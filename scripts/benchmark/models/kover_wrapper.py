"""
Kover wrapper for the AMR benchmark pipeline.

Kover learns interpretable rule-based models (SCM / CART) from k-mer/unitig
presence-absence data.  Because Kover manages its own dataset format (.kover)
and expects a particular CLI workflow, this wrapper:

  1. Writes training data in Kover's transposed TSV format
  2. Creates a .kover dataset (via container)
  3. Splits and trains inside Kover
  4. Parses the learned rules from results.json
  5. Applies those rules to *our* test set directly, so fold-level metrics
     are comparable with RF / LR / etc.

Container support:
  - Docker  : container_cmd = "docker run --rm --platform linux/amd64 -v {bind}:/kover_data aldro61/kover"
  - Singularity: container_cmd = "singularity exec {sif_path}"
  The wrapper auto-detects based on the params.

Config params (passed in YAML under models.params):
  container_runtime : "docker" | "singularity"   (default: "singularity")
  sif_path          : path to kover.sif           (singularity only)
  docker_image      : Docker image name           (default: "aldro61/kover")
  model_type        : "scm" | "tree"              (default: "scm")
  max_rules         : max rules for SCM            (default: 10)
  p                 : SCM p-values to try          (default: "0.1 1.0 10.0")
  hp_choice         : "cv" | "bound"              (default: "bound")
  scm_model_type    : "conjunction disjunction"    (default: "conjunction disjunction")
  max_depth         : CART max depth               (default: 20)
  n_cpu             : CPUs for Kover CV            (default: 4)
  feature_names     : injected by runner at fit()
  sample_ids_train  : injected by runner at fit()
  sample_ids_test   : injected by runner at fit()
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .base import BaseModel
from .registry import register

log = logging.getLogger(__name__)


def _parse_kover_rules(results_json: Path) -> Tuple[str, List[dict]]:
    """
    Parse rules from Kover's results.json.

    Returns (model_type, rules) where each rule is:
        {"feature": "P0000276", "condition": "presence"|"absence", "importance": float}
    """
    with open(results_json) as fh:
        data = json.load(fh)

    model_info = data.get("model", {})
    model_type = model_info.get("type", "conjunction")
    raw_rules = model_info.get("rules", [])
    importances = model_info.get("rule_importances", [])

    rules: List[dict] = []
    for i, rule_str in enumerate(raw_rules):
        imp = importances[i] if i < len(importances) else 0.0
        if rule_str.startswith("Presence("):
            feat = rule_str[len("Presence("):-1]
            rules.append({"feature": feat, "condition": "presence", "importance": imp})
        elif rule_str.startswith("Absence("):
            feat = rule_str[len("Absence("):-1]
            rules.append({"feature": feat, "condition": "absence", "importance": imp})
        else:
            log.warning("Could not parse Kover rule: %s", rule_str)

    return model_type, rules


def _apply_rules(
    X: np.ndarray,
    feature_names: List[str],
    model_type: str,
    rules: List[dict],
) -> np.ndarray:
    """
    Evaluate Kover's learned rules on a matrix to get predictions.

    For conjunction: sample is positive (1) if ALL rules pass.
    For disjunction: sample is positive (1) if ANY rule passes.
    """
    if not rules:
        return np.zeros(X.shape[0], dtype=int)

    feat_to_idx = {f: i for i, f in enumerate(feature_names)}

    from scipy import sparse
    X_dense = X.toarray() if sparse.issparse(X) else np.asarray(X)

    rule_results = np.ones((X_dense.shape[0], len(rules)), dtype=bool)

    for ri, rule in enumerate(rules):
        feat = rule["feature"]
        if feat not in feat_to_idx:
            log.warning("Rule feature '%s' not found in test data; treating as failed", feat)
            rule_results[:, ri] = False
            continue

        col_idx = feat_to_idx[feat]
        vals = X_dense[:, col_idx]

        if rule["condition"] == "presence":
            rule_results[:, ri] = vals >= 1
        else:
            rule_results[:, ri] = vals < 1

    if model_type == "conjunction":
        preds = rule_results.all(axis=1).astype(int)
    else:
        preds = rule_results.any(axis=1).astype(int)

    return preds


@register("kover")
class KoverModel(BaseModel):
    """
    Wrapper around Kover for rule-based interpretable AMR prediction.

    Runs Kover inside a Docker or Singularity container.
    For each fold, trains on training data and applies learned rules
    to test data for fair cross-model comparison.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)
        self._runtime = self.params.get("container_runtime", "singularity")
        self._sif_path = self.params.get("sif_path", "~/sif-images/kover.sif")
        self._docker_image = self.params.get("docker_image", "aldro61/kover")
        self._model_type = self.params.get("model_type", "scm")
        self._max_rules = self.params.get("max_rules", 10)
        self._p_values = self.params.get("p", "0.1 1.0 10.0")
        self._hp_choice = self.params.get("hp_choice", "bound")
        self._scm_types = self.params.get("scm_model_type", "conjunction disjunction")
        self._max_depth = self.params.get("max_depth", 20)
        self._n_cpu = self.params.get("n_cpu", 4)

        self._learned_model_type: Optional[str] = None
        self._learned_rules: List[dict] = []
        self._feature_names: List[str] = []
        self._padded_to_original: Dict[str, str] = {}
        self._results_json_data: Optional[dict] = None
        self._random_seed: int = self.params.get("random_seed", 42)

    def model_name(self) -> str:
        return f"kover_{self._model_type}"

    def fit(self, X, y, **kwargs) -> None:
        """
        Prepare Kover input from training data, run Kover, parse rules.
        Falls back to heuristic if container is unavailable.
        """
        if "random_seed" in kwargs:
            self._random_seed = kwargs["random_seed"]
        self._feature_names = kwargs.get("feature_names", [])
        if not self._feature_names:
            self._feature_names = [f"f{i}" for i in range(X.shape[1])]

        self._tmp_dir = tempfile.mkdtemp(prefix="kover_")

        try:
            self._write_kover_data(X, y)
            self._run_kover_pipeline()
        except subprocess.CalledProcessError as e:
            log.error(
                "Kover container command failed (exit %s).\n  cmd: %s\n  stdout: %s\n  stderr: %s",
                e.returncode,
                " ".join(e.cmd) if isinstance(e.cmd, list) else e.cmd,
                (e.stdout or "")[-2000:],
                (e.stderr or "")[-2000:],
            )
            log.warning("Using fallback predictor for this fold.")
            self._fit_fallback(X, y)
        except (FileNotFoundError, OSError) as e:
            log.warning("Kover container not available (%s). Using fallback predictor.", e)
            self._fit_fallback(X, y)

    def predict(self, X, **kwargs) -> np.ndarray:
        if self._learned_rules:
            return _apply_rules(
                X, self._feature_names,
                self._learned_model_type or "conjunction",
                self._learned_rules,
            )
        return self._predict_fallback(X)

    def predict_proba(self, X) -> np.ndarray:
        raise NotImplementedError("Kover returns discrete rules, not probabilities")

    def get_rules(self) -> List[dict]:
        return self._learned_rules

    def get_kover_metrics(self) -> Optional[dict]:
        """Return Kover's own internal metrics if available."""
        if self._results_json_data:
            return self._results_json_data.get("metrics", {})
        return None

    def save_artifacts(self, run_path: Path, fold: int) -> None:
        """Persist Kover rules and internal metrics to the run directory."""
        if not self._learned_rules:
            return
        artifact = {
            "fold": fold,
            "model_type": self._learned_model_type,
            "rules": self._learned_rules,
        }
        if self._results_json_data:
            artifact["kover_metrics"] = self._results_json_data.get("metrics", {})

        out = run_path / f"kover_rules_fold{fold}.json"
        with open(out, "w") as fh:
            json.dump(artifact, fh, indent=2, default=str)
        log.debug("Saved Kover rules to %s", out)

    # ── Data preparation ──

    def _write_kover_data(self, X, y) -> None:
        """Write training data in Kover's transposed TSV format.

        Kover's ``get_kmer_count`` infers the row count from file size,
        assuming every data line is the same byte length.  When feature
        names differ in length (e.g. variant locus strings) this fails.
        We pad all names to equal length with ``_`` and keep a mapping
        so learned rules can be translated back to original names.
        """
        from scipy import sparse
        X_dense = X.toarray() if sparse.issparse(X) else np.asarray(X)
        n_samples, n_features = X_dense.shape

        sample_ids = [f"s{i}" for i in range(n_samples)]

        raw_names = [
            self._feature_names[fi] if fi < len(self._feature_names) else f"f{fi}"
            for fi in range(n_features)
        ]
        max_len = max(len(n) for n in raw_names) if raw_names else 1
        self._padded_to_original = {}
        padded_names: List[str] = []
        for name in raw_names:
            padded = name.ljust(max_len, "_")
            padded_names.append(padded)
            self._padded_to_original[padded] = name

        matrix_path = Path(self._tmp_dir) / "kover_matrix.tsv"
        with open(matrix_path, "w") as fh:
            header = "kmers\t" + "\t".join(sample_ids) + "\n"
            fh.write(header)
            for fi in range(n_features):
                row = "\t".join(str(int(X_dense[si, fi])) for si in range(n_samples))
                fh.write(f"{padded_names[fi]}\t{row}\n")

        metadata_path = Path(self._tmp_dir) / "kover_metadata.tsv"
        with open(metadata_path, "w") as fh:
            for i, label in enumerate(y):
                fh.write(f"s{i}\t{int(label)}\n")

    # ── Container execution ──

    def _build_container_cmd(self, kover_args: List[str]) -> List[str]:
        """Build the full command to run Kover inside container."""
        if self._runtime == "docker":
            return [
                "docker", "run", "--rm", "--platform", "linux/amd64",
                "-v", f"{self._tmp_dir}:/kover_data",
                self._docker_image,
            ] + kover_args
        else:
            sif = os.path.expanduser(self._sif_path)
            return [
                "singularity", "exec",
                "--bind", f"{self._tmp_dir}:/kover_data",
                sif,
            ] + kover_args

    def _container_path(self, local_name: str) -> str:
        """Map a filename inside tmp_dir to the container mount path."""
        return f"/kover_data/{local_name}"

    def _run_kover_pipeline(self) -> None:
        """Run: dataset create -> dataset split -> learn -> parse results."""
        ds_name = "dataset.kover"
        split_id = "bench_split"
        results_dir = "results"

        # 1. Create dataset
        create_cmd = self._build_container_cmd([
            "kover", "dataset", "create", "from-tsv",
            "--genomic-data", self._container_path("kover_matrix.tsv"),
            "--phenotype-description", "AMR_resistance",
            "--phenotype-metadata", self._container_path("kover_metadata.tsv"),
            "--output", self._container_path(ds_name),
            "--progress",
        ])
        log.info("Kover dataset create (tmp=%s, matrix features=%d) ...",
                 self._tmp_dir, len(self._feature_names))
        subprocess.run(create_cmd, check=True, capture_output=True, text=True, timeout=600)

        # 2. Split dataset (Kover needs a split even for bound selection)
        # Use nearly all data for training so Kover sees the same amount
        # of data as sklearn models.  The tiny held-out set satisfies
        # Kover's internal API requirement without wasting data.
        folds_arg = "0" if self._hp_choice == "bound" else "5"
        split_cmd = self._build_container_cmd([
            "kover", "dataset", "split",
            "--dataset", self._container_path(ds_name),
            "--id", split_id,
            "--train-size", "0.999",
            "--folds", folds_arg,
            "--random-seed", str(self._random_seed),
            "--progress",
        ])
        log.info("Kover dataset split ...")
        subprocess.run(split_cmd, check=True, capture_output=True, text=True, timeout=300)

        # 3. Learn model
        if self._model_type == "scm":
            learn_cmd = self._build_container_cmd([
                "kover", "learn", "scm",
                "--dataset", self._container_path(ds_name),
                "--split", split_id,
                "--model-type"] + self._scm_types.split() + [
                "--p"] + self._p_values.split() + [
                "--max-rules", str(self._max_rules),
                "--hp-choice", self._hp_choice,
                "--n-cpu", str(self._n_cpu),
                "--output-dir", self._container_path(results_dir),
                "--progress",
            ])
        else:
            learn_cmd = self._build_container_cmd([
                "kover", "learn", "tree",
                "--dataset", self._container_path(ds_name),
                "--split", split_id,
                "--criterion", "gini",
                "--max-depth", str(self._max_depth),
                "--hp-choice", self._hp_choice,
                "--n-cpu", str(self._n_cpu),
                "--output-dir", self._container_path(results_dir),
                "--progress",
            ])

        log.info("Kover learn %s ...", self._model_type)
        result = subprocess.run(
            learn_cmd, check=True, capture_output=True, text=True, timeout=3600,
        )
        log.debug("Kover stdout:\n%s", result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout)

        # 4. Parse results and unpad feature names
        results_json = Path(self._tmp_dir) / results_dir / "results.json"
        if results_json.exists():
            self._learned_model_type, self._learned_rules = _parse_kover_rules(results_json)
            with open(results_json) as fh:
                self._results_json_data = json.load(fh)
            for rule in self._learned_rules:
                rule["feature"] = self._padded_to_original.get(
                    rule["feature"], rule["feature"]
                )
            log.info(
                "Kover learned %d rules (%s): %s",
                len(self._learned_rules),
                self._learned_model_type,
                [f"{r['condition']}({r['feature']})" for r in self._learned_rules],
            )
        else:
            log.warning("No results.json found in Kover output")

    # ── Fallback: simple frequency-based predictor ──

    def _fit_fallback(self, X, y) -> None:
        from scipy import sparse
        X_dense = X.toarray() if sparse.issparse(X) else np.asarray(X)

        pos_mask = y == 1
        neg_mask = y == 0
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            self._top_features = np.array([], dtype=int)
            self._majority = int(pos_mask.sum() >= neg_mask.sum())
            return

        pos_freq = X_dense[pos_mask].mean(axis=0)
        neg_freq = X_dense[neg_mask].mean(axis=0)
        diff = np.abs(pos_freq - neg_freq)
        top_k = min(self._max_rules, len(diff))
        self._top_features = np.argsort(diff)[-top_k:]
        self._top_direction = (
            pos_freq[self._top_features] > neg_freq[self._top_features]
        ).astype(int)
        self._threshold = top_k / 2.0

    def _predict_fallback(self, X) -> np.ndarray:
        from scipy import sparse
        X_dense = X.toarray() if sparse.issparse(X) else np.asarray(X)

        if not hasattr(self, "_top_features") or len(self._top_features) == 0:
            majority = getattr(self, "_majority", 0)
            return np.full(X_dense.shape[0], majority, dtype=int)

        sub = X_dense[:, self._top_features]
        scores = np.sum((sub == self._top_direction).astype(float), axis=1)
        return (scores >= self._threshold).astype(int)
