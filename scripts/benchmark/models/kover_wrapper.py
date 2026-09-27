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
  timeout_create    : seconds for ``kover dataset create`` (default: 14400 = 4h)
  timeout_split     : seconds for ``kover dataset split``  (default: 3600  = 1h)
  timeout_learn     : seconds for ``kover learn``          (default: 28800 = 8h)
  feature_names     : injected by runner at fit()
  sample_ids_train  : injected by runner at fit()
  sample_ids_test   : injected by runner at fit()

Timeouts.  Kover's TSV → HDF5 ingestion (``dataset create``) scales
roughly linearly with ``n_samples * n_features``.  For our largest
unitig representations (~1.5M features × 14k samples) the create step
can run well past an hour, so the defaults above are intentionally
generous and stay comfortably inside a 24h Slurm wall-clock.  Override
on a per-experiment basis from the YAML config when needed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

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
        self._timeout_create = int(self.params.get("timeout_create", 14400))
        self._timeout_split = int(self.params.get("timeout_split", 3600))
        self._timeout_learn = int(self.params.get("timeout_learn", 28800))
        # When Kover cannot run (container missing, step timeout, non-zero
        # exit) the wrapper can substitute a cheap frequency-difference
        # heuristic.  That keeps the fold "complete" but silently logs made-up
        # numbers *under the kover label*, which misrepresents Kover in the
        # benchmark (e.g. AUC=nan, arbitrary F1 on the ~10M-feature E. coli
        # unitig matrices where `dataset create` times out).  It is therefore
        # OFF by default: a genuine Kover failure now raises, the per-fold
        # handler in runner.py records the combo as failed (no fabricated
        # row), and `--resume` retries it later.  Set
        # ``models.kover.params.allow_fallback: true`` in the YAML to opt back
        # into the heuristic (e.g. for a quick smoke run without a container).
        self._allow_fallback = bool(self.params.get("allow_fallback", False))
        # Build-once dataset reuse.  ``kover dataset create`` (TSV → HDF5
        # ingestion) is by far the most expensive step and scales with
        # ``n_features * n_samples``; on the widest unitig matrices it runs
        # ~2-3 h *per fold*.  Because the underlying representation matrix is
        # identical across folds and CV strategies (only the train/test split
        # differs) we can create the Kover dataset **once**, cache it on the
        # job-local scratch, and drive each fold with a cheap ``dataset split
        # --train-ids/--test-ids`` + ``learn`` against that shared dataset.
        # This turns ~10×(create) into 1×(create) and keeps kover-on-unitigs
        # comfortably inside a 24 h wall clock.  The runner injects the full
        # matrix + fold indices at ``fit()`` (only when it is safe: no
        # per-fold variance filtering and no resampling); when that context is
        # absent we transparently fall back to the legacy per-fold build.
        self._reuse_dataset = bool(self.params.get("reuse_dataset", True))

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

        The per-fold ``tmp_dir`` (which holds the multi-GB transposed TSV
        and the Kover dataset.kover archive) is always removed before
        returning, even on failure or fallback.  Without this every fold
        leaks ~20 GB of node-local SSD and previously caused job-level
        ENOSPC errors after a few folds on wide unitig matrices.  Rules
        and metrics survive the cleanup because they are parsed into
        ``self._learned_rules`` / ``self._results_json_data`` first.
        """
        if "random_seed" in kwargs:
            self._random_seed = kwargs["random_seed"]
        self._feature_names = kwargs.get("feature_names", [])
        if not self._feature_names:
            self._feature_names = [f"f{i}" for i in range(X.shape[1])]

        self._tmp_dir = tempfile.mkdtemp(prefix="kover_")

        # Runner-injected context that lets us build the Kover dataset once
        # and reuse it across folds (see ``_reuse_dataset`` note in __init__).
        # Present only when it is *safe* to do so (no per-fold feature
        # filtering, no resampling), otherwise we fall back to the legacy
        # per-fold build below.
        reuse_ctx = None
        if self._reuse_dataset:
            full_X = kwargs.get("kover_full_X")
            full_y = kwargs.get("kover_full_y")
            train_idx = kwargs.get("kover_train_idx")
            test_idx = kwargs.get("kover_test_idx")
            cache_key = kwargs.get("kover_cache_key")
            if (
                full_X is not None
                and full_y is not None
                and train_idx is not None
                and test_idx is not None
                and cache_key
            ):
                reuse_ctx = (full_X, full_y, train_idx, test_idx, cache_key)

        try:
            try:
                if reuse_ctx is not None:
                    self._run_kover_reuse(*reuse_ctx)
                else:
                    padded_names = self._compute_padding_map()
                    self._write_kover_data(X, y, self._tmp_dir, padded_names)
                    self._run_kover_pipeline()
            except subprocess.CalledProcessError as e:
                # ``stdout`` / ``stderr`` are None when we stream to file
                # (the new default).  Tail the per-step log instead.
                cmd_str = " ".join(e.cmd) if isinstance(e.cmd, list) else str(e.cmd)
                tail = self._tail_step_logs()
                log.error(
                    "Kover container command failed (exit %s).\n  cmd: %s\n  log tail:\n%s",
                    e.returncode, cmd_str, tail,
                )
                self._handle_failure(
                    X, y, reason=f"kover exited {e.returncode}", cause=e,
                )
            except subprocess.TimeoutExpired as e:
                tail = self._tail_step_logs()
                log.error(
                    "Kover step timed out after %ss.\n  cmd: %s\n  log tail:\n%s",
                    e.timeout,
                    " ".join(e.cmd) if isinstance(e.cmd, list) else str(e.cmd),
                    tail,
                )
                self._handle_failure(
                    X, y,
                    reason=(
                        f"kover step timed out after {e.timeout}s "
                        f"({len(self._feature_names)} features — too wide for "
                        f"Kover within the configured timeout)"
                    ),
                    cause=e,
                )
            except (FileNotFoundError, OSError) as e:
                log.error("Kover container not available (%s).", e)
                self._handle_failure(
                    X, y, reason=f"kover container unavailable ({e})", cause=e,
                )
        finally:
            try:
                shutil.rmtree(self._tmp_dir, ignore_errors=True)
            except Exception:  # noqa: BLE001 - cleanup must never fail the run
                log.debug("Could not remove kover tmp_dir %s", self._tmp_dir)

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

    def _compute_padding_map(self) -> List[str]:
        """Pad all feature names to equal length and build the reverse map.

        Kover's ``get_kmer_count`` infers the row count from file size,
        assuming every data line is the same byte length.  When feature
        names differ in length (e.g. variant locus strings) this fails, so
        we pad all names to equal length with ``_`` and keep a
        ``padded → original`` mapping so learned rules can be translated
        back to original names.

        This is deterministic in ``self._feature_names`` alone, so it can be
        recomputed on any fold — important for the reuse path, where the TSV
        (which used to build this map as a side effect) is only written once
        but rule un-padding is still needed on every fold.  Returns the list
        of padded names (row order) for the matrix writer.
        """
        n_features = len(self._feature_names)
        raw_names = [
            self._feature_names[fi] if fi < len(self._feature_names) else f"f{fi}"
            for fi in range(n_features)
        ]
        max_len = max((len(n) for n in raw_names), default=1)
        padded_names: List[str] = [name.ljust(max_len, "_") for name in raw_names]
        self._padded_to_original = {p: r for p, r in zip(padded_names, raw_names)}
        return padded_names

    def _write_kover_data(self, X, y, out_dir, padded_names: List[str]) -> None:
        """Write training data in Kover's transposed TSV format into ``out_dir``.

        ``padded_names`` must be aligned with the columns of ``X`` (see
        :meth:`_compute_padding_map`).

        Memory note.  An earlier version called ``X.toarray()`` here,
        which on a 14k-sample × 730k-feature unitigs matrix materialised
        a ~10 GiB int8 dense ndarray and was a primary contributor to
        Slurm OOM kills.  We now stream feature-by-feature off a CSC
        view of the sparse matrix and reuse a single ``int8`` scratch
        buffer of length ``n_samples`` (~14 KiB).  Peak overhead drops
        from O(n_samples * n_features) to O(n_samples + nnz).
        """
        n_samples, n_features = X.shape
        sample_ids = [f"s{i}" for i in range(n_samples)]

        matrix_path = Path(out_dir) / "kover_matrix.tsv"
        header = "kmers\t" + "\t".join(sample_ids) + "\n"

        # Kover's ``from-tsv`` ingest (get_kmer_count) assumes every data
        # line is the same byte length and that each cell is a single
        # character 0/1.  Gene copy-number matrices contain integers >1
        # (occasionally ≥10, two digits), which breaks that parser and
        # is also outside Kover's model class: SCM rules are
        # Presence/Absence of a feature, not dosage thresholds
        # (Drouin et al. 2016 BMC Genomics; 2019 Sci Rep).  Collapse
        # CN to presence (≥1 → 1) here only — sklearn/LightGBM still
        # see the raw counts.  Binarised gene_cn is NOT gene_pa: the
        # feature vocabularies differ (e.g. CL* loci vs G* families).
        if sparse.issparse(X):
            # CSC gives O(1) column slicing; conversion is cheap (same nnz)
            # and avoids ever holding a dense view of the full matrix.
            Xc = X.tocsc(copy=False)
            indptr = Xc.indptr
            indices = Xc.indices
            data = Xc.data
            buf = np.zeros(n_samples, dtype=np.int8)
            with open(matrix_path, "w") as fh:
                fh.write(header)
                for fi in range(n_features):
                    start, end = indptr[fi], indptr[fi + 1]
                    buf.fill(0)
                    if end > start:
                        buf[indices[start:end]] = (
                            np.asarray(data[start:end]) >= 1
                        ).astype(np.int8, copy=False)
                    # ``tolist()`` returns native Python ints, sidestepping
                    # any numpy-version quirks in str.join over numpy arrays.
                    fh.write(padded_names[fi])
                    fh.write("\t")
                    fh.write("\t".join(map(str, buf.tolist())))
                    fh.write("\n")
        else:
            Xd = np.asarray(X)
            with open(matrix_path, "w") as fh:
                fh.write(header)
                for fi in range(n_features):
                    col = (np.asarray(Xd[:, fi]) >= 1).astype(np.int8, copy=False)
                    fh.write(padded_names[fi])
                    fh.write("\t")
                    fh.write("\t".join(map(str, col.tolist())))
                    fh.write("\n")

        metadata_path = Path(out_dir) / "kover_metadata.tsv"
        with open(metadata_path, "w") as fh:
            for i, label in enumerate(y):
                fh.write(f"s{i}\t{int(label)}\n")

    # ── Container execution ──

    def _build_container_cmd(
        self, kover_args: List[str], cache_dir: Optional[str] = None,
    ) -> List[str]:
        """Build the full command to run Kover inside container.

        The per-fold ``tmp_dir`` is always bound at ``/kover_data``.  When
        ``cache_dir`` is given (reuse path) it is additionally bound at
        ``/kover_ds`` so the shared ``dataset.kover`` created once can be
        read/split across folds without re-materialising it.
        """
        binds: List[Tuple[str, str]] = [(str(self._tmp_dir), "/kover_data")]
        if cache_dir is not None:
            binds.append((str(cache_dir), "/kover_ds"))

        if self._runtime == "docker":
            cmd = ["docker", "run", "--rm", "--platform", "linux/amd64"]
            for host, cont in binds:
                cmd += ["-v", f"{host}:{cont}"]
            cmd.append(self._docker_image)
            return cmd + kover_args
        else:
            sif = os.path.expanduser(self._sif_path)
            cmd = ["singularity", "exec"]
            for host, cont in binds:
                cmd += ["--bind", f"{host}:{cont}"]
            cmd.append(sif)
            return cmd + kover_args

    def _container_path(self, local_name: str) -> str:
        """Map a filename inside tmp_dir to the container mount path."""
        return f"/kover_data/{local_name}"

    def _step_log_path(self, step_name: str) -> Path:
        return Path(self._tmp_dir) / f"kover_{step_name}.log"

    def _run_kover_step(
        self,
        step_name: str,
        cmd: List[str],
        timeout: int,
    ) -> None:
        """Run a Kover container step, streaming stdout+stderr to a log file.

        Memory note.  Earlier versions used
        ``subprocess.run(..., capture_output=True, text=True)`` together
        with Kover's ``--progress`` flag.  For wide unitig matrices Kover
        emits hundreds of MB of progress text per step; ``capture_output``
        buffers the entire stream in this Python process, which compounded
        with already-loaded feature matrices to push us past the Slurm
        memory cap.  Streaming straight to disk caps that overhead at
        whatever the OS write buffer holds (≪ 1 MB) and keeps the log on
        the per-fold ``tmp_dir`` for post-mortem inspection.
        """
        log_path = self._step_log_path(step_name)
        with open(log_path, "wb") as fh:
            subprocess.run(
                cmd,
                check=True,
                stdout=fh,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )

    def _tail_step_logs(self, max_bytes: int = 4096) -> str:
        """Return the last ``max_bytes`` of every kover step log.

        Used to surface useful diagnostic context when a step raises
        ``CalledProcessError`` / ``TimeoutExpired`` and we no longer have
        in-memory ``stdout``/``stderr`` to inspect.
        """
        if not getattr(self, "_tmp_dir", None):
            return "(no tmp_dir)"
        chunks: List[str] = []
        for path in sorted(Path(self._tmp_dir).glob("kover_*.log")):
            try:
                with open(path, "rb") as fh:
                    fh.seek(0, 2)
                    size = fh.tell()
                    fh.seek(max(0, size - max_bytes))
                    tail = fh.read().decode("utf-8", errors="replace")
            except OSError:
                continue
            chunks.append(f"--- {path.name} (last {min(size, max_bytes)} bytes) ---\n{tail}")
        return "\n".join(chunks) if chunks else "(no kover step logs found)"

    def _run_kover_pipeline(self) -> None:
        """Run: dataset create -> dataset split -> learn -> parse results.

        ``--progress`` is intentionally *not* passed to any sub-command:
        Kover writes a progress bar to stderr that grows to hundreds of
        MB on wide unitig matrices and dominates RAM when captured.  The
        per-step log files in ``tmp_dir`` retain Kover's ordinary stdout
        for debugging; they are removed alongside ``tmp_dir`` once the
        fit finishes (success or failure).
        """
        ds_name = "dataset.kover"
        split_id = "bench_split"
        results_dir = "results"

        create_cmd = self._build_container_cmd([
            "kover", "dataset", "create", "from-tsv",
            "--genomic-data", self._container_path("kover_matrix.tsv"),
            "--phenotype-description", "AMR_resistance",
            "--phenotype-metadata", self._container_path("kover_metadata.tsv"),
            "--output", self._container_path(ds_name),
        ])
        log.info(
            "Kover dataset create (tmp=%s, matrix features=%d, timeout=%ds) ...",
            self._tmp_dir, len(self._feature_names), self._timeout_create,
        )
        self._run_kover_step("create", create_cmd, self._timeout_create)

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
        ])
        log.info("Kover dataset split (timeout=%ds) ...", self._timeout_split)
        self._run_kover_step("split", split_cmd, self._timeout_split)

        learn_cmd = self._build_learn_cmd(
            self._container_path(ds_name),
            split_id,
            self._container_path(results_dir),
        )
        log.info(
            "Kover learn %s (timeout=%ds) ...",
            self._model_type, self._timeout_learn,
        )
        self._run_kover_step("learn", learn_cmd, self._timeout_learn)
        log.debug("Kover learn log: %s", self._step_log_path("learn"))

        self._parse_results(Path(self._tmp_dir) / results_dir / "results.json")

    def _build_learn_cmd(
        self,
        ds_path: str,
        split_id: str,
        results_path: str,
        cache_dir: Optional[str] = None,
    ) -> List[str]:
        """Assemble a ``kover learn`` command (SCM or CART) for a given split.

        Shared by the legacy per-fold pipeline and the reuse path so the two
        can never drift apart on hyper-parameters.
        """
        if self._model_type == "scm":
            args = [
                "kover", "learn", "scm",
                "--dataset", ds_path,
                "--split", split_id,
                "--model-type"] + self._scm_types.split() + [
                "--p"] + self._p_values.split() + [
                "--max-rules", str(self._max_rules),
                "--hp-choice", self._hp_choice,
                "--n-cpu", str(self._n_cpu),
                "--output-dir", results_path,
            ]
        else:
            args = [
                "kover", "learn", "tree",
                "--dataset", ds_path,
                "--split", split_id,
                "--criterion", "gini",
                "--max-depth", str(self._max_depth),
                "--hp-choice", self._hp_choice,
                "--n-cpu", str(self._n_cpu),
                "--output-dir", results_path,
            ]
        return self._build_container_cmd(args, cache_dir=cache_dir)

    def _parse_results(self, results_json: Path) -> None:
        """Parse Kover ``results.json``, unpad rule features, store metrics."""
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

    # ── Build-once dataset reuse (walltime fix for wide unitig matrices) ──

    def _dataset_cache_dir(self, cache_key: str) -> Path:
        """Return (and create) the on-scratch cache dir for a shared dataset.

        Rooted at ``$TMPDIR`` (job-local on PBS/Slurm, so it is wiped when the
        job ends and never collides with other jobs) under a sanitised,
        content-derived sub-path.  Because the key encodes species/drug/rep
        *and the matrix shape*, a changed matrix (e.g. after feature
        reduction) naturally lands on a fresh key and forces a rebuild.
        """
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", cache_key)
        cache = Path(tempfile.gettempdir()) / "kover_ds_cache" / safe
        cache.mkdir(parents=True, exist_ok=True)
        return cache

    def _run_kover_reuse(self, full_X, full_y, train_idx, test_idx, cache_key) -> None:
        """Build the Kover dataset once, then split+learn for one fold.

        The expensive ``dataset create`` (TSV → HDF5) is run a single time per
        ``(species, drug, representation)`` and cached on job-local scratch;
        every fold thereafter only pays a cheap ``dataset split
        --train-ids/--test-ids`` plus ``learn``.  Rule un-padding and rule
        application on the external test set are identical to the legacy path.
        """
        cache = self._dataset_cache_dir(cache_key)
        ds_host = cache / "dataset.kover"
        ready = cache / ".ready"
        ds_container = "/kover_ds/dataset.kover"

        # The padded→original map is needed on *every* fold to translate
        # learned rules, but the TSV that used to build it as a side effect is
        # now written only once — so recompute it here (deterministic in the
        # feature names, which the runner passes every fold).
        padded_names = self._compute_padding_map()

        # ── Build the shared dataset exactly once ──
        if not ready.is_file():
            # Clear any partial remnants from an interrupted earlier build.
            for stale in ("kover_matrix.tsv", "kover_metadata.tsv", "dataset.kover"):
                try:
                    (cache / stale).unlink()
                except OSError:
                    pass
            self._write_kover_data(full_X, full_y, cache, padded_names)
            create_cmd = self._build_container_cmd([
                "kover", "dataset", "create", "from-tsv",
                "--genomic-data", "/kover_ds/kover_matrix.tsv",
                "--phenotype-description", "AMR_resistance",
                "--phenotype-metadata", "/kover_ds/kover_metadata.tsv",
                "--output", ds_container,
            ], cache_dir=cache)
            log.info(
                "Kover shared dataset create (cache=%s, features=%d, "
                "samples=%d, timeout=%ds) — built once, reused across folds ...",
                cache, len(self._feature_names), full_X.shape[0],
                self._timeout_create,
            )
            self._run_kover_step("create", create_cmd, self._timeout_create)
            # The multi-GB transposed TSVs are only needed by `create`; drop
            # them now so the cache holds just the compact HDF5 dataset.
            for tmp_name in ("kover_matrix.tsv", "kover_metadata.tsv"):
                try:
                    (cache / tmp_name).unlink()
                except OSError:
                    pass
            ready.touch()
        else:
            log.info(
                "Kover reusing cached dataset %s (skipping create) ...", ds_host,
            )

        # ── Per-fold split + learn against the shared dataset ──
        tr = np.asarray(train_idx).astype(np.int64).ravel()
        te = np.asarray(test_idx).astype(np.int64).ravel()
        # Key the split id on the actual fold membership so it is unique per
        # distinct split (random vs lineage_aware fold N share a seed but not a
        # membership) and idempotent under --resume re-runs.
        digest = hashlib.md5(tr.tobytes() + b"|" + te.tobytes()).hexdigest()[:12]
        split_id = f"sp_{digest}"

        train_ids_path = Path(self._tmp_dir) / "train.ids"
        test_ids_path = Path(self._tmp_dir) / "test.ids"
        train_ids_path.write_text("".join(f"s{int(i)}\n" for i in tr))
        test_ids_path.write_text("".join(f"s{int(i)}\n" for i in te))

        folds_arg = "0" if self._hp_choice == "bound" else "5"
        split_cmd = self._build_container_cmd([
            "kover", "dataset", "split",
            "--dataset", ds_container,
            "--id", split_id,
            "--train-ids", "/kover_data/train.ids",
            "--test-ids", "/kover_data/test.ids",
            "--folds", folds_arg,
            "--random-seed", str(self._random_seed),
        ], cache_dir=cache)
        log.info(
            "Kover dataset split %s (reuse, timeout=%ds) ...",
            split_id, self._timeout_split,
        )
        try:
            self._run_kover_step("split", split_cmd, self._timeout_split)
        except subprocess.CalledProcessError:
            # A split with this id can already exist if the same fold was
            # attempted before (the dataset survives within a job).  That is
            # harmless — reuse it — but any other split failure is real.
            if "already exists" in self._tail_step_logs():
                log.info("Kover split %s already present; reusing it.", split_id)
            else:
                raise

        learn_cmd = self._build_learn_cmd(
            ds_container, split_id, "/kover_data/results", cache_dir=cache,
        )
        log.info(
            "Kover learn %s (reuse split %s, timeout=%ds) ...",
            self._model_type, split_id, self._timeout_learn,
        )
        self._run_kover_step("learn", learn_cmd, self._timeout_learn)
        log.debug("Kover learn log: %s", self._step_log_path("learn"))

        self._parse_results(Path(self._tmp_dir) / "results" / "results.json")

    # ── Failure handling ──

    def _handle_failure(self, X, y, *, reason: str, cause: Exception) -> None:
        """React to a Kover step that could not run.

        By default (``allow_fallback=False``) we re-raise so the runner
        records the fold as *failed* rather than logging fabricated
        heuristic predictions under the ``kover`` label.  The heuristic
        fallback is only used when explicitly opted into via
        ``params.allow_fallback``.
        """
        if self._allow_fallback:
            log.warning(
                "Kover unusable (%s); using frequency-heuristic fallback "
                "because allow_fallback=True. NOTE: these are NOT real Kover "
                "predictions.", reason,
            )
            self._fit_fallback(X, y)
            return
        raise RuntimeError(
            f"Kover failed and allow_fallback is disabled: {reason}. "
            f"The fold is recorded as failed instead of substituting "
            f"heuristic predictions. Enable models.kover.params.allow_fallback "
            f"to fall back, reduce the feature count, or drop kover for this "
            f"representation."
        ) from cause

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
