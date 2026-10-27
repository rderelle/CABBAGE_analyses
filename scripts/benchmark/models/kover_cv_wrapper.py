"""
Kover SCM with nested cross-validation for hyperparameter selection ("kover_cv").

Why a separate model.  The benchmark's ``kover`` model uses Kover's
``--hp-choice bound``, which selects the model size with a sample-compression
risk bound and in practice returns a single rule in every fold.  ``kover_cv``
selects the model size (and p / conjunction-vs-disjunction) by cross-validation
instead, while keeping the benchmark's outer folds untouched:

    outer fold k (shared with every other model: same train/test isolates)
      └─ inner folds built from the OUTER TRAINING SET only
           random outer CV        → StratifiedKFold(n_inner)
           lineage_aware outer CV → StratifiedGroupKFold(n_inner) on the
                                    training isolates' PopPUNK/fastlin clusters
         for each (model_type, p): kover learn --hp-choice none --max-rules R on
           the inner-train set; score every prefix of the greedy rule list
           (0..R rules) on the inner-validation set
      └─ pick (model_type, p, n_rules) with the lowest mean inner error
      └─ refit on the full outer training set with those values
      └─ outer test fold scored by the runner exactly as for ``kover``

This reproduces Kover's own ``--hp-choice cv`` procedure
(kover/learning/experiments/experiment_scm.py: one fit per fold x setting up
to max_rules, every model length scored by its greedy prefix, mean 0/1 risk,
ties → fewer rules, then p closest to 1) with one change: WE assign the inner
folds, so that in the lineage-aware arm the inner folds also hold out whole
lineages. Kover's built-in split can only assign inner folds at random.

Requires the runner's build-once context (``kover_full_X`` etc.; see
KoverModel) plus ``kover_train_groups`` and ``kover_cv_strategy``.  Without it
the model raises rather than silently doing something different.

Extra params (YAML models.params) on top of KoverModel's:
  inner_folds        : number of inner folds (default 3)
  selection_metric   : "risk" (Kover's criterion, default) or "balanced_risk"
  max_rules          : upper limit of the greedy path (default 10)
  inner_workers      : inner Kover fits run concurrently (default 1 = sequential). The fits are independent
                       single-setting `kover learn` calls on splits created beforehand, so results are
                       identical for any value; only wall time and peak memory change.
"""

from __future__ import annotations

import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from typing import List, Optional

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .kover_wrapper import KoverModel, _apply_rules, _parse_kover_rules
from .registry import register

log = logging.getLogger(__name__)


@register("kover_cv")
class KoverNestedCVModel(KoverModel):

    def __init__(self, params=None):
        super().__init__(params)
        self._inner_folds = int(self.params.get("inner_folds", 3))
        self._inner_workers = max(1, int(self.params.get("inner_workers", 1)))
        self._selection_metric = self.params.get("selection_metric", "risk")
        self._hp_trace: Optional[dict] = None
        self._constant_prediction: Optional[int] = None  # 0-rule model

    def model_name(self) -> str:
        return "kover_cv"

    # ── public API ────────────────────────────────────────────────────────
    def fit(self, X, y, **kwargs) -> None:
        if "random_seed" in kwargs:
            self._random_seed = kwargs["random_seed"]
        self._feature_names = kwargs.get("feature_names") or [f"f{i}" for i in range(X.shape[1])]
        need = ["kover_full_X", "kover_full_y", "kover_train_idx", "kover_test_idx", "kover_cache_key"]
        missing = [k for k in need if kwargs.get(k) is None]
        if missing:
            raise RuntimeError(
                f"kover_cv needs the runner's build-once context; missing {missing}. "
                "It is only valid with variance_threshold == 0 and no resampling.")
        import tempfile, shutil
        self._tmp_dir = tempfile.mkdtemp(prefix="kovercv_")
        try:
            self._fit_nested(
                kwargs["kover_full_X"], np.asarray(kwargs["kover_full_y"]).astype(int),
                np.asarray(kwargs["kover_train_idx"]).astype(np.int64),
                np.asarray(kwargs["kover_test_idx"]).astype(np.int64),
                kwargs["kover_cache_key"], kwargs.get("kover_train_groups"),
                kwargs.get("kover_cv_strategy", "random"))
        finally:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def predict(self, X, **kwargs) -> np.ndarray:
        if self._constant_prediction is not None:
            return np.full(X.shape[0], self._constant_prediction, dtype=int)
        return super().predict(X, **kwargs)

    def save_artifacts(self, run_path: Path, fold: int) -> None:
        super().save_artifacts(run_path, fold)
        if self._hp_trace is not None:
            with open(Path(run_path) / f"kover_cv_selection_fold{fold}.json", "w") as fh:
                json.dump(self._hp_trace, fh, indent=2, default=str)

    # ── internals ─────────────────────────────────────────────────────────
    def _ensure_dataset(self, full_X, full_y, cache_key):
        """Build the shared Kover dataset once per (species, drug, rep) — same
        cache location and procedure as KoverModel._run_kover_reuse, so a job
        running both kover and kover_cv builds it only once."""
        cache = self._dataset_cache_dir(cache_key)
        ready = cache / ".ready"
        padded_names = self._compute_padding_map()
        if not ready.is_file():
            for stale in ("kover_matrix.tsv", "kover_metadata.tsv", "dataset.kover"):
                try:
                    (cache / stale).unlink()
                except OSError:
                    pass
            self._write_kover_data(full_X, full_y, cache, padded_names)
            cmd = self._build_container_cmd([
                "kover", "dataset", "create", "from-tsv",
                "--genomic-data", "/kover_ds/kover_matrix.tsv",
                "--phenotype-description", "AMR_resistance",
                "--phenotype-metadata", "/kover_ds/kover_metadata.tsv",
                "--output", "/kover_ds/dataset.kover",
            ], cache_dir=cache)
            self._run_kover_step("create", cmd, self._timeout_create)
            for tmp_name in ("kover_matrix.tsv", "kover_metadata.tsv"):
                try:
                    (cache / tmp_name).unlink()
                except OSError:
                    pass
            ready.touch()
        return cache

    def _split(self, cache, tr, te, tag):
        digest = hashlib.md5(tr.tobytes() + b"|" + te.tobytes()).hexdigest()[:12]
        split_id = f"{tag}_{digest}"
        (Path(self._tmp_dir) / f"{split_id}.train").write_text("".join(f"s{int(i)}\n" for i in tr))
        (Path(self._tmp_dir) / f"{split_id}.test").write_text("".join(f"s{int(i)}\n" for i in te))
        cmd = self._build_container_cmd([
            "kover", "dataset", "split", "--dataset", "/kover_ds/dataset.kover", "--id", split_id,
            "--train-ids", f"/kover_data/{split_id}.train", "--test-ids", f"/kover_data/{split_id}.test",
            "--folds", "0", "--random-seed", str(self._random_seed),
        ], cache_dir=cache)
        try:
            self._run_kover_step(f"split_{split_id}", cmd, self._timeout_split)
        except Exception:
            if "already exists" not in self._tail_step_logs():
                raise
        return split_id

    def _learn(self, cache, split_id, model_type, p, max_rules, tag):
        out = f"/kover_data/res_{tag}"
        cmd = self._build_container_cmd([
            "kover", "learn", "scm", "--dataset", "/kover_ds/dataset.kover", "--split", split_id,
            "--model-type", model_type, "--p", str(p), "--max-rules", str(max_rules),
            "--hp-choice", "none", "--n-cpu", "1", "--random-seed", str(self._random_seed),
            "--output-dir", out,
        ], cache_dir=cache)
        self._run_kover_step(f"learn_{tag}", cmd, self._timeout_learn)
        res = Path(self._tmp_dir) / f"res_{tag}" / "results.json"
        mtype, rules = _parse_kover_rules(res)
        for r in rules:
            r["feature"] = self._padded_to_original.get(r["feature"], r["feature"])
        return mtype, rules, res

    def _inner_splitter(self, y_tr, groups_tr, strategy):
        n = self._inner_folds
        minority = int(min(np.bincount(y_tr, minlength=2)))
        n = max(2, min(n, minority))
        note = ""
        if strategy == "lineage_aware" and groups_tr is not None:
            n_groups = len(np.unique(groups_tr))
            if n_groups >= 2:
                n = min(n, n_groups)
                sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=self._random_seed)
                return list(sgkf.split(np.zeros(len(y_tr)), y_tr, groups_tr)), "lineage_grouped", note
            note = "fewer than 2 training lineages: fell back to stratified inner folds"
        skf = StratifiedKFold(n_splits=n, shuffle=True, random_state=self._random_seed)
        return list(skf.split(np.zeros(len(y_tr)), y_tr)), "stratified", note

    @staticmethod
    def _score(y_true, y_pred, metric):
        if metric == "balanced_risk":
            rs = [np.mean(y_pred[y_true == c] != c) for c in (0, 1) if np.any(y_true == c)]
            return float(np.mean(rs))
        return float(np.mean(y_pred != y_true))

    def _prefix_predictions(self, Xv, mtype, rules, k):
        if k == 0:  # empty model, as in Kover: conjunction → all positive, disjunction → all negative
            return np.full(Xv.shape[0], 1 if mtype == "conjunction" else 0, dtype=int)
        return _apply_rules(Xv, self._feature_names, mtype, rules[:k])

    def _fit_nested(self, full_X, full_y, train_idx, test_idx, cache_key, groups_tr, strategy):
        cache = self._ensure_dataset(full_X, full_y, cache_key)
        R = int(self._max_rules)
        types = self._scm_types.split()
        ps = [float(v) for v in self._p_values.split()]
        y_tr = full_y[train_idx]
        g_tr = None if groups_tr is None else np.asarray(groups_tr)
        inner, inner_kind, note = self._inner_splitter(y_tr, g_tr, strategy)

        scores = {(t, p): np.zeros((len(inner), R + 1)) for t, p in product(types, ps)}
        # splits write to the shared dataset, so they are created first and sequentially
        splits = []
        for j, (itr, iva) in enumerate(inner):
            gtr, gva = train_idx[itr], train_idx[iva]
            splits.append((self._split(cache, gtr, gva, f"inner{j}"), gva))
        # the learns only read the dataset and write to their own output dir / log, so they can run concurrently
        tasks = [(j, t, p) for j in range(len(splits)) for t, p in product(types, ps)]
        def run(task):
            j, t, p = task
            return task, self._learn(cache, splits[j][0], t, p, R, f"i{j}_{t}_{p}")
        if self._inner_workers > 1:
            with ThreadPoolExecutor(max_workers=self._inner_workers) as ex:
                results = list(ex.map(run, tasks))
        else:
            results = [run(task) for task in tasks]
        for (j, t, p), (mtype, rules, _) in results:
            gva = splits[j][1]
            Xv, yv = full_X[gva], full_y[gva]
            for k in range(R + 1):
                kk = min(k, len(rules))  # Kover repeats the last model if the path stopped early
                scores[(t, p)][j, k] = self._score(yv, self._prefix_predictions(Xv, mtype, rules, kk),
                                                   self._selection_metric)

        # Kover's selection order: lowest mean score; ties → fewer rules; then p closest to 1
        best = None
        for (t, p), s in scores.items():
            m = s.mean(axis=0)
            for k in range(R + 1):
                cand = (m[k], k, abs(1.0 - p), 0 if t == "conjunction" else 1, t, p)
                if best is None or (not np.isclose(cand[0], best[0]) and cand[0] < best[0]) or \
                        (np.isclose(cand[0], best[0]) and cand[1:4] < best[1:4]):
                    best = cand
        best_score, best_k, _, _, best_t, best_p = best

        self._hp_trace = {
            "selection": "nested_cv", "inner_fold_kind": inner_kind, "inner_folds": len(inner), "note": note,
            "selection_metric": self._selection_metric, "outer_cv_strategy": strategy,
            "best": {"model_type": best_t, "p": best_p, "n_rules": int(best_k), "inner_score": float(best_score)},
            "mean_inner_score": {f"{t}|{p}": s.mean(axis=0).round(6).tolist() for (t, p), s in scores.items()},
        }

        if best_k == 0:
            self._constant_prediction = 1 if best_t == "conjunction" else 0
            self._learned_model_type, self._learned_rules = best_t, []
            log.info("kover_cv selected the empty %s model (constant %d)", best_t, self._constant_prediction)
            return
        split_id = self._split(cache, train_idx, test_idx, "outer")
        mtype, rules, res = self._learn(cache, split_id, best_t, best_p, int(best_k), "final")
        self._learned_model_type, self._learned_rules = mtype, rules
        with open(res) as fh:
            self._results_json_data = json.load(fh)
        log.info("kover_cv selected %s p=%s n_rules=%d (inner %s, %d folds): %s", best_t, best_p, best_k,
                 inner_kind, len(inner), [f"{r['condition']}({r['feature']})" for r in rules])
