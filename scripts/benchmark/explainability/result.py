"""
Common result type + on-disk schema for explanation outputs.

Every engine (Tree / Linear / Kernel / KoverRules) returns a
:class:`SHAPResult`.  The result is serialised via
``np.savez_compressed`` so downstream tools (``summary.py``, plots,
notebooks) can re-load it without depending on this module.

Schema written to ``shap_values_fold{idx}.npz``:

* ``shap_values``       (n_samples, top_k) float32 — already projected to
                        the top-K most important features by mean
                        absolute SHAP across the explained subset.
* ``feature_indices``   (top_k,) int32 — column index into the *full*
                        feature space of the representation matrix.
* ``feature_names``     (top_k,) <U... — feature name strings, parallel
                        to ``feature_indices``.
* ``X_subset``          (n_samples, top_k) float32 — original feature
                        values for the same subset / top-K columns;
                        needed for ``shap.plots.beeswarm`` colouring and
                        for downstream sanity checks.
* ``sample_ids``        (n_samples,) <U... — test sample IDs (same order
                        as ``shap_values``).
* ``y_subset``          (n_samples,) int8 — ground-truth labels for the
                        subset, so :mod:`summary` can compute
                        ``prevalence_R`` / ``prevalence_S`` without
                        re-reading the cohort.
* ``expected_value``    scalar float32 — the model's baseline (the value
                        SHAP attributions are offsets from).
* ``meta``              JSON-encoded UTF-8 byte string with auxiliary
                        scalars: ``engine``, ``model_name``, ``fold``,
                        ``representation``, ``species``, ``drug``,
                        ``cv_strategy``, ``n_features_full``,
                        ``runtime_seconds``.

We use a single JSON-blob field for the metadata rather than dozens of
``np.savez`` keys because numpy promotes everything to arrays and
inspecting scalars later via ``str(npz['model_name'])`` is awkward.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class SHAPResult:
    """Result of explaining a single fold.

    ``shap_values`` and ``X_subset`` are already restricted to the
    top-``K`` most important features — engines do the projection so the
    on-disk artefact stays small even for million-feature unitig
    representations.
    """

    shap_values: np.ndarray
    feature_indices: np.ndarray
    feature_names: Sequence[str]
    X_subset: np.ndarray
    sample_ids: Sequence[str]
    y_subset: np.ndarray
    expected_value: float
    engine: str
    model_name: str
    fold_idx: int
    representation: str
    species: str
    drug: str
    cv_strategy: str
    n_features_full: int
    runtime_seconds: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path) -> Path:
        """Serialise to ``path`` (``.npz``).  Returns the path written."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "engine": self.engine,
            "model_name": self.model_name,
            "fold": int(self.fold_idx),
            "representation": self.representation,
            "species": self.species,
            "drug": self.drug,
            "cv_strategy": self.cv_strategy,
            "n_features_full": int(self.n_features_full),
            "runtime_seconds": float(self.runtime_seconds),
        }
        meta.update(self.extra)
        np.savez_compressed(
            path,
            shap_values=np.asarray(self.shap_values, dtype=np.float32),
            feature_indices=np.asarray(self.feature_indices, dtype=np.int32),
            feature_names=np.asarray(self.feature_names, dtype=object),
            X_subset=np.asarray(self.X_subset, dtype=np.float32),
            sample_ids=np.asarray(self.sample_ids, dtype=object),
            y_subset=np.asarray(self.y_subset, dtype=np.int8),
            expected_value=np.float32(self.expected_value),
            meta=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
        )
        log.info(
            "  Wrote %s  (shape %s, %d features, engine=%s)",
            path.name, tuple(self.shap_values.shape),
            len(self.feature_names), self.engine,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "SHAPResult":
        """Inverse of :meth:`save`.  Loads everything lazily into memory."""
        path = Path(path)
        npz = np.load(path, allow_pickle=True)
        meta = json.loads(bytes(npz["meta"]).decode("utf-8"))
        return cls(
            shap_values=np.asarray(npz["shap_values"]),
            feature_indices=np.asarray(npz["feature_indices"]),
            feature_names=[str(s) for s in np.asarray(npz["feature_names"])],
            X_subset=np.asarray(npz["X_subset"]),
            sample_ids=[str(s) for s in np.asarray(npz["sample_ids"])],
            y_subset=np.asarray(npz["y_subset"]),
            expected_value=float(npz["expected_value"]),
            engine=str(meta.get("engine", "?")),
            model_name=str(meta.get("model_name", "?")),
            fold_idx=int(meta.get("fold", -1)),
            representation=str(meta.get("representation", "?")),
            species=str(meta.get("species", "?")),
            drug=str(meta.get("drug", "?")),
            cv_strategy=str(meta.get("cv_strategy", "?")),
            n_features_full=int(meta.get("n_features_full", 0)),
            runtime_seconds=float(meta.get("runtime_seconds", 0.0)),
            extra={k: v for k, v in meta.items() if k not in {
                "engine", "model_name", "fold", "representation",
                "species", "drug", "cv_strategy", "n_features_full",
                "runtime_seconds",
            }},
        )


def stratified_subsample(
    X,
    y: np.ndarray,
    sample_ids: Sequence[str],
    max_samples: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Take a stratified subsample of (X, y) for SHAP.

    Picks roughly ``max_samples / 2`` rows from each class when both
    classes are present; falls back to a random sample for degenerate
    folds.  Returns indices into the original ``y`` plus the sliced
    arrays so callers can keep ``sample_ids`` aligned.
    """
    n = len(y)
    if max_samples <= 0 or max_samples >= n:
        idx = np.arange(n)
    else:
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2 or counts.min() == 0:
            idx = rng.choice(n, size=max_samples, replace=False)
        else:
            per_class = max(1, max_samples // len(classes))
            picks = []
            for c in classes:
                c_idx = np.where(y == c)[0]
                k = min(per_class, len(c_idx))
                picks.append(rng.choice(c_idx, size=k, replace=False))
            idx = np.concatenate(picks)
            # If rounding lost a few rows, top up uniformly.
            if len(idx) < max_samples:
                pool = np.setdiff1d(np.arange(n), idx, assume_unique=False)
                if len(pool):
                    extra = rng.choice(
                        pool, size=min(max_samples - len(idx), len(pool)),
                        replace=False,
                    )
                    idx = np.concatenate([idx, extra])
        idx = np.sort(idx)
    X_sub = X[idx]
    y_sub = np.asarray(y)[idx]
    ids_sub = [sample_ids[i] for i in idx]
    return {"idx": idx, "X": X_sub, "y": y_sub, "sample_ids": ids_sub}


def select_top_k(shap_values: np.ndarray, k: int) -> np.ndarray:
    """Return indices of the top-``k`` features by mean |SHAP|.

    ``shap_values`` is expected to be 2-D ``(n_samples, n_features)``;
    we collapse the sample axis first, then ``argsort`` descending.
    Stable order: ties broken by feature index.
    """
    if shap_values.ndim != 2:
        raise ValueError(f"Expected 2-D shap_values, got shape {shap_values.shape}")
    n_feat = shap_values.shape[1]
    k = max(1, min(int(k), n_feat))
    mean_abs = np.abs(shap_values).mean(axis=0)
    # Argpartition first for O(n) selection of the top-k, then sort the
    # top-k by descending importance for human-friendly output.
    if k < n_feat:
        unsorted_topk = np.argpartition(-mean_abs, k - 1)[:k]
        order = np.argsort(-mean_abs[unsorted_topk])
        return unsorted_topk[order].astype(np.int32)
    return np.argsort(-mean_abs).astype(np.int32)
