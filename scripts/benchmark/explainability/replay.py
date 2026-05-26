"""
Re-fit a single fold of a finished benchmark run from its on-disk
artefacts.

We never persist trained estimators (pickled RF / XGBoost on 10 M
features ≈ 5-10 GB each).  Instead, ``replay_fold`` reproduces the
training conditions deterministically:

1. Read ``config_snapshot.yaml`` from the run directory.
2. Parse the run-dir path itself to recover representation, model,
   cv_strategy, species, drug, and run_id.
3. Read ``fold_indices.json[fold_idx]`` to recover train / test rows.
4. Call :func:`benchmark.data_loader.load_experiment_data` with the
   snapshotted config — this transparently handles ``.tsv.gz`` and
   density-aware loading.
5. Apply Layer 2 pre-cast (int8 → float32) the same way
   :mod:`benchmark.runner` does.
6. Build the model via :func:`benchmark.models.registry.get_model` using
   the parameters from the snapshot and call ``.fit`` with the same
   ``random_seed`` (``cfg.random_seed + fold_idx``) the runner used.
7. Predict on ``X_test`` and compare to the matching rows in
   ``predictions.csv``.  Strict by default — exit non-zero if agreement
   drops below ``--min-agreement`` (CLI knob, default 0.99).

The returned :class:`ReplayedFold` carries everything an engine needs.
"""

from __future__ import annotations

import gc
import json
import logging
import pathlib
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

# Importing runner has the side effect of registering all model wrappers
# (sklearn, kover, resfinder, amrrules).  We deliberately reuse its
# Layer 2 helper instead of duplicating the dtype-cast policy.
from .. import config as _config
from .. import data_loader
from .. import runner as _runner
from ..models.registry import get_model

log = logging.getLogger(__name__)


@dataclass
class ReplayedFold:
    """Everything an explainer engine needs for one (run, fold) pair."""

    cfg: _config.ExperimentConfig
    model: Any  # benchmark.models.base.BaseModel — fitted
    X_train: Any
    X_test: Any
    y_train: np.ndarray
    y_test: np.ndarray
    samples_train: List[str]
    samples_test: List[str]
    feature_names: List[str]
    n_features_full: int
    fold_idx: int
    species: str
    drug: str
    representation: str
    model_name: str
    cv_strategy: str
    run_id: str
    agreement: float  # vs predictions.csv
    train_time_seconds: float

    def free_training_data(self) -> None:
        """Drop X_train + y_train so wide-matrix folds don't double up.

        Engines usually only need ``X_test`` (+ a small slice of
        ``X_train`` for background).  After the explainer has sampled
        its background we call this to give the kernel back the largest
        chunk of memory.
        """
        try:
            del self.X_train
        except AttributeError:
            pass
        self.X_train = None
        gc.collect()


# ── run-dir layout helpers ──────────────────────────────────────────────

_RUN_DIR_RE = re.compile(
    r"^(?P<results>.*)/(?P<species>[^/]+)/(?P<drug>[^/]+)/(?P<rep>[^/]+)/"
    r"(?P<model>[^/]+)/(?P<cv>[^/]+)/(?P<run_id>\d{8}_\d{6}_[0-9a-f]+)/?$"
)


def parse_run_dir(run_dir: pathlib.Path) -> Dict[str, str]:
    """Extract (species, drug, rep, model, cv, run_id) from a run dir.

    The layout is fixed by :class:`benchmark.logger.BenchmarkLogger` and
    is reproduced in :mod:`runner` so we hard-code it here rather than
    threading another argument through every CLI call.
    """
    run_dir = pathlib.Path(run_dir).resolve()
    m = _RUN_DIR_RE.match(str(run_dir))
    if not m:
        raise ValueError(
            f"Could not parse run-dir layout from {run_dir}.\n"
            "Expected <results>/<species>/<drug>/<rep>/<model>/<cv>/<run_id>"
        )
    return m.groupdict()


def load_snapshot(run_dir: pathlib.Path) -> _config.ExperimentConfig:
    """Load ``config_snapshot.yaml`` from ``run_dir``."""
    snap = pathlib.Path(run_dir) / "config_snapshot.yaml"
    if not snap.exists():
        raise FileNotFoundError(f"Missing config_snapshot.yaml under {run_dir}")
    return _config.load_config(snap)


def load_fold_indices(run_dir: pathlib.Path, fold_idx: int) -> Dict[str, np.ndarray]:
    """Return ``{'train': ..., 'test': ...}`` int32 arrays for one fold."""
    path = pathlib.Path(run_dir) / "fold_indices.json"
    with open(path) as fh:
        all_folds = json.load(fh)
    if not isinstance(all_folds, list) or fold_idx >= len(all_folds):
        raise ValueError(
            f"fold {fold_idx} not in {path} (have {len(all_folds)} folds)"
        )
    f = all_folds[fold_idx]
    return {
        "train": np.asarray(f["train"], dtype=np.int64),
        "test": np.asarray(f["test"], dtype=np.int64),
    }


def available_folds(run_dir: pathlib.Path) -> List[int]:
    """Return ``[0, 1, ..., n_folds-1]`` for the run."""
    path = pathlib.Path(run_dir) / "fold_indices.json"
    with open(path) as fh:
        return list(range(len(json.load(fh))))


# ── replay ─────────────────────────────────────────────────────────────

def _find_model_config(cfg: _config.ExperimentConfig, model_name: str) -> _config.ModelConfig:
    for m in cfg.models:
        if m.name == model_name:
            return m
    available = [m.name for m in cfg.models]
    raise ValueError(
        f"Model '{model_name}' not in snapshot.  Available: {available}"
    )


def _slice_X(X, idx: np.ndarray):
    """Fancy-index X with int64 row indices, mirroring runner.py."""
    if sparse.issparse(X):
        return X[idx]
    return np.ascontiguousarray(np.asarray(X)[idx])


def _refit_predictions_path(run_dir: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(run_dir) / "predictions.csv"


def _check_agreement(
    y_pred_recomputed: np.ndarray,
    samples: Sequence[str],
    fold_idx: int,
    predictions_csv: pathlib.Path,
) -> float:
    """Compare re-fit ``y_pred`` against the stored ``predictions.csv``.

    Returns the fraction of rows where the prediction matches.  Logs a
    warning if the row counts differ (some runs had fold-mid kills).
    """
    if not predictions_csv.exists():
        log.warning(
            "  predictions.csv missing in %s — skipping agreement check",
            predictions_csv.parent,
        )
        return float("nan")
    df = pd.read_csv(predictions_csv)
    df = df[df["fold"] == fold_idx].copy()
    if df.empty:
        log.warning(
            "  predictions.csv has no rows for fold %d — skipping agreement check",
            fold_idx,
        )
        return float("nan")
    df = df.set_index("sample_id")
    common = [s for s in samples if s in df.index]
    if not common:
        log.warning("  no overlapping sample IDs vs predictions.csv")
        return float("nan")
    expected = df.loc[common, "y_pred"].to_numpy()
    actual = np.asarray(
        [y_pred_recomputed[i] for i, s in enumerate(samples) if s in df.index]
    )
    agree = float((expected == actual).mean()) if len(expected) else float("nan")
    log.info(
        "  Re-fit prediction agreement (fold %d): %.2f%% over %d test rows",
        fold_idx, 100.0 * agree, len(common),
    )
    return agree


def replay_fold(
    run_dir: pathlib.Path,
    fold_idx: int,
    *,
    min_agreement: float = 0.99,
    allow_mismatch: bool = False,
) -> ReplayedFold:
    """Re-fit a single fold and validate it against ``predictions.csv``.

    Raises :class:`RuntimeError` when prediction agreement drops below
    ``min_agreement``, unless ``allow_mismatch`` is ``True``.  The check
    catches non-determinism (a stale snapshot, wrong sklearn version,
    accidental cohort drift).  Warnings only when ``predictions.csv`` is
    absent or has no rows for the fold.
    """
    run_dir = pathlib.Path(run_dir).resolve()
    parts = parse_run_dir(run_dir)
    log.info(
        "Replaying %s/%s/%s/%s/%s fold %d",
        parts["species"], parts["drug"], parts["rep"],
        parts["model"], parts["cv"], fold_idx,
    )

    cfg = load_snapshot(run_dir)
    model_cfg = _find_model_config(cfg, parts["model"])
    rep_name = parts["rep"]

    fold = load_fold_indices(run_dir, fold_idx)

    log.info("  Loading experiment data for representation '%s'…", rep_name)
    dataset = data_loader.load_experiment_data(cfg, rep_name)
    X = dataset["X"]
    y = dataset["y"]
    samples = dataset["samples"]
    features = dataset["features"]
    n_features_full = X.shape[1]

    train_idx, test_idx = fold["train"], fold["test"]
    if max(int(train_idx.max()), int(test_idx.max())) >= len(samples):
        raise RuntimeError(
            f"fold_indices.json points past the dataset (max idx "
            f"{max(int(train_idx.max()), int(test_idx.max()))}, n_samples "
            f"{len(samples)}).  Did the cohort or representation change "
            "since the run was logged?"
        )

    X_train = _slice_X(X, train_idx)
    X_test = _slice_X(X, test_idx)
    y_train = y[train_idx]
    y_test = y[test_idx]
    samples_train = [samples[i] for i in train_idx]
    samples_test = [samples[i] for i in test_idx]

    # Layer 2 pre-cast — runner does this exact step right before fit.
    X_train_cast = _runner._maybe_precast_to_float32(X_train, model_cfg.name)
    X_test_cast = _runner._maybe_precast_to_float32(X_test, model_cfg.name)
    if X_train_cast is not X_train:
        log.info(
            "  Pre-cast int8 → float32 for %s "
            "(X_train %s, frees ~%.1f GiB)",
            model_cfg.name, X_train.shape,
            X_train.nbytes / 1024 ** 3 if hasattr(X_train, "nbytes") else 0.0,
        )
        del X_train, X_test
        X_train, X_test = X_train_cast, X_test_cast
        gc.collect()
    del X_train_cast, X_test_cast

    # Free the full-cohort X — we already sliced it.
    del X, dataset
    gc.collect()

    seed = int(cfg.random_seed) + int(fold_idx)
    log.info(
        "  Building '%s' with snapshot params and seed %d…", model_cfg.name, seed,
    )
    model = get_model(model_cfg.name, params=dict(model_cfg.params))

    t0 = time.time()
    model.fit(X_train, y_train, feature_names=features, random_seed=seed)
    train_time = time.time() - t0
    log.info("  Re-fit complete in %.1fs", train_time)

    y_pred = np.asarray(model.predict(X_test, sample_ids=samples_test))

    agreement = _check_agreement(
        y_pred, samples_test, fold_idx, _refit_predictions_path(run_dir)
    )
    if not np.isnan(agreement) and agreement < min_agreement and not allow_mismatch:
        raise RuntimeError(
            f"Re-fit agreement {agreement:.4f} < {min_agreement:.4f}.\n"
            "Likely cause: cohort or representation changed since the "
            "run was logged, or sklearn/xgboost version drift.\n"
            "Pass --allow-mismatch to continue anyway (results still "
            "interpretable as long as the model retrained sensibly)."
        )

    return ReplayedFold(
        cfg=cfg,
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        samples_train=samples_train,
        samples_test=samples_test,
        feature_names=list(features),
        n_features_full=n_features_full,
        fold_idx=fold_idx,
        species=parts["species"],
        drug=parts["drug"],
        representation=rep_name,
        model_name=model_cfg.name,
        cv_strategy=parts["cv"],
        run_id=parts["run_id"],
        agreement=agreement,
        train_time_seconds=train_time,
    )
