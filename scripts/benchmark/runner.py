"""
Experiment runner: the orchestration core of the AMR benchmark pipeline.

For each (representation x model x cv_strategy) combination defined in
the config, it:
  1. Loads the feature matrix + phenotype labels (+ clusters)
  2. Generates or loads CV folds
  3. Trains and evaluates the model per fold
  4. Logs metrics, predictions, and artifacts

With ``resume=True`` the runner detects previously completed folds from
output directories and skips them, enabling incremental runs and job
chaining across Slurm time-limit boundaries.
"""

from __future__ import annotations

import logging
import pathlib
import time
from typing import Optional, Set

import numpy as np

from scipy import sparse

from . import data_loader, evaluate, fold_generator
from .config import ExperimentConfig
from .logger import (
    BenchmarkLogger,
    discard_incomplete_folds,
    find_existing_run,
)
from .models.registry import get_model

# trigger auto-registration of all model wrappers
from .models import sklearn_models as _  # noqa: F401
from .models import resfinder_wrapper as __  # noqa: F401
from .models import kover_wrapper as ___  # noqa: F401
from .models import amrrules_wrapper as ____  # noqa: F401

log = logging.getLogger(__name__)


def _apply_resampling(X, y, method: Optional[str], seed: int):
    """Apply optional resampling to training data."""
    if method is None:
        return X, y

    if method == "smote":
        try:
            from imblearn.over_sampling import SMOTE
            sm = SMOTE(random_state=seed)
            return sm.fit_resample(X, y)
        except ImportError:
            log.warning("imblearn not installed; skipping SMOTE resampling")
            return X, y

    if method == "undersample":
        rng = np.random.RandomState(seed)
        classes, counts = np.unique(y, return_counts=True)
        min_count = counts.min()
        indices = []
        for c in classes:
            c_idx = np.where(y == c)[0]
            chosen = rng.choice(c_idx, size=min_count, replace=False)
            indices.extend(chosen)
        indices = sorted(indices)
        return X[indices], y[indices]

    return X, y


def run_experiment(
    cfg: ExperimentConfig,
    results_dir: pathlib.Path,
    variance_threshold: float = 0.0,
    run_id: Optional[str] = None,
    resume: bool = False,
) -> str:
    """
    Run the full benchmark experiment.

    Parameters
    ----------
    resume : bool
        When True, scan the output tree for previously completed folds and
        skip them.  Partial (killed mid-fold) predictions are cleaned up
        automatically.  New combos get the current *run_id*; resumed
        combos reuse their existing *run_id*.

    Returns the run_id used for logging.
    """
    logger = BenchmarkLogger(results_dir, run_id=run_id)
    run_id = logger.run_id
    log.info("=== Experiment '%s' | run_id=%s | resume=%s ===", cfg.name, run_id, resume)

    for rep in cfg.representations:
        log.info("--- Representation: %s ---", rep.name)

        dataset = data_loader.load_experiment_data(cfg, rep.name)
        X = dataset["X"]
        y = dataset["y"]
        samples = dataset["samples"]
        features = dataset["features"]
        clusters = dataset["clusters"]

        for cv_strat in cfg.cv_strategies:
            log.info("  CV strategy: %s", cv_strat)

            folds = fold_generator.generate_folds(
                strategy=cv_strat,
                y=y,
                n_folds=cfg.n_folds,
                random_seed=cfg.random_seed,
                groups=clusters,
            )

            for model_cfg in cfg.models:
                log.info("    Model: %s", model_cfg.name)

                # -- resume logic: detect completed folds --
                completed_folds: Set[int] = set()
                effective_run_id = run_id

                if resume:
                    prev_run_id, prev_done = find_existing_run(
                        results_dir,
                        cfg.species, cfg.antibiotic, rep.name,
                        model_cfg.name, cv_strat,
                        n_folds=cfg.n_folds,
                    )
                    if prev_done and len(prev_done) == cfg.n_folds:
                        log.info(
                            "      SKIP %s|%s|%s: all %d folds complete (run %s)",
                            rep.name, model_cfg.name, cv_strat,
                            cfg.n_folds, prev_run_id,
                        )
                        continue
                    if prev_run_id and prev_done:
                        completed_folds = prev_done
                        effective_run_id = prev_run_id
                        # Clean up any partial fold rows
                        prev_pred = (
                            results_dir / cfg.species / cfg.antibiotic
                            / rep.name / model_cfg.name / cv_strat
                            / prev_run_id / "predictions.csv"
                        )
                        discard_incomplete_folds(prev_pred, completed_folds)
                        log.info(
                            "      RESUME %s|%s|%s from run %s: folds %s done, "
                            "running remaining",
                            rep.name, model_cfg.name, cv_strat,
                            prev_run_id, sorted(completed_folds),
                        )
                        logger.resume_run_log(effective_run_id)

                run_path = logger.run_dir(
                    cfg.species, cfg.antibiotic, rep.name,
                    model_cfg.name, cv_strat,
                )

                fold_generator.save_folds(
                    folds, run_path / "fold_indices.json"
                )

                logger.save_config_snapshot(run_path, cfg.raw)

                fold_metrics = []

                for fold_idx, (train_idx, test_idx) in enumerate(folds):
                    if fold_idx in completed_folds:
                        log.info("      Fold %d: SKIP (already complete)", fold_idx)
                        continue

                    X_train, y_train = X[train_idx], y[train_idx]
                    X_test, y_test = X[test_idx], y[test_idx]
                    fold_features = features

                    if variance_threshold > 0:
                        X_tr_dense = (
                            X_train.toarray()
                            if sparse.issparse(X_train)
                            else np.asarray(X_train)
                        )
                        col_var = X_tr_dense.var(axis=0)
                        keep = col_var >= variance_threshold
                        X_train = X_train[:, keep]
                        X_test = X_test[:, keep]
                        fold_features = [
                            f for f, k in zip(features, keep) if k
                        ]

                    X_train_r, y_train_r = _apply_resampling(
                        X_train, y_train, cfg.resampling, cfg.random_seed + fold_idx,
                    )

                    model = get_model(model_cfg.name, params=model_cfg.params)

                    t0 = time.time()
                    model.fit(
                        X_train_r, y_train_r,
                        feature_names=fold_features,
                        random_seed=cfg.random_seed + fold_idx,
                    )
                    train_time = time.time() - t0

                    test_sample_ids = [samples[i] for i in test_idx]
                    y_pred = model.predict(X_test, sample_ids=test_sample_ids)

                    y_prob = None
                    try:
                        y_prob = model.predict_proba(X_test)
                    except (NotImplementedError, AttributeError):
                        pass

                    metrics = evaluate.compute_metrics(
                        y_test, y_pred, y_prob, requested=cfg.metrics,
                    )
                    fold_metrics.append(metrics)

                    logger.log_fold(
                        species=cfg.species,
                        antibiotic=cfg.antibiotic,
                        representation=rep.name,
                        model=model_cfg.name,
                        cv_strategy=cv_strat,
                        fold=fold_idx,
                        n_train=len(y_train_r),
                        n_test=len(y_test),
                        n_features=X_train_r.shape[1],
                        random_seed=cfg.random_seed,
                        resampling=cfg.resampling,
                        metrics=metrics,
                        train_time_s=train_time,
                    )

                    logger.save_predictions(
                        run_path, samples, y_test, y_pred, y_prob,
                        test_idx.tolist(),
                        fold_number=fold_idx,
                    )

                    if hasattr(model, "save_artifacts"):
                        model.save_artifacts(run_path, fold=fold_idx)

                    log.info(
                        "      Fold %d: F1=%.3f  AUC=%.3f  MCC=%.3f  (%.1fs)",
                        fold_idx,
                        metrics.get("f1", float("nan")),
                        metrics.get("auroc", float("nan")),
                        metrics.get("mcc", float("nan")),
                        train_time,
                    )

                if fold_metrics:
                    agg = evaluate.aggregate_fold_metrics(fold_metrics)
                    log.info(
                        "    %s | %s | %s  =>  "
                        "F1=%.3f±%.3f  AUC=%.3f±%.3f  MCC=%.3f±%.3f",
                        rep.name, cv_strat, model_cfg.name,
                        agg.get("f1", {}).get("mean", float("nan")),
                        agg.get("f1", {}).get("std", float("nan")),
                        agg.get("auroc", {}).get("mean", float("nan")),
                        agg.get("auroc", {}).get("std", float("nan")),
                        agg.get("mcc", {}).get("mean", float("nan")),
                        agg.get("mcc", {}).get("std", float("nan")),
                    )

    logger.flush_to_master()
    log.info("=== Experiment complete: %s ===", run_id)
    return run_id
