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

Memory diagnostics
------------------
Wide-matrix species (Klebsiella, S. pneumoniae, E. coli, MTB, ...) push
the per-fold peak RSS close to the Slurm cgroup limit on a 245 GiB node.
The runner emits short ``Memory:`` lines at every memory-relevant
boundary (after dataset load, before/after each fit, after each fold) so
that post-mortem log analysis can pinpoint exactly *where* in the
lifecycle a future OOM occurred.  The numbers come from
``/proc/self/status`` (``VmRSS`` for the live RSS, ``VmHWM`` for the
per-process high-water mark) which is free of Python overhead and does
not require ``psutil``.

Pre-cast policy
---------------
Dense ``int8`` feature matrices fed to numerical models (RF, SGD,
XGBoost, LightGBM, ...) are cast once to ``float32`` *inside the runner*
right after slicing, then the int8 reference is dropped.  This:

* Releases the int8 train/test slices before ``model.fit`` allocates its
  own float32 buffer (saves ~1× X_train of peak RAM).
* Pins SGD at float32 (sklearn ≥ 1.4 accepts a ``[float64, float32]``
  dtype list) instead of the float64 it would otherwise promote to,
  halving SGD's peak.
* Is a no-op for sparse inputs, already-float inputs, and non-numerical
  models (kover, resfinder, amrrules) which expect raw 0/1 byte inputs.
"""

from __future__ import annotations

import gc
import logging
import os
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
from .models import kover_cv_wrapper as _____  # noqa: F401  (registers "kover_cv")
from .models import amrrules_wrapper as ____  # noqa: F401

log = logging.getLogger(__name__)

# ── Memory instrumentation (Layer 1) ──

def _read_self_status() -> tuple[float, float]:
    """Return (current_rss_gib, peak_rss_gib) by reading /proc/self/status.

    ``VmRSS`` is the live resident set size; ``VmHWM`` is the per-process
    high-water mark (monotonically non-decreasing across the process'
    lifetime).  Linux-only, but every Slurm node we target is Linux, so
    we keep this as a pure stdlib helper rather than pulling in psutil.

    Returns ``(0.0, 0.0)`` on non-Linux systems / read failures so callers
    can log unconditionally without try/except clutter.
    """
    rss_kb = peak_kb = 0
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    peak_kb = int(line.split()[1])
                if rss_kb and peak_kb:
                    break
    except OSError:
        return 0.0, 0.0
    return rss_kb / 1024.0 / 1024.0, peak_kb / 1024.0 / 1024.0


def _log_mem(stage: str, indent: str = "      ") -> None:
    """Emit a single ``Memory:`` INFO line tagged with a lifecycle stage.

    The stage label is free-form and is meant to be greppable in
    post-mortem (e.g. ``rg "Memory: after fit"``).
    """
    rss, peak = _read_self_status()
    if rss == 0.0 and peak == 0.0:
        return
    log.info("%sMemory: rss=%.1f GiB (peak=%.1f GiB) [%s]", indent, rss, peak, stage)


# ── Pre-cast policy (Layer 2) ──

#: Models that internally upcast int8 → float{32,64}.  For these we
#: pre-cast in the runner so the int8 X_train slice can be freed before
#: model.fit allocates its own float buffer.  See module docstring.
_FLOAT_PREFERRING_MODELS = frozenset({
    "random_forest",
    "logistic_regression",
    "sgd_log_loss",
    "gradient_boosting",
    "hist_gradient_boosting",
    "xgboost",
    "lightgbm",
    "svm",
    "mlp",
})


#: Boosting libraries that accept scipy sparse with *either* int32 or int64
#: indices.  For these we can always fall back to a CSR float32 when a dense
#: float32 cast would be too large.
_SPARSE_ANY_INDEX_MODELS = frozenset({
    "lightgbm", "xgboost", "hist_gradient_boosting",
})

#: Upper bound on the dense float32 buffer we are willing to allocate for a
#: single train/test slice.  Above this we keep the data sparse (when the
#: model supports it) rather than materialising a huge contiguous ndarray.
#: Override via ``AMR_BENCHMARK_MAX_PRECAST_BYTES`` (bytes).  Default 200 GiB.
_MAX_PRECAST_BYTES = int(
    os.environ.get("AMR_BENCHMARK_MAX_PRECAST_BYTES", str(200 * 1024 ** 3))
)

_INT32_MAX = np.iinfo(np.int32).max


def _matrix_nbytes(X) -> int:
    """In-memory byte footprint of a dense ndarray *or* a scipy sparse matrix.

    ``numpy.ndarray`` exposes ``.nbytes`` directly, but scipy sparse matrices
    do not — their storage is spread across the ``data``/``indices``/``indptr``
    (CSR/CSC) or ``data``/``row``/``col`` (COO) arrays.  Summing those gives a
    comparable figure without densifying.  Returns 0 for objects that expose
    no recognisable buffer (so callers can log defensively).
    """
    if sparse.issparse(X):
        total = 0
        for attr in ("data", "indices", "indptr", "row", "col"):
            buf = getattr(X, attr, None)
            if buf is not None:
                total += buf.nbytes
        return total
    return int(getattr(X, "nbytes", 0))


def _maybe_precast_to_float32(X, model_name: str):
    """Return ``X`` in a float32 form suitable for a numerical model.

    No-op for non-numerical models (kover, resfinder, amrrules).  For
    numerical models the behaviour depends on the layout and size:

    * **Already sparse** — returned as float32 CSR/CSC (values cast only,
      no densification).  Every numerical wrapper here accepts sparse.
    * **Dense int8 that fits the budget** — cast to a contiguous dense
      float32 ndarray (the historical fast path).
    * **Dense int8 that would blow the budget** — the ~10M-feature unitig
      matrices produce a float32 dense copy of several hundred GiB, which
      OOM-crashes mid-fit and wastes the whole node.  Instead we convert to
      a CSR float32 when the model can consume it:
        - boosting libs (LightGBM/XGBoost/HGB) accept int64 indices, so they
          always get sparse;
        - sklearn tree/linear models (RF/SGD/LR/...) reject int64-indexed
          CSR, so they only get sparse when the matrix is int32-safe
          (``n_features`` and ``nnz`` both < 2**31).
      If neither dense nor sparse is viable (e.g. RF on the widest unitig
      matrices where ``nnz`` exceeds the int32 limit), a ``MemoryError`` is
      raised *before* any large allocation.  The per-fold handler in
      :func:`run_experiment` catches it, skips the combo cleanly, and
      ``--resume`` leaves it for a future feature-reduced run — far better
      than a 20-minute fit that dies on the final allocation.
    """
    if model_name not in _FLOAT_PREFERRING_MODELS:
        return X
    if sparse.issparse(X):
        return X.astype(np.float32) if X.dtype != np.float32 else X
    if not isinstance(X, np.ndarray) or X.dtype != np.int8:
        return X

    projected_bytes = X.shape[0] * X.shape[1] * 4  # dense float32 footprint
    if projected_bytes <= _MAX_PRECAST_BYTES:
        return X.astype(np.float32, copy=True)

    # Dense float32 would exceed the budget — try a sparse fallback.
    nnz = int(np.count_nonzero(X))
    int32_safe = X.shape[1] < _INT32_MAX and nnz < _INT32_MAX
    can_sparse = model_name in _SPARSE_ANY_INDEX_MODELS or int32_safe
    if can_sparse:
        Xs = sparse.csr_matrix(X, dtype=np.float32)
        if int32_safe:
            if Xs.indices.dtype != np.int32:
                Xs.indices = Xs.indices.astype(np.int32, copy=False)
            if Xs.indptr.dtype != np.int32:
                Xs.indptr = Xs.indptr.astype(np.int32, copy=False)
        log.warning(
            "      Dense float32 for %s would need %.0f GiB (> budget %.0f GiB); "
            "using CSR float32 instead (%d features, nnz=%d, %s indices).",
            model_name, projected_bytes / 1024 ** 3,
            _MAX_PRECAST_BYTES / 1024 ** 3, X.shape[1], nnz,
            Xs.indices.dtype,
        )
        return Xs

    raise MemoryError(
        f"{model_name}: dense float32 cast needs "
        f"{projected_bytes / 1024 ** 3:.0f} GiB (> budget "
        f"{_MAX_PRECAST_BYTES / 1024 ** 3:.0f} GiB) and the matrix is too wide "
        f"for int32 CSR ({X.shape[1]} features, nnz={nnz} >= 2**31), which "
        f"sklearn {model_name} requires. Reduce unitig features (frequency "
        f"filter) or raise AMR_BENCHMARK_MAX_PRECAST_BYTES."
    )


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

    _log_mem("experiment start", indent="")

    for rep in cfg.representations:
        log.info("--- Representation: %s ---", rep.name)

        dataset = data_loader.load_experiment_data(cfg, rep.name)
        X = dataset["X"]
        y = dataset["y"]
        samples = dataset["samples"]
        features = dataset["features"]
        clusters = dataset["clusters"]

        _log_mem(f"loaded {rep.name} (X {getattr(X, 'shape', '?')} {getattr(X, 'dtype', '?')})", indent="  ")

        try:
            _run_representation(
                cfg=cfg,
                rep=rep,
                X=X,
                y=y,
                samples=samples,
                features=features,
                clusters=clusters,
                results_dir=results_dir,
                logger=logger,
                run_id=run_id,
                resume=resume,
                variance_threshold=variance_threshold,
            )
        finally:
            # Release the per-representation matrix (often 10–150 GiB) and
            # any cached COO/CSR views before loading the next one.  The
            # nested helper makes ``X``/``y``/etc. local references that
            # vanish when this scope exits, but we also drop the
            # ``dataset`` dict and force a GC cycle so the kernel actually
            # gets the pages back before the next ``load_experiment_data``
            # allocation kicks off.  This is what previously caused
            # OOM-kills on the second representation despite the first
            # finishing cleanly.
            del X, y, samples, features, clusters, dataset
            gc.collect()
            _log_mem(f"after gc.collect() post-{rep.name}", indent="  ")

    logger.flush_to_master()
    log.info("=== Experiment complete: %s ===", run_id)
    return run_id


def _run_representation(
    cfg: ExperimentConfig,
    rep,
    X,
    y,
    samples,
    features,
    clusters,
    results_dir: pathlib.Path,
    logger: BenchmarkLogger,
    run_id: str,
    resume: bool,
    variance_threshold: float,
) -> None:
    """Run all (cv_strategy x model) combinations for a single representation.

    Extracted from ``run_experiment`` so the per-representation locals
    (X, folds, fold_metrics, ...) live in a stack frame that is destroyed
    before the next representation is loaded — which combined with the
    explicit ``gc.collect`` in the caller is enough to hand large numpy
    buffers back to the kernel without waiting for cyclic GC.
    """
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
            combo_failed = False

            for fold_idx, (train_idx, test_idx) in enumerate(folds):
                if fold_idx in completed_folds:
                    log.info("      Fold %d: SKIP (already complete)", fold_idx)
                    continue

                # Per-fold safety net: an exception here (e.g. a wrapper
                # raising MemoryError because dense X is too large, or a
                # transient library failure) must not kill the whole
                # job.  We log, mark the combo as failed, and break out
                # of the fold loop so the outer loop moves on to the
                # next model.  The failed fold simply won't appear in
                # predictions.csv, so --resume will retry it later if
                # the underlying issue is fixed.
                #
                # Note: this CANNOT catch Slurm OOM-kills (SIGKILL) —
                # for that we rely on proactive memory checks in the
                # model wrappers themselves (see HistGradientBoostingModel).
                try:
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

                    # Layer 2: pre-cast int8 → float32 for numerical models so
                    # the int8 train/test slices can be released before
                    # model.fit allocates its own float buffer.  See module
                    # docstring; helper short-circuits for sparse / float /
                    # external (kover, resfinder, ...) models.
                    X_train_cast = _maybe_precast_to_float32(X_train, model_cfg.name)
                    X_test_cast = _maybe_precast_to_float32(X_test, model_cfg.name)
                    if X_train_cast is not X_train:
                        log.info(
                            "      Pre-cast int8 → float32 for %s "
                            "(X_train %s, frees ~%.1f GiB)",
                            model_cfg.name, X_train.shape,
                            _matrix_nbytes(X_train) / 1024 ** 3,
                        )
                        del X_train, X_test
                        X_train, X_test = X_train_cast, X_test_cast
                        gc.collect()
                    del X_train_cast, X_test_cast

                    X_train_r, y_train_r = _apply_resampling(
                        X_train, y_train, cfg.resampling, cfg.random_seed + fold_idx,
                    )

                    model = get_model(model_cfg.name, params=model_cfg.params)

                    _log_mem(f"fold {fold_idx} {model_cfg.name} pre-fit")

                    fit_kwargs = dict(
                        feature_names=fold_features,
                        random_seed=cfg.random_seed + fold_idx,
                    )
                    # Kover's dataset-create step scales with n_features and
                    # dominates walltime on wide unitig matrices.  Hand the
                    # wrapper the full matrix + this fold's indices so it can
                    # build the Kover dataset once per (species, drug, rep) and
                    # only split+learn per fold.  Safe only when the columns
                    # this fold trains on are the *full* feature set (no
                    # per-fold variance filtering) and the rows are the plain
                    # split (no resampling); otherwise fall back to the
                    # legacy per-fold build inside the wrapper.
                    if (
                        model_cfg.name in ("kover", "kover_cv")
                        and variance_threshold == 0
                        and cfg.resampling is None
                    ):
                        fit_kwargs.update(
                            kover_full_X=X,
                            kover_full_y=y,
                            kover_train_idx=train_idx,
                            kover_test_idx=test_idx,
                            kover_cache_key=(
                                f"{cfg.species}__{cfg.antibiotic}__{rep.name}"
                                f"__{X.shape[0]}x{X.shape[1]}"
                            ),
                            # kover_cv only: inner folds are built from the
                            # outer training set and, for lineage-aware outer
                            # CV, grouped by the same clusters (kover ignores).
                            kover_train_groups=(
                                None if clusters is None
                                else np.asarray(clusters)[train_idx]
                            ),
                            kover_cv_strategy=cv_strat,
                        )

                    t0 = time.time()
                    model.fit(X_train_r, y_train_r, **fit_kwargs)
                    train_time = time.time() - t0

                    _log_mem(f"fold {fold_idx} {model_cfg.name} post-fit")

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
                except Exception as exc:  # noqa: BLE001
                    log.exception(
                        "      Fold %d: FAILED for %s|%s|%s — %s: %s. "
                        "Skipping remaining folds for this model and "
                        "continuing with the next combo.",
                        fold_idx, rep.name, model_cfg.name, cv_strat,
                        type(exc).__name__, exc,
                    )
                    combo_failed = True
                    break
                finally:
                    # Nudge the GC between folds.  The next iteration
                    # rebinds every per-fold local (X_train, model, ...),
                    # but for very large estimators (random forests with
                    # hundreds of trees, Kover dataset handles, etc.) we
                    # would rather hand the pages back to the kernel
                    # *before* allocating the next fold's slices.
                    gc.collect()

            if combo_failed:
                log.warning(
                    "    %s | %s | %s  =>  SKIPPED (errored out; "
                    "resume will retry)",
                    rep.name, cv_strat, model_cfg.name,
                )
                continue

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
