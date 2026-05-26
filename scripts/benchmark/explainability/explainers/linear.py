"""
LinearExplainer wrapper: exact SHAP for linear classifiers.

Used for ``logistic_regression`` and ``sgd_log_loss`` (whose underlying
estimator is a sklearn ``SGDClassifier`` with ``loss='log_loss'``).

The math reduces to a matrix multiply of the coefficient vector against
``(X - mean(X_background))``, so this is fast even on millions of
features — but we still subsample to keep the on-disk artefact small
and to align with the tree path output schema.

Background data
---------------
``shap.LinearExplainer(model, background)`` uses the background mean to
centre the explanations.  We pass a stratified sub-sample of
``X_train`` (default 100 rows) for both classes; for sparse matrices
SHAP accepts CSR directly and handles the mean efficiently.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from scipy import sparse

from ..result import SHAPResult, select_top_k, stratified_subsample

log = logging.getLogger(__name__)


def _underlying(model):
    inner = getattr(model, "_model", None)
    if inner is None:
        raise TypeError(
            f"{type(model).__name__} has no ._model attribute — "
            "cannot dispatch to shap.LinearExplainer"
        )
    return inner


def _stratified_background(X_train, y_train, sample_ids_train, size: int, rng):
    """Reuse the result-side helper to keep stratification consistent."""
    return stratified_subsample(
        X_train, y_train, sample_ids_train, max_samples=size, rng=rng,
    )


def explain_linear(
    *,
    replay,
    max_samples: int,
    top_features: int,
    background_size: int,
    rng: np.random.Generator,
) -> SHAPResult:
    """Compute exact linear SHAP for one fold and project to top-K features."""
    import shap  # type: ignore

    estimator = _underlying(replay.model)

    bg = _stratified_background(
        replay.X_train, replay.y_train, replay.samples_train,
        size=background_size, rng=rng,
    )
    sub = stratified_subsample(
        replay.X_test, replay.y_test, replay.samples_test,
        max_samples=max_samples, rng=rng,
    )

    X_bg = bg["X"]
    X_sub = sub["X"]
    y_sub = sub["y"]
    ids_sub = sub["sample_ids"]

    log.info(
        "  LinearExplainer: %d background rows, %d test rows, %d features",
        X_bg.shape[0], X_sub.shape[0], replay.n_features_full,
    )

    t0 = time.time()
    # interventional perturbation is the SHAP default since v0.42; it's
    # what we want — assumes feature independence, matches the linear
    # model's own coefficient interpretation.
    explainer = shap.LinearExplainer(
        estimator, X_bg, feature_perturbation="interventional"
    )
    # LinearExplainer handles sparse natively; only densify the small
    # subset for downstream plotting + storage.
    raw_shap = explainer.shap_values(X_sub)
    if isinstance(raw_shap, list):
        raw_shap = raw_shap[1] if len(raw_shap) > 1 else raw_shap[0]
    shap_vals = np.asarray(raw_shap, dtype=np.float32)
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[..., 1] if shap_vals.shape[-1] >= 2 else shap_vals[..., 0]

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        expected = float(np.asarray(expected).reshape(-1)[0])
    elapsed = time.time() - t0
    log.info("    SHAP computation: %.1fs", elapsed)

    if sparse.issparse(X_sub):
        X_sub_dense = np.asarray(X_sub.todense(), dtype=np.float32)
    else:
        X_sub_dense = np.ascontiguousarray(X_sub, dtype=np.float32)
    if shap_vals.shape != X_sub_dense.shape:
        raise RuntimeError(
            f"LinearExplainer returned shape {shap_vals.shape}; "
            f"expected {X_sub_dense.shape}"
        )

    top_idx = select_top_k(shap_vals, top_features)
    return SHAPResult(
        shap_values=shap_vals[:, top_idx],
        feature_indices=top_idx,
        feature_names=[replay.feature_names[int(i)] for i in top_idx],
        X_subset=X_sub_dense[:, top_idx].astype(np.float32, copy=False),
        sample_ids=ids_sub,
        y_subset=y_sub.astype(np.int8, copy=False),
        expected_value=float(expected),
        engine="linear",
        model_name=replay.model_name,
        fold_idx=replay.fold_idx,
        representation=replay.representation,
        species=replay.species,
        drug=replay.drug,
        cv_strategy=replay.cv_strategy,
        n_features_full=replay.n_features_full,
        runtime_seconds=elapsed,
    )
