"""
TreeExplainer wrapper: exact SHAP for tree ensembles.

Covers Random Forest, XGBoost, LightGBM, and (sklearn) Gradient Boosting
classifiers.  Uses the underlying ``_model`` from our :mod:`models`
wrappers — :class:`benchmark.models.sklearn_models._SklearnWrapper`
already exposes it as ``model._model`` so we don't need a special API.

Two memory knobs (defaults match the plan):

* ``max_samples`` — subsample rows from ``X_test`` (stratified by ``y``)
  before computing SHAP.  10 M-feature × 200-row × 4 B = 8 GB transient,
  versus 140 GB for the full test set.
* ``top_features`` — project the resulting SHAP matrix onto the top-K
  features by mean absolute SHAP.  Persists 200 × 1000 × 4 B = 0.8 MB.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Sequence

import numpy as np
from scipy import sparse

from ..result import SHAPResult, select_top_k, stratified_subsample

log = logging.getLogger(__name__)


def _underlying_estimator(model) -> Any:
    """Return the raw sklearn / xgboost / lightgbm estimator behind a wrapper."""
    inner = getattr(model, "_model", None)
    if inner is None:
        raise TypeError(
            f"{type(model).__name__} has no ._model attribute — "
            "cannot dispatch to shap.TreeExplainer"
        )
    return inner


def _normalise_shap_output(raw: Any, expected_value: Any) -> tuple[np.ndarray, float]:
    """Coerce SHAP output to a 2-D float32 ``(n_samples, n_features)``.

    ``shap.TreeExplainer.shap_values`` returns:
    * list[ndarray] for multi-class (one element per class)
    * ndarray (n, f, n_classes) for newer SHAP versions
    * ndarray (n, f) for binary in some explainers

    We always extract the positive-class contributions (index 1) for
    binary AMR resistance prediction.
    """
    if isinstance(raw, list):
        # list of (n_samples, n_features) — one per class
        if len(raw) == 1:
            arr = raw[0]
        else:
            arr = raw[1]
        ev = expected_value[1] if isinstance(expected_value, (list, np.ndarray)) else expected_value
    elif isinstance(raw, np.ndarray) and raw.ndim == 3:
        # (n_samples, n_features, n_classes) — newer SHAP
        arr = raw[..., 1] if raw.shape[-1] >= 2 else raw[..., 0]
        ev = expected_value[1] if isinstance(expected_value, (list, np.ndarray)) and len(expected_value) > 1 else expected_value
    else:
        arr = np.asarray(raw)
        ev = expected_value
    if isinstance(ev, (list, tuple, np.ndarray)):
        ev = float(np.asarray(ev).reshape(-1)[0])
    return np.asarray(arr, dtype=np.float32), float(ev)


def _is_xgboost(estimator) -> bool:
    return "XGB" in type(estimator).__name__


def _is_lightgbm(estimator) -> bool:
    return "LGBM" in type(estimator).__name__


def _xgboost_native_shap(estimator, X_dense: np.ndarray) -> tuple[np.ndarray, float]:
    """Use XGBoost's built-in TreeSHAP (``pred_contribs=True``).

    This bypasses ``shap.TreeExplainer``, which has a recurring
    incompatibility with XGBoost 3.x's JSON-array ``base_score`` format
    (shap < 0.50 raises ``could not convert string to float: '[...]'``).
    XGBoost's own SHAP implementation is exact TreeSHAP — same numbers,
    no dependency drift.
    """
    import xgboost as xgb  # type: ignore

    booster = estimator.get_booster()
    dmat = xgb.DMatrix(X_dense)
    contribs = booster.predict(dmat, pred_contribs=True)
    # Shape: (n_samples, n_features + 1).  Last column is the bias term
    # (model output baseline) — that's exactly SHAP's ``expected_value``.
    shap_vals = np.asarray(contribs[:, :-1], dtype=np.float32)
    bias = float(np.mean(contribs[:, -1]))
    return shap_vals, bias


def _lightgbm_native_shap(estimator, X_dense: np.ndarray) -> tuple[np.ndarray, float]:
    """Use LightGBM's built-in ``pred_contrib=True`` TreeSHAP."""
    contribs = estimator.predict(X_dense, pred_contrib=True)
    contribs = np.asarray(contribs, dtype=np.float32)
    if contribs.ndim == 2 and contribs.shape[1] == X_dense.shape[1] + 1:
        shap_vals = contribs[:, :-1]
        bias = float(np.mean(contribs[:, -1]))
        return shap_vals, bias
    raise RuntimeError(
        f"LightGBM pred_contrib returned unexpected shape {contribs.shape} "
        f"(expected (n, {X_dense.shape[1] + 1}))"
    )


def explain_tree(
    *,
    replay,                   # ReplayedFold
    max_samples: int,
    top_features: int,
    rng: np.random.Generator,
) -> SHAPResult:
    """Compute exact tree SHAP for one fold and project to top-K features."""
    estimator = _underlying_estimator(replay.model)

    sub = stratified_subsample(
        replay.X_test, replay.y_test, replay.samples_test,
        max_samples=max_samples, rng=rng,
    )
    X_sub = sub["X"]
    y_sub = sub["y"]
    ids_sub = sub["sample_ids"]

    if sparse.issparse(X_sub):
        X_sub_dense = np.asarray(X_sub.todense(), dtype=np.float32)
    else:
        X_sub_dense = np.ascontiguousarray(X_sub, dtype=np.float32)

    log.info(
        "  TreeSHAP (%s): %d test rows subsampled (R=%d, S=%d), %d features",
        type(estimator).__name__, len(y_sub),
        int(y_sub.sum()), int((1 - y_sub).sum()),
        replay.n_features_full,
    )

    t0 = time.time()
    if _is_xgboost(estimator):
        # XGBoost 3.x ships exact TreeSHAP natively; using it avoids the
        # shap 0.49 / xgboost 3.x base_score parsing bug.
        shap_vals, expected = _xgboost_native_shap(estimator, X_sub_dense)
    elif _is_lightgbm(estimator):
        shap_vals, expected = _lightgbm_native_shap(estimator, X_sub_dense)
    else:
        import shap  # type: ignore
        explainer = shap.TreeExplainer(estimator)
        raw = explainer.shap_values(X_sub_dense)
        shap_vals, expected = _normalise_shap_output(raw, explainer.expected_value)
    elapsed = time.time() - t0
    log.info("    SHAP computation: %.1fs", elapsed)

    if shap_vals.shape != X_sub_dense.shape:
        raise RuntimeError(
            f"TreeExplainer returned shape {shap_vals.shape}; "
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
        expected_value=expected,
        engine="tree",
        model_name=replay.model_name,
        fold_idx=replay.fold_idx,
        representation=replay.representation,
        species=replay.species,
        drug=replay.drug,
        cv_strategy=replay.cv_strategy,
        n_features_full=replay.n_features_full,
        runtime_seconds=elapsed,
    )
