"""
KernelExplainer fallback for models without an exact SHAP back-end.

Used for ``hist_gradient_boosting``, ``mlp``, and ``svm``.  KernelExplainer
is model-agnostic: it runs ``2 * n_features`` (or more) predictions per
explained sample, which is **slow** at AMR feature widths (100k+ columns).
We protect the user with:

* Conservative defaults — ``max_samples=50``, ``background_size=50``.
* A pre-flight runtime estimate using one prediction call; we abort with
  a clear message if the projected total exceeds ``time_budget`` seconds
  (CLI knob, default 30 min).
* A K-means-summarised background dataset (``shap.kmeans``) so the
  per-sample cost stays linear in the cluster count, not in
  ``background_size``.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from scipy import sparse

from ..result import SHAPResult, select_top_k, stratified_subsample

log = logging.getLogger(__name__)


def _proba_fn(model):
    """Return a callable that maps X → P(y=1) for our wrapper interface.

    Models in :mod:`benchmark.models` expose either ``predict_proba``
    that returns the positive-class probability vector (sklearn wrapper)
    or, for the underlying estimator, a 2-column array.  We probe and
    adapt rather than assume.
    """
    def predict(X):
        try:
            p = model.predict_proba(X)
        except (NotImplementedError, AttributeError):
            return np.asarray(model.predict(X), dtype=np.float32)
        p = np.asarray(p)
        if p.ndim == 2 and p.shape[1] >= 2:
            return p[:, 1]
        return p
    return predict


def explain_kernel(
    *,
    replay,
    max_samples: int,
    top_features: int,
    background_size: int,
    rng: np.random.Generator,
    time_budget_seconds: float = 1800.0,
    nsamples: int | str = "auto",
) -> SHAPResult:
    """Sampled KernelExplainer SHAP for one fold."""
    import shap  # type: ignore

    predict = _proba_fn(replay.model)

    bg = stratified_subsample(
        replay.X_train, replay.y_train, replay.samples_train,
        max_samples=background_size, rng=rng,
    )
    sub = stratified_subsample(
        replay.X_test, replay.y_test, replay.samples_test,
        max_samples=max_samples, rng=rng,
    )
    X_bg = bg["X"]
    X_sub = sub["X"]
    y_sub = sub["y"]
    ids_sub = sub["sample_ids"]

    # Densify both — KernelExplainer mutates rows internally; sparse
    # inputs would force per-sample CSR builds anyway.
    def _dense(A):
        return np.asarray(A.todense() if sparse.issparse(A) else A, dtype=np.float32)
    X_bg = _dense(X_bg)
    X_sub = _dense(X_sub)

    # K-means-summarise the background to a fixed (small) cluster set so
    # the per-explained-sample cost doesn't explode in background_size.
    k = max(5, min(background_size, 20))
    summarised_bg = shap.kmeans(X_bg, k)

    # Pre-flight runtime estimate.  KernelExplainer cost is roughly
    # n_explain × nsamples × predict_cost.  ``nsamples='auto'`` uses
    # 2*n_features + 2048 as of shap 0.45, which on wide AMR matrices
    # would mean hours — we cap it to 1024 unless overridden.
    if nsamples == "auto":
        nsamples = min(2048, max(256, 4 * int(np.log2(max(2, replay.n_features_full + 1)))))

    log.info(
        "  KernelExplainer: %d test rows, %d-cluster background, "
        "nsamples=%s (n_features_full=%d)",
        len(y_sub), k, nsamples, replay.n_features_full,
    )

    t_probe0 = time.time()
    _ = predict(X_sub[:1])
    per_predict = time.time() - t_probe0
    projected = per_predict * float(nsamples) * len(y_sub) * 1.5  # margin
    log.info(
        "    Probe predict: %.3fs/row; projected total ≈ %.0fs",
        per_predict, projected,
    )
    if projected > time_budget_seconds:
        raise RuntimeError(
            f"KernelExplainer projected runtime ≈ {projected:.0f}s exceeds "
            f"budget of {time_budget_seconds:.0f}s.\n"
            "Reduce --max-samples / --background-size, raise --time-budget, "
            "or pick a model with an exact SHAP back-end (tree / linear)."
        )

    t0 = time.time()
    explainer = shap.KernelExplainer(predict, summarised_bg, link="identity")
    raw = explainer.shap_values(X_sub, nsamples=nsamples, silent=True)
    if isinstance(raw, list):
        raw = raw[1] if len(raw) > 1 else raw[0]
    shap_vals = np.asarray(raw, dtype=np.float32)
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[..., 1] if shap_vals.shape[-1] >= 2 else shap_vals[..., 0]
    elapsed = time.time() - t0
    log.info("    SHAP computation: %.1fs", elapsed)

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        expected = float(np.asarray(expected).reshape(-1)[0])

    if shap_vals.shape != X_sub.shape:
        raise RuntimeError(
            f"KernelExplainer returned shape {shap_vals.shape}; "
            f"expected {X_sub.shape}"
        )

    top_idx = select_top_k(shap_vals, top_features)
    return SHAPResult(
        shap_values=shap_vals[:, top_idx],
        feature_indices=top_idx,
        feature_names=[replay.feature_names[int(i)] for i in top_idx],
        X_subset=X_sub[:, top_idx].astype(np.float32, copy=False),
        sample_ids=ids_sub,
        y_subset=y_sub.astype(np.int8, copy=False),
        expected_value=float(expected),
        engine="kernel",
        model_name=replay.model_name,
        fold_idx=replay.fold_idx,
        representation=replay.representation,
        species=replay.species,
        drug=replay.drug,
        cv_strategy=replay.cv_strategy,
        n_features_full=replay.n_features_full,
        runtime_seconds=elapsed,
        extra={"nsamples": int(nsamples), "background_clusters": int(k)},
    )
