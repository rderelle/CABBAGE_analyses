"""
Scikit-learn model wrappers for the AMR benchmark pipeline.

Each wrapper conforms to BaseModel and auto-registers via @register.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import numpy as np
from scipy import sparse
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from .base import BaseModel
from .registry import register

log = logging.getLogger(__name__)


_N_JOBS_DEFAULT_CAP = 16

#: Width thresholds (number of columns) above which we tighten the
#: ``n_jobs`` cap *at fit time*.  See :func:`_adaptive_n_jobs`.
#:
#: The numbers come from the per-thread histogram cost of the histogram-
#: based gradient boosters (XGBoost ``tree_method=hist``, LightGBM,
#: HistGradientBoosting): each worker holds 256 bins × n_features × 8
#: bytes ≈ ``n_features * 2 KiB`` of gradient/hessian sums.
#:
#: At 1 M features that's 2 GiB / thread (32 GiB at 16 threads — borderline);
#: at 3 M features it's 6 GiB / thread (96 GiB at 16 threads — way over).
#: Empirically the K. pneumoniae unitigs runs (4.9 M features) OOM'd on a
#: 245 GiB cgroup with 16 threads.  Capping to 8 / 4 there caps the
#: histogram bucket at ~50 / ~25 GiB, a tight but workable budget.
_WIDE_FEATURES_THRESHOLD = 1_000_000
_WIDE_N_JOBS_CAP = 8
_ULTRAWIDE_FEATURES_THRESHOLD = 3_000_000
_ULTRAWIDE_N_JOBS_CAP = 4

#: Env override so ops can dial the wide-matrix cap without a code change.
_WIDE_CAP_ENV = "AMR_BENCHMARK_WIDE_N_JOBS_CAP"
_ULTRAWIDE_CAP_ENV = "AMR_BENCHMARK_ULTRAWIDE_N_JOBS_CAP"


def _resolve_n_jobs(value: Any, cap: int = _N_JOBS_DEFAULT_CAP) -> int:
    """Resolve ``n_jobs`` for parallel estimators with a memory-safe cap.

    Why this exists.  ``RandomForestClassifier``, ``XGBClassifier`` and
    ``LGBMClassifier`` all default to ``n_jobs=-1`` (all cores) when
    handed our config, but on a 64-CPU node training on wide unitig
    matrices each thread carries its own histogram / per-tree working
    buffers.  We have observed Slurm OOM kills well below the requested
    --mem because of this.  Speedup from 16 → 64 threads is only ~10 %
    on these matrices, while RAM scales near-linearly with thread count,
    so capping the default to 16 is a strict win for throughput.

    This is the *init-time* cap (we don't yet know the matrix shape).
    The *fit-time* tightening lives in :func:`_adaptive_n_jobs` and is
    applied by per-model ``fit`` overrides.

    Resolution rules:
      * Positive ``int`` (e.g. ``8``) is respected as-is — the user has
        explicitly chosen a value in YAML.
      * ``None``, ``-1`` or any non-positive value means "auto": use
        ``SLURM_CPUS_PER_TASK`` if set, else ``os.cpu_count()``, then
        clamp to ``cap``.

    Parameters
    ----------
    value : Any
        Whatever the user (or wrapper default) put in ``params['n_jobs']``.
    cap : int
        Upper bound applied in auto mode.  Override per-wrapper if a
        model is genuinely embarrassingly parallel and memory-cheap.
    """
    if isinstance(value, int) and value > 0:
        return value
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm and slurm.isdigit() and int(slurm) > 0:
        avail = int(slurm)
    else:
        avail = os.cpu_count() or 1
    return max(1, min(avail, cap))


def _adaptive_n_jobs(X, current: int) -> int:
    """Tighten ``n_jobs`` for wide-matrix fits to keep histograms in check.

    Called from each parallel wrapper's ``fit`` once it knows ``X.shape``.
    The histograms grow linearly in ``n_features × n_threads``, so on
    very wide matrices we drop the thread count rather than rely on a
    universal init-time cap.

    The function never *raises* the thread count — passing a
    user-specified ``n_jobs=4`` will still result in 4 threads even on a
    narrow matrix.  Override the thresholds via the env vars
    ``AMR_BENCHMARK_WIDE_N_JOBS_CAP`` and
    ``AMR_BENCHMARK_ULTRAWIDE_N_JOBS_CAP``.
    """
    n_features = getattr(X, "shape", (None, 0))[1]
    if not n_features:
        return current
    wide_cap = int(os.environ.get(_WIDE_CAP_ENV) or _WIDE_N_JOBS_CAP)
    ultra_cap = int(os.environ.get(_ULTRAWIDE_CAP_ENV) or _ULTRAWIDE_N_JOBS_CAP)
    if n_features > _ULTRAWIDE_FEATURES_THRESHOLD:
        target = ultra_cap
    elif n_features > _WIDE_FEATURES_THRESHOLD:
        target = wide_cap
    else:
        return current
    if not isinstance(current, int) or current <= 0:
        return target
    return min(current, target)


def _apply_adaptive_n_jobs(model, X, label: str) -> None:
    """Apply :func:`_adaptive_n_jobs` to ``model._model.n_jobs`` in place.

    Logs a single INFO line when the cap actually changes the value.
    Safe no-op if the underlying estimator has no ``n_jobs`` parameter.
    """
    try:
        current = model._model.get_params().get("n_jobs")
    except Exception:  # noqa: BLE001 - never block a fit on diagnostics
        return
    target = _adaptive_n_jobs(X, current if isinstance(current, int) else -1)
    if target != current:
        log.info(
            "%s: capping n_jobs %s → %d for wide matrix (%d features)",
            label, current, target, getattr(X, "shape", ("?", "?"))[1],
        )
        try:
            model._model.set_params(n_jobs=target)
        except Exception:  # noqa: BLE001
            pass


class _SklearnWrapper(BaseModel):
    """Generic wrapper that delegates to an sklearn estimator."""

    _estimator_class = None

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)
        self._model = self._estimator_class(**self.params)

    def fit(self, X, y, **kwargs) -> None:
        self._model.fit(X, y)

    def predict(self, X, **kwargs) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        proba = self._model.predict_proba(X)
        return proba[:, 1]

    def get_params(self) -> Dict[str, Any]:
        return self._model.get_params()


@register("random_forest")
class RandomForestModel(_SklearnWrapper):
    _estimator_class = RandomForestClassifier

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        params = dict(params or {})
        params["n_jobs"] = _resolve_n_jobs(params.get("n_jobs"))
        defaults = {"n_estimators": 500, "max_features": "sqrt"}
        merged = {**defaults, **params}
        super().__init__(merged)

    def fit(self, X, y, **kwargs) -> None:
        # Layer 3: drop n_jobs further when the matrix is genuinely wide
        # (≥1 M features).  RF builds trees in parallel and each worker
        # carries its own bootstrap-sample buffer; ~3 GiB / thread at
        # 5 M features is enough to OOM-kill a 245 GiB cgroup at 16
        # threads, even when the data itself fits comfortably.
        _apply_adaptive_n_jobs(self, X, "random_forest")
        super().fit(X, y, **kwargs)

    def model_name(self) -> str:
        return "random_forest"


@register("logistic_regression")
class LogisticRegressionModel(_SklearnWrapper):
    _estimator_class = LogisticRegression

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        defaults = {"C": 1.0, "max_iter": 1000, "solver": "saga"}
        merged = {**defaults, **(params or {})}
        super().__init__(merged)

    def model_name(self) -> str:
        return "logistic_regression"


@register("sgd_log_loss")
class SGDLogLossModel(_SklearnWrapper):
    """SGD-optimised logistic regression.

    Minimises the same L2-regularised log-loss objective as
    :class:`LogisticRegression`, but via stochastic gradient descent.
    Results are close to (but not bit-identical with) the ``saga`` solver;
    both converge to the same minimum up to tolerance.

    Regularisation knob differs from ``LogisticRegression``:
    ``alpha_sgd ≈ 1 / (C_lr * n_samples)``.  Default ``alpha=1e-4``
    works well for typical AMR feature matrices.

    Natively handles scipy CSR, binary 0/1 features need no scaling.
    ``predict_proba`` is supported directly thanks to ``loss='log_loss'``.
    """

    _estimator_class = SGDClassifier

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        defaults = {
            "loss": "log_loss",
            "penalty": "l2",
            "alpha": 1e-4,
            "max_iter": 50,
            "tol": 1e-3,
            "early_stopping": True,
            "n_iter_no_change": 5,
            "average": True,
        }
        merged = {**defaults, **(params or {})}
        super().__init__(merged)

    def fit(self, X, y, **kwargs) -> None:
        seed = kwargs.get("random_seed")
        if seed is not None:
            self._model.set_params(random_state=int(seed))
        self._model.fit(X, y)

    def model_name(self) -> str:
        return "sgd_log_loss"


@register("svm")
class SVMModel(_SklearnWrapper):
    _estimator_class = SVC

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        defaults = {"kernel": "rbf", "probability": True}
        merged = {**defaults, **(params or {})}
        super().__init__(merged)

    def model_name(self) -> str:
        return "svm"


@register("gradient_boosting")
class GradientBoostingModel(_SklearnWrapper):
    _estimator_class = GradientBoostingClassifier

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        defaults = {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.1}
        merged = {**defaults, **(params or {})}
        super().__init__(merged)

    def model_name(self) -> str:
        return "gradient_boosting"


@register("hist_gradient_boosting")
class HistGradientBoostingModel(_SklearnWrapper):
    """Histogram-based gradient boosting (sklearn).

    Multi-threaded via OpenMP (respects ``OMP_NUM_THREADS``); no ``n_jobs``
    parameter.  Not mathematically identical to
    :class:`GradientBoostingClassifier`, but covers the same niche at a
    fraction of the wall time.

    Memory caveat: ``HistGradientBoostingClassifier`` requires dense input.
    Densifying a wide AMR matrix (e.g. unitigs with ~1.5M columns) can
    easily exceed 20 GB per copy, and HGB allocates several internal
    copies — Slurm OOM-kills the whole job, taking out every model that
    would have run after.  To avoid that, this wrapper estimates the
    dense float32 size of ``X`` on each call and raises ``MemoryError``
    *before* any allocation when it exceeds ``max_dense_bytes``
    (default 16 GiB).  Override per-experiment via params, e.g.
    ``params.max_dense_bytes: 32_000_000_000`` if you have headroom.

    For very wide reps prefer ``xgboost`` or ``lightgbm`` — both handle
    sparse CSR natively and have no such limit.
    """

    _estimator_class = HistGradientBoostingClassifier
    _DEFAULT_MAX_DENSE_BYTES = 16 * 1024 ** 3  # 16 GiB

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        params = dict(params or {})
        # Pop wrapper-only knob before forwarding to the estimator; sklearn
        # would otherwise reject the unknown keyword.
        self._max_dense_bytes = int(
            params.pop("max_dense_bytes", self._DEFAULT_MAX_DENSE_BYTES)
        )
        defaults = {
            "max_iter": 200,
            "learning_rate": 0.1,
            "max_depth": None,
            "l2_regularization": 0.0,
            "early_stopping": True,
        }
        merged = {**defaults, **params}
        super().__init__(merged)

    def _check_dense_size(self, X) -> None:
        n_rows, n_cols = X.shape
        # float32 is what we cast to in _densify; covers the worst case.
        est_bytes = int(n_rows) * int(n_cols) * 4
        if est_bytes > self._max_dense_bytes:
            est_gb = est_bytes / 1024 ** 3
            cap_gb = self._max_dense_bytes / 1024 ** 3
            raise MemoryError(
                f"hist_gradient_boosting: densifying X with shape "
                f"({n_rows}, {n_cols}) would need ~{est_gb:.1f} GiB "
                f"(float32) per copy, exceeding the safety cap of "
                f"{cap_gb:.1f} GiB.  Skip this model on this "
                f"representation, raise params.max_dense_bytes if you "
                f"have memory headroom, or use xgboost / lightgbm "
                f"(both sparse-native) instead."
            )

    @staticmethod
    def _densify(X):
        if sparse.issparse(X):
            return X.toarray()
        return X

    def fit(self, X, y, **kwargs) -> None:
        self._check_dense_size(X)
        self._model.fit(self._densify(X), y)

    def predict(self, X, **kwargs) -> np.ndarray:
        self._check_dense_size(X)
        return self._model.predict(self._densify(X))

    def predict_proba(self, X) -> np.ndarray:
        self._check_dense_size(X)
        return self._model.predict_proba(self._densify(X))[:, 1]

    def model_name(self) -> str:
        return "hist_gradient_boosting"


@register("mlp")
class MLPModel(_SklearnWrapper):
    _estimator_class = MLPClassifier

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        defaults = {
            "hidden_layer_sizes": (128, 64),
            "max_iter": 500,
            "early_stopping": True,
        }
        merged = {**defaults, **(params or {})}
        super().__init__(merged)

    def model_name(self) -> str:
        return "mlp"


try:
    from xgboost import XGBClassifier

    @register("xgboost")
    class XGBoostModel(_SklearnWrapper):
        """XGBoost gradient boosting.

        ``tree_method="hist"`` gives the fast histogram-based algorithm,
        which also supports sparse CSR natively.  Parallelised via ``n_jobs``;
        :func:`_resolve_n_jobs` caps the auto value at 16 to keep peak
        memory predictable on wide unitig matrices.
        """

        _estimator_class = XGBClassifier

        def __init__(self, params: Optional[Dict[str, Any]] = None):
            params = dict(params or {})
            params["n_jobs"] = _resolve_n_jobs(params.get("n_jobs"))
            defaults = {
                "n_estimators": 300,
                "max_depth": 6,
                "learning_rate": 0.1,
                "tree_method": "hist",
                "eval_metric": "logloss",
            }
            merged = {**defaults, **params}
            super().__init__(merged)

        def fit(self, X, y, **kwargs) -> None:
            # Layer 3: per-thread XGBoost histograms cost ~n_features * 2 KiB.
            # At 5 M features × 16 threads that's ~160 GiB of histogram alone,
            # which is what tipped K. pneumoniae over the 245 GiB cgroup limit.
            _apply_adaptive_n_jobs(self, X, "xgboost")
            super().fit(X, y, **kwargs)

        def model_name(self) -> str:
            return "xgboost"

except ImportError:
    pass


try:
    from lightgbm import LGBMClassifier

    @register("lightgbm")
    class LightGBMModel(_SklearnWrapper):
        """LightGBM gradient boosting.

        Natively handles scipy CSR sparse inputs.  Parallelised via
        ``n_jobs``; :func:`_resolve_n_jobs` caps the auto value at 16 to
        keep peak memory predictable on wide unitig matrices.

        LightGBM's C backend strictly requires float32/float64 input, so the
        wrapper transparently casts AMR feature matrices (loaded as ``int8``
        in :mod:`benchmark.data_loader` to save memory) on the fly.  The
        cast preserves sparsity and only allocates the data buffer.
        """

        _estimator_class = LGBMClassifier

        def __init__(self, params: Optional[Dict[str, Any]] = None):
            params = dict(params or {})
            params["n_jobs"] = _resolve_n_jobs(params.get("n_jobs"))
            defaults = {
                "n_estimators": 300,
                "learning_rate": 0.1,
                "max_depth": -1,
                "num_leaves": 63,
                "verbose": -1,
            }
            merged = {**defaults, **params}
            super().__init__(merged)

        @staticmethod
        def _to_float(X):
            if sparse.issparse(X):
                if X.dtype not in (np.float32, np.float64):
                    return X.astype(np.float32)
                return X
            if X.dtype not in (np.float32, np.float64):
                return np.asarray(X, dtype=np.float32)
            return X

        def fit(self, X, y, **kwargs) -> None:
            # Layer 3 cap before the cast (cost identical either way).
            _apply_adaptive_n_jobs(self, X, "lightgbm")
            self._model.fit(self._to_float(X), y)

        def predict(self, X, **kwargs) -> np.ndarray:
            return self._model.predict(self._to_float(X))

        def predict_proba(self, X) -> np.ndarray:
            return self._model.predict_proba(self._to_float(X))[:, 1]

        def model_name(self) -> str:
            return "lightgbm"

except ImportError:
    pass
