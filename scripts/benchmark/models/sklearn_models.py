"""
Scikit-learn model wrappers for the AMR benchmark pipeline.

Each wrapper conforms to BaseModel and auto-registers via @register.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from .base import BaseModel
from .registry import register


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
        defaults = {"n_estimators": 500, "max_features": "sqrt", "n_jobs": -1}
        merged = {**defaults, **(params or {})}
        super().__init__(merged)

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
        _estimator_class = XGBClassifier

        def __init__(self, params: Optional[Dict[str, Any]] = None):
            defaults = {
                "n_estimators": 300,
                "max_depth": 6,
                "learning_rate": 0.1,
                "use_label_encoder": False,
                "eval_metric": "logloss",
            }
            merged = {**defaults, **(params or {})}
            super().__init__(merged)

        def model_name(self) -> str:
            return "xgboost"

except ImportError:
    pass
