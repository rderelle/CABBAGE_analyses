"""
Abstract base class for all benchmark models.

Every model (sklearn wrapper, external tool, or custom) must subclass
BaseModel and implement fit() and predict().  predict_proba() is optional
but needed for AUROC/AUPRC metrics.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np


class BaseModel(ABC):
    """Minimal interface that all benchmark models must implement."""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or {}

    @abstractmethod
    def fit(self, X, y, **kwargs) -> None:
        """Train the model on feature matrix X and labels y."""
        ...

    @abstractmethod
    def predict(self, X, **kwargs) -> np.ndarray:
        """Return binary predictions (0/1) for feature matrix X."""
        ...

    def predict_proba(self, X) -> np.ndarray:
        """Return probability of the positive class.  Shape (n_samples,)."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support predict_proba"
        )

    @abstractmethod
    def model_name(self) -> str:
        """Short human-readable name for logging."""
        ...

    def get_params(self) -> Dict[str, Any]:
        """Return model parameters for logging."""
        return dict(self.params)
