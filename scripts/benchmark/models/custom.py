"""
Template for user-defined custom models.

Subclass BaseModel and use @register("your_model_name") to make it
available in the benchmark config.  Examples below show TensorFlow
and PyTorch patterns.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .base import BaseModel
from .registry import register


# ═══════════════════════════════════════════════════════════════════
# Example: simple dense neural network using TensorFlow/Keras
# ═══════════════════════════════════════════════════════════════════

# Uncomment and modify as needed:
#
# @register("tf_dense")
# class TFDenseModel(BaseModel):
#     def __init__(self, params: Optional[Dict[str, Any]] = None):
#         super().__init__(params)
#         self._epochs = self.params.get("epochs", 50)
#         self._batch_size = self.params.get("batch_size", 64)
#         self._hidden = self.params.get("hidden_layers", [128, 64])
#
#     def model_name(self) -> str:
#         return "tf_dense"
#
#     def fit(self, X, y, **kwargs) -> None:
#         import tensorflow as tf
#         from scipy import sparse
#         X_arr = X.toarray() if sparse.issparse(X) else np.asarray(X)
#
#         model = tf.keras.Sequential()
#         model.add(tf.keras.layers.Input(shape=(X_arr.shape[1],)))
#         for units in self._hidden:
#             model.add(tf.keras.layers.Dense(units, activation="relu"))
#             model.add(tf.keras.layers.Dropout(0.3))
#         model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
#
#         model.compile(optimizer="adam", loss="binary_crossentropy")
#         model.fit(X_arr, y, epochs=self._epochs,
#                   batch_size=self._batch_size, verbose=0)
#         self._model = model
#
#     def predict(self, X) -> np.ndarray:
#         from scipy import sparse
#         X_arr = X.toarray() if sparse.issparse(X) else np.asarray(X)
#         proba = self._model.predict(X_arr, verbose=0).flatten()
#         return (proba >= 0.5).astype(int)
#
#     def predict_proba(self, X) -> np.ndarray:
#         from scipy import sparse
#         X_arr = X.toarray() if sparse.issparse(X) else np.asarray(X)
#         return self._model.predict(X_arr, verbose=0).flatten()


# ═══════════════════════════════════════════════════════════════════
# Example: PyTorch MLP
# ═══════════════════════════════════════════════════════════════════

# @register("torch_mlp")
# class TorchMLPModel(BaseModel):
#     def __init__(self, params=None):
#         super().__init__(params)
#         ...
#     def model_name(self): return "torch_mlp"
#     def fit(self, X, y, **kwargs): ...
#     def predict(self, X): ...
