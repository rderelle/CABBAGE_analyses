"""
Evaluation metrics for the AMR benchmark pipeline.

Computes a comprehensive set of classification metrics from true labels,
predicted labels, and (optionally) predicted probabilities.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    requested: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Compute classification metrics.

    Parameters
    ----------
    y_true  : ground truth labels (0/1)
    y_pred  : predicted labels (0/1)
    y_prob  : predicted probability for positive class (for AUROC/AUPRC)
    requested : list of metric names to compute; None = compute all

    Returns
    -------
    dict mapping metric name -> float value
    """
    all_metrics = requested or [
        "accuracy", "precision", "recall", "f1",
        "specificity", "mcc", "auroc", "auprc",
    ]

    results: Dict[str, float] = {}

    for m in all_metrics:
        if m == "accuracy":
            results[m] = accuracy_score(y_true, y_pred)
        elif m == "precision":
            results[m] = precision_score(y_true, y_pred, zero_division=0)
        elif m == "recall":
            results[m] = recall_score(y_true, y_pred, zero_division=0)
        elif m == "f1":
            results[m] = f1_score(y_true, y_pred, zero_division=0)
        elif m == "f1_macro":
            results[m] = f1_score(y_true, y_pred, average="macro", zero_division=0)
        elif m == "mcc":
            results[m] = matthews_corrcoef(y_true, y_pred)
        elif m == "specificity":
            results[m] = _specificity(y_true, y_pred)
        elif m == "auroc":
            if y_prob is not None and len(np.unique(y_true)) > 1:
                results[m] = roc_auc_score(y_true, y_prob)
            else:
                results[m] = float("nan")
        elif m == "auprc":
            if y_prob is not None and len(np.unique(y_true)) > 1:
                results[m] = average_precision_score(y_true, y_prob)
            else:
                results[m] = float("nan")

    return results


def _specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = cm[0, 0], cm[0, 1]
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def aggregate_fold_metrics(
    fold_results: List[Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """
    Aggregate per-fold metrics into mean and std.

    Returns dict like {"accuracy": {"mean": 0.9, "std": 0.02}, ...}
    """
    if not fold_results:
        return {}

    keys = fold_results[0].keys()
    agg: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [r[k] for r in fold_results if not np.isnan(r.get(k, float("nan")))]
        if vals:
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
        else:
            agg[k] = {"mean": float("nan"), "std": float("nan")}
    return agg
