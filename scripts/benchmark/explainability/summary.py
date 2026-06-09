"""
Aggregate per-fold SHAP outputs into a paper-ready ``top_features.tsv``.

Columns
-------

* ``feature_name``         — exactly as it appears in the rep's feature
                             list (e.g. ``LN831051.1:1363493:A>G`` for a
                             SNP, ``unitig_42`` for a unitig pattern).
* ``mean_abs_shap``        — average of (mean absolute SHAP across rows
                             in fold) across all folds where the feature
                             survived top-K projection.
* ``sign_consistency``     — fraction of folds where the per-fold mean
                             SHAP has the same sign (i.e. the feature
                             consistently pushes the prediction in one
                             direction).  In ``[0, 1]``; values near 1.0
                             are the trustworthy ones.
* ``prevalence_R``         — fraction of explained R samples for which
                             the feature value is non-zero.  Pooled
                             across folds.
* ``prevalence_S``         — same, restricted to S samples.
* ``n_folds_in_topk``      — out of the available folds, how many had
                             this feature in the top-K projection.

Output is sorted by ``mean_abs_shap`` descending, ties broken by
``n_folds_in_topk`` descending.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd

from .result import SHAPResult

log = logging.getLogger(__name__)


def _per_fold_stats(res: SHAPResult) -> pd.DataFrame:
    """Per-fold per-feature mean SHAP + prevalence stats."""
    sv = np.asarray(res.shap_values, dtype=np.float32)
    xs = np.asarray(res.X_subset, dtype=np.float32)
    y = np.asarray(res.y_subset, dtype=np.int8)
    feature_names = list(res.feature_names)

    mean_shap = sv.mean(axis=0)
    mean_abs = np.abs(sv).mean(axis=0)
    n_r = int((y == 1).sum())
    n_s = int((y == 0).sum())
    prev_r = (
        (xs[y == 1, :] != 0).sum(axis=0) / max(n_r, 1)
        if n_r else np.zeros(sv.shape[1], dtype=np.float32)
    )
    prev_s = (
        (xs[y == 0, :] != 0).sum(axis=0) / max(n_s, 1)
        if n_s else np.zeros(sv.shape[1], dtype=np.float32)
    )

    return pd.DataFrame({
        "feature_name": feature_names,
        "fold": int(res.fold_idx),
        "mean_shap": mean_shap.astype(np.float32),
        "mean_abs_shap": mean_abs.astype(np.float32),
        "prev_R": prev_r.astype(np.float32),
        "prev_S": prev_s.astype(np.float32),
        "n_R": n_r,
        "n_S": n_s,
    })


def aggregate(results: Iterable[SHAPResult]) -> pd.DataFrame:
    """Combine per-fold :class:`SHAPResult` into the aggregated table."""
    per_fold = [ _per_fold_stats(r) for r in results ]
    if not per_fold:
        return pd.DataFrame(columns=[
            "feature_name", "mean_abs_shap", "sign_consistency",
            "prevalence_R", "prevalence_S", "n_folds_in_topk",
        ])
    df = pd.concat(per_fold, ignore_index=True)

    grouped = df.groupby("feature_name", sort=False)

    def _sign_consistency(s: pd.Series) -> float:
        vals = s.to_numpy()
        if len(vals) <= 1:
            return 1.0
        pos = (vals > 0).sum()
        neg = (vals < 0).sum()
        return float(max(pos, neg) / len(vals))

    def _weighted_prev(group: pd.DataFrame, col: str, n_col: str) -> float:
        w = group[n_col].to_numpy(dtype=np.float64)
        v = group[col].to_numpy(dtype=np.float64)
        wsum = w.sum()
        if wsum <= 0:
            return float(np.nan)
        return float(np.average(v, weights=w))

    rows: List[dict] = []
    for name, g in grouped:
        rows.append({
            "feature_name": name,
            "mean_abs_shap": float(g["mean_abs_shap"].mean()),
            "sign_consistency": _sign_consistency(g["mean_shap"]),
            "prevalence_R": _weighted_prev(g, "prev_R", "n_R"),
            "prevalence_S": _weighted_prev(g, "prev_S", "n_S"),
            "n_folds_in_topk": int(g["fold"].nunique()),
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(
        ["mean_abs_shap", "n_folds_in_topk"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return out


def write_top_features_tsv(
    results: Iterable[SHAPResult],
    out_path: Path,
    top_n: int | None = None,
) -> Path:
    """Aggregate and write the TSV.  Returns the path written."""
    df = aggregate(results)
    if top_n is not None and top_n > 0:
        df = df.head(int(top_n))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, sep="\t", index=False)
    log.info(
        "  Wrote %s  (%d features, %d row%s)",
        out_path.name, len(df), len(df), "" if len(df) == 1 else "s",
    )
    return out_path
