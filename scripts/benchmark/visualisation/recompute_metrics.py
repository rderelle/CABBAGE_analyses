#!/usr/bin/env python3
"""
Recompute per-fold metrics directly from predictions.csv files.

Why this exists
---------------
``rebuilt_master_log_2.tsv`` was reconstructed from existing predictions but
does not contain ``f1_macro`` (every row is NaN). Without it, the F1-macro
figures cannot be drawn. This script walks every

    benchmark_results/<species>/<antibiotic>/<representation>/<model>/<cv>/<run_id>/predictions.csv

re-derives the per-fold metrics that depend only on (y_true, y_pred[, y_prob]),
and merges them back into the master log on
``(species, antibiotic, representation, model, cv_strategy, fold)``.

Existing non-null metric values are preserved by default; pass ``--overwrite``
to force every recomputable metric to be rewritten from predictions. The
output is a new TSV (``master_log_v3.tsv`` by default) so the original log
is left untouched.

Usage
-----
    python recompute_metrics.py \\
        --benchmark-results results/benchmark_results \\
        --master-log        results/rebuilt_master_log_2.tsv \\
        --out               results/master_log_v3.tsv
"""

from __future__ import annotations

import argparse
import pathlib
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


KEY_COLS = [
    "species", "antibiotic", "representation",
    "model", "cv_strategy", "fold",
]

# Metrics this script can recompute purely from predictions.csv
RECOMPUTABLE = [
    "accuracy", "precision", "recall", "f1", "f1_macro",
    "auroc", "auprc", "mcc", "specificity",
]


def _safe(metric_fn, *args, **kwargs):
    """Run a metric, returning np.nan on any failure (e.g. single-class)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return float(metric_fn(*args, **kwargs))
        except Exception:
            return np.nan


def _specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """TN / (TN + FP). Returns NaN when there are no negatives."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    if tn + fp == 0:
        return float("nan")
    return tn / (tn + fp)


def metrics_for_fold(fold_df: pd.DataFrame) -> dict[str, float]:
    """Compute every recomputable metric for one fold."""
    y_true = fold_df["y_true"].to_numpy(dtype=int)
    y_pred = fold_df["y_pred"].to_numpy(dtype=int)
    y_prob = (
        pd.to_numeric(fold_df["y_prob"], errors="coerce").to_numpy()
        if "y_prob" in fold_df.columns else None
    )

    out = {
        "accuracy":  _safe(accuracy_score,  y_true, y_pred),
        "precision": _safe(precision_score, y_true, y_pred, zero_division=0),
        "recall":    _safe(recall_score,    y_true, y_pred, zero_division=0),
        "f1":        _safe(f1_score,        y_true, y_pred, zero_division=0),
        "f1_macro":  _safe(f1_score,        y_true, y_pred,
                           average="macro", zero_division=0),
        "mcc":         _safe(matthews_corrcoef, y_true, y_pred),
        "specificity": _specificity(y_true, y_pred),
    }
    if y_prob is not None and not np.isnan(y_prob).all():
        valid = ~np.isnan(y_prob)
        out["auroc"] = _safe(roc_auc_score,         y_true[valid], y_prob[valid])
        out["auprc"] = _safe(average_precision_score, y_true[valid], y_prob[valid])
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def _parse_path(path: pathlib.Path, root: pathlib.Path) -> Optional[dict]:
    """
    From ``<root>/<species>/<antibiotic>/<rep>/<model>/<cv>/<run_id>/predictions.csv``
    extract the six key components plus ``run_id``. Returns None if the path
    does not match the expected depth.
    """
    try:
        rel = path.relative_to(root)
    except ValueError:
        return None
    parts = rel.parts
    if len(parts) < 7 or parts[-1] != "predictions.csv":
        return None
    return {
        "species":        parts[0],
        "antibiotic":     parts[1],
        "representation": parts[2],
        "model":          parts[3],
        "cv_strategy":    parts[4],
        "run_id":         parts[5],
    }


def walk_predictions(root: pathlib.Path) -> pd.DataFrame:
    """Walk ``benchmark_results/`` and recompute per-fold metrics for every
    predictions.csv. Returns a tidy long dataframe keyed on KEY_COLS + run_id.
    """
    rows = []
    pred_files = list(root.rglob("predictions.csv"))
    print(f"  Found {len(pred_files)} predictions.csv files under {root}")

    for i, pf in enumerate(pred_files, 1):
        meta = _parse_path(pf, root)
        if meta is None:
            continue
        try:
            df = pd.read_csv(pf)
        except Exception as e:
            print(f"  ! could not read {pf}: {e}")
            continue
        if not {"y_true", "y_pred", "fold"}.issubset(df.columns):
            continue

        for fold_id, fold_df in df.groupby("fold"):
            metric_vals = metrics_for_fold(fold_df)
            row = {**meta, "fold": int(fold_id), **metric_vals}
            rows.append(row)

        if i % 200 == 0:
            print(f"  ...processed {i}/{len(pred_files)}")

    return pd.DataFrame(rows)


def merge_into_master(
    master: pd.DataFrame,
    recomputed: pd.DataFrame,
    overwrite: bool,
) -> pd.DataFrame:
    """Merge recomputed metrics into the master log on KEY_COLS.

    By default fills only NaN cells in the master log. With ``overwrite=True``
    every recomputable column is replaced with the recomputed value.
    """
    if recomputed.empty:
        print("  ! no recomputed rows; master log unchanged")
        return master

    for col in KEY_COLS:
        if col in master.columns:
            master[col] = master[col].astype(str)
        if col in recomputed.columns:
            recomputed[col] = recomputed[col].astype(str)

    merged = master.merge(
        recomputed[KEY_COLS + RECOMPUTABLE],
        on=KEY_COLS, how="left",
        suffixes=("", "__recomputed"),
    )

    n_filled = {}
    for col in RECOMPUTABLE:
        recomp_col = f"{col}__recomputed"
        if recomp_col not in merged.columns:
            continue
        if col not in merged.columns:
            merged[col] = merged[recomp_col]
            n_filled[col] = int(merged[col].notna().sum())
        else:
            existing = pd.to_numeric(merged[col], errors="coerce")
            new_vals = pd.to_numeric(merged[recomp_col], errors="coerce")
            if overwrite:
                merged[col] = new_vals.where(new_vals.notna(), existing)
                n_filled[col] = int(merged[col].notna().sum() -
                                    existing.notna().sum() + new_vals.notna().sum())
            else:
                merged[col] = existing.where(existing.notna(), new_vals)
                n_filled[col] = int((existing.isna() & new_vals.notna()).sum())
        merged = merged.drop(columns=[recomp_col])

    print("  Cells filled per metric:")
    for k, v in n_filled.items():
        print(f"    {k}: {v}")
    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Recompute per-fold metrics from predictions.csv files",
    )
    parser.add_argument("--benchmark-results", required=True,
                        help="Root directory containing per-species predictions")
    parser.add_argument("--master-log", required=True,
                        help="Master log to be patched")
    parser.add_argument("--out", required=True,
                        help="Path to write the patched master log to")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing metric values with recomputed "
                             "ones rather than only filling NaNs")
    args = parser.parse_args()

    root = pathlib.Path(args.benchmark_results).resolve()
    master_path = pathlib.Path(args.master_log).resolve()
    out_path = pathlib.Path(args.out).resolve()

    print(f"Walking {root}...")
    recomputed = walk_predictions(root)
    print(f"  Recomputed metrics for {len(recomputed)} fold rows")

    print(f"Reading {master_path}...")
    master = pd.read_csv(master_path, sep="\t", dtype=str)
    print(f"  {len(master)} rows in master log")

    print("Merging recomputed metrics into master log "
          f"(overwrite={args.overwrite})...")
    patched = merge_into_master(master, recomputed, overwrite=args.overwrite)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    patched.to_csv(out_path, sep="\t", index=False)
    print(f"Wrote {out_path}  ({len(patched)} rows)")


if __name__ == "__main__":
    main()
