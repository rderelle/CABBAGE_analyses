#!/usr/bin/env python3
"""
Export master_log.tsv into tidy CSVs suitable for R/ggplot2 plotting.

Produces:
  - tidy_fold_metrics.csv   : one row per fold (long format)
  - tidy_summary_metrics.csv: one row per (model, rep, cv, drug) with mean/std

Supports the same filtering flags as plot_comparison.py:
  --latest, --run-ids, --exclude-runs, --species, --antibiotic, etc.

Usage:
    python export_to_r.py --master-log results/master_log.tsv --out r_data/ --latest
"""

from __future__ import annotations

import argparse
import pathlib

import pandas as pd

try:
    from .log_utils import METRIC_COLS, add_filter_args, load_from_args
except ImportError:
    from log_utils import METRIC_COLS, add_filter_args, load_from_args


def export(df: pd.DataFrame, out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    id_cols = [c for c in df.columns if c not in METRIC_COLS]
    long = df.melt(
        id_vars=id_cols,
        value_vars=[m for m in METRIC_COLS if m in df.columns],
        var_name="metric",
        value_name="value",
    )
    long.to_csv(out_dir / "tidy_fold_metrics.csv", index=False)
    print(f"  Saved {out_dir / 'tidy_fold_metrics.csv'} ({len(long)} rows)")

    group_cols = ["species", "antibiotic", "representation", "model", "cv_strategy"]
    available_group = [c for c in group_cols if c in df.columns]
    available_metrics = [m for m in METRIC_COLS if m in df.columns]

    summary = df.groupby(available_group)[available_metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(out_dir / "tidy_summary_metrics.csv", index=False)
    print(f"  Saved {out_dir / 'tidy_summary_metrics.csv'} ({len(summary)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Export benchmark data for R")
    parser.add_argument("--master-log", required=True)
    parser.add_argument("--out", default="r_data")
    add_filter_args(parser)
    args = parser.parse_args()
    df = load_from_args(args)
    export(df, pathlib.Path(args.out))


if __name__ == "__main__":
    main()
