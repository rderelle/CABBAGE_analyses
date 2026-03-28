#!/usr/bin/env python3
"""
Shared helpers for loading and filtering master_log.tsv.

Used by plot_metrics.py, plot_comparison.py, export_to_r.py, etc.

Key features:
  - load_and_filter() reads master_log.tsv and applies optional filters
  - --run-ids:  explicitly include only specific run IDs
  - --exclude-runs: exclude specific run IDs
  - --latest:  when the same (species, antibiotic, representation, model,
               cv_strategy) appears in multiple runs, keep only the most
               recent one (by timestamp)
  - --species / --antibiotic / --model / --representation / --cv-strategy
"""

from __future__ import annotations

import argparse
import pathlib
from typing import List, Optional

import pandas as pd

METRIC_COLS = [
    "accuracy", "precision", "recall", "f1", "f1_macro",
    "auroc", "auprc", "mcc", "specificity",
]

COMBO_COLS = ["species", "antibiotic", "representation", "model", "cv_strategy"]


def add_filter_args(parser: argparse.ArgumentParser) -> None:
    """Add the standard filtering CLI arguments to any argparse parser."""
    g = parser.add_argument_group("Filtering options")
    g.add_argument(
        "--run-ids", nargs="*", default=None,
        help="Include ONLY these run IDs (space-separated). "
             "Use 'python list_runs.py' to see available IDs.",
    )
    g.add_argument(
        "--exclude-runs", nargs="*", default=None,
        help="Exclude these run IDs (space-separated).",
    )
    g.add_argument(
        "--latest", action="store_true",
        help="When the same (species, drug, rep, model, cv) combo appears "
             "in multiple runs, keep only the latest run.",
    )
    g.add_argument("--species", nargs="*", default=None,
                   help="Filter to these species")
    g.add_argument("--antibiotic", nargs="*", default=None,
                   help="Filter to these antibiotics")
    g.add_argument("--model", nargs="*", default=None,
                   help="Filter to these models")
    g.add_argument("--representation", nargs="*", default=None,
                   help="Filter to these representations")
    g.add_argument("--cv-strategy", default=None,
                   help="Filter to this CV strategy")


def load_and_filter(
    master_log: pathlib.Path,
    run_ids: Optional[List[str]] = None,
    exclude_runs: Optional[List[str]] = None,
    latest: bool = False,
    species: Optional[List[str]] = None,
    antibiotic: Optional[List[str]] = None,
    model: Optional[List[str]] = None,
    representation: Optional[List[str]] = None,
    cv_strategy: Optional[str] = None,
) -> pd.DataFrame:
    """Load master_log.tsv with optional filters applied."""
    df = pd.read_csv(master_log, sep="\t")
    n_raw = len(df)

    for c in METRIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if run_ids:
        df = df[df["run_id"].isin(run_ids)]
    if exclude_runs:
        df = df[~df["run_id"].isin(exclude_runs)]
    if species:
        df = df[df["species"].isin(species)]
    if antibiotic:
        df = df[df["antibiotic"].isin(antibiotic)]
    if model:
        df = df[df["model"].isin(model)]
    if representation:
        df = df[df["representation"].isin(representation)]
    if cv_strategy:
        df = df[df["cv_strategy"] == cv_strategy]

    if latest:
        df = _keep_latest_runs(df)

    n_filtered = len(df)
    if n_filtered < n_raw:
        print(f"  Filtered: {n_raw} -> {n_filtered} rows "
              f"({n_raw - n_filtered} excluded)")

    return df


def _keep_latest_runs(df: pd.DataFrame) -> pd.DataFrame:
    """For each unique combo, keep only rows from the latest run_id."""
    available_combo = [c for c in COMBO_COLS if c in df.columns]
    if not available_combo or "run_id" not in df.columns:
        return df

    latest_run = (
        df.groupby(available_combo)["run_id"]
        .max()
        .reset_index()
        .rename(columns={"run_id": "_latest_run"})
    )

    merged = df.merge(latest_run, on=available_combo, how="left")
    result = merged[merged["run_id"] == merged["_latest_run"]].drop(
        columns=["_latest_run"]
    )
    return result


def load_from_args(args: argparse.Namespace) -> pd.DataFrame:
    """Convenience: extract filter params from parsed args and load."""
    return load_and_filter(
        master_log=pathlib.Path(args.master_log),
        run_ids=getattr(args, "run_ids", None),
        exclude_runs=getattr(args, "exclude_runs", None),
        latest=getattr(args, "latest", False),
        species=getattr(args, "species", None),
        antibiotic=getattr(args, "antibiotic", None),
        model=getattr(args, "model", None),
        representation=getattr(args, "representation", None),
        cv_strategy=getattr(args, "cv_strategy", None),
    )
