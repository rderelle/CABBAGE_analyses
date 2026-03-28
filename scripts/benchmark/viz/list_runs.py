#!/usr/bin/env python3
"""
List all runs in a master_log.tsv with summary info.

Shows run_id, timestamp, species, antibiotic, # rows, and models used.
Useful for deciding which runs to include/exclude in visualizations.

Usage:
    python list_runs.py --master-log results/master_log.tsv
"""

from __future__ import annotations

import argparse
import pathlib

import pandas as pd


def list_runs(master_log: pathlib.Path) -> None:
    df = pd.read_csv(master_log, sep="\t")

    runs = (
        df.groupby("run_id")
        .agg(
            timestamp=("timestamp", "min"),
            species=("species", lambda x: ", ".join(sorted(x.unique()))),
            antibiotic=("antibiotic", lambda x: ", ".join(sorted(x.unique()))),
            models=("model", lambda x: ", ".join(sorted(x.unique()))),
            representations=("representation", lambda x: ", ".join(sorted(x.unique()))),
            n_rows=("run_id", "count"),
        )
        .sort_values("timestamp")
        .reset_index()
    )

    print(f"{'run_id':<36} {'timestamp':<22} {'species':<20} {'drug':<15} "
          f"{'models':<35} {'reps':<25} {'rows':>5}")
    print("-" * 165)

    for _, r in runs.iterrows():
        print(f"{r['run_id']:<36} {str(r['timestamp'])[:19]:<22} "
              f"{r['species']:<20} {r['antibiotic']:<15} "
              f"{r['models']:<35} {r['representations']:<25} "
              f"{r['n_rows']:>5}")

    print(f"\nTotal: {len(runs)} runs, {len(df)} rows")

    dupes = df.groupby(["species", "antibiotic", "representation", "model", "cv_strategy"]).agg(
        n_runs=("run_id", "nunique")
    ).reset_index()
    dupes = dupes[dupes["n_runs"] > 1]

    if not dupes.empty:
        print(f"\nWARNING: {len(dupes)} combos have duplicate runs. "
              f"Use --latest or --exclude-runs to deduplicate.")
        for _, d in dupes.iterrows():
            print(f"  {d['species']} / {d['antibiotic']} / {d['representation']} / "
                  f"{d['model']} / {d['cv_strategy']} -> {d['n_runs']} runs")


def main():
    parser = argparse.ArgumentParser(description="List runs in master_log.tsv")
    parser.add_argument("--master-log", required=True)
    args = parser.parse_args()
    list_runs(pathlib.Path(args.master_log))


if __name__ == "__main__":
    main()
