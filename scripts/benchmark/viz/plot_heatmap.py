#!/usr/bin/env python3
"""
Heatmap visualizations of benchmark results.

Reads master_log.tsv and produces:
  - heatmap_model_drug.png : rows=antibiotics, cols=models, cells=mean metric

Usage:
    python plot_heatmap.py --master-log results/master_log.tsv --out figures/
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRIC_LABELS = {
    "accuracy": "Accuracy", "precision": "Precision",
    "recall": "Recall", "f1": "F1 Score",
    "auroc": "AUROC", "auprc": "AUPRC",
    "mcc": "MCC", "specificity": "Specificity",
}


def load_log(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    for c in METRIC_LABELS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def plot_heatmap(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1",
    row_col: str = "antibiotic",
    col_col: str = "model",
    filter_species: str | None = None,
    filter_representation: str | None = None,
    filter_cv: str | None = None,
) -> None:
    sub = df.copy()
    if filter_species:
        sub = sub[sub["species"] == filter_species]
    if filter_representation:
        sub = sub[sub["representation"] == filter_representation]
    if filter_cv:
        sub = sub[sub["cv_strategy"] == filter_cv]

    pivot = sub.groupby([row_col, col_col])[metric].mean().unstack(fill_value=np.nan)

    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(pivot.columns)),
                                     max(4, 0.6 * len(pivot.index))))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=10)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.4 or val > 0.85 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=9, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(METRIC_LABELS.get(metric, metric))

    title = f"Mean {METRIC_LABELS.get(metric, metric)}"
    parts = []
    if filter_species:
        parts.append(filter_species.replace("_", " "))
    if filter_representation:
        parts.append(filter_representation)
    if filter_cv:
        parts.append(filter_cv)
    if parts:
        title += " — " + " | ".join(parts)
    ax.set_title(title, fontsize=12, pad=10)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"heatmap_{metric}.png"
    fig.savefig(out_dir / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / fname}")


def main():
    parser = argparse.ArgumentParser(description="Plot benchmark heatmaps")
    parser.add_argument("--master-log", required=True)
    parser.add_argument("--out", default="figures")
    parser.add_argument("--metric", default="f1")
    parser.add_argument("--species", default=None)
    parser.add_argument("--representation", default=None)
    parser.add_argument("--cv-strategy", default=None)
    args = parser.parse_args()

    df = load_log(pathlib.Path(args.master_log))
    out = pathlib.Path(args.out)

    plot_heatmap(df, out, metric=args.metric,
                 filter_species=args.species,
                 filter_representation=args.representation,
                 filter_cv=args.cv_strategy)


if __name__ == "__main__":
    main()
