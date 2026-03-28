#!/usr/bin/env python3
"""
Box-plot and bar-chart visualizations of benchmark metrics.

Reads the master_log.tsv and produces:
  - metrics_boxplot.png   : per-metric box plots grouped by model
  - metrics_barplot.png   : mean +/- std bar charts
  - model_comparison.png  : side-by-side model comparison per representation

Usage:
    python plot_metrics.py --master-log results/master_log.tsv --out figures/
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRIC_COLS = [
    "accuracy", "precision", "recall", "f1", "f1_macro",
    "auroc", "auprc", "mcc", "specificity",
]

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall (Sens.)",
    "f1": "F1 Score",
    "f1_macro": "F1 Macro",
    "auroc": "AUROC",
    "auprc": "AUPRC",
    "mcc": "MCC",
    "specificity": "Specificity",
}


def load_log(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    for c in METRIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def plot_boxplots(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metrics: list[str] | None = None,
    group_col: str = "model",
    filter_species: str | None = None,
    filter_antibiotic: str | None = None,
    filter_representation: str | None = None,
    filter_cv: str | None = None,
) -> None:
    """One box-plot panel per metric, grouped by model (or other column)."""
    sub = _apply_filters(df, filter_species, filter_antibiotic,
                         filter_representation, filter_cv)
    metrics = metrics or [m for m in METRIC_COLS if m in sub.columns]
    groups = sorted(sub[group_col].unique())

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(3.2 * n_metrics, 5), sharey=False)
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        data = [sub.loc[sub[group_col] == g, metric].dropna().values for g in groups]
        bp = ax.boxplot(data, tick_labels=groups, patch_artist=True, widths=0.6)
        colors = plt.cm.Set2(np.linspace(0, 1, len(groups)))
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.8)
        ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=11)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)

    title_parts = []
    if filter_species:
        title_parts.append(filter_species.replace("_", " "))
    if filter_antibiotic:
        title_parts.append(filter_antibiotic)
    if filter_representation:
        title_parts.append(filter_representation)
    if filter_cv:
        title_parts.append(filter_cv)
    if title_parts:
        fig.suptitle(" | ".join(title_parts), fontsize=13, y=1.02)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "metrics_boxplot.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / 'metrics_boxplot.png'}")


def plot_barplot(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metrics: list[str] | None = None,
    group_col: str = "model",
    filter_species: str | None = None,
    filter_antibiotic: str | None = None,
    filter_representation: str | None = None,
    filter_cv: str | None = None,
) -> None:
    """Grouped bar chart: mean metric values per model, with std error bars."""
    sub = _apply_filters(df, filter_species, filter_antibiotic,
                         filter_representation, filter_cv)
    metrics = metrics or [m for m in METRIC_COLS if m in sub.columns]
    groups = sorted(sub[group_col].unique())

    means = {g: [] for g in groups}
    stds = {g: [] for g in groups}
    for metric in metrics:
        for g in groups:
            vals = sub.loc[sub[group_col] == g, metric].dropna()
            means[g].append(vals.mean() if len(vals) else np.nan)
            stds[g].append(vals.std() if len(vals) else np.nan)

    x = np.arange(len(metrics))
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(max(8, 2.5 * len(metrics)), 5))
    colors = plt.cm.Set2(np.linspace(0, 1, len(groups)))

    for i, g in enumerate(groups):
        offset = (i - len(groups) / 2 + 0.5) * width
        ax.bar(x + offset, means[g], width, yerr=stds[g],
               label=g, color=colors[i], alpha=0.85, capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS.get(m, m) for m in metrics], rotation=25, ha="right")
    ax.set_ylabel("Score")
    ax.legend(title=group_col.replace("_", " ").title(), loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "metrics_barplot.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / 'metrics_barplot.png'}")


def plot_model_comparison(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1",
    filter_species: str | None = None,
    filter_antibiotic: str | None = None,
    filter_cv: str | None = None,
) -> None:
    """
    Side-by-side box plots: one panel per representation, boxes per model.
    Shows how the same model performs across different data representations.
    """
    sub = _apply_filters(df, filter_species, filter_antibiotic, None, filter_cv)
    reps = sorted(sub["representation"].unique())
    models = sorted(sub["model"].unique())

    fig, axes = plt.subplots(1, len(reps), figsize=(5 * len(reps), 5), sharey=True)
    if len(reps) == 1:
        axes = [axes]

    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))

    for ax, rep in zip(axes, reps):
        rep_data = sub[sub["representation"] == rep]
        data = [rep_data.loc[rep_data["model"] == m, metric].dropna().values
                for m in models]
        bp = ax.boxplot(data, tick_labels=models, patch_artist=True, widths=0.6)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.8)
        ax.set_title(rep, fontsize=12)
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"Model comparison — {METRIC_LABELS.get(metric, metric)}",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / 'model_comparison.png'}")


def _apply_filters(df, species, antibiotic, representation, cv):
    sub = df.copy()
    if species:
        sub = sub[sub["species"] == species]
    if antibiotic:
        sub = sub[sub["antibiotic"] == antibiotic]
    if representation:
        sub = sub[sub["representation"] == representation]
    if cv:
        sub = sub[sub["cv_strategy"] == cv]
    return sub


def main():
    parser = argparse.ArgumentParser(description="Plot benchmark metrics")
    parser.add_argument("--master-log", required=True, help="Path to master_log.tsv")
    parser.add_argument("--out", default="figures", help="Output directory")
    parser.add_argument("--species", default=None)
    parser.add_argument("--antibiotic", default=None)
    parser.add_argument("--representation", default=None)
    parser.add_argument("--cv-strategy", default=None)
    parser.add_argument("--metric", default="f1", help="Metric for model comparison plot")
    args = parser.parse_args()

    df = load_log(pathlib.Path(args.master_log))
    out = pathlib.Path(args.out)

    plot_boxplots(df, out, filter_species=args.species,
                  filter_antibiotic=args.antibiotic,
                  filter_representation=args.representation,
                  filter_cv=args.cv_strategy)
    plot_barplot(df, out, filter_species=args.species,
                 filter_antibiotic=args.antibiotic,
                 filter_representation=args.representation,
                 filter_cv=args.cv_strategy)
    plot_model_comparison(df, out, metric=args.metric,
                          filter_species=args.species,
                          filter_antibiotic=args.antibiotic,
                          filter_cv=args.cv_strategy)


if __name__ == "__main__":
    main()
