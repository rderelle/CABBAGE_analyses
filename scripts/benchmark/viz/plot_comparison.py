#!/usr/bin/env python3
"""
Multi-species, multi-drug comparison plots from master_log.tsv.

Designed to show the full benchmark landscape across all experiments
that have been run.  Produces:

  - species_grid_boxplot.png     : faceted boxplot grid (species x metric)
  - grand_heatmap.png            : full heatmap (species+drug rows x model cols)
  - representation_comparison.png: representation effect across species
  - cv_strategy_comparison.png   : random vs lineage-aware across species

Filtering:
  --latest         : auto-deduplicate: keep only the latest run per combo
  --run-ids A B    : include only these run IDs
  --exclude-runs X : exclude these run IDs
  --species / --antibiotic / --model / --representation / --cv-strategy

Usage:
    python plot_comparison.py --master-log results/master_log.tsv --out figures/
    python plot_comparison.py --master-log results/master_log.tsv --out figures/ --latest
    python plot_comparison.py --master-log results/master_log.tsv --out figures/ \\
        --exclude-runs 20260326_165051_c5610dda
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .log_utils import METRIC_COLS, add_filter_args, load_from_args
except ImportError:
    from log_utils import METRIC_COLS, add_filter_args, load_from_args

METRIC_NICE = {
    "accuracy": "Accuracy", "precision": "Precision",
    "recall": "Recall", "f1": "F1", "f1_macro": "F1 Macro",
    "auroc": "AUROC", "auprc": "AUPRC", "mcc": "MCC",
    "specificity": "Specificity",
}


def _species_label(s: str) -> str:
    """'Staphylococcus_aureus' -> 'S. aureus'"""
    parts = s.replace("_", " ").split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {' '.join(parts[1:])}"
    return s


def plot_species_grid_boxplot(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1",
    cv_filter: str | None = None,
) -> None:
    """
    Faceted grid: one panel per species, boxes per model, colored by
    representation.  Shows fold-level distributions.
    """
    sub = df.copy()
    if cv_filter:
        sub = sub[sub["cv_strategy"] == cv_filter]

    species_list = sorted(sub["species"].unique())
    models = sorted(sub["model"].unique())
    reps = sorted(sub["representation"].unique())

    n_sp = len(species_list)
    if n_sp == 0:
        print("  No data for species_grid_boxplot")
        return

    ncols = min(3, n_sp)
    nrows = (n_sp + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows),
                              squeeze=False, sharey=True)

    colors = plt.cm.Set2(np.linspace(0, 1, max(len(reps), 3)))
    rep_colors = {r: colors[i] for i, r in enumerate(reps)}

    for idx, species in enumerate(species_list):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        sp_data = sub[sub["species"] == species]

        positions = []
        tick_labels = []
        box_data = []
        box_colors = []
        pos = 0

        for model in models:
            for ri, rep in enumerate(reps):
                vals = sp_data.loc[
                    (sp_data["model"] == model) & (sp_data["representation"] == rep),
                    metric,
                ].dropna().values
                if len(vals) == 0:
                    continue
                box_data.append(vals)
                positions.append(pos)
                box_colors.append(rep_colors[rep])
                if ri == len(reps) // 2:
                    tick_labels.append((pos, model))
                pos += 1
            pos += 0.5

        if box_data:
            bp = ax.boxplot(box_data, positions=positions, widths=0.7,
                            patch_artist=True, manage_ticks=False)
            for patch, c in zip(bp["boxes"], box_colors):
                patch.set_facecolor(c)
                patch.set_alpha(0.8)

            ax.set_xticks([t[0] for t in tick_labels])
            ax.set_xticklabels([t[1] for t in tick_labels], rotation=30, ha="right", fontsize=9)

        ax.set_title(_species_label(species), fontsize=12, fontweight="bold")
        ax.set_ylabel(METRIC_NICE.get(metric, metric))
        ax.grid(axis="y", alpha=0.2)

    for idx in range(n_sp, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    legend_patches = [
        plt.Rectangle((0, 0), 1, 1, fc=rep_colors[r], alpha=0.8, label=r)
        for r in reps
    ]
    fig.legend(handles=legend_patches, loc="upper center",
               ncol=len(reps), fontsize=10, title="Representation",
               bbox_to_anchor=(0.5, 1.02))

    cv_label = f" ({cv_filter})" if cv_filter else ""
    fig.suptitle(
        f"{METRIC_NICE.get(metric, metric)} by Species, Model & Representation{cv_label}",
        fontsize=14, y=1.05,
    )
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "species_grid_boxplot.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / 'species_grid_boxplot.png'}")


def plot_grand_heatmap(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1",
    cv_filter: str | None = None,
    rep_filter: str | None = None,
) -> None:
    """
    Grand heatmap: rows = species + antibiotic, cols = models.
    Each cell = mean metric across folds.
    """
    sub = df.copy()
    if cv_filter:
        sub = sub[sub["cv_strategy"] == cv_filter]
    if rep_filter:
        sub = sub[sub["representation"] == rep_filter]

    sub["label"] = sub.apply(
        lambda r: f"{_species_label(r['species'])} — {r['antibiotic']}", axis=1
    )

    pivot = sub.groupby(["label", "model"])[metric].mean().unstack(fill_value=np.nan)
    pivot = pivot.sort_index()

    if pivot.empty:
        print("  No data for grand_heatmap")
        return

    fig, ax = plt.subplots(
        figsize=(max(8, 2 * len(pivot.columns)), max(5, 0.45 * len(pivot.index)))
    )
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.35 or val > 0.85 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=8, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    cbar.set_label(f"Mean {METRIC_NICE.get(metric, metric)}")

    parts = []
    if rep_filter:
        parts.append(rep_filter)
    if cv_filter:
        parts.append(cv_filter)
    suffix = f" ({', '.join(parts)})" if parts else ""
    ax.set_title(f"Grand Benchmark — {METRIC_NICE.get(metric, metric)}{suffix}",
                 fontsize=13, pad=12)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "grand_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / 'grand_heatmap.png'}")


def plot_representation_comparison(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1",
    cv_filter: str | None = None,
) -> None:
    """
    Grouped bar chart: mean metric per (species, representation), averaged
    across models.  Shows which representation works best per species.
    """
    sub = df.copy()
    if cv_filter:
        sub = sub[sub["cv_strategy"] == cv_filter]

    agg = sub.groupby(["species", "representation"])[metric].agg(["mean", "std"]).reset_index()
    agg["species_label"] = agg["species"].apply(_species_label)

    species_list = sorted(agg["species_label"].unique())
    reps = sorted(agg["representation"].unique())

    x = np.arange(len(species_list))
    width = 0.8 / max(len(reps), 1)
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(species_list)), 5))
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(reps), 3)))

    for i, rep in enumerate(reps):
        rep_data = agg[agg["representation"] == rep].set_index("species_label")
        means = [rep_data.loc[s, "mean"] if s in rep_data.index else 0 for s in species_list]
        stds = [rep_data.loc[s, "std"] if s in rep_data.index else 0 for s in species_list]
        offset = (i - len(reps) / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, label=rep,
               color=colors[i], alpha=0.85, capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels(species_list, rotation=25, ha="right", fontsize=10)
    ax.set_ylabel(f"Mean {METRIC_NICE.get(metric, metric)}")
    ax.legend(title="Representation", loc="lower right")
    ax.grid(axis="y", alpha=0.2)
    ax.set_title(f"Representation Effect by Species — {METRIC_NICE.get(metric, metric)}",
                 fontsize=13)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "representation_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / 'representation_comparison.png'}")


def plot_cv_strategy_comparison(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1",
) -> None:
    """
    Side-by-side: random vs lineage_aware folds per species.
    Shows whether lineage-aware CV reduces apparent performance (as expected
    when phylogeny confounds resistance).
    """
    strategies = sorted(df["cv_strategy"].unique())
    if len(strategies) < 2:
        print("  Only one CV strategy found; skipping cv_strategy_comparison")
        return

    agg = df.groupby(["species", "cv_strategy"])[metric].agg(["mean", "std"]).reset_index()
    agg["species_label"] = agg["species"].apply(_species_label)

    species_list = sorted(agg["species_label"].unique())
    x = np.arange(len(species_list))
    width = 0.8 / len(strategies)
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(species_list)), 5))
    colors = plt.cm.Paired(np.linspace(0, 1, max(len(strategies), 3)))

    for i, strat in enumerate(strategies):
        s_data = agg[agg["cv_strategy"] == strat].set_index("species_label")
        means = [s_data.loc[s, "mean"] if s in s_data.index else 0 for s in species_list]
        stds = [s_data.loc[s, "std"] if s in s_data.index else 0 for s in species_list]
        offset = (i - len(strategies) / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, label=strat.replace("_", " "),
               color=colors[i], alpha=0.85, capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels(species_list, rotation=25, ha="right", fontsize=10)
    ax.set_ylabel(f"Mean {METRIC_NICE.get(metric, metric)}")
    ax.legend(title="CV Strategy", loc="lower right")
    ax.grid(axis="y", alpha=0.2)
    ax.set_title(
        f"Random vs Lineage-Aware CV — {METRIC_NICE.get(metric, metric)}",
        fontsize=13,
    )

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "cv_strategy_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / 'cv_strategy_comparison.png'}")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-experiment comparison plots from master_log.tsv"
    )
    parser.add_argument("--master-log", required=True)
    parser.add_argument("--out", default="figures")
    parser.add_argument("--metric", default="f1")
    add_filter_args(parser)
    args = parser.parse_args()

    df = load_from_args(args)
    out = pathlib.Path(args.out)
    cv_filt = getattr(args, "cv_strategy", None)
    rep_filt = args.representation[0] if args.representation and len(args.representation) == 1 else None

    print("Generating multi-experiment comparison plots...")
    plot_species_grid_boxplot(df, out, metric=args.metric, cv_filter=cv_filt)
    plot_grand_heatmap(df, out, metric=args.metric,
                       cv_filter=cv_filt, rep_filter=rep_filt)
    plot_representation_comparison(df, out, metric=args.metric, cv_filter=cv_filt)
    plot_cv_strategy_comparison(df, out, metric=args.metric)
    print("Done.")


if __name__ == "__main__":
    main()
