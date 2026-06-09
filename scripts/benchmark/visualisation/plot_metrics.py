#!/usr/bin/env python3
"""
Box-plot and bar-chart visualizations of benchmark metrics.

Reads master_log.tsv and produces:
  - metrics_boxplot_overview.png       : per-metric box plots grouped by model
                                          (summary view; explicitly merges
                                          all CV strategies and antibiotics)
  - metrics_boxplot_split_by_cv.png    : same shape but with a separate box
                                          for random vs lineage_aware so the
                                          drop is visible per metric
  - metrics_barplot.png                : mean +/- std bar charts (also split
                                          by CV strategy when both present)
  - model_comparison_<metric>.png      : per-representation panel of model
                                          boxes, side-by-side per CV strategy
  - metrics_by_antibiotic_<metric>.png : faceted boxplot — one panel per
                                          antibiotic, CV strategy explicit
                                          via colour + hatching

About axis ranges
-----------------
All metrics except MCC live in [0, 1]; MCC lives in [-1, 1]. Mildly negative
MCC values are NOT a bug — they mean the model performed slightly worse than
chance on that fold (typically the rare class is missed entirely on a small
test fold). The y-axis is fixed per metric so the scale is comparable across
plots.

Empty metrics (e.g. f1_macro when not yet recomputed) are skipped, not
blanked out.

Usage
-----
    python plot_metrics.py --master-log results/master_log_v3.tsv --out figures/
    python plot_metrics.py --master-log results/master_log_v3.tsv --out figures/ \\
        --species Neisseria_gonorrhoeae --metric f1_macro
    python plot_metrics.py --master-log results/master_log_v3.tsv --out figures/ \\
        --antibiotic penicillin tetracycline   # only fully-complete drugs
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .log_utils import (CV_STRATEGY_HATCH, CV_STRATEGY_PALETTE, METRIC_COLS,
                            add_filter_args, available_metrics, cv_color,
                            cv_label, dataset_facts, dataset_size_label,
                            draw_chance_line, journal_style, load_from_args,
                            metric_ylim, rep_palette)
except ImportError:
    from log_utils import (CV_STRATEGY_HATCH, CV_STRATEGY_PALETTE, METRIC_COLS,
                           add_filter_args, available_metrics, cv_color,
                           cv_label, dataset_facts, dataset_size_label,
                           draw_chance_line, journal_style, load_from_args,
                           metric_ylim, rep_palette)

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall (Sens.)",
    "f1": "F1 (resistant)",
    "f1_macro": "F1 Macro",
    "auroc": "AUROC",
    "auprc": "AUPRC",
    "mcc": "MCC",
    "specificity": "Specificity",
}


def _style_box(bp, colors, hatches=None):
    """Apply a consistent journal style to all boxplot artists."""
    for i, (patch, c) in enumerate(zip(bp["boxes"], colors)):
        patch.set_facecolor(c)
        patch.set_edgecolor("0.2")
        patch.set_alpha(0.85)
        if hatches is not None and i < len(hatches) and hatches[i]:
            patch.set_hatch(hatches[i])
    for whisker in bp["whiskers"]:
        whisker.set_color("0.2")
        whisker.set_linewidth(1)
    for cap in bp["caps"]:
        cap.set_color("0.2")
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.6)
    for flier in bp.get("fliers", []):
        flier.set(marker=".", markersize=3, alpha=0.5,
                  markerfacecolor="0.3", markeredgecolor="0.3")


def _filter_subtitle(df: pd.DataFrame) -> str:
    """Compose a subtitle reflecting what is in the (filtered) dataframe.
    For multi-antibiotic views we use :func:`dataset_facts` instead of an
    aggregated isolate count, which would otherwise double-count isolates
    that appear under several drugs."""
    if "antibiotic" in df.columns and df["antibiotic"].nunique() > 1:
        return dataset_facts(df)
    return dataset_size_label(df)


def plot_boxplots(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metrics: list[str] | None = None,
    group_col: str = "model",
    ncols: int = 5,
    split_by_cv: bool = False,
    out_name: str | None = None,
) -> None:
    """
    Per-metric boxplots, one panel per metric, boxes grouped by ``group_col``.

    When ``split_by_cv`` and the dataframe contains both random and
    lineage_aware folds, each group gets two adjacent boxes so the drop is
    visible in every metric panel.
    """
    metrics = metrics or available_metrics(df)
    if not metrics:
        print("  ! no metrics with data; skipping boxplots")
        return

    groups = sorted(df[group_col].unique())

    cv_strategies = (
        [c for c in ("random", "lineage_aware")
         if c in df.get("cv_strategy", pd.Series()).unique()]
        if split_by_cv else []
    )
    show_cv = split_by_cv and len(cv_strategies) > 1

    n = len(metrics)
    ncols = min(ncols, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 4.0 * nrows),
                              squeeze=False)

    rep_colors = plt.cm.Set2(np.linspace(0, 1, max(len(groups), 3)))

    for idx, metric in enumerate(metrics):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        if show_cv:
            box_w = 0.78 / len(cv_strategies)
            positions, data, face_colors, edge_colors, hatches = [], [], [], [], []
            tick_centers = []
            for gi, g in enumerate(groups):
                gx = gi
                tick_centers.append((gx, g))
                for k, cv in enumerate(cv_strategies):
                    vals = df.loc[(df[group_col] == g) &
                                  (df["cv_strategy"] == cv),
                                  metric].dropna().values
                    if len(vals) == 0:
                        continue
                    offset = (k - (len(cv_strategies) - 1) / 2) * box_w
                    positions.append(gx + offset)
                    data.append(vals)
                    face_colors.append(rep_colors[gi % len(rep_colors)])
                    edge_colors.append(cv_color(cv))
                    hatches.append(CV_STRATEGY_HATCH.get(cv, ""))
            if data:
                bp = ax.boxplot(data, positions=positions, widths=box_w * 0.9,
                                patch_artist=True, showfliers=True,
                                manage_ticks=False)
                for patch, fc, ec, h in zip(bp["boxes"], face_colors,
                                              edge_colors, hatches):
                    patch.set_facecolor(fc)
                    patch.set_edgecolor(ec)
                    patch.set_linewidth(1.4)
                    patch.set_alpha(0.85)
                    if h:
                        patch.set_hatch(h)
                for whisker in bp["whiskers"]:
                    whisker.set_color("0.2"); whisker.set_linewidth(1)
                for cap in bp["caps"]:
                    cap.set_color("0.2")
                for median in bp["medians"]:
                    median.set_color("black"); median.set_linewidth(1.4)
                for flier in bp.get("fliers", []):
                    flier.set(marker=".", markersize=3, alpha=0.5,
                              markerfacecolor="0.3", markeredgecolor="0.3")
                ax.set_xticks([t[0] for t in tick_centers])
                ax.set_xticklabels([t[1] for t in tick_centers],
                                   rotation=30, ha="right")
        else:
            data = [df.loc[df[group_col] == g, metric].dropna().values for g in groups]
            bp = ax.boxplot(data, tick_labels=groups, patch_artist=True,
                            widths=0.6, showfliers=True)
            _style_box(bp, rep_colors)
            ax.tick_params(axis="x", rotation=30)
            for lbl in ax.get_xticklabels():
                lbl.set_horizontalalignment("right")

        ax.set_title(METRIC_LABELS.get(metric, metric))
        ax.set_ylim(*metric_ylim(metric))
        draw_chance_line(ax, metric)

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    if show_cv:
        cv_handles = [
            plt.Rectangle((0, 0), 1, 1, fc="white", ec=cv_color(cv),
                          hatch=CV_STRATEGY_HATCH.get(cv, ""),
                          label=cv_label(cv), linewidth=1.4)
            for cv in cv_strategies
        ]
        fig.legend(handles=cv_handles, loc="upper center",
                   title="CV strategy", ncol=len(cv_strategies),
                   bbox_to_anchor=(0.5, 1.05))

    fig.suptitle(_filter_subtitle(df), fontsize=11, y=1.10, weight="normal")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_name is None:
        out_name = ("metrics_boxplot_split_by_cv.png" if show_cv
                    else "metrics_boxplot_overview.png")
    fig.savefig(out_dir / out_name)
    plt.close(fig)
    print(f"  Saved {out_dir / out_name}")


def _grouped_bars(ax, df, metrics, groups, colors, group_col):
    means = {g: [] for g in groups}
    stds = {g: [] for g in groups}
    for metric in metrics:
        for g in groups:
            vals = df.loc[df[group_col] == g, metric].dropna()
            means[g].append(vals.mean() if len(vals) else np.nan)
            stds[g].append(vals.std() if len(vals) else np.nan)

    x = np.arange(len(metrics))
    width = 0.8 / max(len(groups), 1)
    for i, g in enumerate(groups):
        offset = (i - len(groups) / 2 + 0.5) * width
        ax.bar(x + offset, means[g], width,
               yerr=stds[g], label=g,
               color=colors[i], edgecolor="0.2", linewidth=0.6,
               alpha=0.9, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS.get(m, m) for m in metrics],
                       rotation=25, ha="right")


def plot_barplot(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metrics: list[str] | None = None,
    group_col: str = "model",
) -> None:
    """
    Grouped bar chart of mean +/- std per model. MCC is split into its own
    panel so we don't have to use the [-1, 1] scale for the rest.
    """
    metrics = metrics or available_metrics(df)
    if not metrics:
        print("  ! no metrics with data; skipping barplot")
        return
    groups = sorted(df[group_col].unique())

    bounded = [m for m in metrics if m != "mcc"]
    signed = [m for m in metrics if m == "mcc"]

    colors = plt.cm.Set2(np.linspace(0, 1, max(len(groups), 3)))

    if signed:
        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(max(8, 2.0 * len(bounded)), 6.4),
            gridspec_kw={"height_ratios": [3, 1.2]},
        )
        if bounded:
            _grouped_bars(ax_top, df, bounded, groups, colors, group_col)
            ax_top.set_ylabel("Score")
            ax_top.set_ylim(0, 1.05)
            ax_top.legend(title=group_col.replace("_", " ").title(),
                          loc="lower right", ncol=2)
        ax_top.set_title(f"Mean ± SD across folds — {_filter_subtitle(df)}")

        _grouped_bars(ax_bot, df, signed, groups, colors, group_col)
        ax_bot.set_ylabel("MCC")
        ax_bot.set_ylim(-1.05, 1.05)
        ax_bot.axhline(0, color="0.4", linewidth=0.6)
    else:
        fig, ax_top = plt.subplots(figsize=(max(8, 2.0 * len(bounded)), 4.8))
        _grouped_bars(ax_top, df, bounded, groups, colors, group_col)
        ax_top.set_ylabel("Score")
        ax_top.set_ylim(0, 1.05)
        ax_top.legend(title=group_col.replace("_", " ").title(),
                      loc="lower right", ncol=2)
        ax_top.set_title(f"Mean ± SD across folds — {_filter_subtitle(df)}")

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "metrics_barplot.png")
    plt.close(fig)
    print(f"  Saved {out_dir / 'metrics_barplot.png'}")


def plot_model_comparison(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1",
) -> None:
    """
    Side-by-side box plots: one panel per representation, boxes per model.
    Shows how the same model performs across different data representations.
    """
    if metric not in df.columns or pd.to_numeric(
            df[metric], errors="coerce").notna().sum() == 0:
        print(f"  ! metric '{metric}' has no values; skipping model_comparison")
        return

    reps = sorted(df["representation"].unique())
    models = sorted(df["model"].unique())

    fig, axes = plt.subplots(1, len(reps), figsize=(3.6 * len(reps), 5),
                              sharey=True, squeeze=False)
    axes = axes[0]

    colors = plt.cm.Set2(np.linspace(0, 1, max(len(models), 3)))

    for ax, rep in zip(axes, reps):
        rep_data = df[df["representation"] == rep]
        data = [rep_data.loc[rep_data["model"] == m, metric].dropna().values
                for m in models]
        bp = ax.boxplot(data, tick_labels=models, patch_artist=True, widths=0.6)
        _style_box(bp, colors)

        ax.set_title(rep)
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
        ax.set_ylim(*metric_ylim(metric))
        ax.tick_params(axis="x", rotation=30)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")
        draw_chance_line(ax, metric)

    fig.suptitle(
        f"Model comparison — {METRIC_LABELS.get(metric, metric)}  |  "
        f"{_filter_subtitle(df)}",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"model_comparison_{metric}.png")
    plt.close(fig)
    print(f"  Saved {out_dir / f'model_comparison_{metric}.png'}")


def plot_metrics_by_antibiotic(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1",
) -> None:
    """
    One panel per antibiotic. Within each panel: boxes per (model, rep),
    with each (model, rep) showing one box per CV strategy. Box face = rep,
    edge + hatch = CV strategy. CV strategy is therefore unambiguous in the
    figure itself — no caption guessing required.
    """
    if metric not in df.columns or pd.to_numeric(
            df[metric], errors="coerce").notna().sum() == 0:
        print(f"  ! metric '{metric}' has no values; skipping antibiotic plot")
        return

    antibiotics = sorted(df["antibiotic"].unique())
    if not antibiotics:
        return
    models = sorted(df["model"].unique())
    reps = sorted(df["representation"].unique())
    cv_strategies = [c for c in ("random", "lineage_aware")
                     if c in df["cv_strategy"].unique()]
    if not cv_strategies:
        cv_strategies = sorted(df["cv_strategy"].unique())

    n = len(antibiotics)
    ncols = min(2, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(9.5 * ncols, 5.4 * nrows),
                              squeeze=False, sharey=True)

    rep_colors = rep_palette(reps)

    n_cv = max(len(cv_strategies), 1)
    box_w = 0.95 / n_cv
    rep_step = 1.05
    model_gap = 1.20

    for idx, ab in enumerate(antibiotics):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        sub = df[df["antibiotic"] == ab]

        positions, tick_labels = [], []
        box_data, face_colors, edge_colors, hatches = [], [], [], []
        model_extents: list[tuple[float, float, str]] = []
        pos = 0.0
        for model in models:
            slot_start = pos
            n_present = 0
            last_rep_pos = pos
            for rep in reps:
                sub_mr = sub[(sub["model"] == model) &
                             (sub["representation"] == rep)]
                if sub_mr.empty:
                    continue
                any_cv = False
                for k, cv in enumerate(cv_strategies):
                    vals = sub_mr.loc[sub_mr["cv_strategy"] == cv, metric] \
                                 .dropna().values
                    if len(vals) == 0:
                        continue
                    offset = (k - (n_cv - 1) / 2) * box_w
                    positions.append(pos + offset)
                    box_data.append(vals)
                    face_colors.append(rep_colors[rep])
                    edge_colors.append(cv_color(cv))
                    hatches.append(CV_STRATEGY_HATCH.get(cv, ""))
                    any_cv = True
                if any_cv:
                    last_rep_pos = pos
                    pos += rep_step
                    n_present += 1
            if n_present:
                tick_labels.append((slot_start + (n_present - 1) * rep_step / 2, model))
                model_extents.append((slot_start, last_rep_pos, model))
            pos += model_gap

        if box_data:
            bp = ax.boxplot(box_data, positions=positions, widths=box_w * 0.92,
                            patch_artist=True, manage_ticks=False, zorder=3)
            for patch, fc, ec, h in zip(bp["boxes"], face_colors,
                                          edge_colors, hatches):
                patch.set_facecolor(fc)
                patch.set_edgecolor(ec)
                patch.set_linewidth(1.4)
                patch.set_alpha(0.85)
                if h:
                    patch.set_hatch(h)
            for whisker in bp["whiskers"]:
                whisker.set_color("0.2")
            for median in bp["medians"]:
                median.set_color("black"); median.set_linewidth(1.6)
            for flier in bp.get("fliers", []):
                flier.set(marker=".", markersize=3, alpha=0.5,
                          markerfacecolor="0.3", markeredgecolor="0.3")
            for i, (start, end, _) in enumerate(model_extents):
                if i % 2 == 1:
                    ax.axvspan(start - 0.45, end + 0.45,
                               color="0.93", zorder=0, alpha=0.7)
            for (s_a, e_a, _), (s_b, e_b, _) in zip(model_extents[:-1],
                                                    model_extents[1:]):
                ax.axvline((e_a + s_b) / 2, color="0.55", linestyle=":",
                           linewidth=0.9, alpha=0.85, zorder=0.5)
            ax.set_xticks([t[0] for t in tick_labels])
            ax.set_xticklabels([t[1] for t in tick_labels],
                               rotation=30, ha="right")
        else:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes, color="0.5")

        ax.set_title(f"{ab}    {dataset_size_label(sub, concise=True)}",
                     fontweight="bold")
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
        ax.set_ylim(*metric_ylim(metric))

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    rep_handles = [
        plt.Rectangle((0, 0), 1, 1, fc=rep_colors[r], alpha=0.85, label=r)
        for r in reps
    ]
    cv_handles = [
        plt.Rectangle((0, 0), 1, 1, fc="white", ec=cv_color(cv),
                      hatch=CV_STRATEGY_HATCH.get(cv, ""),
                      label=cv_label(cv), linewidth=1.4)
        for cv in cv_strategies
    ]
    fig.legend(handles=rep_handles + cv_handles, loc="upper center",
               ncol=min(len(reps) + len(cv_strategies), 8),
               title="Representation  /  CV strategy",
               bbox_to_anchor=(0.5, 1.02))

    for ax_row in axes:
        for ax in ax_row:
            if ax.get_visible():
                draw_chance_line(ax, metric)

    fig.suptitle(
        f"{METRIC_LABELS.get(metric, metric)} by Antibiotic, Model, "
        f"Representation & CV strategy  |  {_filter_subtitle(df)}",
        fontsize=12, y=1.06,
    )
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"metrics_by_antibiotic_{metric}.png")
    plt.close(fig)
    print(f"  Saved {out_dir / f'metrics_by_antibiotic_{metric}.png'}")


def main():
    parser = argparse.ArgumentParser(description="Plot benchmark metrics")
    parser.add_argument("--master-log", required=True,
                        help="Path to master_log.tsv")
    parser.add_argument("--out", default="figures", help="Output directory")
    parser.add_argument("--metric", default="f1_macro",
                        help="Metric for model_comparison + per-antibiotic plot")
    add_filter_args(parser)
    args = parser.parse_args()

    journal_style()

    df = load_from_args(args)
    if df.empty:
        print("  No rows after filtering — nothing to plot.")
        return

    out = pathlib.Path(args.out)

    plot_boxplots(df, out, split_by_cv=False)
    plot_boxplots(df, out, split_by_cv=True)
    plot_barplot(df, out)
    plot_model_comparison(df, out, metric=args.metric)
    plot_metrics_by_antibiotic(df, out, metric=args.metric)


if __name__ == "__main__":
    main()
