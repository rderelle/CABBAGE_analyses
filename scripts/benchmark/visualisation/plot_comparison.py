#!/usr/bin/env python3
"""
Multi-species, multi-drug comparison plots from ``master_log.tsv``.

Designed to show the full benchmark landscape across all experiments
that have been run. Produces (in ``--out``):

  - ``species_grid_boxplot.png``       : faceted boxplot grid
                                         (species x metric)
  - ``antibiotic_grid_boxplot_<layout>_<metric>.png`` : antibiotic-level
                                         boxplots; ``layout`` is one of
                                         ``side_by_side``, ``facet``,
                                         ``overlay`` (legacy variants
                                         kept for ad-hoc inspection).
  - ``rep_drug_facet_<metric>.png``    : the "supervisor-sketch" layout —
                                         4 columns (representation) x N
                                         rows (antibiotic), each cell
                                         carrying one box per (model, CV)
                                         pair. This is the layout used in
                                         the by_species/ tree.
  - ``grand_heatmap.png``              : full heatmap (species+drug rows
                                         x model cols)
  - ``representation_comparison.png``  : representation effect across
                                         species
  - ``cv_strategy_comparison.png``     : random vs strain-aware across
                                         species
  - ``coverage_report.tsv``            : (species, antibiotic, rep) groups
                                         that are not fully populated

Filtering knobs (provided by ``log_utils.add_filter_args``):
  --complete-only / --include-incomplete  (species-aware, see log_utils)
  --latest               keep only the latest run per combo
  --run-ids A B          include only these run IDs
  --exclude-runs X       exclude these run IDs
  --species / --antibiotic / --model / --representation / --cv-strategy

Usage:
    # the layout used by the v3 pipeline
    python plot_comparison.py \\
        --master-log results/master_log_v3.tsv \\
        --out        figures/v3/by_species/<sp>/<metric>/ \\
        --metric     f1_macro \\
        --cv-layout  facet_by_rep \\
        --species    Neisseria_gonorrhoeae
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .log_utils import (CV_STRATEGY_HATCH, CV_STRATEGY_PALETTE, METRIC_COLS,
                            add_filter_args, available_metrics, coverage_report,
                            cv_color, cv_label, darken, dataset_facts,
                            dataset_size_label, draw_chance_line, journal_style,
                            load_from_args, metric_ylim, rep_palette)
except ImportError:
    from log_utils import (CV_STRATEGY_HATCH, CV_STRATEGY_PALETTE, METRIC_COLS,
                           add_filter_args, available_metrics, coverage_report,
                           cv_color, cv_label, darken, dataset_facts,
                           dataset_size_label, draw_chance_line, journal_style,
                           load_from_args, metric_ylim, rep_palette)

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


def _style_box(bp, colors):
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor("0.2")
        patch.set_alpha(0.85)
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


def plot_species_grid_boxplot(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1",
    cv_filter: str | None = None,
) -> None:
    """
    Faceted grid: one panel per species, boxes per model, colored by
    representation.  Shows fold-level distributions.

    NOTE: when only one species is present this panel collapses ALL
    antibiotics together. Prefer plot_antibiotic_grid_boxplot in that case.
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

    rep_colors = rep_palette(reps)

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
            _style_box(bp, box_colors)

            ax.set_xticks([t[0] for t in tick_labels])
            ax.set_xticklabels([t[1] for t in tick_labels], rotation=30,
                                ha="right", fontsize=9)

        ax.set_title(_species_label(species), fontweight="bold")
        ax.set_ylabel(METRIC_NICE.get(metric, metric))
        ax.set_ylim(*metric_ylim(metric))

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


def _draw_model_separators(ax, model_extents: list[tuple[float, float, str]]) -> None:
    """
    Visually separate consecutive models: alternate-row band shading + a
    dotted boundary line in the gap between two adjacent models. Helpful
    when many small boxes per model risk being mistaken for the next one.
    """
    if not model_extents:
        return
    for i, (start, end, _) in enumerate(model_extents):
        if i % 2 == 1:
            ax.axvspan(start - 0.45, end + 0.45,
                       color="0.93", zorder=0, alpha=0.7)
    for (s_a, e_a, _), (s_b, e_b, _) in zip(model_extents[:-1],
                                            model_extents[1:]):
        boundary = (e_a + s_b) / 2
        ax.axvline(boundary, color="0.55", linestyle=":",
                   linewidth=0.9, alpha=0.85, zorder=0.5)


def _draw_panel_side_by_side(
    ax,
    panel_data: pd.DataFrame,
    metric: str,
    models: list[str],
    reps: list[str],
    rep_colors: dict,
    cv_strategies: list[str],
):
    """
    Within a single panel: for each (model, rep), draw `len(cv_strategies)`
    adjacent boxes. Box face colour = representation, hatch + edge colour
    distinguish CV strategy. Models are visually separated with light bands
    + a dotted boundary line so it stays readable when there are many boxes.
    """
    n_cv = max(len(cv_strategies), 1)
    box_w = 0.95 / n_cv

    rep_step = 1.05
    model_gap = 1.20

    positions, box_data, box_props, tick_labels = [], [], [], []
    model_extents: list[tuple[float, float, str]] = []
    pos = 0.0
    for model in models:
        slot_start = pos
        n_present = 0
        last_rep_pos = pos
        for rep in reps:
            sub_mr = panel_data[(panel_data["model"] == model) &
                                (panel_data["representation"] == rep)]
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
                box_props.append({
                    "facecolor": rep_colors[rep],
                    "hatch": CV_STRATEGY_HATCH.get(cv, ""),
                    "edgecolor": cv_color(cv),
                })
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
        for patch, props in zip(bp["boxes"], box_props):
            patch.set_facecolor(props["facecolor"])
            patch.set_edgecolor(props["edgecolor"])
            patch.set_linewidth(1.4)
            patch.set_alpha(0.85)
            if props["hatch"]:
                patch.set_hatch(props["hatch"])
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
        _draw_model_separators(ax, model_extents)
        ax.set_xticks([t[0] for t in tick_labels])
        ax.set_xticklabels([t[1] for t in tick_labels],
                           rotation=30, ha="right", fontsize=9)
    else:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="0.5")


def _draw_panel_overlay(
    ax,
    panel_data: pd.DataFrame,
    metric: str,
    models: list[str],
    reps: list[str],
    rep_colors: dict,
    cv_strategies: list[str],
):
    """
    Within a single panel: for each (model, rep), draw the CV strategies'
    boxes at the *same* x position, semi-transparent so both are visible.
    Models are separated by light bands + a dotted boundary.
    """
    rep_step = 1.05
    model_gap = 1.20

    positions, box_data, box_props, tick_labels = [], [], [], []
    model_extents: list[tuple[float, float, str]] = []
    pos = 0.0
    for model in models:
        slot_start = pos
        n_present = 0
        last_rep_pos = pos
        for rep in reps:
            sub_mr = panel_data[(panel_data["model"] == model) &
                                (panel_data["representation"] == rep)]
            if sub_mr.empty:
                continue
            any_cv = False
            for cv in cv_strategies:
                vals = sub_mr.loc[sub_mr["cv_strategy"] == cv, metric] \
                             .dropna().values
                if len(vals) == 0:
                    continue
                positions.append(pos)
                box_data.append(vals)
                box_props.append({
                    "facecolor": cv_color(cv),
                    "edgecolor": rep_colors[rep],
                })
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
        bp = ax.boxplot(box_data, positions=positions, widths=0.85,
                        patch_artist=True, manage_ticks=False, zorder=3)
        for patch, props in zip(bp["boxes"], box_props):
            patch.set_facecolor(props["facecolor"])
            patch.set_edgecolor(props["edgecolor"])
            patch.set_linewidth(1.4)
            patch.set_alpha(0.45)
        for whisker in bp["whiskers"]:
            whisker.set_color("0.3")
            whisker.set_linewidth(1)
        for median in bp["medians"]:
            median.set_color("black")
            median.set_linewidth(1.4)
        for flier in bp.get("fliers", []):
            flier.set(marker=".", markersize=2.5, alpha=0.4,
                      markerfacecolor="0.3", markeredgecolor="0.3")
        _draw_model_separators(ax, model_extents)
        ax.set_xticks([t[0] for t in tick_labels])
        ax.set_xticklabels([t[1] for t in tick_labels],
                           rotation=30, ha="right", fontsize=9)
    else:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="0.5")


def _draw_panel_single_cv(
    ax,
    panel_data: pd.DataFrame,
    metric: str,
    models: list[str],
    reps: list[str],
    rep_colors: dict,
):
    """One box per (model, rep), colour by representation. Used for a single
    CV strategy panel (in facet layout) or when only one CV is present."""
    rep_step = 1.05
    model_gap = 1.20

    positions, box_data, box_colors, tick_labels = [], [], [], []
    model_extents: list[tuple[float, float, str]] = []
    pos = 0.0
    for model in models:
        slot_start = pos
        n_present = 0
        last_rep_pos = pos
        for rep in reps:
            vals = panel_data.loc[
                (panel_data["model"] == model) &
                (panel_data["representation"] == rep),
                metric,
            ].dropna().values
            if len(vals) == 0:
                continue
            positions.append(pos)
            box_data.append(vals)
            box_colors.append(rep_colors[rep])
            last_rep_pos = pos
            pos += rep_step
            n_present += 1
        if n_present:
            tick_labels.append((slot_start + (n_present - 1) * rep_step / 2, model))
            model_extents.append((slot_start, last_rep_pos, model))
        pos += model_gap

    if box_data:
        bp = ax.boxplot(box_data, positions=positions, widths=0.85,
                        patch_artist=True, manage_ticks=False, zorder=3)
        _style_box(bp, box_colors)
        _draw_model_separators(ax, model_extents)
        ax.set_xticks([t[0] for t in tick_labels])
        ax.set_xticklabels([t[1] for t in tick_labels],
                           rotation=30, ha="right", fontsize=9)
    else:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="0.5")


def plot_antibiotic_grid_boxplot(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1",
    cv_filter: str | None = None,
    cv_layout: str = "side_by_side",
    out_name: str | None = None,
) -> None:
    """
    Faceted grid: one panel per (species, antibiotic), boxes per (model, rep).
    The CV strategy dimension is shown explicitly via ``cv_layout``:

        "side_by_side": each (model, rep) gets `n_cv` adjacent boxes; box
                        face = representation, edge + hatch = CV strategy.
        "overlay":      both CV strategies overlaid at the same x position;
                        face = CV strategy, edge = representation, alpha=0.45.
        "facet":        two-row panel grid; top row = random, bottom row =
                        lineage_aware. Within a row, single-CV layout
                        (face = representation).

    The output file name is `cv_layout`-stamped unless ``out_name`` is given.
    """
    sub = df.copy()
    if cv_filter:
        sub = sub[sub["cv_strategy"] == cv_filter]

    panels = sorted(sub.groupby(["species", "antibiotic"]).groups.keys())
    if not panels:
        print("  No data for antibiotic_grid_boxplot")
        return

    models = sorted(sub["model"].unique())
    reps = sorted(sub["representation"].unique())
    rep_colors = rep_palette(reps)

    cv_strategies = [
        cv for cv in ("random", "lineage_aware") if cv in sub["cv_strategy"].unique()
    ]
    if not cv_strategies:
        cv_strategies = sorted(sub["cv_strategy"].unique())

    # Single CV strategy degenerates to the simple coloured-by-rep layout.
    effective_layout = cv_layout if len(cv_strategies) > 1 else "single"

    n = len(panels)
    ncols = min(2, n)
    nrows = (n + ncols - 1) // ncols

    if effective_layout == "facet":
        fig, axes = plt.subplots(nrows * len(cv_strategies), ncols,
                                  figsize=(9.0 * ncols,
                                           3.8 * nrows * len(cv_strategies)),
                                  squeeze=False, sharey=True)

        for idx, (sp, ab) in enumerate(panels):
            row, col = divmod(idx, ncols)
            panel_data = sub[(sub["species"] == sp) & (sub["antibiotic"] == ab)]

            for k, cv in enumerate(cv_strategies):
                ax = axes[row * len(cv_strategies) + k][col]
                cv_data = panel_data[panel_data["cv_strategy"] == cv]
                _draw_panel_single_cv(ax, cv_data, metric, models, reps, rep_colors)
                title_prefix = f"{_species_label(sp)} — {ab}"
                cv_tag = f"({cv})"
                ax.set_title(f"{title_prefix}  {cv_tag}",
                             fontweight="bold", fontsize=11)
                ax.set_ylabel(METRIC_NICE.get(metric, metric))
                ax.set_ylim(*metric_ylim(metric))
                # Subtle background tint per CV strategy
                ax.set_facecolor(cv_color(cv) + "10")

        for idx in range(n, nrows * ncols):
            row, col = divmod(idx, ncols)
            for k in range(len(cv_strategies)):
                axes[row * len(cv_strategies) + k][col].set_visible(False)

    else:
        fig, axes = plt.subplots(nrows, ncols,
                                  figsize=(9.5 * ncols, 5.4 * nrows),
                                  squeeze=False, sharey=True)

        for idx, (sp, ab) in enumerate(panels):
            row, col = divmod(idx, ncols)
            ax = axes[row][col]
            panel_data = sub[(sub["species"] == sp) & (sub["antibiotic"] == ab)]

            if effective_layout == "side_by_side":
                _draw_panel_side_by_side(
                    ax, panel_data, metric, models, reps, rep_colors,
                    cv_strategies,
                )
            elif effective_layout == "overlay":
                _draw_panel_overlay(
                    ax, panel_data, metric, models, reps, rep_colors,
                    cv_strategies,
                )
            else:
                _draw_panel_single_cv(
                    ax, panel_data, metric, models, reps, rep_colors,
                )

            ax.set_title(
                f"{_species_label(sp)} — {ab}    "
                f"{dataset_size_label(panel_data, concise=True)}",
                fontweight="bold",
            )
            ax.set_ylabel(METRIC_NICE.get(metric, metric))
            ax.set_ylim(*metric_ylim(metric))

        for idx in range(n, nrows * ncols):
            row, col = divmod(idx, ncols)
            axes[row][col].set_visible(False)

    # Legend: representations always shown; CV strategy added when relevant.
    rep_handles = [
        plt.Rectangle((0, 0), 1, 1, fc=rep_colors[r], alpha=0.85, label=r)
        for r in reps
    ]
    legend_handles = list(rep_handles)
    legend_titles = ["Representation"]

    if effective_layout == "side_by_side":
        cv_handles = [
            plt.Rectangle((0, 0), 1, 1, fc="white",
                          ec=cv_color(cv), hatch=CV_STRATEGY_HATCH.get(cv, ""),
                          label=cv_label(cv), linewidth=1.6)
            for cv in cv_strategies
        ]
        legend_handles += cv_handles
        legend_titles.append("CV strategy")
    elif effective_layout == "overlay":
        cv_handles = [
            plt.Rectangle((0, 0), 1, 1, fc=cv_color(cv), alpha=0.45,
                          label=cv_label(cv))
            for cv in cv_strategies
        ]
        legend_handles += cv_handles
        legend_titles.append("CV strategy")

    fig.legend(handles=legend_handles, loc="upper center",
               ncol=min(len(legend_handles), 6),
               title=" / ".join(legend_titles),
               bbox_to_anchor=(0.5, 1.02))

    for ax_row in axes:
        for ax in ax_row:
            if ax.get_visible():
                draw_chance_line(ax, metric)

    fig.suptitle(
        f"{METRIC_NICE.get(metric, metric)} by Antibiotic, Model & Representation"
        f"  |  cv_layout={effective_layout}  |  {dataset_facts(sub)}",
        fontsize=13, y=1.06,
    )
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_name or f"antibiotic_grid_boxplot_{effective_layout}_{metric}.png"
    fig.savefig(out_dir / fname)
    plt.close(fig)
    print(f"  Saved {out_dir / fname}")


def plot_rep_drug_facet(
    df: pd.DataFrame,
    out_dir: pathlib.Path,
    metric: str = "f1_macro",
    out_name: str | None = None,
) -> None:
    """
    Four-dimension facet view that separates the noisy ``side_by_side`` panel
    into a clean grid:

        rows    = antibiotics (one per drug for the focal species)
        columns = representations (gene_cn, gene_pa, unitigs, variants)
        cell    = one box per (model, cv_strategy):
                    x-axis = model,
                    two adjacent boxes per model = random vs lineage_aware

    Each cell therefore holds at most ``n_models * 2`` boxes — far easier to
    read than the all-in-one panel. The row label includes per-drug sample
    size (n = N (R = a, S = b)).
    """
    sub = df.copy()

    species_list = sorted(sub["species"].unique())
    if len(species_list) > 1:
        print(f"  ! plot_rep_drug_facet expects a single species; "
              f"got {species_list}. Plotting per-species copies.")
        for sp in species_list:
            sp_sub = sub[sub["species"] == sp]
            sp_name = out_name
            if sp_name is None:
                sp_name = f"rep_drug_facet_{sp}_{metric}.png"
            plot_rep_drug_facet(sp_sub, out_dir, metric=metric, out_name=sp_name)
        return

    species = species_list[0] if species_list else ""

    reps = sorted(sub["representation"].unique())
    models = sorted(sub["model"].unique())
    cv_strategies = [c for c in ("random", "lineage_aware")
                     if c in sub["cv_strategy"].unique()]
    if not cv_strategies:
        cv_strategies = sorted(sub["cv_strategy"].unique())

    rep_set = set(reps)
    keep_drugs = []
    for ab, ab_df in sub.groupby("antibiotic"):
        if rep_set.issubset(set(ab_df["representation"].unique())):
            keep_drugs.append(ab)
    antibiotics = sorted(keep_drugs)
    if antibiotics:
        sub = sub[sub["antibiotic"].isin(antibiotics)].copy()

    if not antibiotics or not reps or not models:
        print("  No data for rep_drug_facet (no drug has all representations)")
        return

    n_cv = max(len(cv_strategies), 1)
    box_w = 0.42 if n_cv <= 2 else 0.85 / n_cv

    nrows = len(antibiotics)
    ncols = len(reps)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3.4 * ncols, 2.6 * nrows + 0.4),
        sharey=True, sharex=True, squeeze=False,
    )

    for r, ab in enumerate(antibiotics):
        ab_data = sub[sub["antibiotic"] == ab]
        for c, rep in enumerate(reps):
            ax = axes[r][c]
            cell = ab_data[ab_data["representation"] == rep]

            for mi in range(0, len(models), 2):
                ax.axvspan(mi - 0.5, mi + 0.5, color="0.93",
                           zorder=0, alpha=0.7)

            draw_chance_line(ax, metric)

            positions, box_data = [], []
            face_colors = []
            for mi, model in enumerate(models):
                for k, cv in enumerate(cv_strategies):
                    vals = cell.loc[
                        (cell["model"] == model) &
                        (cell["cv_strategy"] == cv),
                        metric,
                    ].dropna().values
                    if len(vals) == 0:
                        continue
                    offset = (k - (n_cv - 1) / 2) * box_w
                    positions.append(mi + offset)
                    box_data.append(vals)
                    face_colors.append(cv_color(cv))

            if box_data:
                bp = ax.boxplot(box_data, positions=positions,
                                widths=box_w * 0.92,
                                patch_artist=True, manage_ticks=False,
                                zorder=3)
                doubled = [c for c in face_colors for _ in (0, 1)]
                for patch, fc in zip(bp["boxes"], face_colors):
                    patch.set_facecolor(fc)
                    patch.set_edgecolor(fc)
                    patch.set_linewidth(0.8)
                    patch.set_alpha(0.9)
                for w, fc in zip(bp["whiskers"], doubled):
                    w.set_color(fc); w.set_linewidth(1.0); w.set_alpha(0.9)
                for cap, fc in zip(bp["caps"], doubled):
                    cap.set_color(fc); cap.set_alpha(0.9)
                for med, fc in zip(bp["medians"], face_colors):
                    med.set_color(darken(fc, 0.55))
                    med.set_linewidth(1.0)
                for fl, fc in zip(bp.get("fliers", []), face_colors):
                    fl.set(marker=".", markersize=2.5, alpha=0.55,
                           markerfacecolor=fc, markeredgecolor=fc)
            else:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, color="0.5", fontsize=8)

            ax.set_xticks(range(len(models)))
            if r == nrows - 1:
                ax.set_xticklabels(models, rotation=35, ha="right", fontsize=8)
            else:
                ax.set_xticklabels([""] * len(models))
            ax.set_xlim(-0.5, len(models) - 0.5)
            ax.set_ylim(*metric_ylim(metric))
            ax.tick_params(axis="y", labelsize=8)
            ax.grid(axis="y", alpha=0.18, linestyle="--", zorder=0)

            if r == 0:
                ax.set_title(rep, fontweight="bold", fontsize=11, pad=6)

            if c == 0:
                size_label = dataset_size_label(ab_data, concise=True)
                size_label = size_label.replace("isolates ", "").replace(
                    "isolates", "")
                ax.set_ylabel(METRIC_NICE.get(metric, metric), fontsize=9)
                ax.annotate(
                    f"{ab}\n{size_label}",
                    xy=(0, 0.5), xycoords="axes fraction",
                    xytext=(-58, 0), textcoords="offset points",
                    ha="right", va="center",
                    fontsize=9, fontweight="bold",
                )

    cv_handles = [
        plt.Rectangle((0, 0), 1, 1, fc=cv_color(cv), ec=cv_color(cv),
                      alpha=0.9, label=cv_label(cv))
        for cv in cv_strategies
    ]
    fig.legend(handles=cv_handles, loc="upper center",
               ncol=len(cv_handles),
               title="Cross-validation strategy",
               bbox_to_anchor=(0.5, 1.005))

    sp_label = _species_label(species) if species else ""
    n_ab = len(antibiotics)
    n_models = len(models)
    facts = [f"{n_ab} antibiotics", f"{n_models} methods", f"{ncols} representations"]
    if sp_label:
        title = (
            f"{METRIC_NICE.get(metric, metric)} — {sp_label}    |    "
            + "  ·  ".join(facts)
        )
    else:
        title = METRIC_NICE.get(metric, metric) + "    |    " + "  ·  ".join(facts)
    fig.suptitle(title, fontsize=12, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_name or f"rep_drug_facet_{metric}.png"
    fig.savefig(out_dir / fname)
    plt.close(fig)
    print(f"  Saved {out_dir / fname}")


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
    vmin, vmax = (-1, 1) if metric == "mcc" else (0, 1)
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn",
                   vmin=vmin, vmax=vmax)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                # Map value to [0, 1] for contrast picking, regardless of metric range
                norm = (val - vmin) / (vmax - vmin) if vmax != vmin else 0.5
                color = "white" if norm < 0.30 or norm > 0.85 else "black"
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
    rep_colors = rep_palette(reps)

    for i, rep in enumerate(reps):
        rep_data = agg[agg["representation"] == rep].set_index("species_label")
        means = [rep_data.loc[s, "mean"] if s in rep_data.index else 0 for s in species_list]
        stds = [rep_data.loc[s, "std"] if s in rep_data.index else 0 for s in species_list]
        offset = (i - len(reps) / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, label=rep,
               color=rep_colors[rep], alpha=0.85, capsize=3)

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

    for i, strat in enumerate(strategies):
        s_data = agg[agg["cv_strategy"] == strat].set_index("species_label")
        means = [s_data.loc[s, "mean"] if s in s_data.index else 0 for s in species_list]
        stds = [s_data.loc[s, "std"] if s in s_data.index else 0 for s in species_list]
        offset = (i - len(strategies) / 2 + 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, label=cv_label(strat),
               color=cv_color(strat), alpha=0.85, capsize=3)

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
    parser.add_argument(
        "--cv-layout",
        choices=("side_by_side", "facet", "overlay", "facet_by_rep", "all"),
        default="side_by_side",
        help="How to display random vs lineage_aware in the antibiotic grid. "
             "'facet_by_rep' produces a separate (rows=drug, cols=rep) grid "
             "with one box per (model, cv) inside each cell. "
             "'all' produces one figure per layout (good for sampling).",
    )
    add_filter_args(parser)
    args = parser.parse_args()

    journal_style()

    df = load_from_args(args)
    if df.empty:
        print("  No rows after filtering — nothing to plot.")
        return

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cv_filt = getattr(args, "cv_strategy", None)
    rep_filt = (
        args.representation[0]
        if args.representation and len(args.representation) == 1
        else None
    )

    cov = coverage_report(df)
    if not cov.empty:
        cov_path = out / "coverage_report.tsv"
        cov.to_csv(cov_path, sep="\t", index=False)
        print(f"  Saved {cov_path}")
        n_complete = int(cov["complete"].sum())
        print(f"  Coverage: {n_complete}/{len(cov)} (species, antibiotic, "
              f"representation) groups are fully complete.")

    print("Generating multi-experiment comparison plots...")
    plot_species_grid_boxplot(df, out, metric=args.metric, cv_filter=cv_filt)

    if args.cv_layout == "all":
        for layout in ("side_by_side", "facet", "overlay"):
            plot_antibiotic_grid_boxplot(
                df, out, metric=args.metric,
                cv_filter=cv_filt, cv_layout=layout,
            )
        plot_rep_drug_facet(df, out, metric=args.metric)
    elif args.cv_layout == "facet_by_rep":
        plot_rep_drug_facet(df, out, metric=args.metric)
    else:
        plot_antibiotic_grid_boxplot(
            df, out, metric=args.metric,
            cv_filter=cv_filt, cv_layout=args.cv_layout,
        )

    plot_grand_heatmap(df, out, metric=args.metric,
                       cv_filter=cv_filt, rep_filter=rep_filt)
    plot_representation_comparison(df, out, metric=args.metric, cv_filter=cv_filt)
    plot_cv_strategy_comparison(df, out, metric=args.metric)
    print("Done.")


if __name__ == "__main__":
    main()
