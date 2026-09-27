#!/usr/bin/env python3
"""
Stratify benchmark predictions by AST method.

Question this module answers:
    Does a given (species, antibiotic, model, representation, CV strategy)
    perform equally well on isolates whose resistance label was determined
    by broth dilution vs agar dilution vs gradient-strip vs disk diffusion?

It is *additive* — nothing else in the v3 figure tree is touched. The
inputs are:

    1. The per-fold ``predictions.csv`` files under ``benchmark_results/``
       (sample_id, fold, y_true, y_pred, y_prob).
    2. The cohort master file (``master_file_v*.tsv.gz`` at the workspace
       root) which carries the original AST method for every (isolate,
       drug). Any version with the columns ``#biosample, taxo,
       antibiotic, AST_method`` works; defaults to
       ``master_file_v2.tsv.gz``.

Outputs (placed under ``--out``, default ``results/figures/v3/ast_strat``):

    stratified_by_ast.tsv  — per (species, antibiotic, representation,
                              model, cv_strategy, AST_method) accuracy /
                              F1 / sample counts with 95 % Wilson CIs.
    ast_significance.tsv   — χ² test of "AST method × correctness" per
                              (species, antibiotic, representation, model,
                              cv_strategy) with BH-adjusted p-values and
                              Cramér's V effect size. Drops cells with
                              < ``--min-cell`` observations per AST method.
    ast_accuracy_<species>_<metric>.png — bar plot, antibiotic × model
                              grid, bars per AST method coloured by CV.

Usage (defaults run N. gonorrhoeae + S. aureus on accuracy). Run from the
workspace root so that the default workspace-relative paths resolve:

    python scripts/benchmark/viz/ast_stratification/stratify_by_ast.py \\
        --master-file    master_file_v2.tsv.gz \\
        --predictions-dir scripts/benchmark/viz/results/benchmark_results \\
        --out            scripts/benchmark/viz/results/figures/v3/ast_strat

See ``ast_stratification/README.md`` for a description of every output and
the headline biology finding it captures.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats

try:
    from ..log_utils import (CV_STRATEGY_PALETTE, cv_color, cv_label,
                             darken, draw_chance_line, journal_style)
except ImportError:
    sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
    from log_utils import (CV_STRATEGY_PALETTE, cv_color, cv_label,
                           darken, draw_chance_line, journal_style)


# ----------------------------------------------------------------------------
# Metadata
# ----------------------------------------------------------------------------

# Canonical (sortable, easy-to-render) names per AST method. Used for
# consistent labelling + colours across all figures.
AST_METHOD_LABEL = {
    "broth dilution":  "broth",
    "agar dilution":   "agar",
    "gradient strip":  "Etest",
    "disk diffusion":  "disk",
}
AST_METHOD_ORDER = ["broth", "agar", "Etest", "disk"]

AST_METHOD_PALETTE = {
    "broth": "#4C78A8",
    "agar":  "#54A24B",
    "Etest": "#F58518",
    "disk":  "#B279A2",
}


def _norm_species(s: str) -> str:
    """``Neisseria gonorrhoeae`` -> ``Neisseria_gonorrhoeae`` etc."""
    return s.strip().replace(" ", "_")


def load_master_metadata(path: pathlib.Path) -> pd.DataFrame:
    """
    Load the cohort master file and return a deduplicated frame with
    (biosample, species, antibiotic, ast_method, phenotype). Rows with
    blank AST method are dropped because the whole point of the module
    is to compare named AST methods.
    """
    df = pd.read_csv(path, sep="\t", low_memory=False,
                     dtype={"#biosample": "string", " taxo": "string"})
    df = df.rename(columns={"#biosample": "biosample", " taxo": "taxo"})
    df["ast_method_raw"] = df["AST_method"].astype("string").str.strip()
    df = df[df["ast_method_raw"].notna() & (df["ast_method_raw"] != "")]
    df["ast_method"] = df["ast_method_raw"].map(AST_METHOD_LABEL).fillna(
        df["ast_method_raw"]
    )
    df["species"] = df["taxo"].astype(str).map(_norm_species)
    df = df[["biosample", "species", "antibiotic",
             "ast_method", "ast_method_raw", "phenotype"]]
    df = df.dropna(subset=["biosample", "species", "antibiotic"])
    df = df.drop_duplicates(subset=["biosample", "species", "antibiotic"],
                            keep="first")
    return df


# ----------------------------------------------------------------------------
# Walking the predictions tree
# ----------------------------------------------------------------------------

def _iter_pred_files(predictions_root: pathlib.Path,
                     species: Optional[Iterable[str]] = None,
                     antibiotics: Optional[Iterable[str]] = None):
    """Yield (species, antibiotic, rep, model, cv, run_id, path) tuples."""
    species_set = set(species) if species else None
    ab_set = set(antibiotics) if antibiotics else None

    for sp_dir in sorted(predictions_root.iterdir()):
        if not sp_dir.is_dir():
            continue
        sp = sp_dir.name
        if species_set and sp not in species_set:
            continue
        for ab_dir in sorted(sp_dir.iterdir()):
            if not ab_dir.is_dir():
                continue
            ab = ab_dir.name
            if ab_set and ab not in ab_set:
                continue
            for rep_dir in sorted(ab_dir.iterdir()):
                if not rep_dir.is_dir():
                    continue
                for model_dir in sorted(rep_dir.iterdir()):
                    if not model_dir.is_dir():
                        continue
                    for cv_dir in sorted(model_dir.iterdir()):
                        if not cv_dir.is_dir():
                            continue
                        for run_dir in sorted(cv_dir.iterdir()):
                            if not run_dir.is_dir():
                                continue
                            pf = run_dir / "predictions.csv"
                            if pf.exists():
                                yield (sp, ab, rep_dir.name,
                                       model_dir.name, cv_dir.name,
                                       run_dir.name, pf)


def load_all_predictions(
    predictions_root: pathlib.Path,
    species: Optional[Iterable[str]] = None,
    antibiotics: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Concatenate every per-fold predictions.csv found in ``predictions_root``
    into one long frame. Adds species/antibiotic/representation/model/cv_
    strategy/run_id columns.
    """
    frames = []
    n_files = 0
    for sp, ab, rep, model, cv, run_id, pf in _iter_pred_files(
            predictions_root, species, antibiotics):
        try:
            pred = pd.read_csv(pf)
        except Exception as e:
            print(f"  ! could not read {pf}: {e}", file=sys.stderr)
            continue
        pred = pred.assign(species=sp, antibiotic=ab,
                           representation=rep, model=model,
                           cv_strategy=cv, run_id=run_id)
        frames.append(pred)
        n_files += 1
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    print(f"  loaded {n_files} predictions.csv files "
          f"({len(out):,} sample-level rows)")
    return out


# ----------------------------------------------------------------------------
# Per-AST-method summaries + Wilson CIs
# ----------------------------------------------------------------------------

def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95 % CI for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize_stratified(pred_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per (species, antibiotic, representation, model, cv_strategy, ast_method)
    return n, accuracy + 95 % Wilson CI, F1 (resistant), n_R, n_S.
    """
    need = {"species", "antibiotic", "representation", "model",
            "cv_strategy", "ast_method", "y_true", "y_pred"}
    missing = need - set(pred_df.columns)
    if missing:
        raise ValueError(f"missing columns: {missing}")

    pred_df = pred_df.copy()
    pred_df["correct"] = (pred_df["y_pred"] == pred_df["y_true"]).astype(int)
    grp_cols = ["species", "antibiotic", "representation",
                "model", "cv_strategy", "ast_method"]

    rows = []
    for keys, g in pred_df.groupby(grp_cols):
        n = len(g)
        n_correct = int(g["correct"].sum())
        accuracy = n_correct / n if n else float("nan")
        ci_lo, ci_hi = _wilson_ci(n_correct, n)
        n_R = int((g["y_true"] == 1).sum())
        n_S = int((g["y_true"] == 0).sum())
        tp = int(((g["y_true"] == 1) & (g["y_pred"] == 1)).sum())
        fp = int(((g["y_true"] == 0) & (g["y_pred"] == 1)).sum())
        fn = int(((g["y_true"] == 1) & (g["y_pred"] == 0)).sum())
        f1 = (2 * tp / (2 * tp + fp + fn)
              if (2 * tp + fp + fn) > 0 else float("nan"))
        rows.append({
            **dict(zip(grp_cols, keys)),
            "n": n,
            "n_correct": n_correct,
            "accuracy": accuracy,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "f1": f1,
            "n_R": n_R,
            "n_S": n_S,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Significance: χ² of (AST method × correct) per benchmark combo
# ----------------------------------------------------------------------------

def _cramers_v(chi2: float, n: int, r: int, c: int) -> float:
    if n <= 0 or min(r, c) <= 1:
        return float("nan")
    return math.sqrt(chi2 / (n * (min(r, c) - 1)))


def _bh_adjust(pvals: pd.Series) -> pd.Series:
    """Benjamini-Hochberg FDR adjustment."""
    p = pvals.to_numpy(dtype=float)
    n = len(p)
    if n == 0:
        return pvals
    valid = ~np.isnan(p)
    order = np.argsort(p[valid])
    ranks = np.empty(valid.sum(), dtype=int)
    ranks[order] = np.arange(1, valid.sum() + 1)
    adj = np.full_like(p, fill_value=np.nan, dtype=float)
    p_valid = p[valid]
    adj_valid = p_valid * valid.sum() / ranks
    # Enforce monotonicity from largest p downwards
    idx_sorted = np.argsort(-p_valid)
    cummin = np.minimum.accumulate(adj_valid[idx_sorted])
    adj_valid_sorted = np.empty_like(cummin)
    adj_valid_sorted[idx_sorted] = cummin
    adj[valid] = np.clip(adj_valid_sorted, 0, 1)
    return pd.Series(adj, index=pvals.index)


def test_significance(
    pred_df: pd.DataFrame,
    min_cell: int = 20,
) -> pd.DataFrame:
    """
    Per (species, antibiotic, representation, model, cv_strategy) build a
    contingency table of AST method × correctness and run χ² (or Fisher's
    exact for 2 × 2). Drop AST methods with < ``min_cell`` rows in this
    combo so the test is not driven by a handful of disk-diffusion isolates.

    Returns one row per benchmark combo with: n_methods (after cell filter),
    n_total, chi2, dof, p_value, cramers_v, p_adj_bh.
    """
    pred_df = pred_df.copy()
    pred_df["correct"] = (pred_df["y_pred"] == pred_df["y_true"]).astype(int)
    combo_cols = ["species", "antibiotic", "representation",
                  "model", "cv_strategy"]

    rows = []
    for keys, g in pred_df.groupby(combo_cols):
        counts = g.groupby("ast_method")["correct"].agg(["sum", "count"])
        counts = counts[counts["count"] >= min_cell]
        if len(counts) < 2:
            continue
        correct = counts["sum"].astype(int).to_numpy()
        total = counts["count"].astype(int).to_numpy()
        incorrect = total - correct
        table = np.vstack([correct, incorrect])

        try:
            if table.shape == (2, 2):
                _, p_value = stats.fisher_exact(table)
                chi2, _, dof, _ = stats.chi2_contingency(table)
                test = "fisher"
            else:
                chi2, p_value, dof, _ = stats.chi2_contingency(table)
                test = "chi2"
        except Exception as exc:
            print(f"  ! χ² failed for {keys}: {exc}", file=sys.stderr)
            continue

        n_total = int(total.sum())
        v = _cramers_v(chi2, n_total, table.shape[0], table.shape[1])
        per_method_acc = (correct / total).round(4)
        rows.append({
            **dict(zip(combo_cols, keys)),
            "test": test,
            "n_methods": len(counts),
            "n_total": n_total,
            "chi2": chi2,
            "dof": int(dof),
            "p_value": float(p_value),
            "cramers_v": v,
            "accuracy_spread": float(per_method_acc.max() - per_method_acc.min()),
            "methods_used": ",".join(counts.index.tolist()),
        })

    sig = pd.DataFrame(rows)
    if sig.empty:
        return sig
    sig["p_adj_bh"] = _bh_adjust(sig["p_value"])
    sig = sig.sort_values(["species", "antibiotic", "p_adj_bh"])
    return sig.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------

def _species_label(s: str) -> str:
    parts = s.replace("_", " ").split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {' '.join(parts[1:])}"
    return s


def plot_accuracy_by_ast(
    summary_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    out_dir: pathlib.Path,
    species: str,
    representation: str | None = None,
) -> Optional[pathlib.Path]:
    """
    For a single species, draw a grid of antibiotic × model panels. Within
    each panel: bars per AST method with 95 % CI error bars, two adjacent
    bars per AST method (random vs strain-aware CV). Adjusted χ² p-value
    annotated in the corner so readers can see "is this difference real?".

    If ``representation`` is given, only that single rep is plotted (one
    figure per rep keeps each figure printable).
    """
    sub = summary_df[summary_df["species"] == species].copy()
    if representation is not None:
        sub = sub[sub["representation"] == representation]
    if sub.empty:
        return None

    cv_strategies = ["random", "lineage_aware"]
    cv_strategies = [c for c in cv_strategies
                     if c in sub["cv_strategy"].unique()]

    antibiotics = sorted(sub["antibiotic"].unique())
    models = sorted(sub["model"].unique())
    ast_methods = [m for m in AST_METHOD_ORDER
                   if m in sub["ast_method"].unique()]
    ast_methods += [m for m in sub["ast_method"].unique()
                    if m not in ast_methods]

    nrows = len(antibiotics)
    ncols = len(models)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(2.0 * ncols + 1.0, 2.4 * nrows + 0.6),
        sharey=True, squeeze=False,
    )

    bar_w = 0.36
    inner_pad = 0.04
    n_cv = max(len(cv_strategies), 1)

    sig_lookup = {}
    if not sig_df.empty:
        sig_sub = sig_df[sig_df["species"] == species]
        if representation is not None:
            sig_sub = sig_sub[sig_sub["representation"] == representation]
        for _, r in sig_sub.iterrows():
            key = (r["antibiotic"], r["model"], r["cv_strategy"])
            sig_lookup[key] = (r["p_adj_bh"], r["cramers_v"], r["n_total"])

    for ri, ab in enumerate(antibiotics):
        for ci, model in enumerate(models):
            ax = axes[ri][ci]
            cell = sub[(sub["antibiotic"] == ab) & (sub["model"] == model)]

            for mi in range(0, len(ast_methods), 2):
                ax.axvspan(mi - 0.5, mi + 0.5, color="0.93",
                           zorder=0, alpha=0.7)
            draw_chance_line(ax, "accuracy")

            for k, cv in enumerate(cv_strategies):
                for ai, ast in enumerate(ast_methods):
                    row = cell[(cell["cv_strategy"] == cv) &
                               (cell["ast_method"] == ast)]
                    if row.empty:
                        continue
                    row = row.iloc[0]
                    x = ai + (k - (n_cv - 1) / 2) * (bar_w + inner_pad)
                    col = cv_color(cv)
                    ax.bar(x, row["accuracy"], width=bar_w,
                           color=col, edgecolor=darken(col, 0.55),
                           linewidth=0.6, alpha=0.9, zorder=3)
                    err_lo = max(0.0, row["accuracy"] - row["ci_lo"])
                    err_hi = max(0.0, row["ci_hi"] - row["accuracy"])
                    ax.errorbar(x, row["accuracy"],
                                yerr=[[err_lo], [err_hi]],
                                fmt="none", ecolor=darken(col, 0.4),
                                elinewidth=0.9, capsize=2.0, zorder=4)
                    ax.text(x, 0.02, f"n={row['n']}",
                            ha="center", va="bottom",
                            fontsize=6, color="0.4", rotation=90, zorder=5)

            sig_strs = []
            for cv in cv_strategies:
                key = (ab, model, cv)
                if key in sig_lookup:
                    p, v, n_tot = sig_lookup[key]
                    if not pd.isna(p):
                        star = ("***" if p < 1e-3 else
                                "**" if p < 1e-2 else
                                "*" if p < 5e-2 else "")
                        sig_strs.append(
                            f"{cv_label(cv)}: p={p:.2g}{star} V={v:.2f}"
                        )
            if sig_strs:
                # Sit the significance box in the headroom ABOVE the bars
                # (bars top out at accuracy = 1.0; the y-axis now extends to
                # 1.30) so the annotation never overlaps a bar. Anchored just
                # below the top of the axes and left-aligned for readability.
                ax.text(0.02, 0.995, "\n".join(sig_strs),
                        transform=ax.transAxes,
                        ha="left", va="top",
                        fontsize=6.5, color="0.25",
                        bbox=dict(facecolor="white", alpha=0.9,
                                   edgecolor="0.85", boxstyle="round,pad=0.2"))

            ax.set_xticks(range(len(ast_methods)))
            if ri == nrows - 1:
                ax.set_xticklabels(ast_methods, rotation=30,
                                   ha="right", fontsize=8)
            else:
                ax.set_xticklabels([""] * len(ast_methods))
            ax.set_xlim(-0.5, len(ast_methods) - 0.5)
            # Extra headroom (bars only reach 1.0) so the significance box has
            # a dedicated band and does not collide with the bars.
            ax.set_ylim(0, 1.30)
            ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.axhline(1.0, color="0.8", lw=0.6, ls=":", zorder=1)
            ax.tick_params(axis="y", labelsize=8)
            ax.grid(axis="y", alpha=0.18, linestyle="--", zorder=0)

            if ri == 0:
                ax.set_title(model, fontweight="bold", fontsize=10, pad=4)
            if ci == 0:
                ax.set_ylabel("Accuracy", fontsize=9)
                ax.annotate(ab,
                            xy=(0, 0.5), xycoords="axes fraction",
                            xytext=(-58, 0), textcoords="offset points",
                            ha="right", va="center",
                            fontsize=9, fontweight="bold")

    cv_handles = [
        plt.Rectangle((0, 0), 1, 1, fc=cv_color(cv),
                      ec=darken(cv_color(cv), 0.55),
                      alpha=0.9, label=cv_label(cv))
        for cv in cv_strategies
    ]
    fig.legend(handles=cv_handles, loc="upper center",
               ncol=len(cv_handles),
               title="Cross-validation strategy",
               bbox_to_anchor=(0.5, 0.965))

    rep_suffix = f" — {representation}" if representation else ""
    fig.suptitle(
        f"Accuracy by AST method — {_species_label(species)}{rep_suffix}"
        "    |    bars = 95 % Wilson CI, stars = BH-adjusted χ² p-value",
        fontsize=11, y=0.998,
    )
    # Reserve the top ~9 % of the canvas for the suptitle + CV legend so they
    # never overlap the top row of panel titles.
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_tag = f"_{representation}" if representation else ""
    fname = f"ast_accuracy_{species}{rep_tag}.png"
    out_path = out_dir / fname
    fig.savefig(out_path)
    plt.close(fig)
    print(f"  Saved {out_path}")
    return out_path


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Stratify benchmark predictions by AST method "
                    "and test for significant performance differences.",
    )
    parser.add_argument("--master-file",
                        default="master_file_v2.tsv.gz",
                        help="Path to the cohort master file with the "
                             "AST_method column (workspace-relative). "
                             "Any master_file_v*.tsv.gz with the columns "
                             "#biosample, taxo, antibiotic, AST_method "
                             "works.")
    parser.add_argument("--predictions-dir",
                        default="scripts/benchmark/viz/results/benchmark_results",
                        help="Root of the per-fold predictions.csv tree.")
    parser.add_argument("--out",
                        default="scripts/benchmark/viz/results/figures/v3/ast_strat",
                        help="Output directory for TSVs + PNGs.")
    parser.add_argument("--species", nargs="*",
                        default=["Neisseria_gonorrhoeae",
                                 "Staphylococcus_aureus"],
                        help="Restrict to these species (default: the two "
                             "with mature predictions).")
    parser.add_argument("--antibiotic", nargs="*", default=None,
                        help="Restrict to specific antibiotics.")
    parser.add_argument("--min-cell", type=int, default=20,
                        help="Drop AST methods contributing fewer than "
                             "this many predictions from the χ² test "
                             "(default: 20).")
    parser.add_argument("--per-rep", action="store_true",
                        help="Produce one accuracy-by-AST figure per "
                             "representation instead of one per species "
                             "(default representation = 'variants').")
    parser.add_argument("--rep", default="variants",
                        help="Representation to plot when not in per-rep "
                             "mode (default: variants).")
    args = parser.parse_args()

    journal_style()
    out = pathlib.Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading master metadata: {args.master_file}")
    meta = load_master_metadata(pathlib.Path(args.master_file))
    print(f"  {len(meta):,} (biosample, antibiotic) rows after dedup, "
          f"{meta['ast_method'].nunique()} AST methods")

    print(f"Loading predictions: {args.predictions_dir}")
    preds = load_all_predictions(pathlib.Path(args.predictions_dir),
                                 species=args.species,
                                 antibiotics=args.antibiotic)
    if preds.empty:
        print("  ! no predictions found")
        return

    print("Joining predictions to AST metadata...")
    enriched = preds.merge(
        meta.rename(columns={"biosample": "sample_id"}),
        on=["sample_id", "species", "antibiotic"],
        how="left",
    )
    join_rate = enriched["ast_method"].notna().mean()
    print(f"  AST method available for {join_rate * 100:.1f}% of predictions")
    enriched = enriched[enriched["ast_method"].notna()].copy()

    summary = summarize_stratified(enriched)
    out_summary = out / "stratified_by_ast.tsv"
    summary.to_csv(out_summary, sep="\t", index=False)
    print(f"  Saved {out_summary}  ({len(summary):,} rows)")

    sig = test_significance(enriched, min_cell=args.min_cell)
    out_sig = out / "ast_significance.tsv"
    sig.to_csv(out_sig, sep="\t", index=False)
    print(f"  Saved {out_sig}  ({len(sig):,} χ² tests)")

    if not sig.empty:
        n_sig = int((sig["p_adj_bh"] < 0.05).sum())
        print(f"  {n_sig}/{len(sig)} combos show AST × accuracy effect "
              f"(BH p < 0.05).")
        print("  Top 5 most significant combos:")
        cols = ["species", "antibiotic", "model", "cv_strategy",
                "n_total", "cramers_v", "p_value", "p_adj_bh",
                "accuracy_spread", "methods_used"]
        print(sig[cols].head(5).to_string(index=False))

    species_present = sorted(summary["species"].unique())
    for sp in species_present:
        if args.per_rep:
            reps = sorted(summary[summary["species"] == sp]
                          ["representation"].unique())
            for rep in reps:
                plot_accuracy_by_ast(summary, sig, out, sp,
                                     representation=rep)
        else:
            plot_accuracy_by_ast(summary, sig, out, sp,
                                 representation=args.rep)


if __name__ == "__main__":
    main()
