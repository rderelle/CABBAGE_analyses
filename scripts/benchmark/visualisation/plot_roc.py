#!/usr/bin/env python3
"""
ROC curve visualization from per-run prediction files.

Reads predictions.csv files and produces per-model ROC curves
with per-fold traces and a mean curve.

Usage:
    python plot_roc.py --predictions-dir results/Species/drug/rep/model/cv/run_id/ --out figures/
"""

from __future__ import annotations

import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

try:
    from .log_utils import journal_style
except ImportError:
    from log_utils import journal_style


def _parse_pred_path(pf: pathlib.Path) -> dict | None:
    """
    Extract (species, antibiotic, representation, model, cv_strategy, run_id)
    from a predictions.csv path, robust to whatever directory the caller
    passes as --results-dir. The convention is:

        .../<species>/<antibiotic>/<representation>/<model>/<cv>/<run_id>/predictions.csv

    so we always read the last 7 path components.
    """
    parts = pf.parts
    if len(parts) < 7:
        return None
    species, antibiotic, representation, model, cv, run_id = parts[-7:-1]
    return {
        "species": species,
        "antibiotic": antibiotic,
        "representation": representation,
        "model": model,
        "cv_strategy": cv,
        "run_id": run_id,
    }


def plot_roc_from_predictions(
    pred_path: pathlib.Path,
    out_dir: pathlib.Path,
    title: str = "ROC Curves",
) -> None:
    """Plot per-fold ROC curves + mean ROC from a predictions CSV."""
    df = pd.read_csv(pred_path)
    if "y_prob" not in df.columns:
        print(f"  Skipping ROC: no y_prob column in {pred_path}")
        return

    df["y_prob"] = pd.to_numeric(df["y_prob"], errors="coerce")
    df = df.dropna(subset=["y_prob"])

    folds = sorted(df["fold"].unique()) if "fold" in df.columns else [0]

    fig, ax = plt.subplots(figsize=(7, 6))
    tprs = []
    mean_fpr = np.linspace(0, 1, 100)

    for fold_id in folds:
        fold_df = df[df["fold"] == fold_id] if "fold" in df.columns else df
        y_true = fold_df["y_true"].values
        y_prob = fold_df["y_prob"].values

        if len(np.unique(y_true)) < 2:
            continue

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, alpha=0.25, lw=1,
                label=f"Fold {fold_id} (AUC={roc_auc:.2f})")
        tprs.append(np.interp(mean_fpr, fpr, tpr))
        tprs[-1][0] = 0.0

    if tprs:
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = auc(mean_fpr, mean_tpr)
        std_auc = np.std([auc(mean_fpr, t) for t in tprs])
        ax.plot(mean_fpr, mean_tpr, color="navy", lw=2.5,
                label=f"Mean (AUC={mean_auc:.2f} ± {std_auc:.2f})")

        std_tpr = np.std(tprs, axis=0)
        ax.fill_between(
            mean_fpr, np.maximum(mean_tpr - std_tpr, 0),
            np.minimum(mean_tpr + std_tpr, 1),
            color="grey", alpha=0.15, label="± 1 std",
        )

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "roc_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / 'roc_curves.png'}")


def plot_roc_multi_model(
    results_dir: pathlib.Path,
    out_dir: pathlib.Path,
    species: str | None = None,
    antibiotic: str | None = None,
    representation: str | None = None,
    cv_strategy: str | None = None,
) -> None:
    """
    Search results_dir for predictions.csv files and overlay mean ROC
    curves for each model on a single plot.
    """
    pred_files = list(results_dir.rglob("predictions.csv"))
    if not pred_files:
        print("  No prediction files found")
        return

    fig, ax = plt.subplots(figsize=(7, 6))
    colors = plt.cm.Set1(np.linspace(0, 1, 10))
    color_idx = 0

    model_data = {}

    for pf in pred_files:
        meta = _parse_pred_path(pf)
        if meta is None:
            continue
        sp, ab, rep, model, cv = (
            meta["species"], meta["antibiotic"], meta["representation"],
            meta["model"], meta["cv_strategy"],
        )

        if species and sp != species:
            continue
        if antibiotic and ab != antibiotic:
            continue
        if representation and rep != representation:
            continue
        if cv_strategy and cv != cv_strategy:
            continue

        key = f"{model} ({rep})"
        if key not in model_data:
            model_data[key] = []

        df = pd.read_csv(pf)
        if "y_prob" not in df.columns:
            continue
        df["y_prob"] = pd.to_numeric(df["y_prob"], errors="coerce")
        df = df.dropna(subset=["y_prob"])
        model_data[key].append(df)

    mean_fpr = np.linspace(0, 1, 100)

    for key, dfs in sorted(model_data.items()):
        all_tprs = []
        for df in dfs:
            y_true = df["y_true"].values
            y_prob = df["y_prob"].values
            if len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            all_tprs.append(interp_tpr)

        if all_tprs:
            mean_tpr = np.mean(all_tprs, axis=0)
            mean_tpr[-1] = 1.0
            mean_auc = auc(mean_fpr, mean_tpr)
            ax.plot(mean_fpr, mean_tpr, lw=2,
                    color=colors[color_idx % len(colors)],
                    label=f"{key} (AUC={mean_auc:.2f})")
            color_idx += 1

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("Model Comparison — Mean ROC", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "roc_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_dir / 'roc_comparison.png'}")


def plot_roc_grid_by_antibiotic(
    results_dir: pathlib.Path,
    out_dir: pathlib.Path,
    species: str | None = None,
    representation: str | None = None,
    cv_strategy: str | None = None,
) -> None:
    """
    Faceted ROC: one panel per antibiotic, each with one mean ROC per model.
    Skips methods that have no probability column (amrrules, resfinder, kover).
    """
    pred_files = list(results_dir.rglob("predictions.csv"))
    if not pred_files:
        print("  No prediction files found")
        return

    by_antibiotic: dict[str, dict[str, list[pd.DataFrame]]] = {}

    for pf in pred_files:
        meta = _parse_pred_path(pf)
        if meta is None:
            continue
        sp, ab, rep, model, cv = (
            meta["species"], meta["antibiotic"], meta["representation"],
            meta["model"], meta["cv_strategy"],
        )

        if species and sp != species:
            continue
        if representation and rep != representation:
            continue
        if cv_strategy and cv != cv_strategy:
            continue

        df = pd.read_csv(pf)
        if "y_prob" not in df.columns:
            continue
        df["y_prob"] = pd.to_numeric(df["y_prob"], errors="coerce")
        df = df.dropna(subset=["y_prob"])
        if df.empty:
            continue

        key = f"{model} ({rep})"
        by_antibiotic.setdefault(ab, {}).setdefault(key, []).append(df)

    if not by_antibiotic:
        print("  No probability-bearing predictions for any antibiotic")
        return

    antibiotics = sorted(by_antibiotic.keys())
    n = len(antibiotics)
    ncols = min(2, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(6 * ncols, 5.2 * nrows),
                              squeeze=False, sharex=True, sharey=True)

    mean_fpr = np.linspace(0, 1, 100)
    palette = plt.cm.tab10(np.linspace(0, 1, 10))

    for idx, ab in enumerate(antibiotics):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        model_data = by_antibiotic[ab]

        # consistent colour per model+rep across panels
        all_keys = sorted({k for ab2 in by_antibiotic for k in by_antibiotic[ab2]})
        color_map = {k: palette[i % len(palette)] for i, k in enumerate(all_keys)}

        for key in sorted(model_data.keys()):
            dfs = model_data[key]
            tprs, aucs = [], []
            for df in dfs:
                y_true = df["y_true"].values
                y_prob = df["y_prob"].values
                if len(np.unique(y_true)) < 2:
                    continue
                fpr, tpr, _ = roc_curve(y_true, y_prob)
                interp_tpr = np.interp(mean_fpr, fpr, tpr)
                interp_tpr[0] = 0.0
                tprs.append(interp_tpr)
                aucs.append(auc(fpr, tpr))

            if not tprs:
                continue
            mean_tpr = np.mean(tprs, axis=0)
            mean_tpr[-1] = 1.0
            mean_auc = auc(mean_fpr, mean_tpr)
            std_auc = float(np.std(aucs)) if aucs else 0.0
            ax.plot(mean_fpr, mean_tpr, lw=1.8, color=color_map[key],
                    label=f"{key}  AUC={mean_auc:.2f}±{std_auc:.2f}")

        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_title(ab, fontweight="bold")
        if col == 0:
            ax.set_ylabel("True Positive Rate")
        if row == nrows - 1:
            ax.set_xlabel("False Positive Rate")
        ax.legend(loc="lower right", fontsize=8)

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    cv_label = f" ({cv_strategy})" if cv_strategy else ""
    rep_label = f" — {representation}" if representation else ""
    fig.suptitle(
        f"Mean ROC by Antibiotic{rep_label}{cv_label}",
        fontsize=14, y=1.02,
    )
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "roc_grid_by_antibiotic.png")
    plt.close(fig)
    print(f"  Saved {out_dir / 'roc_grid_by_antibiotic.png'}")


def main():
    parser = argparse.ArgumentParser(description="Plot ROC curves")
    parser.add_argument("--predictions-dir", help="Dir containing predictions.csv")
    parser.add_argument("--results-dir", help="Top-level results dir for multi-model comparison")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--species", default=None)
    parser.add_argument("--antibiotic", default=None)
    parser.add_argument("--representation", default=None)
    parser.add_argument("--cv-strategy", default=None)
    parser.add_argument("--title", default="ROC Curves")
    parser.add_argument("--by-antibiotic", action="store_true",
                        help="Make a per-antibiotic faceted ROC grid")
    args = parser.parse_args()

    journal_style()

    out = pathlib.Path(args.out)

    if args.predictions_dir:
        pred = pathlib.Path(args.predictions_dir) / "predictions.csv"
        if pred.exists():
            plot_roc_from_predictions(pred, out, title=args.title)

    if args.results_dir:
        results_dir = pathlib.Path(args.results_dir)
        plot_roc_multi_model(
            results_dir, out,
            species=args.species, antibiotic=args.antibiotic,
            representation=args.representation,
            cv_strategy=args.cv_strategy,
        )
        if args.by_antibiotic:
            plot_roc_grid_by_antibiotic(
                results_dir, out,
                species=args.species,
                representation=args.representation,
                cv_strategy=args.cv_strategy,
            )


if __name__ == "__main__":
    main()
