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
        parts = pf.relative_to(results_dir).parts
        if len(parts) < 6:
            continue
        sp, ab, rep, model, cv, run_id = parts[:6]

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
    args = parser.parse_args()

    out = pathlib.Path(args.out)

    if args.predictions_dir:
        pred = pathlib.Path(args.predictions_dir) / "predictions.csv"
        if pred.exists():
            plot_roc_from_predictions(pred, out, title=args.title)

    if args.results_dir:
        plot_roc_multi_model(
            pathlib.Path(args.results_dir), out,
            species=args.species, antibiotic=args.antibiotic,
            representation=args.representation,
            cv_strategy=args.cv_strategy,
        )


if __name__ == "__main__":
    main()
