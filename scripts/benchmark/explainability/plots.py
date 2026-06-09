"""
Matplotlib plots for the explanations sub-tree.

We deliberately use matplotlib directly (no seaborn) so the runtime
dependency footprint stays minimal.  Headless backend ('Agg') is set at
import time so this works under Slurm / PBS without an X server.

Outputs
-------

* ``shap_summary_bar.png``       — bar of top-20 features by mean
                                    |SHAP|, averaged across folds.
* ``shap_summary_beeswarm.png``  — beeswarm using the pooled SHAP values
                                    and X_subset across folds (top-20).
* ``shap_dependence_top5.png``   — 1×5 panel of SHAP vs. feature value
                                    for the top-5 features.

For huge feature spaces ``top_n`` defaults to 20 so the plots stay
readable.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .result import SHAPResult

log = logging.getLogger(__name__)


def _pool_results(results: Sequence[SHAPResult]) -> dict:
    """Stack per-fold SHAP arrays after re-aligning on a shared feature set.

    Returns
    -------
    dict with keys
        ``feature_names``  : list[str]
        ``shap_values``    : (n_total_samples, n_features) np.ndarray
        ``X``              : (n_total_samples, n_features) np.ndarray
        ``y``              : (n_total_samples,) np.ndarray
    """
    # Union of feature names, preserving rank order by mean |SHAP|.
    score: dict[str, float] = {}
    for r in results:
        m = np.abs(r.shap_values).mean(axis=0)
        for name, v in zip(r.feature_names, m):
            score[name] = max(score.get(name, 0.0), float(v))
    feature_names = sorted(score.keys(), key=lambda n: -score[n])
    name_to_col = {n: i for i, n in enumerate(feature_names)}
    n_feat = len(feature_names)

    rows_sv, rows_x, rows_y = [], [], []
    for r in results:
        sv = np.asarray(r.shap_values, dtype=np.float32)
        xs = np.asarray(r.X_subset, dtype=np.float32)
        # Align fold to full feature axis.
        full_sv = np.zeros((sv.shape[0], n_feat), dtype=np.float32)
        full_xs = np.zeros((xs.shape[0], n_feat), dtype=np.float32)
        for j, name in enumerate(r.feature_names):
            k = name_to_col[name]
            full_sv[:, k] = sv[:, j]
            full_xs[:, k] = xs[:, j]
        rows_sv.append(full_sv)
        rows_x.append(full_xs)
        rows_y.append(np.asarray(r.y_subset, dtype=np.int8))

    return {
        "feature_names": feature_names,
        "shap_values": np.vstack(rows_sv) if rows_sv else np.zeros((0, n_feat), np.float32),
        "X": np.vstack(rows_x) if rows_x else np.zeros((0, n_feat), np.float32),
        "y": np.concatenate(rows_y) if rows_y else np.zeros((0,), np.int8),
    }


def plot_bar(pooled: dict, out_path: Path, top_n: int = 20) -> Path:
    names = pooled["feature_names"][:top_n]
    sv = pooled["shap_values"][:, :top_n]
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)  # ascending so largest is at top
    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(names))))
    ax.barh(np.arange(len(names)), mean_abs[order], color="#2b7a78")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels([names[i] for i in order], fontsize=8)
    ax.set_xlabel("Mean |SHAP| (positive-class contribution)")
    ax.set_title(f"Top {len(names)} features by mean |SHAP|")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("  Wrote %s", out_path.name)
    return out_path


def plot_beeswarm(pooled: dict, out_path: Path, top_n: int = 20) -> Path:
    """Lightweight beeswarm: jittered scatter of SHAP, coloured by feature value.

    Mimics ``shap.plots.beeswarm`` enough for paper figures without
    pulling in the full shap.plots dependency tree.
    """
    names = pooled["feature_names"][:top_n]
    sv = pooled["shap_values"][:, :top_n]
    xs = pooled["X"][:, :top_n]
    if sv.shape[0] == 0:
        log.warning("  Pooled SHAP is empty, skipping beeswarm")
        return out_path
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(names))))
    rng = np.random.default_rng(0)
    for j, name in enumerate(names):
        y_pos = (top_n - 1 - j) + rng.uniform(-0.25, 0.25, size=sv.shape[0])
        col = xs[:, j]
        # Normalise the colour to [0, 1] per-feature for plotting.
        if np.ptp(col) > 0:
            col_norm = (col - col.min()) / np.ptp(col)
        else:
            col_norm = np.zeros_like(col)
        sc = ax.scatter(
            sv[:, j], y_pos,
            c=col_norm, cmap="coolwarm",
            s=8, alpha=0.7, edgecolor="none",
        )
    ax.axvline(0, color="0.6", lw=0.5, ls="--")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(list(reversed(names)), fontsize=8)
    ax.set_xlabel("SHAP value (positive-class contribution)")
    ax.set_title(f"Beeswarm — top {len(names)} features (colour = feature value)")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Feature value (per-feature scaled)")
    cbar.set_ticks([])
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("  Wrote %s", out_path.name)
    return out_path


def plot_dependence_top5(pooled: dict, out_path: Path) -> Path:
    """1×5 panel — SHAP value vs. feature value for the top 5 features."""
    names = pooled["feature_names"][:5]
    sv = pooled["shap_values"][:, :len(names)]
    xs = pooled["X"][:, :len(names)]
    y = pooled["y"]
    if not len(names):
        log.warning("  No features available for dependence plot")
        return out_path
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.5), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, name, j in zip(axes, names, range(n)):
        # Class colouring keeps the plots interpretable for binary AMR.
        for label, colour in [(1, "#c0392b"), (0, "#2980b9")]:
            mask = y == label
            ax.scatter(xs[mask, j], sv[mask, j], c=colour, s=8, alpha=0.6, label=f"y={label}")
        ax.axhline(0, color="0.6", lw=0.5, ls="--")
        ax.set_title(name, fontsize=8)
        ax.set_xlabel("Feature value")
    axes[0].set_ylabel("SHAP value")
    axes[0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("  Wrote %s", out_path.name)
    return out_path


def render_all(results: Sequence[SHAPResult], out_dir: Path, top_n: int = 20) -> dict:
    """Pool and render all standard plots.  Returns the paths produced."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pooled = _pool_results(results)
    out = {
        "bar": plot_bar(pooled, out_dir / "shap_summary_bar.png", top_n=top_n),
        "beeswarm": plot_beeswarm(pooled, out_dir / "shap_summary_beeswarm.png", top_n=top_n),
        "dependence": plot_dependence_top5(pooled, out_dir / "shap_dependence_top5.png"),
    }
    return out
