#!/usr/bin/env python3
"""
Shared helpers for loading + filtering ``master_log.tsv`` and for the
consistent styling (palettes, chance lines, sample-size labels) that
every plot script in this folder uses.

Used by ``plot_metrics.py``, ``plot_comparison.py``,
``recompute_metrics.py``, and the AST-stratification module under
``ast_stratification/``.

Key features:
  - ``load_and_filter()`` reads ``master_log.tsv`` and applies the
    optional filter flags below.
  - ``--run-ids``: explicitly include only specific run IDs
  - ``--exclude-runs``: exclude specific run IDs
  - ``--latest``: when the same (species, antibiotic, representation,
    model, cv_strategy) appears in multiple runs, keep only the most
    recent one (by timestamp). On by default in the driver.
  - ``--complete-only`` / ``--include-incomplete``: species-aware
    completeness filter so we don't drop e.g. amrrules just because it
    isn't run on every species.
  - ``--species`` / ``--antibiotic`` / ``--model`` / ``--representation``
    / ``--cv-strategy``: per-axis subset filters.
  - Shared palettes (``CV_STRATEGY_PALETTE``, ``REP_PALETTE``),
    ``cv_label()`` for the "lineage_aware -> strain-aware" rename, and
    ``draw_chance_line()`` for the dashed 0.5 reference.
"""

from __future__ import annotations

import argparse
import pathlib
from typing import List, Optional

import pandas as pd

METRIC_COLS = [
    "accuracy", "precision", "recall", "f1", "f1_macro",
    "auroc", "auprc", "mcc", "specificity",
]

# Metrics whose natural range is [-1, 1] (everything else is [0, 1])
SIGNED_METRICS = {"mcc"}

COMBO_COLS = ["species", "antibiotic", "representation", "model", "cv_strategy"]

# Use the same colour for the same CV strategy everywhere in the manuscript.
# Picked for high contrast on screen and greyscale: random reads as a cool
# teal, strain-aware (a.k.a. lineage_aware) as a warm coral. Both come from
# the Wes Anderson "Zissou1" / "FantasticFox1" mix.
CV_STRATEGY_PALETTE = {
    "random":        "#3B9AB2",  # Zissou1 ocean blue
    "lineage_aware": "#E55934",  # warm coral
}

CV_STRATEGY_HATCH = {
    "random":        "",
    "lineage_aware": "",
}

# Display label -> the column value uses ``lineage_aware`` for back-compat,
# but every figure should read "strain-aware" to match the rest of the
# manuscript and the AMR community wording.
CV_STRATEGY_LABEL = {
    "random":        "random",
    "lineage_aware": "strain-aware",
}


def cv_label(cv_strategy: str) -> str:
    """Display label for a CV strategy (e.g. ``lineage_aware`` -> 'strain-aware')."""
    return CV_STRATEGY_LABEL.get(cv_strategy, cv_strategy)


def darken(color, factor: float = 0.55) -> str:
    """
    Return a darker hex form of ``color`` (RGB scaled by ``factor``).
    Used for median/whisker accents so they read as "the same colour but
    a step darker", in the same vein as ggplot2 defaults.
    """
    import matplotlib.colors as mcolors
    rgb = mcolors.to_rgb(color)
    return mcolors.to_hex(tuple(max(0.0, min(1.0, c * factor)) for c in rgb))

# Wes-Anderson-inspired palette for the four genomic representations. Picked
# from "Zissou1" + a "Cavalcanti1" tone so the four reps stay easily
# distinguishable on screen and after greyscale conversion. Used everywhere
# representation appears as a categorical hue.
REP_PALETTE = {
    "variants": "#3B9AB2",   # ocean blue   (Zissou1)
    "unitigs":  "#E1AF00",   # mustard      (Zissou1)
    "gene_pa":  "#02401B",   # forest green (Cavalcanti1)
    "gene_cn":  "#F21A00",   # warm red     (Zissou1)
}

# Fallback list for representations not in REP_PALETTE.
_REP_FALLBACK = ["#9986A5", "#79402E", "#CCBA72", "#0F0D0E", "#D9D0D3"]


def rep_color(rep: str, fallback_idx: int = 0) -> str:
    """Stable colour for a genomic representation."""
    if rep in REP_PALETTE:
        return REP_PALETTE[rep]
    return _REP_FALLBACK[fallback_idx % len(_REP_FALLBACK)]


def rep_palette(reps: list[str]) -> dict[str, str]:
    """Return a dict mapping each rep to its stable colour."""
    out: dict[str, str] = {}
    fb = 0
    for r in reps:
        if r in REP_PALETTE:
            out[r] = REP_PALETTE[r]
        else:
            out[r] = _REP_FALLBACK[fb % len(_REP_FALLBACK)]
            fb += 1
    return out


def metric_ylim(metric: str, pad: float = 0.02) -> tuple[float, float]:
    """Sensible y-axis limits per metric, with a tiny padding."""
    if metric in SIGNED_METRICS:
        return (-1.0 - pad, 1.0 + pad)
    return (0.0 - pad, 1.0 + pad)


def chance_line(metric: str) -> Optional[float]:
    """
    Reference y-value for a chance/baseline line: 0.5 for the bounded
    metrics, 0 for MCC, ``None`` for metrics where a single horizontal
    line is misleading.
    """
    if metric in SIGNED_METRICS:
        return 0.0
    if metric in {"accuracy", "precision", "recall", "f1", "f1_macro",
                  "auroc", "auprc", "specificity"}:
        return 0.5
    return None


def draw_chance_line(ax, metric: str) -> None:
    """Draw a faint dashed reference line on ``ax`` if one is appropriate."""
    y = chance_line(metric)
    if y is None:
        return
    ax.axhline(y, color="0.45", linestyle="--", linewidth=0.8,
               alpha=0.7, zorder=1)


def dataset_facts(df: "pd.DataFrame") -> str:
    """
    Compact "N antibiotics · N methods · ..." summary for figure suptitles
    that span multiple antibiotics. Crucially this does NOT sum isolate
    counts across antibiotics — that aggregate is meaningless because the
    same isolate is reused across drugs. Per-panel sample sizes (via
    :func:`dataset_size_label` with ``concise=True``) remain accurate.
    """
    bits = []
    if "species" in df.columns:
        n_sp = df["species"].nunique()
        if n_sp > 1:
            bits.append(f"{n_sp} species")
    if "antibiotic" in df.columns:
        bits.append(f"{df['antibiotic'].nunique()} antibiotics")
    if "model" in df.columns:
        bits.append(f"{df['model'].nunique()} methods")
    if "representation" in df.columns:
        bits.append(f"{df['representation'].nunique()} representations")
    if "cv_strategy" in df.columns and df["cv_strategy"].nunique() == 2:
        bits.append("random + strain-aware")
    return "  ·  ".join(bits)


def cv_color(cv_strategy: str) -> str:
    """Stable colour for a CV strategy, falling back to grey if unknown."""
    return CV_STRATEGY_PALETTE.get(cv_strategy, "#888888")


def available_metrics(df: "pd.DataFrame",
                      candidates: Optional[List[str]] = None) -> List[str]:
    """
    Return the subset of metric columns that have at least one non-NaN value
    in the dataframe. This stops plots from drawing empty panels for metrics
    that are missing in a given filter (e.g. f1_macro before recompute).
    """
    candidates = candidates or METRIC_COLS
    out = []
    for c in candidates:
        if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any():
            out.append(c)
    return out


_DEFAULT_PREDICTIONS_ROOT: Optional[pathlib.Path] = None


def set_default_predictions_root(p: Optional[pathlib.Path]) -> None:
    """
    Set a process-wide predictions root so :func:`dataset_size_label` can
    upgrade titles to the isolate-based form without every caller threading
    the path through. Called once by the driver script.
    """
    global _DEFAULT_PREDICTIONS_ROOT
    _DEFAULT_PREDICTIONS_ROOT = pathlib.Path(p) if p else None


def _pick_up_predictions_root_env() -> None:
    """Initialise the default predictions root from the environment if set."""
    import os
    env = os.environ.get("CABBAGE_PREDICTIONS_ROOT", "").strip()
    if env:
        set_default_predictions_root(pathlib.Path(env))


_pick_up_predictions_root_env()


def dataset_size_label(df: "pd.DataFrame",
                       scope: str = "auto",
                       predictions_root: Optional[pathlib.Path] = None,
                       concise: bool = False) -> str:
    """
    A short human-readable label describing the size of the (already-filtered)
    dataframe, suitable for figure titles.

    When a predictions root is known (either passed here or set globally via
    :func:`set_default_predictions_root`), this returns the *isolate*-based
    summary with the resistant/susceptible class breakdown:

        "n = 1206 isolates (R = 728, S = 478)  |  azithromycin"

    Otherwise it falls back to the older fold-based summary:

        "n = 280 folds  |  4 antibiotics  |  random + strain-aware"
    """
    root = predictions_root or _DEFAULT_PREDICTIONS_ROOT
    if root is not None:
        try:
            label = dataset_size_label_isolates(df, root, concise=concise)
            if label:
                return label
        except Exception:
            pass

    return _folds_label(df)


def _folds_label(df: "pd.DataFrame") -> str:
    """Fallback fold-based summary used when no predictions root is known."""
    n = len(df)
    parts = [f"n = {n} folds"]
    if "antibiotic" in df.columns:
        n_ab = df["antibiotic"].nunique()
        if n_ab > 1:
            parts.append(f"{n_ab} antibiotics")
    if "species" in df.columns:
        n_sp = df["species"].nunique()
        if n_sp > 1:
            parts.append(f"{n_sp} species")
    if "model" in df.columns and df["model"].nunique() > 1:
        parts.append(f"{df['model'].nunique()} models")
    if "representation" in df.columns and df["representation"].nunique() > 1:
        parts.append(f"{df['representation'].nunique()} reps")
    if "cv_strategy" in df.columns and df["cv_strategy"].nunique() > 1:
        parts.append("random + strain-aware")
    elif "cv_strategy" in df.columns and df["cv_strategy"].nunique() == 1:
        parts.append(cv_label(str(df["cv_strategy"].iloc[0])))
    return "  |  ".join(parts)


def per_combo_test_size(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    For each (species, antibiotic) combo, sum the test fold sizes to give a
    sample-size headline ("test set was N isolates"). Returns a small df.
    """
    cols = ["species", "antibiotic"]
    if not all(c in df.columns for c in cols) or "n_test" not in df.columns:
        return pd.DataFrame()
    n_test = pd.to_numeric(df["n_test"], errors="coerce")
    sub = df.assign(_n=n_test).dropna(subset=["_n"]).copy()
    if sub.empty:
        return pd.DataFrame()
    # Sum test sizes within one fold = total dataset size, so we average
    # across (model, rep) which all use the same fold layout.
    grp = (
        sub.groupby(cols + ["model", "representation", "cv_strategy"])
        ["_n"].sum()
        .groupby(cols).mean()
        .round()
        .astype(int)
        .reset_index(name="n_isolates")
    )
    return grp


_SAMPLE_SIZE_CACHE: dict[tuple[str, str], tuple[int, int, int]] = {}


def sample_size_table(
    df: "pd.DataFrame",
    predictions_root: Optional[pathlib.Path] = None,
) -> "pd.DataFrame":
    """
    For each (species, antibiotic) in ``df``, return the total isolate count
    plus the resistant/susceptible breakdown.

    Strategy:
      * For each (sp, ab), walk down to one ``predictions.csv`` (any model /
        rep / cv) and concatenate folds (the union over folds = the full
        dataset, since folds partition isolates). Count y_true == 1 vs 0.
      * Falls back to summing ``n_test`` if no predictions file is reachable.

    The resulting DataFrame has columns: species, antibiotic, n_total, n_R,
    n_S. Results are cached in-process so repeated calls are cheap.
    """
    cols = ["species", "antibiotic"]
    if not all(c in df.columns for c in cols):
        return pd.DataFrame(columns=cols + ["n_total", "n_R", "n_S"])

    rows = []
    for (sp, ab), grp in df.groupby(cols):
        key = (str(sp), str(ab))
        if key in _SAMPLE_SIZE_CACHE:
            n_t, n_r, n_s = _SAMPLE_SIZE_CACHE[key]
            rows.append({"species": sp, "antibiotic": ab,
                         "n_total": n_t, "n_R": n_r, "n_S": n_s})
            continue

        n_total: Optional[int] = None
        n_R: Optional[int] = None
        n_S: Optional[int] = None

        if predictions_root is not None:
            for _, row in grp.iterrows():
                rep = row.get("representation")
                model = row.get("model")
                cv = row.get("cv_strategy")
                run_id = row.get("run_id")
                if any(pd.isna(x) for x in (rep, model, cv, run_id)):
                    continue
                pred_path = (
                    pathlib.Path(predictions_root)
                    / sp / ab / str(rep) / str(model) / str(cv) / str(run_id)
                    / "predictions.csv"
                )
                if pred_path.exists():
                    try:
                        pred = pd.read_csv(pred_path, usecols=["y_true"])
                    except Exception:
                        continue
                    y = pd.to_numeric(pred["y_true"], errors="coerce").dropna()
                    if not len(y):
                        continue
                    n_total = int(len(y))
                    n_R = int((y == 1).sum())
                    n_S = int((y == 0).sum())
                    break

        if n_total is None and "n_test" in grp.columns:
            keys = ["model", "representation", "cv_strategy", "run_id"]
            keys = [k for k in keys if k in grp.columns]
            if keys:
                n_test = pd.to_numeric(grp["n_test"], errors="coerce")
                per_run = (
                    grp.assign(_n=n_test)
                    .dropna(subset=["_n"])
                    .groupby(keys)["_n"].sum()
                )
                if len(per_run):
                    n_total = int(round(per_run.mean()))

        if n_total is None:
            continue

        _SAMPLE_SIZE_CACHE[key] = (n_total,
                                   n_R if n_R is not None else -1,
                                   n_S if n_S is not None else -1)
        rows.append({"species": sp, "antibiotic": ab,
                     "n_total": n_total,
                     "n_R": n_R if n_R is not None else None,
                     "n_S": n_S if n_S is not None else None})

    return pd.DataFrame(rows)


def format_sample_size(n_total: Optional[int],
                       n_R: Optional[int] = None,
                       n_S: Optional[int] = None) -> str:
    """Format a sample-size string like ``n = 1200 (R = 800, S = 400)``."""
    if n_total is None:
        return ""
    if n_R is not None and n_S is not None and (n_R >= 0) and (n_S >= 0):
        return f"n = {n_total} (R = {n_R}, S = {n_S})"
    return f"n = {n_total}"


def dataset_size_label_isolates(
    df: "pd.DataFrame",
    predictions_root: Optional[pathlib.Path] = None,
    concise: bool = False,
) -> str:
    """
    Like :func:`dataset_size_label` but expressed in *isolates* (after
    summing one fold of test sizes per combo) rather than folds. Adds an
    R/S class breakdown when reachable via predictions.csv.

    Examples:
        "n = 1206 isolates (R = 728, S = 478)  |  azithromycin"
        "n = 8412 isolates  |  4 species  |  35 antibiotics"
    """
    sizes = sample_size_table(df, predictions_root=predictions_root)
    if sizes.empty:
        return _folds_label(df)

    n_total = int(sizes["n_total"].sum())
    parts = []

    n_sp = df["species"].nunique() if "species" in df.columns else 0
    n_ab = df["antibiotic"].nunique() if "antibiotic" in df.columns else 0
    is_single_combo = (n_sp <= 1 and n_ab <= 1)
    unit = "isolates" if is_single_combo else "isolate-tests"

    have_classes = (
        "n_R" in sizes.columns
        and "n_S" in sizes.columns
        and sizes["n_R"].notna().all()
        and sizes["n_S"].notna().all()
    )
    if have_classes:
        n_R = int(sizes["n_R"].sum())
        n_S = int(sizes["n_S"].sum())
        parts.append(f"n = {n_total} {unit} (R = {n_R}, S = {n_S})")
    else:
        parts.append(f"n = {n_total} {unit}")

    if not concise:
        if n_sp > 1:
            parts.append(f"{n_sp} species")
        if n_ab > 1:
            parts.append(f"{n_ab} antibiotics")
        if "cv_strategy" in df.columns and df["cv_strategy"].nunique() == 2:
            parts.append("random + strain-aware")
        elif "cv_strategy" in df.columns and df["cv_strategy"].nunique() == 1:
            parts.append(cv_label(str(df["cv_strategy"].iloc[0])))

    return "  |  ".join(parts)


def journal_style() -> None:
    """Apply a consistent journal-quality matplotlib style."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.fontsize": 9,
        "legend.frameon": False,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })


def add_filter_args(parser: argparse.ArgumentParser) -> None:
    """Add the standard filtering CLI arguments to any argparse parser."""
    g = parser.add_argument_group("Filtering options")
    g.add_argument(
        "--run-ids", nargs="*", default=None,
        help="Include ONLY these run IDs (space-separated). "
             "Use 'python list_runs.py' to see available IDs.",
    )
    g.add_argument(
        "--exclude-runs", nargs="*", default=None,
        help="Exclude these run IDs (space-separated).",
    )
    g.add_argument(
        "--latest", action="store_true",
        help="When the same (species, drug, rep, model, cv) combo appears "
             "in multiple runs, keep only the latest run.",
    )
    g.add_argument("--species", nargs="*", default=None,
                   help="Filter to these species")
    g.add_argument("--antibiotic", nargs="*", default=None,
                   help="Filter to these antibiotics")
    g.add_argument("--model", nargs="*", default=None,
                   help="Filter to these models")
    g.add_argument("--representation", nargs="*", default=None,
                   help="Filter to these representations")
    g.add_argument("--cv-strategy", default=None,
                   help="Filter to this CV strategy")
    completeness = g.add_mutually_exclusive_group()
    completeness.add_argument(
        "--complete-only", dest="complete_only", action="store_true",
        default=True,
        help="(Default) Keep only (species, antibiotic, representation) "
             "groups that have data for ALL methods that exist for that "
             "species. Methods that are species-specific (e.g. amrrules on "
             "N. gonorrhoeae) are not held against species where they do "
             "not run. This is the right choice for head-to-head plots.",
    )
    completeness.add_argument(
        "--include-incomplete", dest="complete_only", action="store_false",
        help="Disable the species-aware completeness filter and include "
             "groups even if some methods are missing. Useful for "
             "exploratory or work-in-progress views.",
    )
    g.add_argument(
        "--min-folds", type=int, default=0,
        help="Drop (species, antibiotic, representation, model, cv_strategy) "
             "combos with fewer than this many folds. 0 = keep all.",
    )


def load_and_filter(
    master_log: pathlib.Path,
    run_ids: Optional[List[str]] = None,
    exclude_runs: Optional[List[str]] = None,
    latest: bool = False,
    species: Optional[List[str]] = None,
    antibiotic: Optional[List[str]] = None,
    model: Optional[List[str]] = None,
    representation: Optional[List[str]] = None,
    cv_strategy: Optional[str] = None,
    complete_only: bool = True,
    min_folds: int = 0,
) -> pd.DataFrame:
    """Load master_log.tsv with optional filters applied."""
    df = pd.read_csv(master_log, sep="\t")
    n_raw = len(df)

    for c in METRIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if run_ids:
        df = df[df["run_id"].isin(run_ids)]
    if exclude_runs:
        df = df[~df["run_id"].isin(exclude_runs)]
    if species:
        df = df[df["species"].isin(species)]
    if antibiotic:
        df = df[df["antibiotic"].isin(antibiotic)]
    if model:
        df = df[df["model"].isin(model)]
    if representation:
        df = df[df["representation"].isin(representation)]
    if cv_strategy:
        df = df[df["cv_strategy"] == cv_strategy]

    if latest:
        df = _keep_latest_runs(df)

    if min_folds > 0:
        df = _drop_thin_combos(df, min_folds)

    if complete_only:
        df = _keep_complete_groups(df)

    n_filtered = len(df)
    if n_filtered < n_raw:
        print(f"  Filtered: {n_raw} -> {n_filtered} rows "
              f"({n_raw - n_filtered} excluded)")

    return df


def _drop_thin_combos(df: pd.DataFrame, min_folds: int) -> pd.DataFrame:
    """Drop (species, antibiotic, rep, model, cv) combos with too few folds."""
    keys = [c for c in COMBO_COLS if c in df.columns]
    counts = df.groupby(keys).size().reset_index(name="_n")
    keep = counts[counts["_n"] >= min_folds][keys]
    return df.merge(keep, on=keys, how="inner")


def _keep_complete_groups(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop (species, antibiotic, representation) groups that don't have data
    for *all* (model, cv_strategy) combos that have ANY data for that
    species. The "expected set" is computed *per species* so a method that
    is genuinely not applicable to a species (e.g. ``amrrules`` only runs
    on N. gonorrhoeae) does not cause every other species to be flagged
    incomplete.

    This is the answer to the "missing methods for unitigs" question: it
    keeps a strict, fully-balanced subset for figures that need to show
    head-to-head comparisons without empty cells, while accepting that
    some methods are species-specific.
    """
    needed = ["species", "antibiotic", "representation", "model", "cv_strategy"]
    if not all(c in df.columns for c in needed):
        return df

    keep_dfs = []
    for sp, sp_df in df.groupby("species"):
        sp_expected = set(zip(sp_df["model"], sp_df["cv_strategy"]))
        for (ab, rep), grp in sp_df.groupby(["antibiotic", "representation"]):
            present = set(zip(grp["model"], grp["cv_strategy"]))
            if sp_expected.issubset(present):
                keep_dfs.append(grp)

    if not keep_dfs:
        return df.iloc[0:0]
    return pd.concat(keep_dfs, ignore_index=True)


def coverage_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a per (species, antibiotic, representation) coverage summary
    showing how many (model, cv_strategy) combos are present out of all
    combos seen anywhere in the log.
    """
    needed = ["species", "antibiotic", "representation", "model", "cv_strategy"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    expected = set(zip(df["model"], df["cv_strategy"]))
    n_expected = len(expected)
    rows = []
    grp_cols = ["species", "antibiotic", "representation"]
    for key, sub in df.groupby(grp_cols):
        present = set(zip(sub["model"], sub["cv_strategy"]))
        missing = expected - present
        rows.append({
            "species": key[0],
            "antibiotic": key[1],
            "representation": key[2],
            "n_present": len(present),
            "n_expected": n_expected,
            "complete": len(missing) == 0,
            "missing": "; ".join(sorted(f"{m}/{c}" for m, c in missing)),
        })
    return pd.DataFrame(rows).sort_values(grp_cols).reset_index(drop=True)


def _keep_latest_runs(df: pd.DataFrame) -> pd.DataFrame:
    """For each unique combo, keep only rows from the latest run_id."""
    available_combo = [c for c in COMBO_COLS if c in df.columns]
    if not available_combo or "run_id" not in df.columns:
        return df

    latest_run = (
        df.groupby(available_combo)["run_id"]
        .max()
        .reset_index()
        .rename(columns={"run_id": "_latest_run"})
    )

    merged = df.merge(latest_run, on=available_combo, how="left")
    result = merged[merged["run_id"] == merged["_latest_run"]].drop(
        columns=["_latest_run"]
    )
    return result


def load_from_args(args: argparse.Namespace) -> pd.DataFrame:
    """Convenience: extract filter params from parsed args and load."""
    return load_and_filter(
        master_log=pathlib.Path(args.master_log),
        run_ids=getattr(args, "run_ids", None),
        exclude_runs=getattr(args, "exclude_runs", None),
        latest=getattr(args, "latest", False),
        species=getattr(args, "species", None),
        antibiotic=getattr(args, "antibiotic", None),
        model=getattr(args, "model", None),
        representation=getattr(args, "representation", None),
        cv_strategy=getattr(args, "cv_strategy", None),
        complete_only=getattr(args, "complete_only", True),
        min_folds=getattr(args, "min_folds", 0),
    )
