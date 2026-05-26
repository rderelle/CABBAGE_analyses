#!/usr/bin/env python3
"""
One-shot driver that produces the entire ``results/figures/v3/`` figure
tree. This is the main entry point for the visualization suite — if you
want every figure that the benchmark currently knows how to produce,
this is the only script you need to run.

What it builds (relative to ``--out-root``):

    data/                                # patched master log + provenance
    by_species/<species>/<metric>/       # species-level summaries
                                         #   * boxplots, bar charts, model
                                         #     comparison, antibiotic grid
                                         #     in facet-by-rep layout,
                                         #     coverage report, grand heatmap
    by_antibiotic/<species>/<drug>/      # detailed per-drug panel of
                                         # metrics (drilled-down view)
    ast_strat/                           # AST-method stratification:
                                         # accuracy by broth / agar /
                                         # Etest / disk per benchmark
                                         # cell, with χ² significance.

Both ``f1_macro`` (primary) and ``f1`` (supplementary, F1 on the
resistant class) variants of every figure are produced.

Prerequisites:

    1. A master log built by ``recompute_metrics.py`` (e.g.
       ``results/master_log_v3.tsv``).
    2. The per-fold predictions tree under
       ``results/benchmark_results/<sp>/<ab>/<rep>/<model>/<cv>/<run_id>/predictions.csv``.
       The driver auto-detects this as ``<master-log dir>/benchmark_results``
       and exposes it to the plotting scripts via the
       ``CABBAGE_PREDICTIONS_ROOT`` environment variable so figure titles
       can use isolate-level sample-size labels.
    3. (Only for AST stratification) ``master_file_v*.tsv.gz`` at the
       workspace root, supplying the original AST method per isolate.
       Any version with the columns ``#biosample, taxo, antibiotic,
       AST_method`` works; defaults to ``master_file_v4.tsv.gz``.

Usage:

    python scripts/benchmark/visualisation/build_v3_figures.py \\
        --master-log scripts/benchmark/visualisation/results/master_log_v3.tsv \\
        --out-root   scripts/benchmark/visualisation/results/figures/v3

Run from the workspace root so that the AST-stratification step can
find ``master_file_v*.tsv.gz`` with its default path. Add ``--skip-ast``
if the master file is missing or AST results are not wanted.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Iterable, List


HERE = pathlib.Path(__file__).resolve().parent
PYTHON = sys.executable


def run(cmd: List[str], *, cwd: pathlib.Path | None = None,
        env: dict | None = None) -> None:
    """Run a subprocess, streaming output. Raises on non-zero exit."""
    print(">>", " ".join(str(c) for c in cmd))
    res = subprocess.run(cmd, cwd=cwd, env=env, check=False)
    if res.returncode != 0:
        raise SystemExit(f"  ! command failed: {' '.join(map(str, cmd))}")


def maybe_run(cmd: List[str], env: dict | None = None) -> None:
    """Run a subprocess, printing a warning on non-zero exit but continuing."""
    print(">>", " ".join(str(c) for c in cmd))
    res = subprocess.run(cmd, env=env, check=False)
    if res.returncode != 0:
        print(f"  ! command failed (continuing): "
              f"{' '.join(map(str, cmd))}")


def main():
    parser = argparse.ArgumentParser(description="Build the v3 figure tree")
    parser.add_argument("--master-log", required=True,
                        help="Path to master log (e.g. master_log_v3.tsv)")
    parser.add_argument("--out-root", required=True,
                        help="Root output directory (e.g. results/figures/v3)")
    parser.add_argument("--predictions-dir", default=None,
                        help="Root of the per-fold predictions tree. When "
                             "given, figure titles use the isolate-level "
                             "sample-size label (n = N (R = a, S = b)). "
                             "Defaults to <master-log dir>/benchmark_results.")
    parser.add_argument("--metrics", nargs="*",
                        default=["f1_macro", "f1"],
                        help="Metrics to render (each gets its own subtree)")
    parser.add_argument("--species", nargs="*", default=None,
                        help="Subset to specific species (default: all)")

    completeness = parser.add_mutually_exclusive_group()
    completeness.add_argument("--complete", dest="complete",
                              action="store_true", default=True,
                              help="(Default) Drop incomplete groups so every "
                                   "panel compares like-for-like. Methods that "
                                   "are species-specific (e.g. amrrules on "
                                   "N. gonorrhoeae) are NOT held against "
                                   "species where they are not run.")
    completeness.add_argument("--include-incomplete", dest="complete",
                              action="store_false",
                              help="Disable the species-aware completeness "
                                   "filter and include partial runs.")

    parser.add_argument("--skip-by-species", action="store_true",
                        help="Skip the by_species/ tree")
    parser.add_argument("--skip-by-antibiotic", action="store_true",
                        help="Skip the by_antibiotic/ tree")
    parser.add_argument("--skip-ast", action="store_true",
                        help="Skip the AST-method stratification step "
                             "(needs master_file_v*.tsv.gz).")
    parser.add_argument("--master-file",
                        default="master_file_v4.tsv.gz",
                        help="Cohort master file with the AST_method "
                             "column (used by the AST stratification "
                             "step). Workspace-relative. Any "
                             "master_file_v*.tsv.gz with the same schema "
                             "(#biosample, taxo, antibiotic, AST_method) "
                             "works.")
    args = parser.parse_args()

    master_log = pathlib.Path(args.master_log).resolve()
    if not master_log.exists():
        raise SystemExit(f"master log not found: {master_log}")

    if args.predictions_dir:
        predictions_root = pathlib.Path(args.predictions_dir).resolve()
    else:
        predictions_root = master_log.parent / "benchmark_results"
    if not predictions_root.exists():
        print(f"  ! predictions dir not found ({predictions_root}); "
              "titles will fall back to fold-based sample sizes.")
        predictions_root = None

    out_root = pathlib.Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    child_env = os.environ.copy()
    if predictions_root is not None:
        child_env["CABBAGE_PREDICTIONS_ROOT"] = str(predictions_root)
    elif "CABBAGE_PREDICTIONS_ROOT" in child_env:
        child_env.pop("CABBAGE_PREDICTIONS_ROOT")

    completeness_args: list[str] = (
        ["--complete-only"] if args.complete else ["--include-incomplete"]
    )

    data_dir = out_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(master_log, data_dir / master_log.name)
    (data_dir / "README.txt").write_text(
        "This directory holds the master log used to generate the v3 figures.\n"
        f"Source: {master_log}\n"
        f"Predictions root: {predictions_root}\n"
        f"Completeness filter: {'on' if args.complete else 'off'}\n"
        "Recompute via:\n"
        "  python scripts/benchmark/visualisation/recompute_metrics.py \\\n"
        "      --benchmark-results <predictions_root> \\\n"
        "      --master-log <rebuilt_master_log_2.tsv> \\\n"
        "      --out <master_log_v3.tsv>\n"
    )

    common_filter = []
    if args.species:
        common_filter += ["--species", *args.species]

    if not args.skip_by_species:
        species_list = _list_species(master_log, args.species)
        for sp in species_list:
            for metric in args.metrics:
                sp_dir = out_root / "by_species" / sp / metric
                run([
                    PYTHON, str(HERE / "plot_metrics.py"),
                    "--master-log", str(master_log),
                    "--out", str(sp_dir),
                    "--metric", metric,
                    "--species", sp,
                    *completeness_args,
                ], env=child_env)
                run([
                    PYTHON, str(HERE / "plot_comparison.py"),
                    "--master-log", str(master_log),
                    "--out", str(sp_dir),
                    "--metric", metric,
                    "--cv-layout", "facet_by_rep",
                    "--species", sp,
                    *completeness_args,
                ], env=child_env)

    if not args.skip_by_antibiotic:
        for sp, ab in _list_species_antibiotic(master_log, args.species):
            for metric in args.metrics:
                ab_dir = out_root / "by_antibiotic" / sp / ab / metric
                maybe_run([
                    PYTHON, str(HERE / "plot_metrics.py"),
                    "--master-log", str(master_log),
                    "--out", str(ab_dir),
                    "--metric", metric,
                    "--species", sp,
                    "--antibiotic", ab,
                    *completeness_args,
                ], env=child_env)

    if not args.skip_ast:
        master_file = pathlib.Path(args.master_file)
        if not master_file.exists():
            print(f"  ! AST master file not found ({master_file}); "
                  "skipping AST stratification.")
        elif predictions_root is None:
            print("  ! predictions dir is unknown; skipping AST stratification.")
        else:
            ast_dir = out_root / "ast_strat"
            ast_species = args.species or [
                "Neisseria_gonorrhoeae", "Staphylococcus_aureus",
            ]
            maybe_run([
                PYTHON, str(HERE / "ast_stratification" / "stratify_by_ast.py"),
                "--master-file", str(master_file),
                "--predictions-dir", str(predictions_root),
                "--out", str(ast_dir),
                "--species", *ast_species,
                "--per-rep",
            ], env=child_env)

    print()
    print("Done. Tree:")
    _print_tree(out_root, max_depth=3)


def _list_species(master_log, restrict):
    import pandas as pd
    df = pd.read_csv(master_log, sep="\t", usecols=["species"])
    sp = sorted(df["species"].dropna().unique())
    if restrict:
        sp = [s for s in sp if s in set(restrict)]
    return sp


def _list_species_antibiotic(master_log, restrict_species) -> Iterable[tuple]:
    import pandas as pd
    df = pd.read_csv(master_log, sep="\t", usecols=["species", "antibiotic"])
    pairs = sorted(df.dropna().drop_duplicates().itertuples(index=False, name=None))
    if restrict_species:
        sp_set = set(restrict_species)
        pairs = [p for p in pairs if p[0] in sp_set]
    return pairs


def _print_tree(root: pathlib.Path, max_depth: int = 3) -> None:
    root = root.resolve()
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        depth = len(rel.parts)
        if depth > max_depth:
            continue
        prefix = "  " * (depth - 1)
        marker = "/" if path.is_dir() else ""
        print(f"  {prefix}{rel.parts[-1]}{marker}")


if __name__ == "__main__":
    main()
