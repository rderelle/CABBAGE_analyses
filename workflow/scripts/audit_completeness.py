#!/usr/bin/env python3
"""Fold- and CV-level completeness audit for the benchmark results tree.

Why this exists
---------------
``claim_existing_results.py`` (and the ``.done`` sentinels it writes) judge a
``(species, drug)`` pair as complete at the **(representation, model)** level:
one ``predictions.csv`` anywhere under a ``(rep, model)`` leaf is enough. That
collapses across *both* CV strategy (``random`` + ``lineage_aware``) *and*
folds, so a pair can be flagged "done" while it is actually missing an entire
CV strategy or some folds within a cell. This tool checks the finer grain:

    <results_dir>/<species>/<drug>/<rep>/<model>/<cv>/<run_id>/predictions.csv

For every cell ``(rep, model, cv)`` it counts how many distinct folds are
present (taking the best run_id if a cell was resumed under several), and
compares against the pair's **generated config YAML** — the exact spec that
``run_experiment.py`` consumed (representations, ``cv.strategies``,
``cv.n_folds``, models). The config is the ground truth for "what should have
run", so the audit needs no preset re-derivation.

It then cross-references the ``.done`` sentinels and flags:

  * OVER-CLAIMED — a sentinel exists but the pair is not fold/CV complete
    (Snakemake will SKIP it, so the gap never gets filled — needs attention).
  * READY        — fold/CV complete but no sentinel yet (safe to claim).
  * PARTIAL      — genuinely unfinished, no sentinel (resume will target it).
  * COMPLETE     — fold/CV complete and already sentinelled.
  * EMPTY        — nothing on disk.

Usage
-----
    cd CABBAGE_analyses/workflow
    python scripts/audit_completeness.py                     # summary + per-pair status
    python scripts/audit_completeness.py --show-missing      # list the missing cells
    python scripts/audit_completeness.py --species Escherichia_coli
    python scripts/audit_completeness.py --only over-claimed
    python scripts/audit_completeness.py --tsv /tmp/audit.tsv  # machine-readable per-cell dump

This tool is READ-ONLY. It never writes or deletes sentinels or results.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from collections import defaultdict
from typing import Optional

import yaml

HERE = pathlib.Path(__file__).resolve().parent
WORKFLOW_DIR = HERE.parent
CONFIG_DIR = WORKFLOW_DIR / "config"


def _load_yaml(path: pathlib.Path) -> dict:
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


# ---------------------------------------------------------------------------
# Expected cells, straight from a generated config YAML (what actually ran).
# ---------------------------------------------------------------------------
def expected_cells_from_config(cfg: dict) -> tuple[str, str, int, list[tuple[str, str, str]]]:
    """Return (species, drug, n_folds, [(rep, model, cv), ...]) for one config."""
    exp = cfg["experiment"]
    species = exp["species"]
    drug = exp["antibiotic"]
    reps = [r["name"] for r in cfg["data"]["representations"]]
    cv = cfg.get("cv", {})
    n_folds = int(cv.get("n_folds", 5))
    strategies = list(cv.get("strategies", ["random"]))
    models = [m["name"] for m in cfg["models"]]
    cells = [
        (rep, model, strat)
        for rep in reps
        for model in models
        for strat in strategies
    ]
    return species, drug, n_folds, cells


# ---------------------------------------------------------------------------
# Disk truth: how many distinct folds exist for one (rep, model, cv) cell.
#
# A cell may hold several run_id dirs (an original run + one or more resumes).
# ``run_experiment --resume`` reuses a run_id and tops up its folds, so the
# authoritative "is this cell done" is: does the *best* run_id contain all
# n_folds folds. We therefore report the max distinct-fold count over run_ids.
# ---------------------------------------------------------------------------
def folds_present_for_cell(cell_dir: pathlib.Path) -> int:
    if not cell_dir.is_dir():
        return 0
    best = 0
    for run_dir in cell_dir.iterdir():
        preds = run_dir / "predictions.csv"
        if not preds.is_file():
            continue
        folds: set[str] = set()
        try:
            with open(preds, newline="") as fh:
                reader = csv.reader(fh)
                header = next(reader, None)
                if not header:
                    continue
                try:
                    fcol = header.index("fold")
                except ValueError:
                    continue
                for row in reader:
                    if len(row) > fcol:
                        folds.add(row[fcol])
        except OSError:
            continue
        best = max(best, len(folds))
    return best


# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--preset", help="Preset name (defaults to config.yaml's `preset`).")
    ap.add_argument("--configs-dir", help="Override generated-config dir (absolute).")
    ap.add_argument("--results-dir", help="Override results dir (absolute).")
    ap.add_argument(
        "--species", action="append", default=None,
        help="Restrict to one species (repeatable).",
    )
    ap.add_argument(
        "--show-missing", action="store_true",
        help="For incomplete pairs, list each incomplete (rep, model, cv) cell.",
    )
    ap.add_argument(
        "--only",
        choices=("complete", "ready", "partial", "over-claimed", "empty"),
        help="Only print pairs with this status.",
    )
    ap.add_argument(
        "--tsv", help="Also write a machine-readable per-cell TSV to this path.",
    )
    args = ap.parse_args(argv)

    main_cfg = _load_yaml(CONFIG_DIR / "config.yaml")
    preset_name = args.preset or main_cfg["preset"]
    data_root = pathlib.Path(main_cfg["data_root"]).resolve()

    presets = _load_yaml(CONFIG_DIR / "presets.yaml").get("presets", {})
    if preset_name not in presets:
        sys.exit(f"ERROR: preset '{preset_name}' not in presets.yaml")
    preset = presets[preset_name]

    results_dir = (
        pathlib.Path(args.results_dir).resolve()
        if args.results_dir
        else (data_root / preset["results_dir"]).resolve()
    )
    configs_dir = (
        pathlib.Path(args.configs_dir).resolve()
        if args.configs_dir
        else (data_root / preset["configs_dir"]).resolve()
    )
    sentinel_root = results_dir / ".snakemake" / "sentinels"

    if not configs_dir.is_dir():
        sys.exit(f"ERROR: configs dir not found: {configs_dir}")

    config_files = sorted(configs_dir.glob("*/*.yaml"))
    if not config_files:
        sys.exit(f"ERROR: no config YAMLs under {configs_dir}")

    print(f"Preset        : {preset_name}")
    print(f"Configs dir   : {configs_dir}")
    print(f"Results dir   : {results_dir}")
    print(f"Sentinel root : {sentinel_root}")
    print(f"Config pairs  : {len(config_files)}")
    print()

    tsv_rows: list[tuple] = []
    status_counts: dict[str, int] = defaultdict(int)
    overclaimed: list[str] = []
    ready: list[str] = []
    lines: list[str] = []

    for cf in config_files:
        cfg = _load_yaml(cf)
        species, drug, n_folds, cells = expected_cells_from_config(cfg)
        if args.species and species not in args.species:
            continue

        pair_dir = results_dir / species / drug
        sentinel = sentinel_root / species / f"{drug}.done"
        has_sentinel = sentinel.is_file()

        complete_cells = 0
        incomplete: list[tuple[str, str, str, int]] = []
        any_present = False
        for rep, model, cv in cells:
            got = folds_present_for_cell(pair_dir / rep / model / cv)
            if got > 0:
                any_present = True
            if got >= n_folds:
                complete_cells += 1
            else:
                incomplete.append((rep, model, cv, got))
            tsv_rows.append((species, drug, rep, model, cv, got, n_folds))

        total = len(cells)
        fold_complete = complete_cells == total

        if not any_present:
            status = "EMPTY"
        elif fold_complete and has_sentinel:
            status = "COMPLETE"
        elif fold_complete and not has_sentinel:
            status = "READY"          # safe to claim
            ready.append(f"{species}/{drug}")
        elif has_sentinel:            # sentinel but NOT fold-complete
            status = "OVER-CLAIMED"
            overclaimed.append(f"{species}/{drug}")
        else:
            status = "PARTIAL"

        status_counts[status] += 1

        only_map = {
            "complete": "COMPLETE", "ready": "READY", "partial": "PARTIAL",
            "over-claimed": "OVER-CLAIMED", "empty": "EMPTY",
        }
        if args.only and status != only_map[args.only]:
            continue

        sent = "sentinel" if has_sentinel else "no-sentinel"
        lines.append(
            f"  {status:13s} {species:28s} {drug:32s} "
            f"{complete_cells}/{total} cells  [{sent}]"
        )
        if args.show_missing and incomplete:
            for rep, model, cv, got in incomplete:
                lines.append(
                    f"        missing: {rep:9s} {model:16s} {cv:13s} "
                    f"{got}/{n_folds} folds"
                )

    print("\n".join(lines))
    print()
    print("  ── SUMMARY ──")
    for st in ("COMPLETE", "READY", "OVER-CLAIMED", "PARTIAL", "EMPTY"):
        print(f"  {st:13s}: {status_counts.get(st, 0)}")
    print()
    if overclaimed:
        print(f"  ⚠ OVER-CLAIMED ({len(overclaimed)}) — sentinel present but folds/CV "
              "incomplete; Snakemake will SKIP these so the gap persists.")
        print("    Delete the sentinel to let --resume finish them, e.g.:")
        for p in overclaimed:
            sp, dr = p.split("/", 1)
            print(f"      rm {sentinel_root / sp / (dr + '.done')}")
        print()
    if ready:
        print(f"  ✓ READY ({len(ready)}) — fold/CV complete, no sentinel yet; "
              "claim_existing_results.py will pick these up safely.")
        print()

    if args.tsv:
        with open(args.tsv, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["species", "drug", "rep", "model", "cv",
                        "folds_present", "folds_expected"])
            w.writerows(tsv_rows)
        print(f"  Per-cell TSV written: {args.tsv}  ({len(tsv_rows)} cells)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
