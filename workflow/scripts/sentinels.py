"""Shared sentinel logic for the CABBAGE Snakemake workflow.

A benchmark sentinel is the workflow's record that a particular
``(preset, species, antibiotic)`` triple has been fully evaluated.

Completeness granularity
------------------------
Historically a pair was judged "done" at the coarse **(representation,
model)** level: one ``master_log.tsv`` row (or one ``predictions.csv``
anywhere) for a ``(rep, model)`` was enough. That collapses across *both*
CV strategy (``random`` + ``lineage_aware``) *and* folds, so a pair could
be sentinelled — and therefore skipped forever by Snakemake — while it was
actually missing an entire CV strategy or some folds within a cell (the
"over-claim" bug).

The preferred check is now **fold/CV-granular and disk-based**: for every
expected ``(rep, model, cv)`` cell we require all ``n_folds`` folds to be
present in ``predictions.csv``. The pair's generated config YAML is the
source of truth for what should exist (representations, ``cv.strategies``,
``cv.n_folds``, models), and the per-fold ``predictions.csv`` tree is the
ground truth for what actually ran — so the check is immune to
``master_log.tsv`` lagging behind disk. The legacy coarse master_log path
is retained for backwards compatibility (``--master-log/--reps/--models``).

Sentinels live under

    <results_dir>/.snakemake/sentinels/<species>/<drug>.done

and contain a small JSON payload (preset name, expected tuples, verification
timestamp). They are written by the `benchmark_one` rule after a successful
`run_experiment.py` invocation, and by
``scripts/claim_existing_results.py`` when back-filling existing outputs.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import pathlib
import sys
from typing import Iterable

import yaml


# Master log column header (must match scripts/benchmark/data_loader.py).
SPECIES_COL = "species"
DRUG_COL = "antibiotic"
REP_COL = "representation"
MODEL_COL = "model"

# master_log calls SNPs "variants"; we normalise to a single canonical name
# inside this module so the rest of the workflow can pretend it's all "snps".
REP_ALIASES = {"snps": "variants", "variants": "variants"}


def canon_rep(name: str) -> str:
    """Canonicalise a representation name to the master_log spelling."""
    return REP_ALIASES.get(name, name)


def expected_tuples(
    representations: Iterable[str],
    models: Iterable[str],
) -> set[tuple[str, str]]:
    """Cartesian product of (rep, model) the preset expects to find in
    `master_log.tsv` for a single (species, drug) pair.
    """
    return {(canon_rep(r), m) for r in representations for m in models}


def observed_tuples_for_pair(
    master_log: pathlib.Path,
    species: str,
    drug: str,
) -> set[tuple[str, str]]:
    """All (rep, model) tuples present for one (species, drug) in master_log."""
    seen: set[tuple[str, str]] = set()
    if not master_log.exists():
        return seen
    with open(master_log, newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row.get(SPECIES_COL) != species or row.get(DRUG_COL) != drug:
                continue
            rep = row.get(REP_COL)
            model = row.get(MODEL_COL)
            if rep and model:
                seen.add((rep, model))
    return seen


def index_master_log(master_log: pathlib.Path) -> dict[tuple[str, str], set[tuple[str, str]]]:
    """Single-pass build of {(species, drug): {(rep, model), ...}}.

    Use this when iterating over many (species, drug) pairs to avoid
    re-reading the whole log per pair.
    """
    out: dict[tuple[str, str], set[tuple[str, str]]] = {}
    if not master_log.exists():
        return out
    with open(master_log, newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            sp = row.get(SPECIES_COL)
            drug = row.get(DRUG_COL)
            rep = row.get(REP_COL)
            model = row.get(MODEL_COL)
            if not (sp and drug and rep and model):
                continue
            out.setdefault((sp, drug), set()).add((rep, model))
    return out


def missing_tuples(
    expected: set[tuple[str, str]],
    observed: set[tuple[str, str]],
) -> set[tuple[str, str]]:
    return expected - observed


# ---------------------------------------------------------------------------
# Fold/CV-granular completeness — the durable anti-over-claim check.
#
# Expected cells come straight from the pair's generated config YAML (exactly
# what ``run_experiment.py`` consumed); disk truth comes from the per-fold
# ``predictions.csv`` tree:
#
#   <results_dir>/<species>/<drug>/<rep>/<model>/<cv>/<run_id>/predictions.csv
# ---------------------------------------------------------------------------
def _load_yaml(path: pathlib.Path) -> dict:
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


def expected_cells_from_config(
    cfg: dict,
) -> tuple[str, str, int, list[tuple[str, str, str]]]:
    """Return ``(species, drug, n_folds, [(rep, model, cv), ...])`` for one config.

    Reads the representations, models, ``cv.strategies`` and ``cv.n_folds``
    directly from the generated config — the authoritative spec of what the
    run was asked to produce.
    """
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


def folds_present_for_cell(cell_dir: pathlib.Path) -> int:
    """Max number of distinct folds present across run_id dirs for one cell.

    A cell may hold several run_id dirs (an original run plus ``--resume``
    top-ups); ``run_experiment --resume`` reuses a run_id and tops up its
    folds, so the authoritative "is this cell done" is the best (max)
    distinct-fold count over its run_ids.
    """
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


def incomplete_cells_on_disk(
    results_dir: pathlib.Path,
    config_path: pathlib.Path,
) -> tuple[str, str, int, list[tuple[str, str, str, int]], list[tuple[str, str, str]]]:
    """Fold/CV-granular completeness for one pair.

    Returns ``(species, drug, n_folds, incomplete, cells)`` where ``incomplete``
    is the list of ``(rep, model, cv, folds_present)`` cells that have fewer
    than ``n_folds`` folds on disk, and ``cells`` is the full expected set.
    """
    cfg = _load_yaml(config_path)
    species, drug, n_folds, cells = expected_cells_from_config(cfg)
    pair_dir = results_dir / species / drug
    incomplete: list[tuple[str, str, str, int]] = []
    for rep, model, cv in cells:
        got = folds_present_for_cell(pair_dir / rep / model / cv)
        if got < n_folds:
            incomplete.append((rep, model, cv, got))
    return species, drug, n_folds, incomplete, cells


def write_sentinel(
    path: pathlib.Path,
    *,
    preset_name: str,
    species: str,
    drug: str,
    expected: set[tuple[str, str]],
    observed: set[tuple[str, str]],
    source: str = "run",
) -> None:
    """Atomically create the sentinel file with verification metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "preset": preset_name,
        "species": species,
        "antibiotic": drug,
        "verified_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "source": source,                # "run" or "claim"
        "expected_count": len(expected),
        "observed_count": len(observed & expected),
        "expected": sorted(expected),
        "extra_observed": sorted(observed - expected),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# CLI: invoked by the `benchmark_one` rule to verify completeness right after
# `run_experiment.py` returns. Exits non-zero if the pair is not complete, so
# Snakemake marks the job failed and no (misleading) sentinel is written.
#
# Preferred mode (--config + --results-dir): fold/CV-granular disk check.
# Legacy mode (--master-log + --reps + --models): coarse (rep, model) check.
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify a (species, drug) benchmark run is complete and "
                    "write its sentinel.",
    )
    ap.add_argument("--sentinel", required=True, type=pathlib.Path)
    ap.add_argument("--preset-name", required=True)
    ap.add_argument("--species", required=True)
    ap.add_argument("--drug", required=True)
    # Preferred: fold/CV-granular, disk-based verification.
    ap.add_argument(
        "--config", type=pathlib.Path,
        help="Generated config YAML for this pair. Enables fold/CV-granular "
             "disk verification (preferred; requires --results-dir).",
    )
    ap.add_argument(
        "--results-dir", type=pathlib.Path,
        help="Results root holding the predictions.csv tree (with --config).",
    )
    # Legacy: coarse (rep, model) verification against master_log.
    ap.add_argument("--master-log", type=pathlib.Path)
    ap.add_argument(
        "--reps", nargs="+",
        help="[legacy] Representation names the preset expects.",
    )
    ap.add_argument(
        "--models", nargs="+",
        help="[legacy] Canonical model names the preset expects.",
    )
    args = ap.parse_args(argv)

    # ── Preferred path: fold/CV-granular disk verification ──
    if args.config is not None:
        if args.results_dir is None:
            sys.exit("ERROR: --results-dir is required together with --config.")
        species, drug, n_folds, incomplete, cells = incomplete_cells_on_disk(
            args.results_dir, args.config,
        )
        if incomplete:
            sys.stderr.write(
                f"ERROR: {species}/{drug}: not complete at fold/CV granularity "
                f"— refusing to write sentinel. Missing folds in "
                f"{len(incomplete)}/{len(cells)} cells:\n"
            )
            for rep, model, cv, got in sorted(incomplete):
                sys.stderr.write(
                    f"        {rep:12s} {model:16s} {cv:13s} {got}/{n_folds} folds\n"
                )
            sys.stderr.write(
                "        (--resume will target these on the next run; this job "
                "is marked failed so the sentinel is not written prematurely.)\n"
            )
            return 1

        cell_set = set(cells)
        write_sentinel(
            args.sentinel,
            preset_name=args.preset_name,
            species=species,
            drug=drug,
            expected=cell_set,
            observed=cell_set,
            source="run",
        )
        print(
            f"sentinel written (fold/CV-verified, {len(cells)} cells x "
            f"{n_folds} folds): {args.sentinel}"
        )
        return 0

    # ── Legacy path: coarse (rep, model) verification against master_log ──
    if not (args.master_log and args.reps and args.models):
        sys.exit(
            "ERROR: provide either --config (+ --results-dir) for fold/CV "
            "verification, or --master-log --reps --models for the legacy "
            "coarse check."
        )

    expected = expected_tuples(args.reps, args.models)
    observed = observed_tuples_for_pair(args.master_log, args.species, args.drug)
    missing = missing_tuples(expected, observed)
    if missing:
        sys.stderr.write(
            f"ERROR: {args.species}/{args.drug}: master_log is missing rows for:\n"
        )
        for rep, model in sorted(missing):
            sys.stderr.write(f"        {rep:12s}  {model}\n")
        return 1

    write_sentinel(
        args.sentinel,
        preset_name=args.preset_name,
        species=args.species,
        drug=args.drug,
        expected=expected,
        observed=observed,
        source="run",
    )
    print(f"sentinel written: {args.sentinel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
