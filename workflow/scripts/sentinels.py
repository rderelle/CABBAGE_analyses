"""Shared sentinel logic for the CABBAGE Snakemake workflow.

A benchmark sentinel is the workflow's record that a particular
``(preset, species, antibiotic)`` triple has been fully evaluated: that
``benchmark_results/master_log.tsv`` contains rows for every
``(representation, model)`` combination the active preset expects.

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
# `run_experiment.py` returns. Exits non-zero if any expected tuple is
# missing, so Snakemake marks the job failed.
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Verify a (species, drug) benchmark run is complete and "
                    "write its sentinel.",
    )
    ap.add_argument("--master-log", required=True, type=pathlib.Path)
    ap.add_argument("--sentinel", required=True, type=pathlib.Path)
    ap.add_argument("--preset-name", required=True)
    ap.add_argument("--species", required=True)
    ap.add_argument("--drug", required=True)
    ap.add_argument(
        "--reps", required=True, nargs="+",
        help="Representation names the preset expects (e.g. snps unitigs).",
    )
    ap.add_argument(
        "--models", required=True, nargs="+",
        help="Canonical model names the preset expects "
             "(e.g. random_forest sgd_log_loss kover).",
    )
    args = ap.parse_args(argv)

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
