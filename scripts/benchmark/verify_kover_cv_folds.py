#!/usr/bin/env python3
"""
Check that every kover_cv cell used exactly the same outer folds (and test
isolates) as the original kover cell of the release.

For each (species, drug, representation, cv_strategy) present in the kover_cv
results directory, compares:
  * fold_indices.json   (train/test index lists per fold) — must be identical
  * predictions.csv     (sample_id, fold, y_true)          — must be identical
and summarises the number of rules selected per fold (from
kover_cv_selection_fold*.json), flagging cells where the selection hit the
max_rules ceiling (consider a rerun with a larger max_rules for those).

Usage:
    python verify_kover_cv_folds.py --release /path/to/amr_benchmark_results_v2 \
                                    --kover-cv-results /path/to/benchmark_results_kover_cv
Exit code 1 if any fold mismatch is found.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys


def newest_run(d: pathlib.Path):
    runs = sorted([p for p in d.iterdir() if p.is_dir()]) if d.is_dir() else []
    return runs[-1] if runs else None


def load_pred(p: pathlib.Path):
    with open(p) as fh:
        return sorted((r["sample_id"], r["fold"], r["y_true"]) for r in csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, type=pathlib.Path)
    ap.add_argument("--kover-cv-results", required=True, type=pathlib.Path)
    args = ap.parse_args()

    man = {}
    with open(args.release / "MANIFEST_completeness.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r = {k: "".join(v.split()) for k, v in r.items()}
            if r["model"] == "kover":
                man[(r["species"], r["antibiotic"], r["representation"], r["cv_strategy"])] = r["run_id"]

    bad, checked, ceiling = [], 0, []
    for cell in sorted(args.kover_cv_results.glob("*/*/*/kover_cv/*")):
        sp, ab, rep, _, cv = cell.parts[-5:]
        run = newest_run(cell)
        ref_id = man.get((sp, ab, rep, cv))
        if run is None or ref_id is None:
            bad.append((sp, ab, rep, cv, "missing run or no reference kover cell"))
            continue
        ref = args.release / "results" / sp / ab / rep / "kover" / cv / ref_id
        same_folds = json.load(open(run / "fold_indices.json")) == json.load(open(ref / "fold_indices.json"))
        same_pred = (run / "predictions.csv").exists() and load_pred(run / "predictions.csv") == load_pred(ref / "predictions.csv")
        checked += 1
        if not (same_folds and same_pred):
            bad.append((sp, ab, rep, cv, f"fold_indices identical={same_folds}, test isolates identical={same_pred}"))
        for sel in sorted(run.glob("kover_cv_selection_fold*.json")):
            s = json.load(open(sel))
            if s["best"]["n_rules"] >= max(len(v) for v in s["mean_inner_score"].values()) - 1:
                ceiling.append((sp, ab, rep, cv, sel.name))
    print(f"checked {checked} kover_cv cells; mismatches: {len(bad)}; folds at the max_rules ceiling: {len(ceiling)}")
    for b in bad:
        print("MISMATCH", *b, sep="\t")
    for c in ceiling:
        print("CEILING", *c, sep="\t")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
