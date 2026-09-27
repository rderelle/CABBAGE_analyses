#!/usr/bin/env python3
"""Regenerate ResFinder ``predictions.csv`` y_pred from the pre-run cache.

Why this exists
---------------
The ResFinder wrapper used to look up antibiotics by the cohort's underscored
name (e.g. ``amoxicillin_clavulanic_acid``) while the pre-run cache stores
ResFinder's own spelling (``amoxicillin+clavulanic acid``).  For every
combination / multi-word drug the lookup missed, so the wrapper fell back to
an all-susceptible (all-0) placeholder.  ``resfinder_wrapper.py`` is now fixed
(separator-insensitive lookup), but every ``predictions.csv`` written *before*
the fix still holds the wrong all-0 y_pred.

ResFinder is deterministic — its prediction for a sample is purely
``cache[sample, antibiotic]`` — so we can regenerate y_pred in place from the
same cache the fixed wrapper would consult, without re-running the (often very
expensive) benchmark pipeline.  The recompute is applied to *every* resfinder
predictions.csv; files that were already correct (single-word drugs) are left
untouched because the recomputed y_pred matches what is already on disk.

Behaviour mirrors the wrapper exactly:
* a drug present in the cache -> y_pred = 1 if phenotype == "Resistant" else 0
  (samples absent from the cache -> 0, matching the wrapper's zero-fill);
* a drug *absent* from the cache (ResFinder genuinely does not cover it, e.g.
  cefmetazole, fluoroquinolones) -> left all-0, i.e. unchanged.

Usage
-----
    # dry run: report what would change, write nothing
    python fix_resfinder_predictions.py \
        --results-dir /.../benchmark_results \
        --resfinder-cache-root /.../resfinder_cache

    # apply: back up affected files into one archive, then rewrite them
    python fix_resfinder_predictions.py \
        --results-dir /.../benchmark_results \
        --resfinder-cache-root /.../resfinder_cache --apply

After --apply, refresh the summary log:
    python rebuild_master_log.py --results-dir /.../benchmark_results
"""
from __future__ import annotations

import argparse
import csv
import datetime
import pathlib
import re
import sys
import tarfile


def _normalize_ab(name: str) -> str:
    """Separator-insensitive antibiotic key (matches resfinder_wrapper)."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


# Must stay in sync with resfinder_wrapper._RESFINDER_DRUG_ALIASES.
_RESFINDER_DRUG_ALIASES: dict[str, str] = {
    "methicillin": "cefoxitin",
    "oxacillin": "cefoxitin",
}


def _resolve_ab(name: str) -> str:
    key = _normalize_ab(name)
    return _RESFINDER_DRUG_ALIASES.get(key, key)


def load_species_cache(cache_tsv: pathlib.Path) -> dict[str, dict[str, int]]:
    """Return {normalized_antibiotic: {sample_id: 0/1}} for one species."""
    out: dict[str, dict[str, int]] = {}
    with open(cache_tsv, newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            ab = _normalize_ab(row.get("antibiotic", ""))
            if not ab:
                continue
            sid = row.get("sample_id", "")
            pheno = row.get("phenotype", "").strip()
            out.setdefault(ab, {})[sid] = 1 if pheno == "Resistant" else 0
    return out


def iter_resfinder_predictions(results_dir: pathlib.Path):
    """Yield (species, drug, pred_path) for every resfinder predictions.csv."""
    for pred in results_dir.glob("*/*/*/resfinder/*/*/predictions.csv"):
        rel = pred.relative_to(results_dir).parts
        # <species>/<drug>/<rep>/resfinder/<cv>/<run>/predictions.csv
        if len(rel) != 7 or rel[3] != "resfinder":
            continue
        yield rel[0], rel[1], pred


def recompute_file(
    pred_path: pathlib.Path,
    drug_cache: dict[str, int] | None,
) -> tuple[int, int, list[list[str]]]:
    """Return (n_rows, n_changed, new_rows) for one predictions.csv.

    ``drug_cache`` is {sample_id: 0/1} for this (species, drug) or None when
    the drug is absent from the cache (then nothing changes).
    """
    with open(pred_path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)

    col = {name: i for i, name in enumerate(header)}
    sid_i, pred_i = col["sample_id"], col["y_pred"]

    n_changed = 0
    new_rows = [header]
    for r in rows:
        new = list(r)
        if drug_cache is not None:
            expected = drug_cache.get(r[sid_i], 0)
            if str(expected) != r[pred_i]:
                new[pred_i] = str(expected)
                n_changed += 1
        new_rows.append(new)
    return len(rows), n_changed, new_rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True, type=pathlib.Path)
    ap.add_argument("--resfinder-cache-root", required=True, type=pathlib.Path)
    ap.add_argument("--apply", action="store_true",
                    help="Rewrite affected files (a single .tar.gz backup is "
                         "kept). Default is a dry run.")
    args = ap.parse_args(argv)

    results_dir = args.results_dir.resolve()
    cache_root = args.resfinder_cache_root.resolve()

    # Group prediction files by species so each cache is read once.
    by_species: dict[str, list[tuple[str, pathlib.Path]]] = {}
    for species, drug, pred in iter_resfinder_predictions(results_dir):
        by_species.setdefault(species, []).append((drug, pred))

    total_files = sum(len(v) for v in by_species.values())
    print(f"ResFinder predictions.csv found : {total_files}")
    print(f"Species with resfinder outputs  : {len(by_species)}")
    print(f"Mode                            : {'APPLY' if args.apply else 'dry-run'}")
    print()

    to_write: list[tuple[pathlib.Path, list[list[str]]]] = []
    files_changed = 0
    rows_changed = 0
    no_cache_drugs: set[str] = set()

    for species in sorted(by_species):
        cache_tsv = cache_root / species / "resfinder_predictions.tsv"
        if not cache_tsv.exists():
            print(f"  ! {species}: cache missing ({cache_tsv}); skipped")
            continue
        cache = load_species_cache(cache_tsv)

        sp_files = 0
        sp_rows = 0
        for drug, pred in by_species[species]:
            drug_cache = cache.get(_resolve_ab(drug))
            if drug_cache is None:
                no_cache_drugs.add(f"{species}/{drug}")
            n_rows, n_changed, new_rows = recompute_file(pred, drug_cache)
            if n_changed:
                files_changed += 1
                rows_changed += n_changed
                sp_files += 1
                sp_rows += n_changed
                to_write.append((pred, new_rows))
        if sp_files:
            print(f"  {species:32s} {sp_files:4d} files, {sp_rows:8d} rows to fix")

    print()
    print(f"  FILES to change : {files_changed}")
    print(f"  ROWS  to change : {rows_changed}")
    if no_cache_drugs:
        print(f"  drugs absent from cache (left all-0, genuinely uncovered): "
              f"{len(no_cache_drugs)}")
        for d in sorted(no_cache_drugs):
            print(f"      {d}")

    if not args.apply:
        print("\n  dry-run: nothing written. Re-run with --apply to fix, then "
              "rebuild_master_log.py.")
        return 0

    if not to_write:
        print("\n  nothing to change.")
        return 0

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = results_dir / f"resfinder_predictions_backup_{stamp}.tar.gz"
    print(f"\n  backing up {len(to_write)} files -> {backup}")
    with tarfile.open(backup, "w:gz") as tar:
        for pred, _ in to_write:
            tar.add(pred, arcname=str(pred.relative_to(results_dir)))

    for pred, new_rows in to_write:
        tmp = pred.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="") as fh:
            csv.writer(fh).writerows(new_rows)
        tmp.replace(pred)

    print(f"  rewrote {len(to_write)} files.")
    print("  next: python rebuild_master_log.py --results-dir "
          f"{results_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
