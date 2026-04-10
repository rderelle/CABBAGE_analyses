#!/usr/bin/env python3
"""
Build AMRrules prediction cache from genome_summary TSV files.

Reads the ``*_genome_summary.tsv`` produced by AMRrules for each species
and writes a unified ``amrrules_predictions.tsv`` per species in the
designated cache directory.

Usage:
    python build_amrrules_cache.py \
        --amrfinder-dir /projects/.../AMRFinder \
        --cache-dir /projects/.../amrrules_cache

Expected input layout::

    {amrfinder_dir}/{Species_name}/amrrules/*_genome_summary.tsv

Output layout::

    {cache_dir}/{Species_name}/amrrules_predictions.tsv

The prediction TSV has columns:
    sample_id, drug, drug_class, clinical_category, phenotype, evidence_grade,
    markers_nonS, markers_S, status

The wrapper reads this at benchmark time, filtering to the target antibiotic.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys


CACHE_COLUMNS = [
    "sample_id", "drug", "drug_class", "clinical_category", "phenotype",
    "evidence_grade", "markers_nonS", "markers_S", "status",
]


def build_species_cache(
    genome_summary: pathlib.Path,
    out_tsv: pathlib.Path,
) -> int:
    """Read one genome_summary TSV and write the cache file.

    Returns the number of data rows written.
    """
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(genome_summary, "r", newline="") as fin, \
         open(out_tsv, "w", newline="") as fout:
        reader = csv.DictReader(fin, delimiter="\t")
        writer = csv.DictWriter(fout, fieldnames=CACHE_COLUMNS, delimiter="\t")
        writer.writeheader()
        for row in reader:
            drug = row.get("drug", "").strip()
            if drug in ("", "-", "(n/a)"):
                continue
            writer.writerow({
                "sample_id": row["sample"],
                "drug": drug,
                "drug_class": row.get("drug class", ""),
                "clinical_category": row.get("clinical category", "-"),
                "phenotype": row.get("phenotype", "-"),
                "evidence_grade": row.get("evidence grade", ""),
                "markers_nonS": row.get("markers (non-S)", ""),
                "markers_S": row.get("markers (S)", ""),
                "status": "ok",
            })
            count += 1
    return count


def build_all(amrfinder_dir: pathlib.Path, cache_dir: pathlib.Path) -> None:
    total_species = 0
    total_rows = 0
    for species_dir in sorted(amrfinder_dir.iterdir()):
        amrrules_dir = species_dir / "amrrules"
        if not amrrules_dir.is_dir():
            continue
        summaries = list(amrrules_dir.glob("*_genome_summary.tsv"))
        if not summaries:
            continue
        genome_summary = summaries[0]
        out_tsv = cache_dir / species_dir.name / "amrrules_predictions.tsv"
        n = build_species_cache(genome_summary, out_tsv)
        print(f"  {species_dir.name}: {n} rows -> {out_tsv}")
        total_species += 1
        total_rows += n

    print(f"\nBuilt AMRrules cache for {total_species} species ({total_rows} total rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AMRrules prediction cache")
    parser.add_argument(
        "--amrfinder-dir", required=True,
        help="Root of AMRFinder output (containing species subdirs with amrrules/)",
    )
    parser.add_argument(
        "--cache-dir", required=True,
        help="Output directory for per-species amrrules_predictions.tsv",
    )
    args = parser.parse_args()
    build_all(pathlib.Path(args.amrfinder_dir), pathlib.Path(args.cache_dir))


if __name__ == "__main__":
    main()
