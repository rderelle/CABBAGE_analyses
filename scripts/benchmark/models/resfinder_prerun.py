#!/usr/bin/env python3
"""
Pre-run ResFinder on all assemblies and cache the results.

Since ResFinder is deterministic (database lookup, no training), you only
need to run this ONCE per species.  A single run produces R/S predictions
for ALL antibiotics in the ResFinder database, so there is no need to
re-run per drug.

Invocation (per the official docs, https://pypi.org/project/resfinder/):
  python -m resfinder -o outdir -s "Escherichia coli" -l 0.6 -t 0.8 \
      --acquired --point -ifa assembly.fa

Notes:
  - ResFinder only accepts uncompressed FASTA; this script handles .gz
    by decompressing to a temp file automatically.
  - ResFinder processes ONE assembly per invocation (no batch mode).
    This script parallelises across samples using threads.

Produces for each sample:
  {cache_dir}/{sample_id}/   (full ResFinder output: pheno_table.txt, JSON, etc.)

And a merged summary:
  {cache_dir}/resfinder_predictions.tsv
    Columns: sample_id, antibiotic, phenotype, match, genetic_background

This stores ALL antimicrobial predictions from pheno_table.txt so that
the benchmark wrapper can filter to any specific drug at query time.

Usage (on HPC):
    python resfinder_prerun.py \
        --assemblies cohorts/Escherichia_coli/assemblies_input.tsv \
        --species "escherichia coli" \
        --cache-dir resfinder_cache/Escherichia_coli/ \
        --threads 8

    # With explicit DB paths and conda env:
    python resfinder_prerun.py \
        --assemblies cohorts/Staphylococcus_aureus/assemblies_input.tsv \
        --species "staphylococcus aureus" \
        --cache-dir resfinder_cache/Staphylococcus_aureus/ \
        --threads 8 \
        --db-res-path /path/to/resfinder_db \
        --db-point-path /path/to/pointfinder_db \
        --conda-env resfinder

The assemblies TSV should have columns: isolate  assembly
(same format used by the unitig and SNP pipelines).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s"
)
log = logging.getLogger(__name__)


def load_assembly_list(tsv_path: pathlib.Path) -> List[Tuple[str, str]]:
    """Load isolate/assembly pairs from a TSV.

    Accepts both formats:
      - With header:  isolate<TAB>assembly  (first line is column names)
      - Without header:  SAMN123<TAB>/path/to/assembly.fa.gz  (raw two-column)
    """
    pairs: List[Tuple[str, str]] = []
    known_headers = {"isolate", "sample_id", "id", "assembly", "path",
                     "biosample", "sample"}

    with open(tsv_path) as fh:
        first_line = fh.readline().strip()
        if not first_line:
            return pairs

        cols = first_line.split("\t")
        has_header = cols[0].lower() in known_headers

        if has_header:
            fh.seek(0)
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                sid = (row.get("isolate") or row.get("sample_id")
                       or row.get("id") or row.get("biosample")
                       or row.get("sample"))
                asm = row.get("assembly") or row.get("path")
                if sid and asm:
                    pairs.append((sid.strip(), asm.strip()))
        else:
            parts = cols
            if len(parts) >= 2:
                pairs.append((parts[0].strip(), parts[1].strip()))
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    pairs.append((parts[0].strip(), parts[1].strip()))

    log.info("Loaded %d assemblies from %s", len(pairs), tsv_path)
    return pairs


def _decompress_if_gzipped(assembly: str, tmpdir: str) -> str:
    if assembly.endswith(".gz"):
        out = pathlib.Path(tmpdir) / pathlib.Path(assembly).stem
        with gzip.open(assembly, "rb") as fin, open(out, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        return str(out)
    return assembly


def _parse_pheno_table(pheno_path: pathlib.Path) -> List[Dict[str, str]]:
    """
    Parse pheno_table.txt into per-antibiotic rows.
    Format: Antimicrobial<TAB>Class<TAB>WGS-predicted phenotype<TAB>Match<TAB>Genetic background
    """
    rows: List[Dict[str, str]] = []
    with open(pheno_path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                rows.append({
                    "antibiotic": parts[0].strip(),
                    "class": parts[1].strip() if len(parts) > 1 else "",
                    "phenotype": parts[2].strip(),
                    "match": parts[3].strip() if len(parts) > 3 else "",
                    "genetic_background": parts[4].strip() if len(parts) > 4 else "",
                })
    return rows


def _parse_json_phenotypes(json_path: pathlib.Path) -> List[Dict[str, str]]:
    """Fallback: parse the JSON if pheno_table.txt is missing."""
    with open(json_path) as fh:
        data = json.load(fh)

    rows: List[Dict[str, str]] = []
    for atb_name, entry in data.get("phenotypes", {}).items():
        resistant = bool(entry.get("amr_resistant", False))
        classes = entry.get("amr_classes", [])
        rows.append({
            "antibiotic": atb_name,
            "class": classes[0] if isinstance(classes, list) and classes else "",
            "phenotype": "Resistant" if resistant else "No resistance",
            "match": "",
            "genetic_background": "",
        })
    return rows


def run_resfinder_single(
    sample_id: str,
    assembly: str,
    cache_dir: pathlib.Path,
    species: str,
    min_cov: float = 0.6,
    threshold: float = 0.8,
    point: bool = True,
    db_res_path: str = "",
    db_point_path: str = "",
    conda_env: Optional[str] = None,
) -> Dict:
    """Run ResFinder on a single assembly, write results to cache."""
    out = cache_dir / sample_id
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        fasta = _decompress_if_gzipped(assembly, tmpdir)

        cmd = [
            "python", "-m", "resfinder",
            "-ifa", fasta,
            "-o", str(out),
            "-s", species,
            "-l", str(min_cov),
            "-t", str(threshold),
            "--acquired",
        ]
        if point:
            cmd.append("--point")
        if db_res_path:
            cmd.extend(["-db_res", db_res_path])
        if db_point_path:
            cmd.extend(["-db_point", db_point_path])
        if conda_env:
            cmd = ["conda", "run", "-n", conda_env, "--no-banner"] + cmd

        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                log.warning("%s: ResFinder exit %d: %s", sample_id, r.returncode,
                            r.stderr[:300])
                return {"sample_id": sample_id, "status": "error", "phenotypes": []}
        except FileNotFoundError:
            log.error("ResFinder not found. Install with: pip install resfinder")
            return {"sample_id": sample_id, "status": "not_found", "phenotypes": []}
        except subprocess.TimeoutExpired:
            log.warning("%s: ResFinder timed out (>600s)", sample_id)
            return {"sample_id": sample_id, "status": "timeout", "phenotypes": []}

    pheno_file = out / "pheno_table.txt"
    if pheno_file.exists():
        phenotypes = _parse_pheno_table(pheno_file)
    else:
        json_files = list(out.glob("*.json"))
        if json_files:
            phenotypes = _parse_json_phenotypes(json_files[0])
        else:
            log.warning("%s: no pheno_table.txt or JSON found", sample_id)
            phenotypes = []

    return {
        "sample_id": sample_id,
        "status": "ok",
        "phenotypes": phenotypes,
    }


def _write_result(
    fh,
    writer: csv.DictWriter,
    result: Dict,
    lock,
) -> None:
    """Thread-safe: write one sample's results to the TSV immediately."""
    rows_to_write = []
    if result["phenotypes"]:
        for p in result["phenotypes"]:
            rows_to_write.append({
                "sample_id": result["sample_id"],
                "antibiotic": p["antibiotic"],
                "class": p.get("class", ""),
                "phenotype": p["phenotype"],
                "match": p.get("match", ""),
                "genetic_background": p.get("genetic_background", ""),
                "status": result["status"],
            })
    else:
        rows_to_write.append({
            "sample_id": result["sample_id"],
            "antibiotic": "",
            "class": "",
            "phenotype": "",
            "match": "",
            "genetic_background": "",
            "status": result["status"],
        })

    with lock:
        for row in rows_to_write:
            writer.writerow(row)
        fh.flush()


def run_all(
    assemblies: List[Tuple[str, str]],
    cache_dir: pathlib.Path,
    species: str,
    threads: int = 4,
    **kwargs,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)

    already_cached: set = set()
    summary_path = cache_dir / "resfinder_predictions.tsv"
    if summary_path.exists():
        with open(summary_path) as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                already_cached.add(row["sample_id"])
        log.info("Found %d already-cached samples, will skip them",
                 len(already_cached))

    to_run = [(s, a) for s, a in assemblies if s not in already_cached]
    log.info("Running ResFinder on %d samples (%d cached, %d total)",
             len(to_run), len(already_cached), len(assemblies))

    if not to_run:
        log.info("Nothing to run. All samples already cached.")
        return

    import threading
    lock = threading.Lock()
    fieldnames = ["sample_id", "antibiotic", "class", "phenotype",
                  "match", "genetic_background", "status"]

    write_header = not summary_path.exists() or not already_cached
    ok_count = 0
    err_count = 0
    pheno_count = 0
    done = 0

    with open(summary_path, "a" if already_cached else "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        if write_header:
            writer.writeheader()
            fh.flush()

        with ThreadPoolExecutor(max_workers=threads) as pool:
            futures = {
                pool.submit(
                    run_resfinder_single, sid, asm, cache_dir, species, **kwargs
                ): sid
                for sid, asm in to_run
            }
            for fut in as_completed(futures):
                res = fut.result()
                _write_result(fh, writer, res, lock)

                done += 1
                if res["status"] == "ok":
                    ok_count += 1
                    pheno_count += len(res["phenotypes"])
                else:
                    err_count += 1

                if done % 50 == 0 or done == len(to_run):
                    log.info("Progress: %d/%d  (ok=%d, err=%d)",
                             done, len(to_run), ok_count, err_count)

    log.info("Complete. %d samples ok (%d phenotype rows), %d errors, "
             "%d cached previously",
             ok_count, pheno_count, err_count, len(already_cached))
    log.info("Summary: %s", summary_path)


def main():
    parser = argparse.ArgumentParser(
        description="Pre-run ResFinder on all assemblies and cache predictions"
    )
    parser.add_argument("--assemblies", required=True,
                        help="TSV with isolate + assembly columns")
    parser.add_argument("--species", required=True,
                        help='Full species name (e.g. "escherichia coli")')
    parser.add_argument("--cache-dir", required=True,
                        help="Output directory for cached results")
    parser.add_argument("--threads", type=int, default=4,
                        help="Parallel workers (default 4)")
    parser.add_argument("--min-cov", type=float, default=0.6,
                        help="Minimum breadth-of-coverage, 0-1 (default 0.6)")
    parser.add_argument("--threshold", type=float, default=0.8,
                        help="Minimum identity, 0-1 (default 0.8)")
    parser.add_argument("--no-point", action="store_true",
                        help="Skip PointFinder chromosomal mutations")
    parser.add_argument("--db-res-path", default="",
                        help="Path to resfinder_db (or set CGE_RESFINDER_RESGENE_DB)")
    parser.add_argument("--db-point-path", default="",
                        help="Path to pointfinder_db (or set CGE_RESFINDER_RESPOINT_DB)")
    parser.add_argument("--conda-env", default=None,
                        help="Conda env name to activate for ResFinder")
    args = parser.parse_args()

    assemblies = load_assembly_list(pathlib.Path(args.assemblies))
    run_all(
        assemblies=assemblies,
        cache_dir=pathlib.Path(args.cache_dir),
        species=args.species,
        threads=args.threads,
        min_cov=args.min_cov,
        threshold=args.threshold,
        point=not args.no_point,
        db_res_path=args.db_res_path,
        db_point_path=args.db_point_path,
        conda_env=args.conda_env,
    )


if __name__ == "__main__":
    main()
