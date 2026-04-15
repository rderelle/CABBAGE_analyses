#!/usr/bin/env python3
"""
Process a pangenome gene_presence_absence.Rtab into a filtered, pattern-
collapsed ML-ready matrix compatible with the AMR benchmark pipeline.

Input
-----
A ``gene_presence_absence.Rtab`` file produced by Panaroo, PanTA, PIRATE Roary, or a
similar pangenome tool.  Format: tab-separated, genes as rows, samples
as columns, values 0/1.

Processing
----------
1. Prevalence filtering (--min-present / --min-absent) removes genes that
   are too rare or too ubiquitous to be informative.
2. Pattern collapsing groups genes with identical presence/absence profiles
   into a single pattern ID (G0000001, G0000002, ...) using MD5 hashing of
   numpy-packed bit vectors.
3. The ML matrix is written in sample-major layout (samples as rows,
   patterns as columns) with a gzip companion, directly loadable by
   ``benchmark.data_loader.load_feature_matrix``.

Output files (all under --outdir, configurable --prefix):
  <prefix>.tsv(.gz)              ML-ready matrix (samples x patterns)
  <prefix>.rtab                  patterns x samples (reference format)
  <prefix>.pattern_map.tsv       pattern_id -> gene_id mapping
  <prefix>.pattern_stats.tsv     prevalence and group size per pattern
  <prefix>.summary.txt           human-readable processing report

Usage:
    python genes/gene_pa.py \\
        --input /path/to/gene_presence_absence.Rtab \\
        -o /path/to/representations/Species/gene_pa \\
        --min-present 2 --min-absent 2 --gzip-outputs
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

__version__ = "1.0.0"


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


def _gzip_companion(plain: Path, gz: Path) -> None:
    with open(plain, "rb") as f_in, gzip.open(gz, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def run(
    *,
    input_path: Path,
    outdir: Path,
    prefix: str = "gene_pa_matrix",
    min_present: int = 2,
    min_absent: int = 2,
    collapse: bool = True,
    gzip_outputs: bool = False,
) -> Path:
    """
    Read a pangenome Rtab, filter, collapse patterns, write ML-ready outputs.

    Returns the path to the ML-ready TSV.
    """
    if not input_path.is_file():
        die(f"Input file not found: {input_path}")

    outdir.mkdir(parents=True, exist_ok=True)

    # ── Read the Rtab (genes x samples) ──────────────────────────────
    print(f"[INFO] Reading {input_path} ...")
    with open(input_path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        sample_names = header[1:]
        n_samples = len(sample_names)

        gene_ids: List[str] = []
        rows: List[np.ndarray] = []
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            gene_ids.append(parts[0])
            vals = np.array([int(v) for v in parts[1:]], dtype=np.uint8)
            rows.append(vals)

    if not rows:
        die("Input file contains no gene rows.")

    arr = np.vstack(rows)
    n_genes = arr.shape[0]
    print(f"[INFO] {n_samples} samples, {n_genes} genes")

    # Clamp to binary
    arr = (arr > 0).astype(np.uint8)

    # ── Prevalence filtering ─────────────────────────────────────────
    prevalence = arr.sum(axis=1)
    max_present = n_samples - min_absent if min_absent > 0 else n_samples

    mask_rare = prevalence < min_present
    mask_common = prevalence > max_present
    mask_keep = ~(mask_rare | mask_common)

    dropped_rare = int(mask_rare.sum())
    dropped_common = int(mask_common.sum())
    n_kept = int(mask_keep.sum())

    print(f"[INFO] Filtering: {n_genes} -> {n_kept} genes "
          f"(dropped {dropped_rare} rare, {dropped_common} common)")

    kept_gene_ids = [gene_ids[i] for i in np.where(mask_keep)[0]]
    kept_arr = arr[mask_keep]
    kept_prev = prevalence[mask_keep]

    # ── Pattern collapsing ───────────────────────────────────────────
    if collapse and n_kept > 0:
        sig_to_pid: Dict[str, str] = {}
        pid_to_packed: Dict[str, np.ndarray] = {}
        pid_to_prev: Dict[str, int] = {}
        pid_to_genes: Dict[str, List[str]] = defaultdict(list)

        packed_all = np.packbits(kept_arr, axis=1)

        for i, gid in enumerate(kept_gene_ids):
            packed_row = packed_all[i]
            sig = hashlib.md5(packed_row.tobytes()).hexdigest()

            if sig not in sig_to_pid:
                pid = f"G{len(sig_to_pid) + 1:07d}"
                sig_to_pid[sig] = pid
                pid_to_packed[pid] = packed_row
                pid_to_prev[pid] = int(kept_prev[i])
            pid_to_genes[sig_to_pid[sig]].append(gid)

        n_patterns = len(sig_to_pid)
        print(f"[INFO] Pattern collapse: {n_kept} genes -> {n_patterns} patterns")

        pids_sorted = sorted(pid_to_packed.keys())

        # Unpack to full matrix for writing
        pattern_packed = np.vstack([pid_to_packed[pid] for pid in pids_sorted])
        pattern_arr = np.unpackbits(pattern_packed, axis=1)[:, :n_samples]

        feature_ids = pids_sorted
        n_features = n_patterns
    else:
        feature_ids = kept_gene_ids
        pattern_arr = kept_arr
        n_patterns = 0
        n_features = n_kept
        pid_to_genes = {}
        pid_to_prev = {}
        pids_sorted = []

    # ── Write pattern_map.tsv ────────────────────────────────────────
    if collapse and n_patterns > 0:
        map_path = outdir / f"{prefix}.pattern_map.tsv"
        with open(map_path, "w") as out:
            out.write("pattern_id\tgene_id\n")
            for pid in pids_sorted:
                for gid in pid_to_genes[pid]:
                    out.write(f"{pid}\t{gid}\n")
        print(f"[DONE] Pattern map: {map_path}")

        stats_path = outdir / f"{prefix}.pattern_stats.tsv"
        with open(stats_path, "w") as out:
            out.write("pattern_id\tprevalence\tn_genes_in_pattern\n")
            for pid in pids_sorted:
                out.write(f"{pid}\t{pid_to_prev[pid]}\t{len(pid_to_genes[pid])}\n")
        print(f"[DONE] Pattern stats: {stats_path}")

    # ── Write rtab (patterns/genes x samples) ────────────────────────
    rtab_path = outdir / f"{prefix}.rtab"
    with open(rtab_path, "w") as out:
        out.write("gene_id\t" + "\t".join(sample_names) + "\n")
        for i, fid in enumerate(feature_ids):
            out.write(fid + "\t" + "\t".join(str(v) for v in pattern_arr[i]) + "\n")
    print(f"[DONE] Rtab: {rtab_path}")

    # ── Write ML-ready matrix (samples x features) ───────────────────
    ml_plain = outdir / f"{prefix}.tsv"
    ml_gz = outdir / f"{prefix}.tsv.gz"

    ml_arr = pattern_arr.T
    with open(ml_plain, "w") as out:
        out.write("isolate\t" + "\t".join(feature_ids) + "\n")
        for j, sname in enumerate(sample_names):
            out.write(sname + "\t" + "\t".join(str(v) for v in ml_arr[j]) + "\n")

    if gzip_outputs:
        _gzip_companion(ml_plain, ml_gz)
        print(f"[DONE] ML matrix: {ml_plain}  (+.gz)")
    else:
        print(f"[DONE] ML matrix: {ml_plain}")

    # ── Summary report ───────────────────────────────────────────────
    summary_path = outdir / f"{prefix}.summary.txt"
    _write_summary(
        summary_path,
        n_samples=n_samples,
        n_total_genes=n_genes,
        min_present=min_present,
        min_absent=min_absent,
        max_present=max_present,
        dropped_rare=dropped_rare,
        dropped_common=dropped_common,
        n_kept=n_kept,
        collapse=collapse,
        n_patterns=n_patterns,
        pid_to_genes=pid_to_genes,
        outdir=outdir,
    )
    print(f"[DONE] Summary: {summary_path}")

    return ml_plain


def _write_summary(
    path: Path, *,
    n_samples: int,
    n_total_genes: int,
    min_present: int,
    min_absent: int,
    max_present: int,
    dropped_rare: int,
    dropped_common: int,
    n_kept: int,
    collapse: bool,
    n_patterns: int,
    pid_to_genes: Dict[str, List[str]],
    outdir: Path,
) -> None:
    filter_pct = (n_kept / n_total_genes * 100) if n_total_genes else 0.0

    with open(path, "w") as out:
        out.write("Gene presence/absence -> Matrix processing summary\n")
        out.write("=" * 50 + "\n\n")

        out.write("Inputs\n------\n")
        out.write(f"Output directory:  {outdir}\n")
        out.write(f"Samples (isolates): {n_samples}\n\n")

        out.write("Gene counts\n-----------\n")
        out.write(f"Total genes in pangenome: {n_total_genes}\n\n")

        out.write("Filtering rules\n---------------\n")
        out.write(f"--min-present: {min_present}\n")
        out.write(f"--min-absent:  {min_absent}\n")
        out.write(f"  keep if prevalence >= {min_present}\n")
        out.write(f"  keep if prevalence <= {max_present}\n\n")

        out.write("Gene filtering\n--------------\n")
        out.write(f"Dropped (too rare):       {dropped_rare}\n")
        out.write(f"Dropped (too common):     {dropped_common}\n")
        out.write(f"Kept after filters:       {n_kept}\n")
        out.write(f"Filter retention:         {filter_pct:.2f}%\n\n")

        if collapse and n_patterns > 0:
            sizes = [len(v) for v in pid_to_genes.values()]
            size_counts = Counter(sizes)
            n_gt1 = sum(1 for s in sizes if s > 1)
            n_collapsed = sum(s - 1 for s in sizes if s > 1)
            collapse_pct = ((1 - n_patterns / n_kept) * 100) if n_kept else 0.0
            overall_pct = ((1 - n_patterns / n_total_genes) * 100) if n_total_genes else 0.0

            out.write("Pattern collapsing\n------------------\n")
            out.write(f"Unique patterns:          {n_patterns}\n")
            out.write(f"Patterns with >1 gene:    {n_gt1}\n")
            out.write(f"Genes collapsed away:     {n_collapsed}\n")
            out.write(f"Collapse reduction:       {collapse_pct:.2f}%\n")
            out.write(f"Overall reduction:        {overall_pct:.2f}%\n\n")

            out.write("Pattern size distribution\n-------------------------\n")
            out.write("n_genes\tcount\n")
            for k in sorted(size_counts):
                out.write(f"{k}\t{size_counts[k]}\n")
        elif not collapse:
            out.write("Pattern collapsing: disabled\n")
            out.write(f"Final feature count:      {n_kept}\n")


# ── CLI ──────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Process pangenome gene_presence_absence.Rtab into a "
                    "filtered, pattern-collapsed ML-ready matrix.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("-V", "--version", action="version",
                    version=f"%(prog)s {__version__}")
    ap.add_argument("--input", required=True, type=Path,
                    help="Path to gene_presence_absence.Rtab from pangenome output.")
    ap.add_argument("-o", "--outdir", required=True, type=Path,
                    help="Output directory.")
    ap.add_argument("--prefix", default="gene_pa_matrix",
                    help="Filename prefix (default: gene_pa_matrix).")
    ap.add_argument("--min-present", type=int, default=2,
                    help="Keep genes present in >= K samples (default: 2).")
    ap.add_argument("--min-absent", type=int, default=2,
                    help="Keep genes absent in >= A samples (default: 2).")
    ap.add_argument("--no-collapse", action="store_true",
                    help="Skip pattern collapsing (keep individual gene columns).")
    ap.add_argument("--gzip-outputs", action="store_true",
                    help="Write gzip companions for the ML matrix.")

    args = ap.parse_args(argv)

    run(
        input_path=args.input,
        outdir=args.outdir,
        prefix=args.prefix,
        min_present=args.min_present,
        min_absent=args.min_absent,
        collapse=not args.no_collapse,
        gzip_outputs=args.gzip_outputs,
    )


if __name__ == "__main__":
    main()
