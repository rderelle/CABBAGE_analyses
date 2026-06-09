#!/usr/bin/env python3
"""
Step 2: Build a SNP presence/absence matrix from per-isolate filtered
SNP lists, apply site-level filtering, optionally collapse co-occurring
SNPs into patterns, and write outputs with gzip companions.

Filters:
  --min-present K   keep sites present in >= K samples (default 1)
  --min-absent  A   keep sites absent  in >= A samples (default 0)

Output files (all in --outdir, prefix = ``snp_matrix``):
  <prefix>.raw.tsv(.gz)           raw unfiltered matrix
  <prefix>.tsv(.gz)               filtered ML-ready matrix (samples x sites)
  <prefix>.pattern_map.tsv        pattern_id -> snp_id mapping  (if --collapse)
  <prefix>.pattern_stats.tsv      prevalence and size per pattern (if --collapse)
  <prefix>.summary.txt            human-readable processing summary

Usage (standalone):
    python scripts/snps/matrix.py \\
        --indir snp_out/calls -o snp_out/matrix --min-present 2 --min-absent 2
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

__version__ = "2.0.0"


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


# ── IO helpers ───────────────────────────────────────────────────────

def _gzip_companion(plain: Path, gz: Path) -> None:
    with open(plain, "rb") as f_in, gzip.open(gz, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def read_filtered_snps(filtered_path: Path) -> Set[str]:
    snps: Set[str] = set()
    with open(filtered_path, "rt", errors="replace") as f:
        f.readline()
        for line in f:
            s = line.strip()
            if s:
                snps.add(s)
    return snps


def read_isolate_path_tsv(tsv_path: Path) -> List[Tuple[str, Path]]:
    if not tsv_path.is_file():
        die(f"Input TSV not found: {tsv_path}")
    pairs: List[Tuple[str, Path]] = []
    with open(tsv_path, "rt") as f:
        for i, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                die(f"Invalid TSV at {tsv_path}:{i}")
            pairs.append((parts[0].strip(), Path(parts[1].strip())))
    return pairs


# ── Bit-packing (reused from unitig patterns.py) ────────────────────

def _pack_bits(values01: List[int]) -> bytes:
    n = len(values01)
    out = bytearray((n + 7) // 8)
    for i, v in enumerate(values01):
        if v:
            out[i // 8] |= 1 << (i % 8)
    return bytes(out)


def _unpack_bits(packed: bytes, n_bits: int) -> List[int]:
    return [1 if (packed[i // 8] >> (i % 8)) & 1 else 0
            for i in range(n_bits)]


# ── Public API ───────────────────────────────────────────────────────

def run(
    *,
    isolate_snps: Dict[str, Set[str]],
    outdir: Path,
    prefix: str = "snp_matrix",
    min_present: int = 1,
    min_absent: int = 0,
    collapse: bool = True,
) -> Path:
    """
    Build SNP matrix, filter sites, optionally collapse patterns.

    Returns path to the ML-ready matrix.
    """
    if not isolate_snps:
        die("No isolate SNP data provided.")

    outdir.mkdir(parents=True, exist_ok=True)

    all_snps: Set[str] = set()
    for s in isolate_snps.values():
        all_snps.update(s)

    snp_list = sorted(all_snps)
    isolate_names = sorted(isolate_snps.keys())
    n_samples = len(isolate_names)
    n_total_sites = len(snp_list)

    print(f"[INFO] {n_samples} isolates, {n_total_sites} total SNP sites")

    # ── build prevalence vector ──────────────────────────────────────
    snp_prevalence: Dict[str, int] = {}
    for snp in snp_list:
        snp_prevalence[snp] = sum(1 for iso in isolate_names
                                  if snp in isolate_snps[iso])

    # ── write raw (unfiltered) matrix ────────────────────────────────
    raw_plain = outdir / f"{prefix}.raw.tsv"
    raw_gz = outdir / f"{prefix}.raw.tsv.gz"

    with open(raw_plain, "w") as out:
        out.write("isolate\t" + "\t".join(snp_list) + "\n")
        for iso in isolate_names:
            iso_set = isolate_snps[iso]
            row = [iso] + ["1" if snp in iso_set else "0" for snp in snp_list]
            out.write("\t".join(row) + "\n")
    _gzip_companion(raw_plain, raw_gz)
    print(f"[DONE] Raw matrix: {raw_plain}  (+.gz)")

    # ── site-level filtering ─────────────────────────────────────────
    max_present = n_samples - min_absent if min_absent > 0 else n_samples
    kept_snps: List[str] = []
    dropped_rare = 0
    dropped_common = 0

    for snp in snp_list:
        prev = snp_prevalence[snp]
        if prev < min_present:
            dropped_rare += 1
        elif prev > max_present:
            dropped_common += 1
        else:
            kept_snps.append(snp)

    n_kept = len(kept_snps)
    print(f"[INFO] Filtering: {n_total_sites} -> {n_kept} sites "
          f"(dropped {dropped_rare} rare, {dropped_common} common)")

    # ── optional pattern collapsing ──────────────────────────────────
    if collapse and n_kept > 0:
        sig_to_pid: Dict[str, str] = {}
        pid_to_bits: Dict[str, bytes] = {}
        pid_to_prev: Dict[str, int] = {}
        pid_to_snps: Dict[str, List[str]] = defaultdict(list)

        for snp in kept_snps:
            prev = snp_prevalence[snp]
            vals = [1 if snp in isolate_snps[iso] else 0
                    for iso in isolate_names]
            packed = _pack_bits(vals)
            sig = hashlib.md5(packed).hexdigest()

            if sig not in sig_to_pid:
                pid = f"S{len(sig_to_pid) + 1:07d}"
                sig_to_pid[sig] = pid
                pid_to_bits[pid] = packed
                pid_to_prev[pid] = prev
            pid_to_snps[sig_to_pid[sig]].append(snp)

        n_patterns = len(sig_to_pid)
        print(f"[INFO] Pattern collapse: {n_kept} sites -> {n_patterns} patterns")

        # pattern_map
        map_path = outdir / f"{prefix}.pattern_map.tsv"
        with open(map_path, "w") as out:
            out.write("pattern_id\tsnp_id\n")
            for pid in sorted(pid_to_snps):
                for sid in pid_to_snps[pid]:
                    out.write(f"{pid}\t{sid}\n")

        # pattern_stats
        stats_path = outdir / f"{prefix}.pattern_stats.tsv"
        with open(stats_path, "w") as out:
            out.write("pattern_id\tprevalence\tn_snps_in_pattern\n")
            for pid in sorted(pid_to_snps):
                out.write(f"{pid}\t{pid_to_prev[pid]}\t{len(pid_to_snps[pid])}\n")

        # ML-ready matrix (samples x patterns)
        ml_plain = outdir / f"{prefix}.tsv"
        ml_gz = outdir / f"{prefix}.tsv.gz"
        pids_sorted = sorted(pid_to_bits.keys())

        with open(ml_plain, "w") as out:
            out.write("isolate\t" + "\t".join(pids_sorted) + "\n")
            for j, iso in enumerate(isolate_names):
                row = [iso]
                for pid in pids_sorted:
                    b = pid_to_bits[pid][j // 8]
                    row.append("1" if (b >> (j % 8)) & 1 else "0")
                out.write("\t".join(row) + "\n")
        _gzip_companion(ml_plain, ml_gz)

        feature_ids = pids_sorted
        n_features = n_patterns
    else:
        # no collapse: write filtered matrix directly
        ml_plain = outdir / f"{prefix}.tsv"
        ml_gz = outdir / f"{prefix}.tsv.gz"

        with open(ml_plain, "w") as out:
            out.write("isolate\t" + "\t".join(kept_snps) + "\n")
            for iso in isolate_names:
                iso_set = isolate_snps[iso]
                row = [iso] + ["1" if snp in iso_set else "0"
                               for snp in kept_snps]
                out.write("\t".join(row) + "\n")
        _gzip_companion(ml_plain, ml_gz)

        pid_to_snps = {}
        pid_to_prev = {}
        n_patterns = 0
        feature_ids = kept_snps
        n_features = n_kept

    print(f"[DONE] ML-ready matrix: {ml_plain}  (+.gz)")

    # ── summary report ───────────────────────────────────────────────
    summary_path = outdir / f"{prefix}.summary.txt"
    _write_summary(
        summary_path,
        n_samples=n_samples,
        n_total_sites=n_total_sites,
        min_present=min_present,
        min_absent=min_absent,
        max_present=max_present,
        dropped_rare=dropped_rare,
        dropped_common=dropped_common,
        n_kept=n_kept,
        collapse=collapse,
        n_patterns=n_patterns,
        pid_to_snps=pid_to_snps,
        outdir=outdir,
    )
    print(f"[DONE] Summary: {summary_path}")

    return ml_plain


def _write_summary(
    path: Path, *,
    n_samples: int,
    n_total_sites: int,
    min_present: int,
    min_absent: int,
    max_present: int,
    dropped_rare: int,
    dropped_common: int,
    n_kept: int,
    collapse: bool,
    n_patterns: int,
    pid_to_snps: Dict[str, List[str]],
    outdir: Path,
) -> None:
    filter_pct = (n_kept / n_total_sites * 100) if n_total_sites else 0.0

    with open(path, "w") as out:
        out.write("SNP -> Matrix processing summary\n")
        out.write("=" * 40 + "\n\n")

        out.write("Inputs\n------\n")
        out.write(f"Output directory:  {outdir}\n")
        out.write(f"Samples (isolates): {n_samples}\n\n")

        out.write("SNP site counts\n---------------\n")
        out.write(f"Total unique SNP sites:   {n_total_sites}\n\n")

        out.write("Filtering rules\n---------------\n")
        out.write(f"--min-present: {min_present}\n")
        out.write(f"--min-absent:  {min_absent}\n")
        out.write(f"  keep if prevalence >= {min_present}\n")
        out.write(f"  keep if prevalence <= {max_present}\n\n")

        out.write("Site filtering\n--------------\n")
        out.write(f"Dropped (too rare):       {dropped_rare}\n")
        out.write(f"Dropped (too common):     {dropped_common}\n")
        out.write(f"Kept after filters:       {n_kept}\n")
        out.write(f"Filter retention:         {filter_pct:.2f}%\n\n")

        if collapse and n_patterns > 0:
            sizes = [len(v) for v in pid_to_snps.values()]
            size_counts = Counter(sizes)
            n_gt1 = sum(1 for s in sizes if s > 1)
            n_collapsed = sum(s - 1 for s in sizes if s > 1)
            collapse_pct = ((1 - n_patterns / n_kept) * 100) if n_kept else 0.0
            overall_pct = ((1 - n_patterns / n_total_sites) * 100) if n_total_sites else 0.0

            out.write("Pattern collapsing\n------------------\n")
            out.write(f"Unique patterns:          {n_patterns}\n")
            out.write(f"Patterns with >1 SNP:     {n_gt1}\n")
            out.write(f"SNPs collapsed away:      {n_collapsed}\n")
            out.write(f"Collapse reduction:       {collapse_pct:.2f}%\n")
            out.write(f"Overall reduction:        {overall_pct:.2f}%\n\n")

            out.write("Pattern size distribution\n-------------------------\n")
            out.write("n_snps\tcount\n")
            for k in sorted(size_counts):
                out.write(f"{k}\t{size_counts[k]}\n")
        elif not collapse:
            out.write("Pattern collapsing: disabled\n")
            out.write(f"Final feature count:      {n_kept}\n")


# ── CLI ──────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Step 2: Build SNP matrix with site filtering and pattern collapsing.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("-V", "--version", action="version",
                    version=f"%(prog)s {__version__}")

    inp = ap.add_mutually_exclusive_group(required=True)
    inp.add_argument("--indir", type=Path,
                     help="Directory containing *.snps.filtered.tsv files.")
    inp.add_argument("--infile", type=Path,
                     help="TSV (no header): isolate<TAB>path_to_filtered_snp_tsv")

    ap.add_argument("-o", "--outdir", required=True, type=Path,
                    help="Output directory.")
    ap.add_argument("--prefix", default="snp_matrix",
                    help="Filename prefix (default: snp_matrix).")
    ap.add_argument("--min-present", type=int, default=1,
                    help="Keep sites present in >= K samples (default: 1).")
    ap.add_argument("--min-absent", type=int, default=0,
                    help="Keep sites absent in >= A samples (default: 0).")
    ap.add_argument("--no-collapse", action="store_true",
                    help="Skip pattern collapsing (keep individual SNP sites).")

    args = ap.parse_args(argv)

    # Load per-isolate SNP sets
    isolate_snps: Dict[str, Set[str]] = {}

    if args.indir is not None:
        if not args.indir.is_dir():
            die(f"Not a directory: {args.indir}")
        for fp in sorted(args.indir.glob("*.snps.filtered.tsv")):
            iso = fp.name.replace(".snps.filtered.tsv", "")
            isolate_snps[iso] = read_filtered_snps(fp)
        if not isolate_snps:
            die(f"No *.snps.filtered.tsv files in {args.indir}")
    else:
        pairs = read_isolate_path_tsv(args.infile)
        for iso, fp in pairs:
            if not fp.is_file():
                die(f"File not found for '{iso}': {fp}")
            isolate_snps[iso] = read_filtered_snps(fp)

    print(f"[INFO] Loaded SNP data for {len(isolate_snps)} isolates")

    run(
        isolate_snps=isolate_snps,
        outdir=args.outdir,
        prefix=args.prefix,
        min_present=args.min_present,
        min_absent=args.min_absent,
        collapse=not args.no_collapse,
    )


if __name__ == "__main__":
    main()
