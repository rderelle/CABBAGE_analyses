#!/usr/bin/env python3
"""
Step 3: Filter a unitig presence/absence matrix and collapse perfectly
co-occurring unitigs into unique "patterns".

Filters applied before collapsing:
  --min-present K   keep unitigs present  in >= K samples  (removes singletons at K=2)
  --min-absent  A   keep unitigs absent   in >= A samples  (removes near-constant features)

After filtering, unitigs with identical presence/absence vectors are
collapsed into a single "pattern".  The mapping from patterns back to
their constituent unitigs is written to a side-car file.

Output (all in --outdir):
  <prefix>.rtab                 pattern matrix  (patterns × samples, 0/1)
  <prefix>.rtab.gz              gzipped companion of the above
  <prefix>.samples.tsv          ML-ready matrix (isolates × patterns, 0/1)
  <prefix>.samples.tsv.gz       gzipped companion of the above
  <prefix>.pattern_map.tsv      pattern_id → unitig_id mapping
  <prefix>.pattern_stats.tsv    prevalence and size per pattern
  <prefix>.summary.txt          human-readable processing summary
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

__version__ = "0.1.0"


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


# ── IO helpers ──────────────────────────────────────────────────────

def _open_maybe_gz(path: Path, mode: str = "rt"):
    if str(path).endswith(".gz"):
        return gzip.open(path, mode)
    return open(path, mode)


def _gzip_companion(plain: Path, gz: Path) -> None:
    """Compress *plain* into *gz* as a companion file."""
    with open(plain, "rb") as f_in, gzip.open(gz, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def clean_sample_name(name: str) -> str:
    """
    Normalise column headers produced by unitig-caller / Bifrost.

      SAMN123.unitigs            -> SAMN123
      SAMN123.unitigs.filtered   -> SAMN123
      SAMN123.fasta(.gz)         -> SAMN123
      SAMN123.fa(.gz)            -> SAMN123
    """
    name = re.sub(r"\.unitigs(\.filtered)?$", "", name)
    name = re.sub(r"\.fa(sta)?(\.gz)?$", "", name)
    return name


# ── Bit-packing for memory-efficient pattern storage ────────────────

def _pack_bits(values01: List[int]) -> bytes:
    n = len(values01)
    out = bytearray((n + 7) // 8)
    for i, v in enumerate(values01):
        if v:
            out[i // 8] |= 1 << (i % 8)
    return bytes(out)


def _unpack_bits(packed: bytes, n_bits: int) -> List[int]:
    out = [0] * n_bits
    for i in range(n_bits):
        if (packed[i // 8] >> (i % 8)) & 1:
            out[i] = 1
    return out


def _iter_ones(packed: bytes, n_bits: int) -> Iterable[int]:
    for i in range(n_bits):
        if (packed[i // 8] >> (i % 8)) & 1:
            yield i


# ── Filtering ───────────────────────────────────────────────────────

def _passes_filters(
    prev: int, n_samples: int, min_present: int, min_absent: int,
) -> Tuple[bool, str]:
    absent = n_samples - prev
    if prev < min_present:
        return False, "low_present"
    if absent < min_absent:
        return False, "low_absent"
    return True, ""


# ── Public API ──────────────────────────────────────────────────────

def run(
    *,
    input_path: Path,
    outdir: Path,
    min_present: int = 1,
    min_absent: int = 0,
    prefix: str = "patterns",
    force_binary: bool = False,
    hash_algo: str = "md5",
    write_sparse_long: bool = False,
    gzip_outputs: bool = False,
) -> Path:
    """
    Filter unitigs, collapse into patterns, write outputs.

    Returns the path to the ML-ready matrix (isolates × patterns).
    """
    if min_present < 1:
        die("--min-present must be >= 1")
    if min_absent < 0:
        die("--min-absent must be >= 0")

    outdir.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.md5 if hash_algo == "md5" else hashlib.sha1

    patterns_rtab_plain = outdir / f"{prefix}.rtab"
    patterns_rtab_gz = outdir / f"{prefix}.rtab.gz"
    ml_matrix_plain = outdir / f"{prefix}.samples.tsv"
    ml_matrix_gz = outdir / f"{prefix}.samples.tsv.gz"
    pattern_map_path = outdir / f"{prefix}.pattern_map.tsv"
    pattern_stats_path = outdir / f"{prefix}.pattern_stats.tsv"
    summary_path = outdir / f"{prefix}.summary.txt"

    sparse_long_plain = outdir / f"{prefix}.samples.long.tsv"
    sparse_long_gz = outdir / f"{prefix}.samples.long.tsv.gz"

    # ── pattern stores ──────────────────────────────────────────────
    sig_to_pid: Dict[str, str] = {}
    pid_to_bits: Dict[str, bytes] = {}
    pid_to_prev: Dict[str, int] = {}
    pid_to_unitigs: Dict[str, List[str]] = defaultdict(list)

    total_unitigs = 0
    nonbinary_rows = 0
    dropped_low_present = 0
    dropped_low_absent = 0
    kept_after_filters = 0

    # ── single-pass read ────────────────────────────────────────────
    with _open_maybe_gz(input_path, "rt") as fh:
        header = fh.readline().rstrip("\n")
        if not header:
            die("Empty input file")

        cols = header.split("\t")
        sample_names = [clean_sample_name(x) for x in cols[1:]]
        n_samples = len(sample_names)

        for line_no, line in enumerate(fh, start=2):
            if not line.strip():
                continue
            total_unitigs += 1
            parts = line.rstrip("\n").split("\t")
            unitig_id = parts[0]

            try:
                vals = [int(x) for x in parts[1:]]
            except ValueError:
                die(f"Non-integer value at line {line_no}")

            if force_binary:
                vals01 = [1 if v > 0 else 0 for v in vals]
            else:
                vals01 = vals
                if not all(v in (0, 1) for v in vals01):
                    nonbinary_rows += 1

            prev = sum(vals01)
            ok, reason = _passes_filters(prev, n_samples, min_present, min_absent)
            if not ok:
                if reason == "low_present":
                    dropped_low_present += 1
                else:
                    dropped_low_absent += 1
                continue

            kept_after_filters += 1
            packed = _pack_bits(vals01)
            sig = hasher(packed).hexdigest()

            if sig not in sig_to_pid:
                pid = f"P{len(sig_to_pid) + 1:07d}"
                sig_to_pid[sig] = pid
                pid_to_bits[pid] = packed
                pid_to_prev[pid] = prev
            else:
                pid = sig_to_pid[sig]

            pid_to_unitigs[pid].append(unitig_id)

    n_patterns = len(sig_to_pid)
    print(
        f"[INFO] {total_unitigs} unitigs -> "
        f"{kept_after_filters} after filter -> "
        f"{n_patterns} patterns"
    )

    # ── pattern_map.tsv ─────────────────────────────────────────────
    with open(pattern_map_path, "w") as out:
        out.write("pattern_id\tunitig_id\n")
        for pid in sorted(pid_to_unitigs):
            for uid in pid_to_unitigs[pid]:
                out.write(f"{pid}\t{uid}\n")

    # ── pattern_stats.tsv ───────────────────────────────────────────
    with open(pattern_stats_path, "w") as out:
        out.write("pattern_id\tprevalence\tn_unitigs_in_pattern\n")
        for pid in sorted(pid_to_unitigs):
            out.write(f"{pid}\t{pid_to_prev[pid]}\t{len(pid_to_unitigs[pid])}\n")

    # ── patterns.rtab  (patterns × samples) ─────────────────────────
    with open(patterns_rtab_plain, "w") as out:
        out.write("pattern_id\t" + "\t".join(sample_names) + "\n")
        for pid in sorted(pid_to_bits):
            row = _unpack_bits(pid_to_bits[pid], n_samples)
            out.write(pid + "\t" + "\t".join(str(v) for v in row) + "\n")
    _gzip_companion(patterns_rtab_plain, patterns_rtab_gz)

    # ── ML-ready matrix  (isolates × patterns) ──────────────────────
    pids_sorted = sorted(pid_to_bits.keys())
    with open(ml_matrix_plain, "w") as out:
        out.write("isolate\t" + "\t".join(pids_sorted) + "\n")
        for j, sname in enumerate(sample_names):
            row = [sname]
            for pid in pids_sorted:
                b = pid_to_bits[pid][j // 8]
                v = 1 if (b >> (j % 8)) & 1 else 0
                row.append(str(v))
            out.write("\t".join(row) + "\n")
    _gzip_companion(ml_matrix_plain, ml_matrix_gz)

    # ── optional sparse long format ─────────────────────────────────
    if write_sparse_long:
        with open(sparse_long_plain, "w") as out:
            out.write("isolate\tpattern_id\tvalue\n")
            for pid in sorted(pid_to_bits):
                packed = pid_to_bits[pid]
                for j in _iter_ones(packed, n_samples):
                    out.write(f"{sample_names[j]}\t{pid}\t1\n")
        _gzip_companion(sparse_long_plain, sparse_long_gz)

    # ── summary ─────────────────────────────────────────────────────
    sizes = [len(pid_to_unitigs[pid]) for pid in pid_to_unitigs]
    size_counts = Counter(sizes)
    n_patterns_gt1 = sum(1 for s in sizes if s > 1)
    n_collapsed = sum(s - 1 for s in sizes if s > 1)
    overall_pct = (1 - n_patterns / total_unitigs) * 100 if total_unitigs else 0.0
    filter_pct = (kept_after_filters / total_unitigs) * 100 if total_unitigs else 0.0
    collapse_pct = (
        (1 - n_patterns / kept_after_filters) * 100 if kept_after_filters else 0.0
    )
    max_allowed = n_samples - min_absent if min_absent > 0 else n_samples

    with open(summary_path, "w") as out:
        out.write("Unitig -> Pattern processing summary\n")
        out.write("=" * 40 + "\n\n")

        out.write("Inputs\n------\n")
        out.write(f"Input counts file: {input_path}\n")
        out.write(f"Output directory:  {outdir}\n")
        out.write(f"Samples (columns): {n_samples}\n\n")

        out.write("Filtering rules\n---------------\n")
        out.write(f"--min-present: {min_present}\n")
        out.write(f"--min-absent:  {min_absent}\n")
        out.write(f"  keep if prevalence >= {min_present}\n")
        out.write(f"  keep if prevalence <= {max_allowed}\n\n")

        out.write("Row counts\n----------\n")
        out.write(f"Total unitigs read:       {total_unitigs}\n")
        out.write(f"Non-binary rows:          {nonbinary_rows}\n")
        out.write(f"Dropped (too rare):       {dropped_low_present}\n")
        out.write(f"Dropped (too common):     {dropped_low_absent}\n")
        out.write(f"Kept after filters:       {kept_after_filters}\n")
        out.write(f"Filter retention:         {filter_pct:.2f}%\n\n")

        out.write("Pattern collapsing\n------------------\n")
        out.write(f"Unique patterns:          {n_patterns}\n")
        out.write(f"Patterns with >1 unitig:  {n_patterns_gt1}\n")
        out.write(f"Unitigs collapsed away:   {n_collapsed}\n")
        out.write(f"Collapse reduction:       {collapse_pct:.2f}%\n")
        out.write(f"Overall reduction:        {overall_pct:.2f}%\n\n")

        out.write("Pattern size distribution\n-------------------------\n")
        out.write("n_unitigs\tcount\n")
        for k in sorted(size_counts):
            out.write(f"{k}\t{size_counts[k]}\n")

    ml_matrix_path = ml_matrix_gz if gzip_outputs else ml_matrix_plain

    print(f"[DONE] Pattern matrix:  {patterns_rtab_plain}  (+.gz)")
    print(f"[DONE] ML-ready matrix: {ml_matrix_plain}  (+.gz)")
    print(f"[DONE] Summary:         {summary_path}")

    return ml_matrix_path


# ── CLI ─────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Step 3: Filter unitigs by prevalence and collapse "
            "perfectly co-occurring unitigs into patterns."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {__version__}",
    )

    ap.add_argument(
        "--input", required=True, type=Path,
        help="Input counts.rtab(.gz) from step 2 (unitigs × samples).",
    )
    ap.add_argument(
        "-o", "--outdir", required=True, type=Path,
        help="Output directory for pattern files.",
    )
    ap.add_argument(
        "--min-present", type=int, default=1,
        help="Keep unitigs present in >= K samples (default: 1).\n"
             "Use 2 to drop singletons.",
    )
    ap.add_argument(
        "--min-absent", type=int, default=0,
        help="Keep unitigs absent in >= A samples (default: 0).\n"
             "Use 2 to drop near-constant features.",
    )
    ap.add_argument(
        "--prefix", default="patterns",
        help="Filename prefix for outputs (default: patterns).",
    )
    ap.add_argument(
        "--force-binary", action="store_true",
        help="Convert any value >0 to 1 (useful if counts are not 0/1).",
    )
    ap.add_argument(
        "--hash", default="md5", choices=["md5", "sha1"],
        help="Hash for pattern signatures (default: md5).",
    )
    ap.add_argument(
        "--write-sparse-long", action="store_true",
        help="Also write sparse long format (isolate, pattern_id, 1).",
    )
    ap.add_argument(
        "--gzip-outputs", action="store_true",
        help="Gzip large matrix outputs.",
    )

    args = ap.parse_args(argv)

    run(
        input_path=args.input,
        outdir=args.outdir,
        min_present=args.min_present,
        min_absent=args.min_absent,
        prefix=args.prefix,
        force_binary=args.force_binary,
        hash_algo=args.hash,
        write_sparse_long=args.write_sparse_long,
        gzip_outputs=args.gzip_outputs,
    )


if __name__ == "__main__":
    main()
