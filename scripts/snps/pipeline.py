#!/usr/bin/env python3
"""
SNP pipeline: Snippy calling -> matrix building -> site filtering.

Two steps:
  Step 1 (call)   Run Snippy per isolate in parallel, extract variants by
                   INFO TYPE (default: snp, ins, del), write per-isolate TSVs.
  Step 2 (matrix) Combine per-isolate TSVs into a presence/absence matrix,
                   apply site-level filters (--min-present, --min-absent),
                   and optionally collapse co-occurring SNPs into patterns.

Usage:
  python scripts/snps/pipeline.py \\
      --infile assemblies_input.tsv -r ref.fasta \\
      -o snp_outputs/ -t 64 --min-present 2 --min-absent 2

The pipeline auto-partitions: each Snippy job gets 4 CPUs by default,
so with -t 64 it runs 16 isolates in parallel.  Graph/matrix steps use
a single thread and are I/O-bound.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import FrozenSet, List, Tuple


sys.path.insert(0, str(Path(__file__).resolve().parent))

import call as call_mod  # noqa: E402
import matrix as matrix_mod  # noqa: E402

__version__ = "2.0.0"

THREADS_PER_SNIPPY = 4


def _fmt_elapsed(secs: float) -> str:
    m, s = divmod(int(secs), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s"


def run(
    *,
    items: List[Tuple[str, Path]],
    ref_path: Path,
    outdir: Path,
    threads: int = 4,
    freq_threshold: float = 0.8,
    allowed_types: FrozenSet[str] = call_mod.DEFAULT_VARIANT_TYPES,
    min_present: int = 1,
    min_absent: int = 0,
    collapse: bool = True,
    prefix: str = "snp_matrix",
    keep_tmp: bool = False,
    resume: bool = False,
) -> Path:
    """Run the full SNP pipeline. Returns path to the ML-ready matrix."""

    calls_dir = outdir / "calls"
    matrix_dir = outdir / "matrix"

    tpj = THREADS_PER_SNIPPY
    jobs = max(1, threads // tpj)

    # ── Step 1: Snippy calling ───────────────────────────────────────
    print("=" * 60)
    print(f"  Step 1/2: Snippy SNP calling ({len(items)} isolates)")
    print(f"            {jobs} parallel jobs x {tpj} cpus/job")
    print("=" * 60)

    t0 = time.time()
    call_mod.run(
        items=items,
        ref_path=ref_path,
        outdir=calls_dir,
        threads=threads,
        jobs=jobs,
        threads_per_job=tpj,
        freq_threshold=freq_threshold,
        allowed_types=allowed_types,
        keep_tmp=keep_tmp,
        resume=resume,
    )
    t_call = time.time() - t0
    print(f"\n  Step 1 completed in {_fmt_elapsed(t_call)}\n")

    # ── Step 2: Matrix + filtering ───────────────────────────────────
    print("=" * 60)
    print("  Step 2/2: Build SNP matrix + filter + collapse")
    print("=" * 60)

    # Collect all per-isolate SNP files
    from typing import Dict, Set
    isolate_snps: Dict[str, Set[str]] = {}
    for fp in sorted(calls_dir.glob("*.snps.filtered.tsv")):
        iso = fp.name.replace(".snps.filtered.tsv", "")
        isolate_snps[iso] = matrix_mod.read_filtered_snps(fp)

    if not isolate_snps:
        print("[ERROR] No per-isolate SNP files found in calls/", file=sys.stderr)
        sys.exit(1)

    t0 = time.time()
    ml_path = matrix_mod.run(
        isolate_snps=isolate_snps,
        outdir=matrix_dir,
        prefix=prefix,
        min_present=min_present,
        min_absent=min_absent,
        collapse=collapse,
    )
    t_mat = time.time() - t0
    print(f"\n  Step 2 completed in {_fmt_elapsed(t_mat)}\n")

    # ── Summary ──────────────────────────────────────────────────────
    print("=" * 60)
    print("  Pipeline complete!")
    print(f"    Step 1 (snippy):  {_fmt_elapsed(t_call)}")
    print(f"    Step 2 (matrix):  {_fmt_elapsed(t_mat)}")
    print(f"    Total:            {_fmt_elapsed(t_call + t_mat)}")
    print(f"    ML-ready matrix:  {ml_path}")
    print("=" * 60)

    return ml_path


# ── CLI ──────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="SNP pipeline: Snippy calling -> matrix -> filtering.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("-V", "--version", action="version",
                    version=f"%(prog)s {__version__}")

    inp = ap.add_mutually_exclusive_group(required=True)
    inp.add_argument("--indir", type=Path,
                     help="Directory of assemblies (.fa/.fasta/.fna[.gz]).")
    inp.add_argument("--infile", type=Path,
                     help="TSV (no header): isolate<TAB>path_to_assembly")

    ap.add_argument("-r", "--ref", required=True, type=Path,
                    help="Reference genome FASTA.")
    ap.add_argument("-o", "--outdir", required=True, type=Path,
                    help="Output root directory.")
    ap.add_argument("-t", "--threads", type=int, default=4,
                    help="Total threads (auto-partitioned for Step 1).")
    ap.add_argument("--freq-threshold", type=float, default=0.8,
                    help="AF filter on top of snps.filt.vcf (default: 0.8).")
    ap.add_argument(
        "--only-snps", action="store_true",
        help="Keep only TYPE=snp (default: snp, ins, del).",
    )
    ap.add_argument(
        "--variant-types",
        metavar="LIST",
        help="Comma-separated INFO TYPE list (overrides default), e.g.\n"
             "snp,mnp,ins,del,complex",
    )
    ap.add_argument("--min-present", type=int, default=1,
                    help="Site filter: present in >= K samples (default: 1).")
    ap.add_argument("--min-absent", type=int, default=0,
                    help="Site filter: absent in >= A samples (default: 0).")
    ap.add_argument("--no-collapse", action="store_true",
                    help="Skip co-occurring SNP pattern collapsing.")
    ap.add_argument("--prefix", default="snp_matrix",
                    help="Output filename prefix (default: snp_matrix).")
    ap.add_argument("--keep-tmp", action="store_true",
                    help="Keep Snippy temp dirs.")
    ap.add_argument("--resume", action="store_true",
                    help="Resume from existing per-isolate outputs.")

    args = ap.parse_args()

    if not args.ref.is_file():
        print(f"[ERROR] Reference not found: {args.ref}", file=sys.stderr)
        sys.exit(1)

    if args.indir is not None:
        assemblies = call_mod.find_assemblies(args.indir)
        items = [(call_mod.isolate_name_from_path(p), p) for p in assemblies]
    else:
        items = call_mod.read_isolate_path_tsv(args.infile)
        for iso, p in items:
            if not p.is_file():
                print(f"[ERROR] Assembly not found for '{iso}': {p}",
                      file=sys.stderr)
                sys.exit(1)

    if args.only_snps and args.variant_types:
        print("[ERROR] Use only one of --only-snps and --variant-types",
              file=sys.stderr)
        sys.exit(1)

    if args.variant_types:
        allowed = frozenset(
            x.strip().lower()
            for x in args.variant_types.split(",")
            if x.strip()
        )
        if not allowed:
            print("[ERROR] --variant-types must list at least one type",
                  file=sys.stderr)
            sys.exit(1)
    elif args.only_snps:
        allowed = call_mod.ONLY_SNPS_TYPES
    else:
        allowed = call_mod.DEFAULT_VARIANT_TYPES

    run(
        items=items,
        ref_path=args.ref,
        outdir=args.outdir,
        threads=args.threads,
        freq_threshold=args.freq_threshold,
        allowed_types=allowed,
        min_present=args.min_present,
        min_absent=args.min_absent,
        collapse=not args.no_collapse,
        prefix=args.prefix,
        keep_tmp=args.keep_tmp,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
