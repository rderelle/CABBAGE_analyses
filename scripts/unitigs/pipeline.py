#!/usr/bin/env python3
"""
Unitig pipeline: assemblies -> unitig FASTAs -> coloured dBG -> pattern matrix.

Chains all three steps in sequence:
  1) create   – BCALM2 per assembly          -> <outdir>/unitigs/
  2) graph    – unitig-caller build + query   -> <outdir>/graph/
                (saves graph + feature FASTA by default for validation)
  3) patterns – filter + collapse             -> <outdir>/patterns/

Usage:
  python scripts/unitigs/pipeline.py \\
      --indir assemblies/ -o unitig_output/ -t 48 \\
      --min-present 2 --min-absent 2

  python scripts/unitigs/pipeline.py \\
      --infile assemblies.tsv -o unitig_output/ -t 48
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow imports of sibling modules regardless of how the script is invoked
sys.path.insert(0, str(Path(__file__).resolve().parent))

from create import run as run_create      # noqa: E402
from graph import run as run_graph        # noqa: E402
from patterns import run as run_patterns  # noqa: E402

__version__ = "0.1.0"

_BCALM_THREADS_PER_JOB = 4


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


def _partition_threads(total_threads: int) -> tuple[int, int]:
    """
    Split *total_threads* into (jobs, threads_per_job) for BCALM2.

    Benchmarks show BCALM2 on small assemblies (~5 MB) gains ~2.4x from
    _BCALM_THREADS_PER_JOB threads but almost nothing beyond that.  Saturating CPUs with many
    single-or-few-threaded parallel jobs is faster than few highly-threaded
    sequential jobs.

    Strategy: give each BCALM2 invocation up to _BCALM_THREADS_PER_JOB threads,
    then run as many concurrent jobs as fit in the budget.
    """
    tpj = min(_BCALM_THREADS_PER_JOB, total_threads)
    jobs = max(1, total_threads // tpj)
    return jobs, tpj


def run(
    *,
    indir: Path | None = None,
    infile: Path | None = None,
    outdir: Path,
    kmer_size: int = 31,
    abundance_min: int = 1,
    threads: int = 1,
    resume: bool = False,
    stats: bool = False,
    histogram: bool = False,
    save_graph: bool = True,
    min_present: int = 1,
    min_absent: int = 0,
    query: Path | None = None,
    force_binary: bool = False,
    gzip_outputs: bool = False,
    prefix: str = "patterns",
) -> Path:
    """
    Run the full unitig pipeline.  Returns path to the ML-ready matrix.

    *threads* is the total CPU budget.  Step 1 auto-partitions into
    parallel BCALM2 jobs; steps 2-3 use the full thread count.
    """
    outdir.mkdir(parents=True, exist_ok=True)

    unitigs_dir = outdir / "unitigs"
    graph_dir = outdir / "graph"
    patterns_dir = outdir / "patterns"

    # ── Step 1: Create per-sample unitigs ───────────────────────────
    create_jobs, create_tpj = _partition_threads(threads)

    print("\n" + "=" * 60)
    print(" STEP 1 / 3 : BCALM2 — unitig creation")
    print("=" * 60)
    if create_jobs > 1:
        print(
            f"  (auto-parallel: {create_jobs} jobs x "
            f"{create_tpj} threads each from {threads} total)\n"
        )
    else:
        print()

    run_create(
        indir=indir,
        infile=infile,
        outdir=unitigs_dir,
        kmer_size=kmer_size,
        abundance_min=abundance_min,
        threads=create_tpj,
        jobs=create_jobs,
        resume=resume,
        stats=stats,
        histogram=histogram,
    )

    # ── Step 2: Build graph + query P/A ─────────────────────────────
    print("\n" + "=" * 60)
    print(" STEP 2 / 3 : unitig-caller — graph + presence/absence")
    print("=" * 60 + "\n")

    rtab_path = run_graph(
        indir=unitigs_dir,
        outdir=graph_dir,
        kmer_size=kmer_size,
        threads=threads,
        query=query,
        resume=resume,
        write_graph=save_graph,
    )

    # ── Step 3: Filter + collapse into patterns ─────────────────────
    print("\n" + "=" * 60)
    print(" STEP 3 / 3 : pattern filtering + collapsing")
    print("=" * 60 + "\n")

    ml_matrix = run_patterns(
        input_path=rtab_path,
        outdir=patterns_dir,
        min_present=min_present,
        min_absent=min_absent,
        prefix=prefix,
        force_binary=force_binary,
        gzip_outputs=gzip_outputs,
    )

    # ── Summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(" PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\n  Per-sample unitigs : {unitigs_dir}/")
    print(f"  Graph + counts     : {graph_dir}/")
    if save_graph:
        print("  Graph saved (GFA + colours) for future querying")
    print(f"  Feature unitigs    : {graph_dir / 'calls.unitigs.fa'}")
    print(f"  Patterns           : {patterns_dir}/")
    print(f"\n  ML-ready matrix    : {ml_matrix}\n")

    return ml_matrix


# ── CLI ─────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Full unitig pipeline: assemblies -> BCALM2 -> "
            "coloured dBG -> filtered pattern matrix."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {__version__}",
    )

    # ── input ───────────────────────────────────────────────────────
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument(
        "--indir", type=Path,
        help="Directory of genome assemblies (.fa/.fasta/.fna[.gz]).",
    )
    grp.add_argument(
        "--infile", type=Path,
        help="TSV (no header): isolate<TAB>path_to_assembly.",
    )

    # ── output ──────────────────────────────────────────────────────
    ap.add_argument(
        "-o", "--outdir", required=True, type=Path,
        help="Root output directory (subdirs: unitigs/, graph/, patterns/).",
    )

    # ── BCALM2 params (step 1) ─────────────────────────────────────
    ap.add_argument(
        "-k", "--kmer-size", type=int, default=31,
        help="k-mer size for BCALM2 and Bifrost (default: 31).",
    )
    ap.add_argument(
        "-a", "--abundance-min", type=int, default=1,
        help="Minimum k-mer abundance for BCALM2 (default: 1).",
    )
    ap.add_argument(
        "-t", "--threads", type=int, default=1,
        help="Total CPU threads (default: 1).  Step 1 auto-parallelises\n"
             "isolates; steps 2-3 use all threads for unitig-caller.",
    )

    # ── graph params (step 2) ──────────────────────────────────────
    ap.add_argument(
        "--query", type=Path, default=None,
        help="External unitig FASTA to query against the graph\n"
             "(default: use the graph's own unitigs).",
    )

    ap.add_argument(
        "--save-graph", action="store_true", default=True,
        help="Save the Bifrost graph (GFA + colours) + feature FASTA\n"
             "for future validation/querying (default: on).",
    )
    ap.add_argument(
        "--no-save-graph", dest="save_graph", action="store_false",
        help="Do not save the Bifrost graph (only keep calls.rtab).",
    )

    # ── pattern params (step 3) ────────────────────────────────────
    ap.add_argument(
        "--min-present", type=int, default=1,
        help="Keep unitigs present in >= K samples (default: 1).",
    )
    ap.add_argument(
        "--min-absent", type=int, default=0,
        help="Keep unitigs absent in >= A samples (default: 0).",
    )
    ap.add_argument(
        "--prefix", default="patterns",
        help="Filename prefix for pattern outputs (default: patterns).",
    )
    ap.add_argument(
        "--force-binary", action="store_true",
        help="Convert counts >0 to 1 before pattern collapsing.",
    )
    ap.add_argument(
        "--gzip-outputs", action="store_true",
        help="Gzip large matrix outputs.",
    )

    # ── general ─────────────────────────────────────────────────────
    ap.add_argument(
        "--resume", action="store_true",
        help="Resume: skip steps/isolates with existing outputs.",
    )
    ap.add_argument(
        "--stats", action="store_true", default=False,
        help="Write per-isolate summary.tsv in step 1.",
    )
    ap.add_argument(
        "--no-stats", dest="stats", action="store_false",
        help="Disable per-isolate summary (default).",
    )
    ap.add_argument(
        "--histogram", action="store_true", default=False,
        help="Write per-isolate histogram.tsv.gz in step 1.",
    )
    ap.add_argument(
        "--no-histogram", dest="histogram", action="store_false",
        help="Disable per-isolate histogram (default).",
    )

    args = ap.parse_args(argv)

    if args.kmer_size < 1:
        die("--kmer-size must be >= 1")
    if args.abundance_min < 1:
        die("--abundance-min must be >= 1")
    if args.threads < 1:
        die("--threads must be >= 1")

    run(
        indir=args.indir,
        infile=args.infile,
        outdir=args.outdir,
        kmer_size=args.kmer_size,
        abundance_min=args.abundance_min,
        threads=args.threads,
        resume=args.resume,
        stats=args.stats,
        histogram=args.histogram,
        save_graph=args.save_graph,
        min_present=args.min_present,
        min_absent=args.min_absent,
        query=args.query,
        force_binary=args.force_binary,
        gzip_outputs=args.gzip_outputs,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    main()
