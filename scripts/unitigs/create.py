#!/usr/bin/env python3
"""
Step 1: Run BCALM2 per assembly to produce per-sample unitig FASTA files.

Input (one of):
  --indir   directory of genome assemblies (.fa/.fasta/.fna[.gz])
  --infile  TSV (no header): isolate<TAB>path_to_assembly

Output structure:
  OUTDIR/<isolate>/<isolate>.unitigs.fa

Optional per-isolate outputs:
  --stats       OUTDIR/<isolate>/summary.tsv
  --histogram   OUTDIR/<isolate>/histogram.tsv.gz

Defaults tuned for assemblies: --kmer-size 31, --abundance-min 1.
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

__version__ = "0.2.0"

FASTA_EXTS = (".fa", ".fasta", ".fna", ".fas")


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


def is_fasta_path(p: Path) -> bool:
    name = p.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return any(name.endswith(ext) for ext in FASTA_EXTS)


def isolate_name_from_path(p: Path) -> str:
    name = p.name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    for ext in FASTA_EXTS:
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def find_assemblies(assemblies_dir: Path) -> List[Path]:
    if not assemblies_dir.is_dir():
        die(f"Assemblies directory not found: {assemblies_dir}")
    files = sorted(
        p for p in assemblies_dir.iterdir() if p.is_file() and is_fasta_path(p)
    )
    if not files:
        die(f"No FASTA assemblies found in {assemblies_dir}")
    return files


def read_isolate_path_tsv(tsv_path: Path) -> List[Tuple[str, Path]]:
    if not tsv_path.is_file():
        die(f"Input TSV not found: {tsv_path}")
    pairs: List[Tuple[str, Path]] = []
    with open(tsv_path, "rt", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                die(f"Invalid TSV (need 2 columns) at {tsv_path}:{i}")
            isolate = parts[0].strip()
            path = Path(parts[1].strip())
            if not isolate:
                die(f"Empty isolate name at {tsv_path}:{i}")
            pairs.append((isolate, path))
    if not pairs:
        die(f"No entries in {tsv_path}")
    return pairs


# ── Unitig stats from FASTA ─────────────────────────────────────────

def compute_unitig_stats(fasta_path: Path, kmer_size: int) -> Dict:
    """
    Parse a unitig FASTA and return summary statistics + length histogram.

    Returns dict with keys:
      unitig_count, base_count, kmer_count, singletons, pct_single,
      histogram (Counter: length -> count)
    """
    lengths: List[int] = []
    seq_len = 0

    with open(fasta_path, "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                if seq_len > 0:
                    lengths.append(seq_len)
                seq_len = 0
            else:
                seq_len += len(line.rstrip("\n"))
    if seq_len > 0:
        lengths.append(seq_len)

    unitig_count = len(lengths)
    base_count = sum(lengths)
    kmer_count = sum(max(0, L - kmer_size + 1) for L in lengths)
    singletons = sum(1 for L in lengths if L == kmer_size)
    pct_single = (singletons / unitig_count * 100) if unitig_count else 0.0

    return {
        "unitig_count": unitig_count,
        "base_count": base_count,
        "kmer_count": kmer_count,
        "singletons": singletons,
        "pct_single": pct_single,
        "histogram": Counter(lengths),
    }


def write_isolate_summary(isolate_dir: Path, st: Dict) -> Path:
    """Write a single-isolate summary.tsv inside its subfolder."""
    summary_path = isolate_dir / "summary.tsv"
    with open(summary_path, "wt") as fh:
        fh.write("unitig_count\tbase_count\tkmer_count\tsingletons\tpct_single\n")
        fh.write(
            f"{st['unitig_count']}\t{st['base_count']}\t"
            f"{st['kmer_count']}\t{st['singletons']}\t{st['pct_single']:.2f}\n"
        )
    return summary_path


def write_isolate_histogram(isolate_dir: Path, st: Dict) -> Path:
    """Write a single-isolate histogram.tsv.gz inside its subfolder."""
    hist_path = isolate_dir / "histogram.tsv.gz"
    with gzip.open(hist_path, "wt") as fh:
        fh.write("length\tcount\n")
        for length in sorted(st["histogram"]):
            fh.write(f"{length}\t{st['histogram'][length]}\n")
    return hist_path


# ── BCALM2 runner ───────────────────────────────────────────────────

def run_bcalm_for_isolate(
    isolate: str,
    assembly_path: Path,
    isolate_dir: Path,
    outdir: Path,
    kmer_size: int,
    abundance_min: int,
    threads: int,
) -> Path:
    """Run BCALM2 in an isolated temp dir, return final unitigs path.

    Raises RuntimeError on failure (safe for use inside a process pool).
    """
    final_path = isolate_dir / f"{isolate}.unitigs.fa"

    with tempfile.TemporaryDirectory(dir=outdir, prefix=f"_bcalm_{isolate}_") as tmp:
        out_prefix = Path(tmp) / isolate

        cmd = [
            "bcalm",
            "-in", str(assembly_path.resolve()),
            "-out", str(out_prefix),
            "-kmer-size", str(kmer_size),
            "-abundance-min", str(abundance_min),
            "-nb-cores", str(threads),
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except FileNotFoundError:
            raise RuntimeError(
                "bcalm not found in PATH. "
                "Install: conda install -c bioconda bcalm"
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(
                f"bcalm failed for isolate '{isolate}' (exit {e.returncode}).\n"
                f"stderr: {e.stderr[:500]}"
            )

        unitigs_fa = Path(f"{out_prefix}.unitigs.fa")
        if not unitigs_fa.exists() or unitigs_fa.stat().st_size == 0:
            raise RuntimeError(f"BCALM2 produced no unitigs for '{isolate}'")

        shutil.move(str(unitigs_fa), str(final_path))

    return final_path


def _process_isolate(
    isolate: str,
    assembly_path: Path,
    outdir: Path,
    kmer_size: int,
    abundance_min: int,
    threads_per_job: int,
    resume: bool,
    do_stats: bool,
    do_histogram: bool,
) -> Tuple[str, Path, str | None]:
    """
    Self-contained worker for one isolate.

    Returns (isolate, unitig_path, error_message_or_None).
    Designed to be submitted to a ProcessPoolExecutor.
    """
    isolate_dir = outdir / isolate
    isolate_dir.mkdir(parents=True, exist_ok=True)
    final = isolate_dir / f"{isolate}.unitigs.fa"

    if resume and final.exists() and final.stat().st_size > 0:
        path = final
    else:
        try:
            path = run_bcalm_for_isolate(
                isolate, assembly_path, isolate_dir, outdir,
                kmer_size, abundance_min, threads_per_job,
            )
        except RuntimeError as exc:
            return (isolate, final, str(exc))

    if do_stats or do_histogram:
        st = compute_unitig_stats(path, kmer_size)
        if do_stats:
            write_isolate_summary(isolate_dir, st)
        if do_histogram:
            write_isolate_histogram(isolate_dir, st)

    return (isolate, path, None)


# ── Public API ──────────────────────────────────────────────────────

def run(
    *,
    indir: Path | None = None,
    infile: Path | None = None,
    outdir: Path,
    kmer_size: int = 31,
    abundance_min: int = 1,
    threads: int = 1,
    jobs: int = 1,
    resume: bool = False,
    stats: bool = False,
    histogram: bool = False,
) -> List[Tuple[str, Path]]:
    """
    Run BCALM2 per assembly. Returns [(isolate, unitig_fasta_path), ...].

    When *jobs* > 1, isolates are processed in parallel using a
    ProcessPoolExecutor.  Each worker gets *threads* CPU threads for
    its BCALM2 invocation.  For assemblies, ``jobs=N, threads=1`` is
    typically faster than ``jobs=1, threads=N`` (see benchmarks in README).
    """
    if (indir is None) == (infile is None):
        die("Provide exactly one of --indir or --infile")

    items: List[Tuple[str, Path]] = []
    if indir is not None:
        assemblies = find_assemblies(indir)
        items = [(isolate_name_from_path(p), p) for p in assemblies]
        print(f"[INFO] Found {len(items)} assemblies in {indir}")
    else:
        items = read_isolate_path_tsv(infile)
        for iso, p in items:
            if not p.is_file():
                die(f"Assembly not found for '{iso}': {p}")
        print(f"[INFO] Found {len(items)} assemblies in {infile}")

    outdir.mkdir(parents=True, exist_ok=True)

    if jobs > 1:
        print(
            f"[INFO] BCALM2: k={kmer_size}, abundance-min={abundance_min}, "
            f"jobs={jobs}, threads-per-job={threads}"
        )
    else:
        print(f"[INFO] BCALM2: k={kmer_size}, abundance-min={abundance_min}, threads={threads}")
    if stats:
        print("[INFO] Per-isolate stats enabled  (summary.tsv)")
    if histogram:
        print("[INFO] Per-isolate histograms enabled (histogram.tsv.gz)")

    results: List[Tuple[str, Path]] = []
    errors: List[str] = []

    if jobs <= 1:
        # ── serial path (original behaviour) ────────────────────────
        for isolate, asm in items:
            existing = outdir / isolate / f"{isolate}.unitigs.fa"
            was_present = existing.exists() and existing.stat().st_size > 0
            iso, path, err = _process_isolate(
                isolate, asm, outdir, kmer_size, abundance_min,
                threads, resume, stats, histogram,
            )
            if err:
                die(err)
            tag = "SKIP" if (resume and was_present) else "DONE"
            print(f"[{tag}] {iso} -> {iso}/{path.name}")
            results.append((iso, path))
    else:
        # ── parallel path ───────────────────────────────────────────
        done_count = 0
        total = len(items)

        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {
                pool.submit(
                    _process_isolate,
                    isolate, asm, outdir, kmer_size, abundance_min,
                    threads, resume, stats, histogram,
                ): isolate
                for isolate, asm in items
            }

            for future in as_completed(futures):
                done_count += 1
                iso, path, err = future.result()
                if err:
                    errors.append(f"{iso}: {err}")
                    print(f"[FAIL] {iso} ({done_count}/{total})", flush=True)
                else:
                    results.append((iso, path))
                    print(f"[DONE] {iso} ({done_count}/{total})", flush=True)

        if errors:
            print(f"\n[ERROR] {len(errors)} isolate(s) failed:", file=sys.stderr)
            for e in errors:
                print(f"  {e}", file=sys.stderr)
            die(f"Aborting: {len(errors)}/{total} isolates failed")

    print(f"[INFO] Unitigs created for {len(results)} isolates -> {outdir}")
    return results


# ── CLI ─────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Step 1: Run BCALM2 per assembly to generate unitig FASTA files.",
    )
    ap.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {__version__}",
    )

    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument(
        "--indir", type=Path,
        help="Directory of genome assemblies (.fa/.fasta/.fna[.gz]).",
    )
    grp.add_argument(
        "--infile", type=Path,
        help="TSV (no header): isolate<TAB>path_to_assembly.",
    )

    ap.add_argument(
        "-o", "--outdir", required=True, type=Path,
        help="Output directory (creates <isolate>/ subfolders).",
    )
    ap.add_argument(
        "-k", "--kmer-size", type=int, default=31,
        help="k-mer size for BCALM2 (default: 31).",
    )
    ap.add_argument(
        "-a", "--abundance-min", type=int, default=1,
        help="Minimum k-mer abundance (default: 1, appropriate for assemblies).",
    )
    ap.add_argument(
        "-j", "--jobs", type=int, default=1,
        help="Number of isolates to process in parallel (default: 1).\n"
             "For assemblies, --jobs N --threads-per-job 1 is typically\n"
             "faster than --jobs 1 --threads-per-job N.",
    )
    ap.add_argument(
        "-t", "--threads-per-job", type=int, default=1,
        help="CPU threads per BCALM2 invocation (default: 1).",
    )
    ap.add_argument(
        "--resume", action="store_true",
        help="Skip isolates whose output unitig file already exists.",
    )
    ap.add_argument(
        "--stats", action="store_true", default=False,
        help="Write per-isolate summary.tsv (unitig_count, base_count, "
             "kmer_count, singletons, pct_single).",
    )
    ap.add_argument(
        "--no-stats", dest="stats", action="store_false",
        help="Disable per-isolate summary (default).",
    )
    ap.add_argument(
        "--histogram", action="store_true", default=False,
        help="Write per-isolate histogram.tsv.gz (unitig length distribution).",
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
    if args.jobs < 1:
        die("--jobs must be >= 1")
    if args.threads_per_job < 1:
        die("--threads-per-job must be >= 1")

    run(
        indir=args.indir,
        infile=args.infile,
        outdir=args.outdir,
        kmer_size=args.kmer_size,
        abundance_min=args.abundance_min,
        jobs=args.jobs,
        threads=args.threads_per_job,
        resume=args.resume,
        stats=args.stats,
        histogram=args.histogram,
    )


if __name__ == "__main__":
    main()
