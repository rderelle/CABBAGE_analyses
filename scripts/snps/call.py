#!/usr/bin/env python3
"""
Step 1: Run Snippy per isolate and extract filtered SNP lists.

Parallelism
-----------
Multiple isolates are processed concurrently using ProcessPoolExecutor.
Each Snippy job receives ``--threads-per-job`` CPUs (default 4).
The number of parallel jobs is ``total_threads // threads_per_job``.

VCF filtering
-------------
After Snippy finishes, ``snps.filt.vcf`` is parsed with two filters:

  1. INFO ``TYPE=`` must be in the allowed set (default: snp, ins, del —
     Snippy labels: snp, mnp, ins, del, complex).
  2. AF >= freq_threshold  (AO / DP from FORMAT field; default 0.8)

Use ``--only-snps`` for TYPE=snp only.  Override with ``--variant-types``.

The per-isolate output is ``<outdir>/<isolate>.snps.filtered.tsv`` (first
column ``snp_id`` — variant IDs ``chrom:pos:ref>alt``).

Usage (standalone):
    python scripts/snps/call.py \\
        --infile assemblies_input.tsv -r ref.fasta \\
        -o snp_out/calls -t 8
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

__version__ = "2.1.0"

# Default: SNPs + short indels (Snippy TYPE); excludes mnp/complex unless requested.
DEFAULT_VARIANT_TYPES: FrozenSet[str] = frozenset({"snp", "ins", "del"})
ONLY_SNPS_TYPES: FrozenSet[str] = frozenset({"snp"})

FASTA_EXTS = (".fa", ".fasta", ".fna", ".fas")


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


# ── IO helpers ───────────────────────────────────────────────────────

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
    files = [p for p in sorted(assemblies_dir.iterdir())
             if p.is_file() and is_fasta_path(p)]
    if not files:
        die(f"No FASTA assemblies found in {assemblies_dir}")
    return files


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
                die(f"Invalid TSV (need 2 columns) at {tsv_path}:{i}")
            isolate = parts[0].strip()
            path = Path(parts[1].strip())
            if not isolate or not parts[1].strip():
                die(f"Empty isolate/path at {tsv_path}:{i}")
            pairs.append((isolate, path))
    if not pairs:
        die(f"No entries found in {tsv_path}")
    return pairs


def decompress_if_needed(src: Path, tmp_dir: Path) -> Path:
    if not src.name.lower().endswith(".gz"):
        return src
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = tmp_dir / src.name[:-3]
    if out.exists() and out.stat().st_size > 0:
        return out
    with gzip.open(src, "rb") as fin, open(out, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    return out


# ── VCF parsing ──────────────────────────────────────────────────────

def _parse_format_sample(fmt: str, sample: str) -> Dict[str, str]:
    return dict(zip(fmt.split(":"), sample.split(":")))


def _safe_int(val: Optional[str]) -> int:
    if val in (None, ".", ""):
        return 0
    try:
        return int(val.split(",")[0])
    except ValueError:
        return 0


def _extract_type(info: str) -> str:
    """Pull TYPE=xxx from VCF INFO field."""
    for part in info.split(";"):
        if part.startswith("TYPE="):
            return part[5:]
    return ""


def filtered_snps_from_vcf(
    vcf_path: Path,
    freq_threshold: float,
    *,
    allowed_types: FrozenSet[str] = DEFAULT_VARIANT_TYPES,
) -> Tuple[Set[str], int, int]:
    """Parse snps.filt.vcf, return (kept variant IDs, total rows, skipped TYPE)."""
    variants: Set[str] = set()
    total_variants = 0
    skipped_type = 0

    with open(vcf_path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue

            total_variants += 1
            chrom, pos, _id, ref, alt, _qual, _flt, info, fmt, sample = parts[:10]

            if "," in alt:
                continue

            vtype = _extract_type(info).lower()
            if vtype not in allowed_types:
                skipped_type += 1
                continue

            fmt_map = _parse_format_sample(fmt, sample)
            dp = _safe_int(fmt_map.get("DP"))
            ao = _safe_int(fmt_map.get("AO"))

            if dp <= 0:
                continue

            af = ao / dp
            if af < freq_threshold:
                continue

            variants.add(f"{chrom}:{pos}:{ref}>{alt}")

    return variants, total_variants, skipped_type


# ── Per-isolate worker ───────────────────────────────────────────────

def _process_isolate(
    isolate: str,
    assembly_path: Path,
    ref_path: Path,
    outdir: Path,
    tmp_root: Path,
    threads: int,
    freq_threshold: float,
    allowed_types: FrozenSet[str],
    keep_tmp: bool,
) -> Tuple[str, int, bool, str]:
    """
    Run Snippy for one isolate, parse VCF, write filtered TSV.
    Returns (isolate, n_snps, was_skip, error_msg).
    """
    out_filtered = outdir / f"{isolate}.snps.filtered.tsv"
    if out_filtered.exists() and out_filtered.stat().st_size > 0:
        n_existing = sum(1 for _ in open(out_filtered)) - 1
        return (isolate, n_existing, True, "")

    iso_tmp_dir = tmp_root / isolate
    if iso_tmp_dir.exists():
        shutil.rmtree(iso_tmp_dir, ignore_errors=True)

    tmp_decomp = tmp_root / "_tmp_decompressed"
    asm_for_snippy = decompress_if_needed(assembly_path, tmp_decomp)

    cmd = [
        "snippy",
        "--outdir", str(iso_tmp_dir),
        "--ref", str(ref_path),
        "--ctgs", str(asm_for_snippy),
        "--cpus", str(threads),
    ]

    try:
        subprocess.run(
            cmd, check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        return (isolate, 0, False, "snippy not found in PATH")
    except subprocess.CalledProcessError as e:
        return (isolate, 0, False, f"snippy exit code {e.returncode}")

    src_vcf = iso_tmp_dir / "snps.filt.vcf"
    if not src_vcf.exists() or src_vcf.stat().st_size == 0:
        return (isolate, 0, False, "snps.filt.vcf missing/empty")

    variants, _total, _skipped = filtered_snps_from_vcf(
        src_vcf, freq_threshold, allowed_types=allowed_types,
    )

    out_filtered.parent.mkdir(parents=True, exist_ok=True)
    with open(out_filtered, "w") as out:
        out.write("snp_id\n")
        for s in sorted(variants):
            out.write(s + "\n")

    if not keep_tmp:
        shutil.rmtree(iso_tmp_dir, ignore_errors=True)

    return (isolate, len(variants), False, "")


# ── Public entry point ───────────────────────────────────────────────

def run(
    *,
    items: List[Tuple[str, Path]],
    ref_path: Path,
    outdir: Path,
    threads: int = 4,
    jobs: int = 1,
    threads_per_job: int = 4,
    freq_threshold: float = 0.8,
    allowed_types: FrozenSet[str] = DEFAULT_VARIANT_TYPES,
    keep_tmp: bool = False,
    resume: bool = False,
) -> Path:
    """
    Run Snippy in parallel for all isolates.

    Returns outdir (containing <isolate>.snps.filtered.tsv files).
    """
    outdir.mkdir(parents=True, exist_ok=True)
    tmp_root = outdir / "_snippy_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)

    todo = []
    for isolate, asm in items:
        out_filtered = outdir / f"{isolate}.snps.filtered.tsv"
        if resume and out_filtered.exists() and out_filtered.stat().st_size > 0:
            print(f"[SKIP] {isolate}")
            continue
        todo.append((isolate, asm))

    if not todo:
        print("[INFO] All isolates already processed, nothing to do.")
        return outdir

    print(f"[INFO] {len(todo)} isolates to process ({len(items) - len(todo)} skipped)")
    print(f"[INFO] Parallel jobs: {jobs}, threads/job: {threads_per_job}")
    type_str = ",".join(sorted(allowed_types))
    print(f"[INFO] Variant TYPE filter: {{{type_str}}}  AF>={freq_threshold}")

    completed = 0
    failed: List[Tuple[str, str]] = []

    if jobs <= 1:
        for isolate, asm in todo:
            iso, n, skip, err = _process_isolate(
                isolate, asm, ref_path, outdir, tmp_root,
                threads_per_job, freq_threshold, allowed_types, keep_tmp,
            )
            completed += 1
            if err:
                failed.append((iso, err))
                print(f"[FAIL] {iso}: {err}  ({completed}/{len(todo)})")
            else:
                tag = "SKIP" if skip else "DONE"
                print(f"[{tag}] {iso}: {n} variants  ({completed}/{len(todo)})")
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = {}
            for isolate, asm in todo:
                fut = pool.submit(
                    _process_isolate,
                    isolate, asm, ref_path, outdir, tmp_root,
                    threads_per_job, freq_threshold, allowed_types, keep_tmp,
                )
                futures[fut] = isolate

            for fut in as_completed(futures):
                completed += 1
                iso, n, skip, err = fut.result()
                if err:
                    failed.append((iso, err))
                    print(f"[FAIL] {iso}: {err}  ({completed}/{len(todo)})")
                else:
                    tag = "SKIP" if skip else "DONE"
                    print(f"[{tag}] {iso}: {n} variants  ({completed}/{len(todo)})")

    if not keep_tmp and tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)

    if failed:
        print(f"\n[WARN] {len(failed)} isolates failed:")
        for iso, err in failed:
            print(f"  {iso}: {err}")

    return outdir


# ── CLI ──────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Step 1: Run Snippy per isolate (parallel) with VCF TYPE filtering.",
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
                    help="Output directory for per-isolate filtered SNP TSVs.")
    ap.add_argument("-t", "--threads", type=int, default=4,
                    help="Total threads available (default: 4).")
    ap.add_argument("-j", "--jobs", type=int, default=None,
                    help="Parallel jobs (default: threads // threads-per-job).")
    ap.add_argument("--threads-per-job", type=int, default=4,
                    help="CPUs per Snippy instance (default: 4).")
    ap.add_argument("--freq-threshold", type=float, default=0.8,
                    help="Allele freq filter: AO/DP >= val (default: 0.8).\n"
                         "Use 0.0 to keep all passing variants (e.g. very low-coverage\n"
                         "assembly pseudo-reads).")
    ap.add_argument(
        "--only-snps", action="store_true",
        help="Keep only TYPE=snp (default: snp, ins, del).",
    )
    ap.add_argument(
        "--variant-types",
        metavar="LIST",
        help="Override allowed INFO TYPE values, comma-separated, e.g.\n"
             "snp,mnp,ins,del,complex.  Implies --only-snps is ignored.",
    )
    ap.add_argument("--resume", action="store_true",
                    help="Skip isolates with existing output.")
    ap.add_argument("--keep-tmp", action="store_true",
                    help="Keep Snippy temp directories (debug).")

    args = ap.parse_args(argv)

    if args.indir is not None:
        assemblies = find_assemblies(args.indir)
        items = [(isolate_name_from_path(p), p) for p in assemblies]
    else:
        items = read_isolate_path_tsv(args.infile)
        for iso, p in items:
            if not p.is_file():
                die(f"Assembly not found for '{iso}': {p}")

    tpj = args.threads_per_job
    jobs = args.jobs if args.jobs is not None else max(1, args.threads // tpj)

    print(f"[INFO] {len(items)} assemblies, ref={args.ref.name}")

    if args.only_snps and args.variant_types:
        die("Use only one of --only-snps and --variant-types")

    if args.variant_types:
        allowed = frozenset(
            x.strip().lower()
            for x in args.variant_types.split(",")
            if x.strip()
        )
        if not allowed:
            die("--variant-types must list at least one type")
    elif args.only_snps:
        allowed = ONLY_SNPS_TYPES
    else:
        allowed = DEFAULT_VARIANT_TYPES

    run(
        items=items,
        ref_path=args.ref,
        outdir=args.outdir,
        threads=args.threads,
        jobs=jobs,
        threads_per_job=tpj,
        freq_threshold=args.freq_threshold,
        allowed_types=allowed,
        keep_tmp=args.keep_tmp,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
