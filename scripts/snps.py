#!/usr/bin/env python3
"""
Batch SNP calling with Snippy + filtered SNP presence/absence matrix.

Subcommands:

  1) call
     - Run snippy per isolate (temporary per-isolate folder OUTDIR/_snippy_tmp/<isolate>)
     - Parse snps.filt.vcf, write OUTDIR/<isolate>.snps.filtered.tsv
     - Delete the temporary snippy folder for that isolate (unless --keep-tmp)

  2) matrix
     - From a directory: read INDIR/*.snps.filtered.tsv
       OR
     - From an infile TSV: read exactly the files listed in the TSV (col1 isolate, col2 path)
     - Write SNP presence/absence matrix

Filters (AO/DP-only from FORMAT):
  Keep biallelic sites (ALT has no comma) with:
      AF = AO / DP  >= freq_threshold
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

__version__ = "1.0.0"

FASTA_EXTS = (".fa", ".fasta", ".fna", ".fas")


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


def is_fasta_path(p: Path) -> bool:
    name = p.name.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return name.endswith(FASTA_EXTS)


def isolate_name_from_path(p: Path) -> str:
    name = p.name
    if name.lower().endswith(".gz"):
        name = name[:-3]
    for ext in FASTA_EXTS:
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return Path(name).stem


def ensure_outdir_for_call(outdir: Path, resume: bool) -> None:
    if outdir.exists():
        if not outdir.is_dir():
            die(f"Output path exists but is not a directory: {outdir}")
        if not resume:
            die(f"Output directory already exists: {outdir} (use --resume to continue)")
    else:
        outdir.mkdir(parents=True, exist_ok=False)


def ensure_outdir_for_matrix(outdir: Path) -> None:
    if not outdir.exists() or not outdir.is_dir():
        die(f"Output directory not found or not a directory: {outdir}")


def find_assemblies(assemblies_dir: Path) -> List[Path]:
    if not assemblies_dir.is_dir():
        die(f"Assemblies directory not found or not a directory: {assemblies_dir}")

    files = [p for p in sorted(assemblies_dir.iterdir()) if p.is_file() and is_fasta_path(p)]
    if not files:
        die(f"No FASTA assemblies found in {assemblies_dir} (expected .fa/.fasta/.fna[.gz])")
    return files


def read_isolate_path_tsv(tsv_path: Path) -> List[Tuple[str, Path]]:
    """
    TSV without header:
      col1 = isolate name
      col2 = file path
    """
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
            if not parts[1].strip():
                die(f"Empty path at {tsv_path}:{i}")
            pairs.append((isolate, path))

    if not pairs:
        die(f"No entries found in {tsv_path}")
    return pairs


def decompress_if_needed(src: Path, tmp_dir: Path) -> Path:
    """Decompress .gz to a temp file (robust across Snippy builds)."""
    if not src.name.lower().endswith(".gz"):
        return src

    tmp_dir.mkdir(parents=True, exist_ok=True)
    out = tmp_dir / src.name[:-3]  # drop .gz

    if out.exists() and out.stat().st_size > 0:
        return out

    with gzip.open(src, "rb") as fin, open(out, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    return out


def run_snippy_for_isolate(
    isolate: str,
    assembly_path: Path,
    ref_path: Path,
    tmp_root: Path,
    threads: int,
) -> Path:
    """
    Run snippy for one isolate in a TEMP folder.

    Returns the temp isolate directory: tmp_root/<isolate>
    """
    iso_tmp_dir = tmp_root / isolate
    snps_filt_vcf = iso_tmp_dir / "snps.filt.vcf"

    if iso_tmp_dir.exists():
        shutil.rmtree(iso_tmp_dir, ignore_errors=True)

    tmp_decomp = tmp_root / "_tmp_decompressed"
    asm_for_snippy = decompress_if_needed(assembly_path, tmp_decomp)

    cmd = [
        "snippy",
        "--outdir",
        str(iso_tmp_dir),
        "--ref",
        str(ref_path),
        "--ctgs",
        str(asm_for_snippy),
        "--cpus",
        str(threads),
    ]

    print(f"[RUN ] {isolate} -> snippy")
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        die("snippy not found in PATH. Please ensure Snippy is installed and available.")
    except subprocess.CalledProcessError as e:
        die(
            f"snippy failed for isolate '{isolate}' (exit code {e.returncode}). "
            f"Check Snippy output in: {iso_tmp_dir}"
        )

    if not snps_filt_vcf.exists() or snps_filt_vcf.stat().st_size == 0:
        die(f"Snippy completed but snps.filt.vcf not found (or empty) for isolate '{isolate}' in {iso_tmp_dir}")

    return iso_tmp_dir


def _parse_format_and_sample(format_str: str, sample_str: str) -> Dict[str, str]:
    keys = format_str.split(":")
    vals = sample_str.split(":")
    return {k: v for k, v in zip(keys, vals)}


def _parse_int_field(x: str | None, field: str, vcf_path: Path, fmt: str) -> int:
    if x in (None, ".", ""):
        die(f"Missing {field} in {vcf_path}. FORMAT was: {fmt}")
    try:
        return int(x)
    except ValueError:
        die(f"{field} not an integer in {vcf_path}: {field}='{x}'. FORMAT was: {fmt}")


def _parse_ao_field(x: str | None, vcf_path: Path, fmt: str) -> int:
    if x in (None, ".", ""):
        die(f"Missing AO in {vcf_path}. FORMAT was: {fmt}")
    try:
        return int(x.split(",")[0])
    except ValueError:
        die(f"AO not parseable in {vcf_path}: AO='{x}'. FORMAT was: {fmt}")


def filtered_snps_from_vcf(vcf_path: Path, freq_threshold: float) -> Set[str]:
    snps: Set[str] = set()

    with open(vcf_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                continue

            parts = line.rstrip("\n").split("\t")
            if len(parts) < 10:
                continue

            chrom, pos, _id, ref, alt, _qual, _flt, _info, fmt, sample = parts[:10]

            if "," in alt:
                continue

            fmt_map = _parse_format_and_sample(fmt, sample)

            dp = _parse_int_field(fmt_map.get("DP"), "DP", vcf_path, fmt)
            ao = _parse_ao_field(fmt_map.get("AO"), vcf_path, fmt)

            if dp <= 0:
                continue

            af = ao / dp
            if af < freq_threshold:
                continue

            snp_id = f"{chrom}:{pos}:{ref}>{alt}"
            snps.add(snp_id)

    return snps


def write_filtered_snps_from_vcf(vcf_path: Path, out_filtered_path: Path, freq_threshold: float) -> Path:
    if out_filtered_path.exists() and out_filtered_path.stat().st_size > 0:
        return out_filtered_path

    snps = filtered_snps_from_vcf(vcf_path, freq_threshold)

    out_filtered_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_filtered_path, "wt", encoding="utf-8") as out:
        out.write("snp_id\n")
        for s in sorted(snps):
            out.write(s + "\n")

    print(f"[INFO] {out_filtered_path.stem}: kept {len(snps)} variants after AF filter -> {out_filtered_path.name}")
    return out_filtered_path


def read_filtered_snps(filtered_path: Path) -> Set[str]:
    snps: Set[str] = set()
    with open(filtered_path, "rt", encoding="utf-8", errors="replace") as f:
        _ = f.readline()  # header
        for line in f:
            s = line.strip()
            if s:
                snps.add(s)
    return snps


def build_matrix_from_files(isolate_file_pairs: Iterable[Tuple[str, Path]], matrix_path: Path) -> None:
    isolate_to_snps: Dict[str, Set[str]] = {}
    all_snps: Set[str] = set()

    for isolate, fp in isolate_file_pairs:
        if not fp.is_file():
            die(f"Filtered SNP file not found for isolate '{isolate}': {fp}")
        snps = read_filtered_snps(fp)
        isolate_to_snps[isolate] = snps
        all_snps.update(snps)

    if not isolate_to_snps:
        die("No completed isolates found to build the matrix.")

    snp_list = sorted(all_snps)

    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    with open(matrix_path, "wt", encoding="utf-8") as out:
        out.write("isolate\t" + "\t".join(snp_list) + "\n")
        for isolate in sorted(isolate_to_snps.keys()):
            s = isolate_to_snps[isolate]
            row = ["1" if snp in s else "0" for snp in snp_list]
            out.write(isolate + "\t" + "\t".join(row) + "\n")

    print(f"[DONE] Wrote SNP presence/absence matrix: {matrix_path}")


def build_matrix_from_dir(filtered_dir: Path, matrix_path: Path) -> None:
    if not filtered_dir.exists() or not filtered_dir.is_dir():
        die(f"Filtered SNPs directory not found: {filtered_dir}")

    filtered_files = sorted(filtered_dir.glob("*.snps.filtered.tsv"))
    if not filtered_files:
        die(f"No filtered SNP files found in {filtered_dir}")

    pairs = []
    for fp in filtered_files:
        isolate = fp.name.replace(".snps.filtered.tsv", "")
        pairs.append((isolate, fp))

    build_matrix_from_files(pairs, matrix_path)


def _require_one_input(indir: Path | None, infile: Path | None, what: str) -> None:
    if (indir is None and infile is None) or (indir is not None and infile is not None):
        die(f"{what}: you must provide exactly one of --indir or --infile")


def cmd_call(args: argparse.Namespace) -> None:
    if args.threads < 1:
        die("--threads must be >= 1")
    if not args.ref.is_file():
        die(f"Reference genome not found: {args.ref}")

    _require_one_input(args.indir, args.infile, "call")

    ensure_outdir_for_call(args.outdir, args.resume)

    # Collect (isolate, assembly_path)
    items: List[Tuple[str, Path]] = []
    if args.indir is not None:
        assemblies = find_assemblies(args.indir)
        items = [(isolate_name_from_path(p), p) for p in assemblies]
        print(f"[INFO] Found {len(items)} assemblies in {args.indir}")
    else:
        pairs = read_isolate_path_tsv(args.infile)
        for isolate, p in pairs:
            if not p.is_file():
                die(f"Assembly file not found for isolate '{isolate}': {p}")
            if not is_fasta_path(p):
                die(f"Assembly path does not look like FASTA (.fa/.fasta/.fna/.fas[.gz]) for isolate '{isolate}': {p}")
            items.append((isolate, p))
        print(f"[INFO] Found {len(items)} assemblies in {args.infile}")

    print(f"[INFO] Variant filter: AO/DP >= {args.freq_threshold}")
    print(f"[INFO] Writing only: OUTDIR/<isolate>.snps.filtered.tsv")

    tmp_root = args.outdir / "_snippy_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)

    for isolate, asm in items:
        out_filtered = args.outdir / f"{isolate}.snps.filtered.tsv"

        if args.resume and out_filtered.exists() and out_filtered.stat().st_size > 0:
            print(f"[SKIP] {isolate} (already has {out_filtered.name})")
            continue

        iso_tmp_dir = run_snippy_for_isolate(
            isolate=isolate,
            assembly_path=asm,
            ref_path=args.ref,
            tmp_root=tmp_root,
            threads=args.threads,
        )

        src_vcf = iso_tmp_dir / "snps.filt.vcf"
        if not src_vcf.exists() or src_vcf.stat().st_size == 0:
            die(f"Missing/empty snps.filt.vcf for isolate '{isolate}' in {iso_tmp_dir}")

        write_filtered_snps_from_vcf(src_vcf, out_filtered, args.freq_threshold)

        if not args.keep_tmp:
            shutil.rmtree(iso_tmp_dir, ignore_errors=True)

    if not args.keep_tmp:
        shutil.rmtree(tmp_root, ignore_errors=True)


def cmd_matrix(args: argparse.Namespace) -> None:
    _require_one_input(args.indir, args.infile, "matrix")

    matrix_path = args.output

    if args.resume and matrix_path.exists() and matrix_path.stat().st_size > 0:
        print(f"[SKIP] Matrix already exists: {matrix_path}")
        return

    if args.indir is not None:
        if not args.indir.exists() or not args.indir.is_dir():
            die(f"Input directory not found or not a directory: {args.indir}")
        build_matrix_from_dir(args.indir, matrix_path)
    else:
        pairs = read_isolate_path_tsv(args.infile)
        build_matrix_from_files(pairs, matrix_path)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Batch SNP calling with Snippy + build a filtered SNP presence/absence matrix."
    )

    ap.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Print program version and exit.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # --- call subcommand ---
    ap_call = sub.add_parser(
        "call",
        help="Run Snippy per assembly and write per-isolate filtered SNP list TSVs.",
    )
    ap_call.add_argument(
        "--indir",
        type=Path,
        default=None,
        help="Directory containing genome assemblies (.fa/.fasta/.fna, optionally .gz).",
    )
    ap_call.add_argument(
        "--infile",
        type=Path,
        default=None,
        help="TSV (no header): isolate<TAB>path_to_assembly",
    )
    ap_call.add_argument(
        "-r",
        "--ref",
        required=True,
        type=Path,
        help="Reference genome FASTA for SNP calling.",
    )
    ap_call.add_argument(
        "-o",
        "--outdir",
        required=True,
        type=Path,
        help="Output directory. Must not exist unless --resume is used.",
    )
    ap_call.add_argument(
        "-t",
        "--threads",
        required=True,
        type=int,
        help="Threads to give Snippy (--cpus).",
    )
    ap_call.add_argument(
        "--freq-threshold",
        type=float,
        default=0.80,
        help="Allele frequency threshold: keep if AO/DP >= this value (default: 0.80).",
    )
    ap_call.add_argument(
        "--resume",
        action="store_true",
        help="Resume: skip isolates that already have filtered SNP output TSV.",
    )
    ap_call.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Do not delete temporary snippy folders (debug).",
    )
    ap_call.set_defaults(func=cmd_call)

    # --- matrix subcommand ---
    ap_mat = sub.add_parser(
        "matrix",
        help="Build SNP presence/absence matrix from per-isolate filtered SNP list TSVs.",
    )
    ap_mat.add_argument(
        "--indir",
        type=Path,
        default=None,
        help="Directory containing *.snps.filtered.tsv files.",
    )
    ap_mat.add_argument(
        "--infile",
        type=Path,
        default=None,
        help="TSV (no header): isolate<TAB>path_to_filtered_snp_tsv",
    )
    ap_mat.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Output SNP presence/absence matrix file.",
    )
    ap_mat.add_argument(
        "--resume",
        action="store_true",
        help="Skip if output matrix already exists and is non-empty.",
    )
    ap_mat.set_defaults(func=cmd_matrix)

    args = ap.parse_args()

    if args.cmd == "call":
        if not (0.0 <= args.freq_threshold <= 1.0):
            die("--freq-threshold must be between 0 and 1")

    args.func(args)


if __name__ == "__main__":
    main()
