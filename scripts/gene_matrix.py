#!/usr/bin/env python3
"""
Build a gene presence/absence TSV matrix from gzipped proteome FASTA files,
using UniRef90 (default) or UniRef50 IDs found in FASTA headers.

Input can be:
  1) a directory (--indir) containing *.fas.gz / *.faa.gz / *.fasta.gz / *.fa.gz (or any *.gz)
     -> isolate name = filename with extensions removed (e.g. SAMEA123.fas.gz -> SAMEA123)
  2) a tabular file (--infile) with NO header:
        <isolate_name>\t<path_to_gzipped_fasta>

Expected FASTA header format:
    >EKBHNK_00010 product=PE-PGRS family protein PE_PGRS3 Uniref90=UniRef90_A0A1K7GE87 Uniref50=UniRef50_A0A1K7GE87
or
    >EKBHNK_00005 product=hypothetical protein Uniref90= Uniref50=

Classification rule:
  - By default, use UniRef90 IDs as gene families.
  - Optionally, use UniRef50 IDs instead (--uniref 50).
  - If the chosen UniRef field is blank/missing, that protein is ignored.

Output:
  TSV with first column = isolate, then one column per UniRef ID, values 0/1.
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

__version__ = "0.2.0"


def strip_extensions(p: Path) -> str:
    """
    Remove common double extensions cleanly:
      X.fas.gz -> X
      X.faa.gz -> X
      X.fasta.gz -> X
      X.fa.gz -> X
    Fallback: repeatedly strip suffixes.
    """
    name = p.name
    for suf in [".fas.gz", ".faa.gz", ".fasta.gz", ".fa.gz", ".fna.gz"]:
        if name.endswith(suf):
            return name[: -len(suf)]

    stem = p.stem
    while stem.endswith(".fas") or stem.endswith(".faa") or stem.endswith(".fasta") or stem.endswith(".fa") or stem.endswith(".fna"):
        stem = Path(stem).stem
    while Path(stem).suffix:
        stem = Path(stem).stem
    return stem


def iter_gz_fasta_headers(gz_path: Path) -> Iterable[str]:
    """Yield header lines (without leading '>') from a gzipped FASTA."""
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                yield line[1:].strip()


def extract_uniref_id(header: str, level: str) -> str | None:
    """
    Extract UniRef90 or UniRef50 from a FASTA header.

    Examples:
      header: 'EKBHNK_00010 product=... Uniref90=UniRef90_A0A1K7GE87 Uniref50=UniRef50_A0A1K7GE87'
      level='90' -> 'UniRef90_A0A1K7GE87'
      level='50' -> 'UniRef50_A0A1K7GE87'

    Returns None if the chosen field is absent or blank.
    """
    field = f"Uniref{level}="

    # Capture text after UnirefXX= up to the next " key=" token or end of line.
    # This handles both:
    #   Uniref90=UniRef90_XXXX
    #   Uniref90=
    m = re.search(rf"(?:^|\s){re.escape(field)}(.*?)(?=\s+\w+=|$)", header)
    if not m:
        return None

    value = m.group(1).strip()
    return value if value else None


def load_inputs_from_indir(indir: Path) -> List[Tuple[str, Path]]:
    """Find gz files under indir (non-recursive)."""
    if not indir.is_dir():
        raise FileNotFoundError(f"--indir not found or not a directory: {indir}")

    files = sorted([p for p in indir.iterdir() if p.is_file() and p.name.endswith(".gz")])
    if not files:
        raise FileNotFoundError(f"No .gz files found in: {indir}")

    pairs: List[Tuple[str, Path]] = []
    for p in files:
        isolate = strip_extensions(p)
        pairs.append((isolate, p))
    return pairs


def load_inputs_from_infile(infile: Path) -> List[Tuple[str, Path]]:
    """Read a 2-column file: isolate<TAB>path_to_gzipped_fasta (no header)."""
    if not infile.is_file():
        raise FileNotFoundError(f"--infile not found: {infile}")

    pairs: List[Tuple[str, Path]] = []
    with infile.open("rt", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                cols = line.split()
            if len(cols) < 2:
                raise ValueError(f"Bad line {i} in --infile (need 2 columns): {line!r}")

            isolate = cols[0].strip()
            path = Path(cols[1].strip())
            pairs.append((isolate, path))

    if not pairs:
        raise ValueError(f"--infile has no usable lines: {infile}")
    return pairs


def build_presence_absence(
    pairs: List[Tuple[str, Path]],
    uniref_level: str,
) -> Tuple[List[str], List[str], Dict[str, Set[str]]]:
    """
    Returns:
      isolates (ordered),
      families (sorted UniRef IDs),
      isolate_to_families mapping
    """
    isolate_to_families: Dict[str, Set[str]] = {}
    all_families: Set[str] = set()
    isolates: List[str] = []

    for isolate, gz_path in pairs:
        if isolate in isolate_to_families:
            raise ValueError(f"Duplicate isolate name: {isolate}")
        if not gz_path.is_file():
            raise FileNotFoundError(f"Proteome file not found for {isolate}: {gz_path}")

        families: Set[str] = set()
        for hdr in iter_gz_fasta_headers(gz_path):
            family = extract_uniref_id(hdr, uniref_level)
            if family is None:
                continue
            families.add(family)

        isolate_to_families[isolate] = families
        isolates.append(isolate)
        all_families.update(families)

    families_sorted = sorted(all_families)
    return isolates, families_sorted, isolate_to_families


def write_matrix(
    out_tsv: Path,
    isolates: List[str],
    families: List[str],
    isolate_to_families: Dict[str, Set[str]],
) -> None:
    """Write TSV matrix with values 0/1."""
    out_tsv.parent.mkdir(parents=True, exist_ok=True)

    with out_tsv.open("wt", encoding="utf-8", newline="") as out:
        out.write("isolate")
        for fam in families:
            out.write("\t")
            out.write(fam)
        out.write("\n")

        for isolate in isolates:
            present = isolate_to_families.get(isolate, set())
            out.write(isolate)
            for fam in families:
                out.write("\t")
                out.write("1" if fam in present else "0")
            out.write("\n")


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Build a gene presence/absence TSV matrix from gzipped proteome FASTA files using UniRef IDs."
    )
    ap.add_argument(
        "-V", "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Print version and exit.",
    )

    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--indir", type=Path, help="Directory containing gzipped proteome FASTA files.")
    group.add_argument("--infile", type=Path, help="2-column file: isolate<TAB>path_to_gzipped_fasta (no header).")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output TSV path.")
    ap.add_argument(
        "--uniref",
        choices=["90", "50"],
        default="90",
        help="Use UniRef90 (default) or UniRef50 to define gene families.",
    )

    args = ap.parse_args(argv)

    pairs = load_inputs_from_indir(args.indir) if args.indir else load_inputs_from_infile(args.infile)
    isolates, families, isolate_to_families = build_presence_absence(pairs, args.uniref)
    write_matrix(args.out, isolates, families, isolate_to_families)

    sys.stderr.write(
        f"Done. version={__version__} isolates={len(isolates)} "
        f"families={len(families)} uniref={args.uniref} output={args.out}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
