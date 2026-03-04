#!/usr/bin/env python3
"""
Build a gene presence/absence TSV matrix from gzipped proteome FASTA files.

- Input can be:
  1) a directory (--indir) containing *.fas.gz / *.faa.gz / *.fasta.gz / *.fa.gz (or any *.gz)
     -> isolate name = filename with extensions removed (e.g. SAMEA123.fas.gz -> SAMEA123)
  2) a tabular file (--infile) with NO header:
        <isolate_name>\t<path_to_gzipped_fasta>

- Genes (matrix columns) are taken from the FASTA header AFTER the first space.
  Example header:
    >CNPKNL_00040 MHYT domain, NO-binding membrane sensor
  Column name becomes:
    "MHYT domain, NO-binding membrane sensor"

- Output:
  TSV with first column = isolate, then one column per gene description, values 0/1.
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

__version__ = "0.1.0"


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
    # Generic fallback: remove all suffixes (.something)
    stem = p.stem
    while stem.endswith(".fas") or stem.endswith(".faa") or stem.endswith(".fasta") or stem.endswith(".fa") or stem.endswith(".fna"):
        stem = Path(stem).stem
    # If it's still like X.fas (non-gz), keep stripping suffixes:
    while Path(stem).suffix:
        stem = Path(stem).stem
    return stem


def iter_gz_fasta_headers(gz_path: Path) -> Iterable[str]:
    """Yield header lines (without leading '>') from a gzipped FASTA."""
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                yield line[1:].strip()


def header_to_gene_description(header: str) -> str | None:
    """Extract gene description: everything after the first space."""
    header = header.strip()
    if not header:
        return None
    parts = header.split(None, 1)  # split on any whitespace, once
    if len(parts) < 2:
        return None
    desc = parts[1].strip()
    return desc if desc else None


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


def build_presence_absence(pairs: List[Tuple[str, Path]]) -> Tuple[List[str], List[str], Dict[str, Set[str]]]:
    """
    Returns:
      isolates (ordered),
      genes (sorted),
      isolate_to_genes mapping
    """
    isolate_to_genes: Dict[str, Set[str]] = {}
    all_genes: Set[str] = set()
    isolates: List[str] = []

    for isolate, gz_path in pairs:
        if isolate in isolate_to_genes:
            raise ValueError(f"Duplicate isolate name: {isolate}")
        if not gz_path.is_file():
            raise FileNotFoundError(f"Proteome file not found for {isolate}: {gz_path}")

        genes: Set[str] = set()
        for hdr in iter_gz_fasta_headers(gz_path):
            desc = header_to_gene_description(hdr)
            if desc is None:
                continue
            genes.add(desc)

        isolate_to_genes[isolate] = genes
        isolates.append(isolate)
        all_genes.update(genes)

    genes_sorted = sorted(all_genes)
    return isolates, genes_sorted, isolate_to_genes


def write_matrix(out_tsv: Path, isolates: List[str], genes: List[str], isolate_to_genes: Dict[str, Set[str]]) -> None:
    """Write TSV matrix with values 0/1."""
    out_tsv.parent.mkdir(parents=True, exist_ok=True)

    with out_tsv.open("wt", encoding="utf-8", newline="") as out:
        out.write("isolate")
        for g in genes:
            out.write("\t")
            out.write(g)
        out.write("\n")

        for isolate in isolates:
            present = isolate_to_genes.get(isolate, set())
            out.write(isolate)
            for g in genes:
                out.write("\t")
                out.write("1" if g in present else "0")
            out.write("\n")


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Build a gene presence/absence TSV matrix from gzipped proteome FASTA files."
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

    args = ap.parse_args(argv)

    pairs = load_inputs_from_indir(args.indir) if args.indir else load_inputs_from_infile(args.infile)
    isolates, genes, isolate_to_genes = build_presence_absence(pairs)
    write_matrix(args.out, isolates, genes, isolate_to_genes)

    sys.stderr.write(f"Done. version={__version__} isolates={len(isolates)} genes={len(genes)} output={args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
