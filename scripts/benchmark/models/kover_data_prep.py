#!/usr/bin/env python3
"""
Convert CABBAGE benchmark data to Kover-compatible formats.

Kover expects:
  1. Genomic data TSV (features as ROWS, samples as COLUMNS — transposed):
       kmers        GenomeID_1  GenomeID_2  ...
       P0000001     1           0           ...
       P0000002     0           1           ...

  2. Metadata TSV (no header, two columns: genome_id  0/1):
       GenomeID_1   1
       GenomeID_2   0

Our patterns.samples.tsv.gz format (samples as ROWS, features as COLUMNS):
  isolate      P0000001  P0000002  ...
  SAMN10000000 0         0         ...

This script handles the transposition + format conversion.

Usage:
    python kover_data_prep.py \
        --matrix representations/Species/unitigs/patterns.samples.tsv.gz \
        --phenotype cohorts/Species/drug_a.tsv \
        --label-column phenotype \
        --positive-class resistant \
        --out kover_input/Species_drug_a/
"""

from __future__ import annotations

import argparse
import gzip
import pathlib
import sys
from typing import Dict, List, Optional, Tuple


def load_phenotype(
    path: pathlib.Path,
    label_column: str = "phenotype",
    positive_class: str = "resistant",
    sample_column: Optional[str] = None,
) -> Dict[str, int]:
    """Load phenotype file and map to binary 0/1."""
    labels: Dict[str, int] = {}
    with open(path) as fh:
        header = fh.readline().strip().split("\t")
        sid_col = sample_column or header[0]
        sid_idx = header.index(sid_col)
        lab_idx = header.index(label_column)

        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) <= max(sid_idx, lab_idx):
                continue
            sid = parts[sid_idx]
            val = 1 if parts[lab_idx].lower() == positive_class.lower() else 0
            labels[sid] = val

    return labels


def convert(
    matrix_path: pathlib.Path,
    phenotype_path: pathlib.Path,
    out_dir: pathlib.Path,
    label_column: str = "phenotype",
    positive_class: str = "resistant",
    sample_subset: Optional[List[str]] = None,
) -> Tuple[pathlib.Path, pathlib.Path]:
    """
    Convert CABBAGE matrix + phenotype to Kover format.

    Returns (genomic_data_path, metadata_path).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_phenotype(phenotype_path, label_column, positive_class)

    opener = gzip.open if str(matrix_path).endswith(".gz") else open
    with opener(matrix_path, "rt") as fh:
        header = fh.readline().strip().split("\t")
        feature_names = header[1:]

        sample_ids: List[str] = []
        data_cols: List[List[int]] = []

        for line in fh:
            parts = line.strip().split("\t")
            sid = parts[0]
            if sid not in labels:
                continue
            if sample_subset and sid not in sample_subset:
                continue
            sample_ids.append(sid)
            data_cols.append([int(v) for v in parts[1:]])

    if not sample_ids:
        raise ValueError(
            f"No overlapping samples between matrix ({matrix_path}) "
            f"and phenotype ({phenotype_path})"
        )

    n_samples = len(sample_ids)
    n_features = len(feature_names)
    print(f"  {n_samples} samples x {n_features} features")

    genomic_path = out_dir / "kover_matrix.tsv"
    with open(genomic_path, "w") as fh:
        fh.write("kmers\t" + "\t".join(sample_ids) + "\n")
        for fi in range(n_features):
            row_vals = "\t".join(str(data_cols[si][fi]) for si in range(n_samples))
            fh.write(f"{feature_names[fi]}\t{row_vals}\n")

    metadata_path = out_dir / "kover_metadata.tsv"
    with open(metadata_path, "w") as fh:
        for sid in sample_ids:
            fh.write(f"{sid}\t{labels[sid]}\n")

    n_pos = sum(labels[s] for s in sample_ids)
    n_neg = n_samples - n_pos
    print(f"  Labels: {n_pos} positive ({positive_class}), {n_neg} negative")
    print(f"  Saved: {genomic_path}")
    print(f"  Saved: {metadata_path}")

    return genomic_path, metadata_path


def main():
    parser = argparse.ArgumentParser(
        description="Convert CABBAGE data to Kover input format"
    )
    parser.add_argument("--matrix", required=True,
                        help="Patterns/unitigs matrix (TSV or TSV.gz)")
    parser.add_argument("--phenotype", required=True,
                        help="Phenotype TSV with sample IDs and R/S labels")
    parser.add_argument("--label-column", default="phenotype")
    parser.add_argument("--positive-class", default="resistant")
    parser.add_argument("--out", required=True,
                        help="Output directory for Kover-format files")
    args = parser.parse_args()

    convert(
        matrix_path=pathlib.Path(args.matrix),
        phenotype_path=pathlib.Path(args.phenotype),
        out_dir=pathlib.Path(args.out),
        label_column=args.label_column,
        positive_class=args.positive_class,
    )


if __name__ == "__main__":
    main()
