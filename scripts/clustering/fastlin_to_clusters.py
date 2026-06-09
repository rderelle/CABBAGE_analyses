#!/usr/bin/env python3
"""
Convert fastlin output to a PopPUNK-style cluster CSV for lineage-aware CV.

M. tuberculosis is not compatible with PopPUNK, so we use fastlin's lineage
calls as a proxy for population structure.  This script takes the raw
``out_fastlin.txt`` file and emits:

  fastlin_clusters_clusters.csv
      Columns: Taxon,Cluster  (same layout as poppunk_clusters_clusters.csv)

  fastlin_cluster_map.tsv
      Columns: Cluster,Lineage,N_samples   (audit / plotting aid)

Input format (tab-separated, first line is header starting with '#'):

    #sample  data_type  k_cov  mixture  lineages               log_barcodes  log_errors
    SAMEA…   assembly   1      no       4.3.4.2 (1)            4 (…), 4.3…   <empty>
    SAMEA…   assembly   1      no       4.3.3 (1), 2.2.1 (1)   …             …

Policies applied:
  * ``(count)`` suffixes are stripped.
  * For the 29 "mixed" samples (>1 comma-separated lineage) the FIRST
    listed lineage is taken.  A warning count is printed.
  * The 248 rows with an empty lineage string are assigned to a dedicated
    ``unassigned`` cluster so they are not dropped by the benchmark
    runner (which requires every sample to be present in the cluster map
    when ``clusters`` is configured).
  * Unique lineage labels are sorted alphabetically; cluster IDs start at
    1 and are assigned in that deterministic order.  ``unassigned`` always
    gets the largest ID.

Usage:
    python fastlin_to_clusters.py \\
        --fastlin /projects/b35bt/public/mnsubuga/fastlin_outputs/out_fastlin.txt \\
        --out-dir /projects/b35bt/public/mnsubuga/clustering/Mycobacterium_tuberculosis/fastlin_clusters
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import re
import sys
from collections import Counter
from typing import Dict, List, Tuple


UNASSIGNED_LABEL = "unassigned"
_COUNT_SUFFIX = re.compile(r"\s*\([^)]*\)")


def parse_lineage_field(raw: str) -> Tuple[str, bool]:
    """Return (first_lineage_or_empty, is_mixed).

    An empty ``raw`` (or one that becomes empty after stripping) yields
    ``("", False)``.  ``is_mixed`` is True when more than one lineage is
    listed; the caller decides the policy.
    """
    if raw is None:
        return "", False
    stripped = _COUNT_SUFFIX.sub("", raw).strip()
    if not stripped:
        return "", False
    parts = [p.strip() for p in stripped.split(",") if p.strip()]
    if not parts:
        return "", False
    return parts[0], len(parts) > 1


def build_clusters(fastlin_path: pathlib.Path) -> Tuple[
    List[Tuple[str, str]],
    Dict[str, int],
    Counter,
    int,
    int,
]:
    """Parse fastlin TSV and return (sample_labels, label_to_id, counts, n_mixed, n_empty).

    ``sample_labels`` is a list of ``(sample_id, lineage_label)`` preserving
    input order.  ``label_to_id`` maps each unique label (including
    ``unassigned``) to a stable integer cluster id starting at 1.
    """
    sample_labels: List[Tuple[str, str]] = []
    n_mixed = 0
    n_empty = 0

    with open(fastlin_path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        if header and header[0].startswith("#"):
            header[0] = header[0].lstrip("#")
        try:
            sid_idx = header.index("sample")
            lin_idx = header.index("lineages")
        except ValueError as exc:
            raise RuntimeError(
                f"fastlin header missing expected columns: {header}"
            ) from exc

        for line in fh:
            fields = line.rstrip("\n").split("\t")
            if len(fields) <= max(sid_idx, lin_idx):
                continue
            sid = fields[sid_idx].strip()
            if not sid:
                continue
            first, is_mixed = parse_lineage_field(fields[lin_idx])
            if is_mixed:
                n_mixed += 1
            if not first:
                first = UNASSIGNED_LABEL
                n_empty += 1
            sample_labels.append((sid, first))

    counts = Counter(lbl for _, lbl in sample_labels)

    unique_labels = sorted(
        lbl for lbl in counts if lbl != UNASSIGNED_LABEL
    )
    if UNASSIGNED_LABEL in counts:
        unique_labels.append(UNASSIGNED_LABEL)

    label_to_id = {lbl: idx + 1 for idx, lbl in enumerate(unique_labels)}

    return sample_labels, label_to_id, counts, n_mixed, n_empty


def write_outputs(
    out_dir: pathlib.Path,
    sample_labels: List[Tuple[str, str]],
    label_to_id: Dict[str, int],
    counts: Counter,
) -> Tuple[pathlib.Path, pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    clusters_csv = out_dir / "fastlin_clusters_clusters.csv"
    with open(clusters_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Taxon", "Cluster"])
        for sid, lbl in sample_labels:
            writer.writerow([sid, label_to_id[lbl]])

    map_tsv = out_dir / "fastlin_cluster_map.tsv"
    with open(map_tsv, "w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["Cluster", "Lineage", "N_samples"])
        for lbl, cid in sorted(label_to_id.items(), key=lambda kv: kv[1]):
            writer.writerow([cid, lbl, counts[lbl]])

    return clusters_csv, map_tsv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert fastlin lineages to PopPUNK-style cluster CSV",
    )
    parser.add_argument(
        "--fastlin", required=True, type=pathlib.Path,
        help="Path to out_fastlin.txt",
    )
    parser.add_argument(
        "--out-dir", required=True, type=pathlib.Path,
        help="Output directory (will be created).  Files written: "
             "fastlin_clusters_clusters.csv, fastlin_cluster_map.tsv",
    )
    args = parser.parse_args()

    if not args.fastlin.exists():
        print(f"ERROR: fastlin file not found: {args.fastlin}", file=sys.stderr)
        sys.exit(1)

    sample_labels, label_to_id, counts, n_mixed, n_empty = build_clusters(
        args.fastlin,
    )

    clusters_csv, map_tsv = write_outputs(
        args.out_dir, sample_labels, label_to_id, counts,
    )

    total = len(sample_labels)
    n_unique = len(label_to_id)
    largest_label, largest_n = max(counts.items(), key=lambda kv: kv[1])

    print(f"Input:             {args.fastlin}")
    print(f"Samples parsed:    {total}")
    print(f"Unique clusters:   {n_unique}  (including '{UNASSIGNED_LABEL}' "
          f"if present)")
    print(f"Mixed-lineage rows (took first listed):  {n_mixed}")
    print(f"Empty-lineage rows (→ '{UNASSIGNED_LABEL}'): {n_empty}")
    print(f"Largest cluster:   '{largest_label}' → "
          f"id={label_to_id[largest_label]}  n={largest_n}")
    print(f"Wrote: {clusters_csv}")
    print(f"Wrote: {map_tsv}")


if __name__ == "__main__":
    main()
