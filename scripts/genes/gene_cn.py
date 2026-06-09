#!/usr/bin/env python3
"""
Build a gene copy-number matrix from PanTA ``clusters.json``.

Input
-----
A ``clusters.json`` file produced by PanTA (or similar pangenome tools).
Each key is a representative gene ID and its value is a list of other
gene IDs belonging to the same cluster.  Gene IDs embed the sample name
as the first field before the first hyphen (PanTA / Prodigal convention).

Optionally, a ``gene_presence_absence.Rtab`` may be provided to obtain
the canonical sample list.  If omitted, sample IDs are derived from the
gene IDs themselves.

Processing
----------
1. For each cluster, count how many of each sample's genes belong to it,
   yielding an integer copy-number value per (cluster, sample) cell.
2. Prevalence filtering (--min-present / --min-absent) uses *presence*
   (count > 0), **not** the count values.
3. Optional pattern collapsing (off by default) groups clusters whose
   copy-number profiles are identical across all samples.  Because
   integer profiles are far more diverse than binary ones, collapsing
   typically has minimal effect, but the summary always reports how many
   features *could* be collapsed.
4. The ML matrix is written in sample-major layout (samples as rows,
   features as columns), directly loadable by
   ``benchmark.data_loader.load_feature_matrix``.

Output files (all under --outdir, configurable --prefix):
  <prefix>.tsv(.gz)           ML-ready matrix (samples x features)
  <prefix>.cluster_map.tsv    cluster_id -> representative gene + all members
  <prefix>.cluster_stats.tsv  prevalence, max CN, cluster size per feature
  <prefix>.summary.txt        human-readable processing report

Usage:
    python genes/gene_cn.py \\
        --clusters /path/to/clusters.json \\
        -o /path/to/representations/Species/gene_cn \\
        --min-present 2 --min-absent 2 --gzip-outputs
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

__version__ = "1.0.0"


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


def _gzip_companion(plain: Path, gz: Path) -> None:
    with open(plain, "rb") as f_in, gzip.open(gz, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def _extract_sample(gene_id: str) -> str:
    """Extract sample ID from a PanTA gene ID (SAMPLE-SAMPLE.contigXX-LOCUS)."""
    return gene_id.split("-")[0]


def run(
    *,
    clusters_path: Path,
    rtab_path: Optional[Path] = None,
    outdir: Path,
    prefix: str = "gene_cn_matrix",
    min_present: int = 2,
    min_absent: int = 2,
    collapse: bool = False,
    gzip_outputs: bool = False,
) -> Path:
    """
    Build a copy-number matrix from clusters.json, filter by prevalence,
    optionally collapse identical profiles.

    Returns the path to the ML-ready TSV.
    """
    if not clusters_path.is_file():
        die(f"Input file not found: {clusters_path}")

    outdir.mkdir(parents=True, exist_ok=True)

    # ── 1. Read clusters.json ─────────────────────────────────────────
    print(f"[INFO] Reading {clusters_path} ...")
    with open(clusters_path) as fh:
        raw_clusters: Dict[str, List[str]] = json.load(fh)

    n_raw = len(raw_clusters)

    # ── 2. Canonical sample list ──────────────────────────────────────
    if rtab_path and rtab_path.is_file():
        print(f"[INFO] Reading sample names from {rtab_path} ...")
        with open(rtab_path) as fh:
            header = fh.readline().rstrip("\n").split("\t")
            sample_names: List[str] = header[1:]
    else:
        all_gene_ids: List[str] = []
        for rep, members in raw_clusters.items():
            all_gene_ids.append(rep)
            all_gene_ids.extend(members)
        sample_names = sorted({_extract_sample(gid) for gid in all_gene_ids})

    n_samples = len(sample_names)
    sample_to_idx = {s: i for i, s in enumerate(sample_names)}
    print(f"[INFO] {n_samples} samples, {n_raw} raw clusters")

    # ── 3. Build copy-number matrix (clusters × samples) ──────────────
    arr = np.zeros((n_raw, n_samples), dtype=np.int16)
    rep_genes: List[str] = []
    all_genes_per_cluster: List[List[str]] = []
    unmapped = 0

    for i, (rep, members) in enumerate(raw_clusters.items()):
        genes = [rep] + members
        rep_genes.append(rep)
        all_genes_per_cluster.append(genes)
        for gid in genes:
            sid = _extract_sample(gid)
            idx = sample_to_idx.get(sid)
            if idx is not None:
                arr[i, idx] += 1
            else:
                unmapped += 1

    max_cn = int(arr.max())
    cn_dist = Counter(arr.ravel().tolist())
    print(f"[INFO] Max copy number = {max_cn}")
    if unmapped:
        print(f"[WARN] {unmapped} gene IDs could not be mapped to a known sample")

    # ── 4. Prevalence filtering (on presence, not counts) ─────────────
    prevalence = (arr > 0).sum(axis=1).astype(np.int32)
    max_present = n_samples - min_absent if min_absent > 0 else n_samples

    mask_rare = prevalence < min_present
    mask_common = prevalence > max_present
    mask_keep = ~(mask_rare | mask_common)

    dropped_rare = int(mask_rare.sum())
    dropped_common = int(mask_common.sum())
    n_kept = int(mask_keep.sum())

    print(f"[INFO] Filtering: {n_raw} -> {n_kept} clusters "
          f"(dropped {dropped_rare} rare, {dropped_common} common)")

    kept_idx = np.where(mask_keep)[0]
    kept_arr = arr[mask_keep]
    kept_prev = prevalence[mask_keep]
    kept_reps = [rep_genes[i] for i in kept_idx]
    kept_genes = [all_genes_per_cluster[i] for i in kept_idx]

    # ── 5. Collapsibility analysis (always computed for reporting) ─────
    sig_to_indices: Dict[str, List[int]] = defaultdict(list)
    for j in range(n_kept):
        sig = hashlib.md5(kept_arr[j].tobytes()).hexdigest()
        sig_to_indices[sig].append(j)

    n_unique = len(sig_to_indices)
    n_would_collapse = n_kept - n_unique

    # ── 6. Apply collapsing (if requested and beneficial) ─────────────
    if collapse and n_kept > 0 and n_unique < n_kept:
        print(f"[INFO] Pattern collapse: {n_kept} clusters -> {n_unique} patterns")

        sorted_groups = sorted(sig_to_indices.values(), key=lambda g: g[0])

        feature_ids: List[str] = []
        final_rows: List[np.ndarray] = []
        final_prev_list: List[int] = []
        final_reps: List[str] = []
        final_genes: List[List[str]] = []

        for pidx, group in enumerate(sorted_groups):
            pid = f"CL{pidx + 1:07d}"
            feature_ids.append(pid)
            final_rows.append(kept_arr[group[0]])
            final_prev_list.append(int(kept_prev[group[0]]))
            final_reps.append(kept_reps[group[0]])
            merged_genes: List[str] = []
            for g_idx in group:
                merged_genes.extend(kept_genes[g_idx])
            final_genes.append(merged_genes)

        final_arr = np.vstack(final_rows)
        n_features = n_unique
        collapsed = True
    else:
        if collapse:
            print("[INFO] Pattern collapse: no redundant profiles found")
        feature_ids = [f"CL{j + 1:07d}" for j in range(n_kept)]
        final_arr = kept_arr
        final_prev_list = kept_prev.tolist()
        final_reps = kept_reps
        final_genes = kept_genes
        n_features = n_kept
        collapsed = False

    # ── 7. Write cluster_map.tsv ──────────────────────────────────────
    cmap_path = outdir / f"{prefix}.cluster_map.tsv"
    with open(cmap_path, "w") as out:
        out.write("cluster_id\trepresentative_gene\tn_genes\tgene_ids\n")
        for j, cid in enumerate(feature_ids):
            genes = final_genes[j]
            out.write(f"{cid}\t{final_reps[j]}\t{len(genes)}\t{','.join(genes)}\n")
    print(f"[DONE] Cluster map: {cmap_path}")

    # ── 8. Write cluster_stats.tsv ────────────────────────────────────
    stats_path = outdir / f"{prefix}.cluster_stats.tsv"
    with open(stats_path, "w") as out:
        out.write("cluster_id\tprevalence\tmax_copy_number\tn_genes\n")
        for j, cid in enumerate(feature_ids):
            row_max = int(final_arr[j].max())
            out.write(
                f"{cid}\t{final_prev_list[j]}\t{row_max}\t{len(final_genes[j])}\n"
            )
    print(f"[DONE] Cluster stats: {stats_path}")

    # ── 9. Write ML-ready matrix (samples × features) ─────────────────
    ml_plain = outdir / f"{prefix}.tsv"
    ml_gz = outdir / f"{prefix}.tsv.gz"

    ml_arr = final_arr.T  # (n_samples, n_features)
    with open(ml_plain, "w") as out:
        out.write("isolate\t" + "\t".join(feature_ids) + "\n")
        for j, sname in enumerate(sample_names):
            out.write(sname + "\t" + "\t".join(str(v) for v in ml_arr[j]) + "\n")

    if gzip_outputs:
        _gzip_companion(ml_plain, ml_gz)
        print(f"[DONE] ML matrix: {ml_plain}  (+.gz)")
    else:
        print(f"[DONE] ML matrix: {ml_plain}")

    # ── 10. Summary report ────────────────────────────────────────────
    summary_path = outdir / f"{prefix}.summary.txt"
    _write_summary(
        summary_path,
        n_samples=n_samples,
        n_raw_clusters=n_raw,
        max_cn=max_cn,
        cn_dist=cn_dist,
        min_present=min_present,
        min_absent=min_absent,
        max_present=max_present,
        dropped_rare=dropped_rare,
        dropped_common=dropped_common,
        n_kept=n_kept,
        collapse_requested=collapse,
        collapsed=collapsed,
        n_unique=n_unique,
        n_would_collapse=n_would_collapse,
        n_features=n_features,
        final_genes=final_genes,
        outdir=outdir,
    )
    print(f"[DONE] Summary: {summary_path}")

    return ml_plain


def _write_summary(
    path: Path,
    *,
    n_samples: int,
    n_raw_clusters: int,
    max_cn: int,
    cn_dist: Counter,
    min_present: int,
    min_absent: int,
    max_present: int,
    dropped_rare: int,
    dropped_common: int,
    n_kept: int,
    collapse_requested: bool,
    collapsed: bool,
    n_unique: int,
    n_would_collapse: int,
    n_features: int,
    final_genes: List[List[str]],
    outdir: Path,
) -> None:
    filter_pct = (n_kept / n_raw_clusters * 100) if n_raw_clusters else 0.0
    total_cells = n_raw_clusters * n_samples

    with open(path, "w") as out:
        out.write("Gene copy-number matrix processing summary\n")
        out.write("=" * 50 + "\n\n")

        out.write("Inputs\n------\n")
        out.write(f"Output directory:     {outdir}\n")
        out.write(f"Samples (isolates):   {n_samples}\n")
        out.write(f"Raw clusters:         {n_raw_clusters}\n\n")

        out.write("Copy-number distribution (all cells before filtering)\n")
        out.write("-" * 50 + "\n")
        for cn in sorted(cn_dist):
            pct = cn_dist[cn] / total_cells * 100 if total_cells else 0
            out.write(f"  CN={cn}: {cn_dist[cn]:>12,}  ({pct:5.1f}%)\n")
        out.write(f"  Max CN observed: {max_cn}\n\n")

        out.write("Prevalence filtering (based on presence, not counts)\n")
        out.write("-" * 50 + "\n")
        out.write(f"--min-present: {min_present}\n")
        out.write(f"--min-absent:  {min_absent}\n")
        out.write(f"  keep if prevalence >= {min_present}\n")
        out.write(f"  keep if prevalence <= {max_present}\n\n")

        out.write("Filtering results\n-----------------\n")
        out.write(f"Dropped (too rare):     {dropped_rare}\n")
        out.write(f"Dropped (too common):   {dropped_common}\n")
        out.write(f"Kept after filters:     {n_kept}\n")
        out.write(f"Filter retention:       {filter_pct:.2f}%\n\n")

        out.write("Pattern collapsing\n------------------\n")
        out.write(f"Unique CN profiles after filtering: {n_unique}\n")
        out.write(f"Collapsible features:               {n_would_collapse}\n")

        if collapsed:
            collapse_pct = ((n_kept - n_unique) / n_kept * 100) if n_kept else 0
            out.write(f"Collapsing applied:                 YES\n")
            out.write(f"Final feature count:                {n_features}\n")
            out.write(f"Collapse reduction:                 {collapse_pct:.2f}%\n\n")
        elif collapse_requested:
            out.write(f"Collapsing applied:                 NO (nothing to collapse)\n")
            out.write(f"Final feature count:                {n_features}\n\n")
        else:
            out.write(f"Collapsing applied:                 NO (not requested)\n")
            out.write(f"Final feature count:                {n_features}\n\n")

        sizes = [len(g) for g in final_genes]
        if sizes:
            size_counts = Counter(sizes)
            out.write("Cluster size distribution (genes per feature)\n")
            out.write("-" * 45 + "\n")
            out.write("n_genes\tcount\n")
            for k in sorted(size_counts):
                out.write(f"{k}\t{size_counts[k]}\n")


# ── CLI ──────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Build a gene copy-number matrix from PanTA clusters.json.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("-V", "--version", action="version",
                    version=f"%(prog)s {__version__}")
    ap.add_argument("--clusters", required=True, type=Path,
                    help="Path to clusters.json from pangenome output.")
    ap.add_argument("--rtab", type=Path, default=None,
                    help="Optional gene_presence_absence.Rtab for canonical "
                         "sample list.  If omitted, samples are derived from "
                         "gene IDs in clusters.json.")
    ap.add_argument("-o", "--outdir", required=True, type=Path,
                    help="Output directory.")
    ap.add_argument("--prefix", default="gene_cn_matrix",
                    help="Filename prefix (default: gene_cn_matrix).")
    ap.add_argument("--min-present", type=int, default=2,
                    help="Keep clusters present in >= K samples (default: 2).")
    ap.add_argument("--min-absent", type=int, default=2,
                    help="Keep clusters absent in >= A samples (default: 2).")
    ap.add_argument("--collapse", action="store_true",
                    help="Collapse clusters with identical CN profiles into "
                         "single features (off by default).")
    ap.add_argument("--gzip-outputs", action="store_true",
                    help="Write gzip companions for the ML matrix.")

    args = ap.parse_args(argv)

    run(
        clusters_path=args.clusters,
        rtab_path=args.rtab,
        outdir=args.outdir,
        prefix=args.prefix,
        min_present=args.min_present,
        min_absent=args.min_absent,
        collapse=args.collapse,
        gzip_outputs=args.gzip_outputs,
    )


if __name__ == "__main__":
    main()
