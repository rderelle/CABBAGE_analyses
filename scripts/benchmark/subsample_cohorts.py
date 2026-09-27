#!/usr/bin/env python3
"""
Build a *memory-matched, lineage-stratified* subsampled copy of the cohorts.

Why
---
The unitig matrices for the three largest species (E. coli, Salmonella, MTB)
are too big to fit the sklearn / dense-cast path within a 920 GiB node: the
dense training fold is ``n_samples x n_features x 4 bytes`` and the sparse
fallback overflows scipy's int32 CSR index (nnz >= 2**31).  Cutting the number
of *isolates* shrinks the dense fold linearly and is the cleanest fix.

This script does **not** touch the big feature matrices.  It only writes
smaller per-(species, drug) cohort TSVs; the benchmark's data loader
intersects the representation matrix with the cohort file
(``common = set(sample_ids) & pheno_set``), so a smaller cohort automatically
means fewer matrix rows are loaded and cast.  Every representation of a pair is
driven by the same cohort file, so all reps stay on the *identical* isolate set
(clean for cross-representation comparison and lineage-aware CV).

What it does
------------
For each (species, drug) row of ``cohorts/index.tsv`` whose species is one of
the targets:

* if the cohort already has ``<= cap`` isolates -> copied verbatim (no loss);
* otherwise -> **stratified random subsample** to ``cap`` isolates that
    - preserves the resistance *prevalence* (R/S ratio of the full cohort), and
    - preserves the PopPUNK / fastlin *lineage* composition (proportional
      allocation across clusters within each phenotype class, with an optional
      floor so rare lineages are not silently dropped).

Caps are **memory-matched**: E. coli's unitig matrix is ~2x wider than
Salmonella/MTB, so E. coli gets ~half the isolates for the same dense-fold
footprint (~170 GiB/fold at the defaults below).

Outputs (all under ``--out-dir``, default ``cohorts_subsampled/``):
    <out-dir>/<species>/<drug>.tsv      # subsampled (or copied) cohort
    <out-dir>/index.tsv                 # index restricted to the target species,
                                        # with n_total/n_susceptible/n_resistant
                                        # updated to the subsampled counts
    <out-dir>/subsample_manifest.tsv    # per-pair before/after audit trail

The originals under ``cohorts/`` are never modified (read-only).

Usage
-----
    python subsample_cohorts.py --data-root /path/to/cabbage_payload            # dry-run report
    python subsample_cohorts.py --data-root /path/to/cabbage_payload --write    # actually write

    # override a cap:
    python subsample_cohorts.py --data-root ... --cap Escherichia_coli=6000 --write
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import random
import shutil
import sys
import zlib
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

# -----------------------------------------------------------------------------
# Defaults
# -----------------------------------------------------------------------------
# Memory-matched isolate caps.  E. coli unitigs ~10.3 M features vs ~5.1 M for
# Salmonella/MTB, so E. coli gets ~half the isolates for the same dense fold
# (~170 GiB at these numbers).  A cap is an UPPER BOUND: pairs already below it
# keep every isolate.
DEFAULT_CAPS: Dict[str, int] = {
    "Escherichia_coli": 5000,
    "Salmonella_enterica": 10000,
    "Mycobacterium_tuberculosis": 10000,
}

# Per-species RNG bases (mirror generate_configs.py::SPECIES_SEEDS) so the
# subsample is reproducible.
SPECIES_SEEDS: Dict[str, int] = {
    "Escherichia_coli": 87,
    "Salmonella_enterica": 112,
    "Mycobacterium_tuberculosis": 33,
}

# The isolate-selection RNG lives in its OWN numeric namespace, far away from
# the CV/model seeds used by the benchmark (SPECIES_SEEDS ~10-1112). This makes
# the subsampling draw provably independent of — and never numerically equal to
# — any fold/model seed, while staying deterministic and distinct per pair.
SUBSAMPLE_SEED_SALT = 900_000

# Cohort TSV layout: sample id is column 0, phenotype is a named column.
SAMPLE_COL = 0
PHENOTYPE_COL_NAME = "phenotype"

# Cluster CSV layout (both PopPUNK and fastlin emit this exact header).
CLUSTER_ID_COL = "Taxon"
CLUSTER_LABEL_COL = "Cluster"

# Label a sample with no cluster assignment as its own stratum so it is still
# eligible for selection rather than silently dropped.
NO_CLUSTER = "__NA__"


# -----------------------------------------------------------------------------
# IO helpers
# -----------------------------------------------------------------------------
def load_clusters(path: pathlib.Path) -> Dict[str, str]:
    """Return {sample_id: cluster_label} from a ``Taxon,Cluster`` CSV."""
    clusters: Dict[str, str] = {}
    if not path.is_file():
        return clusters
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return clusters
        try:
            id_idx = header.index(CLUSTER_ID_COL)
            cl_idx = header.index(CLUSTER_LABEL_COL)
        except ValueError:
            # Fall back to first two columns.
            id_idx, cl_idx = 0, 1
        for row in reader:
            if len(row) > max(id_idx, cl_idx):
                clusters[row[id_idx]] = row[cl_idx]
    return clusters


def cluster_csv_for(clustering_dir: pathlib.Path, species: str) -> pathlib.Path:
    """PopPUNK if present on disk, else fastlin — mirrors common.smk::cluster_csv."""
    pp = clustering_dir / species / "poppunk_clusters" / "poppunk_clusters_clusters.csv"
    if pp.is_file():
        return pp
    return clustering_dir / species / "fastlin_clusters" / "fastlin_clusters_clusters.csv"


def read_cohort(path: pathlib.Path) -> Tuple[List[str], int]:
    """Return (data_lines, phenotype_col_idx). ``data_lines`` excludes the header;
    each entry is the raw (newline-stripped) TSV line, preserved verbatim so we
    never lose columns when rewriting."""
    with open(path) as fh:
        header = fh.readline().rstrip("\n")
        cols = header.split("\t")
        try:
            pidx = cols.index(PHENOTYPE_COL_NAME)
        except ValueError:
            pidx = 1
        data = [ln.rstrip("\n") for ln in fh if ln.strip()]
    return [header] + data, pidx


# -----------------------------------------------------------------------------
# Allocation: largest-remainder proportional split, capped at group size,
# with an optional floor.
# -----------------------------------------------------------------------------
def allocate(sizes: Dict[str, int], target: int, floor: int = 0) -> Dict[str, int]:
    """Distribute ``target`` picks across groups proportionally to ``sizes``.

    * never exceeds a group's size,
    * applies ``floor`` (>=1 typically) per group when the budget allows,
    * hits ``target`` exactly when ``target <= sum(sizes)``.
    """
    total = sum(sizes.values())
    if target >= total:
        return dict(sizes)
    if target <= 0:
        return {k: 0 for k in sizes}

    alloc = {k: 0 for k in sizes}

    # Optional floor, only if we can afford at least `floor` for every group.
    if floor > 0:
        floored = {k: min(floor, s) for k, s in sizes.items()}
        if sum(floored.values()) <= target:
            alloc = floored

    remaining = target - sum(alloc.values())
    if remaining > 0:
        capacity = {k: sizes[k] - alloc[k] for k in sizes}
        cap_total = sum(capacity.values())
        if cap_total > 0:
            raw = {k: remaining * capacity[k] / cap_total for k in sizes}
            base = {k: int(math.floor(raw[k])) for k in sizes}
            # never exceed capacity
            base = {k: min(base[k], capacity[k]) for k in sizes}
            for k in sizes:
                alloc[k] += base[k]
            leftover = target - sum(alloc.values())
            # hand out the remaining units by largest fractional remainder,
            # skipping groups that are already full.
            frac = sorted(
                sizes.keys(),
                key=lambda k: (raw[k] - math.floor(raw[k])),
                reverse=True,
            )
            i = 0
            while leftover > 0 and frac:
                k = frac[i % len(frac)]
                if alloc[k] < sizes[k]:
                    alloc[k] += 1
                    leftover -= 1
                i += 1
                # safety: if we looped over everyone and nobody had capacity, stop
                if i > len(frac) * (max(sizes.values()) + 1):
                    break
    return alloc


# -----------------------------------------------------------------------------
# Core subsample for one cohort
# -----------------------------------------------------------------------------
def stratified_subsample(
    data_lines: List[str],
    pidx: int,
    clusters: Dict[str, str],
    cap: int,
    rng: random.Random,
    floor: int,
) -> List[str]:
    """Return the header + selected data lines (order-preserving-ish)."""
    header, rows = data_lines[0], data_lines[1:]
    if len(rows) <= cap:
        return data_lines  # keep all

    # Group rows by phenotype, then by cluster.
    by_pheno: Dict[str, List[str]] = defaultdict(list)
    for ln in rows:
        parts = ln.split("\t")
        pheno = parts[pidx].strip().lower() if len(parts) > pidx else "unknown"
        by_pheno[pheno].append(ln)

    n_total = len(rows)
    # Preserve prevalence: proportional target per phenotype class (largest
    # remainder across classes so the class targets sum to exactly `cap`).
    class_sizes = {p: len(v) for p, v in by_pheno.items()}
    class_target = allocate(class_sizes, cap, floor=0)

    selected: List[str] = []
    for pheno, lines in by_pheno.items():
        t = class_target[pheno]
        if t >= len(lines):
            selected.extend(lines)
            continue
        # Within the class, stratify by cluster (proportional + floor).
        by_cluster: Dict[str, List[str]] = defaultdict(list)
        for ln in lines:
            sid = ln.split("\t")[SAMPLE_COL]
            by_cluster[clusters.get(sid, NO_CLUSTER)].append(ln)
        cl_sizes = {c: len(v) for c, v in by_cluster.items()}
        cl_alloc = allocate(cl_sizes, t, floor=floor)
        for c, lines_c in by_cluster.items():
            k = cl_alloc[c]
            if k >= len(lines_c):
                selected.extend(lines_c)
            elif k > 0:
                selected.extend(rng.sample(lines_c, k))

    # Deterministic order: keep original file order for reproducibility/diffing.
    order = {ln: i for i, ln in enumerate(rows)}
    selected.sort(key=lambda ln: order.get(ln, 1 << 30))
    return [header] + selected


def count_pheno(data_lines: List[str], pidx: int) -> Tuple[int, int, int]:
    """(n_total, n_susceptible, n_resistant) over the data rows."""
    rows = data_lines[1:]
    c = Counter()
    for ln in rows:
        parts = ln.split("\t")
        p = parts[pidx].strip().lower() if len(parts) > pidx else "unknown"
        c[p] += 1
    return len(rows), c.get("susceptible", 0), c.get("resistant", 0)


def n_clusters(data_lines: List[str], clusters: Dict[str, str]) -> int:
    seen = set()
    for ln in data_lines[1:]:
        sid = ln.split("\t")[SAMPLE_COL]
        seen.add(clusters.get(sid, NO_CLUSTER))
    return len(seen)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--data-root",
        default="/rds/general/project/cabbagedata/live/cabbage_payload",
        help="Payload root containing cohorts/ and clustering/.",
    )
    ap.add_argument(
        "--index", help="Cohort index TSV (default <data-root>/cohorts/index.tsv)."
    )
    ap.add_argument(
        "--out-dir",
        help="Output cohorts dir (default <data-root>/cohorts_subsampled).",
    )
    ap.add_argument(
        "--species",
        action="append",
        help="Target species (repeatable). Default: the three big cohorts.",
    )
    ap.add_argument(
        "--cap",
        action="append",
        default=[],
        metavar="SPECIES=N",
        help="Override a per-species cap, e.g. --cap Escherichia_coli=6000.",
    )
    ap.add_argument(
        "--floor",
        type=int,
        default=1,
        help="Minimum isolates kept per (phenotype x cluster) stratum when the "
        "budget allows (default 1; 0 disables).",
    )
    ap.add_argument(
        "--write",
        action="store_true",
        help="Actually write outputs. Without this flag it's a dry-run report.",
    )
    args = ap.parse_args(argv)

    data_root = pathlib.Path(args.data_root).resolve()
    index_path = pathlib.Path(args.index) if args.index else data_root / "cohorts" / "index.tsv"
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else data_root / "cohorts_subsampled"
    clustering_dir = data_root / "clustering"

    if not index_path.is_file():
        sys.exit(f"ERROR: cohort index not found: {index_path}")

    caps = dict(DEFAULT_CAPS)
    for spec in args.cap:
        if "=" not in spec:
            sys.exit(f"ERROR: --cap expects SPECIES=N, got '{spec}'")
        sp, n = spec.split("=", 1)
        caps[sp] = int(n)

    targets = set(args.species) if args.species else set(DEFAULT_CAPS)

    # Read the full index.
    with open(index_path) as fh:
        idx_reader = csv.reader(fh, delimiter="\t")
        idx_header = next(idx_reader)
        idx_rows = [r for r in idx_reader if r]

    col = {name: i for i, name in enumerate(idx_header)}
    cf_idx = col["cohort_file"]

    # Cache cluster maps per species.
    cluster_cache: Dict[str, Dict[str, str]] = {}

    manifest: List[dict] = []
    out_index_rows: List[List[str]] = []
    n_written = 0
    n_copied = 0

    for row in idx_rows:
        cohort_file = row[cf_idx]  # e.g. "Escherichia_coli/amikacin.tsv"
        species_dir = cohort_file.split("/")[0]
        if species_dir not in targets:
            continue

        cap = caps.get(species_dir)
        if cap is None:
            print(f"  [skip] no cap defined for {species_dir}", file=sys.stderr)
            continue

        src = index_path.parent / cohort_file
        if not src.is_file():
            print(f"  [warn] missing cohort file: {src}", file=sys.stderr)
            continue

        if species_dir not in cluster_cache:
            cluster_cache[species_dir] = load_clusters(
                cluster_csv_for(clustering_dir, species_dir)
            )
        clusters = cluster_cache[species_dir]

        data_lines, pidx = read_cohort(src)
        n_full, s_full, r_full = count_pheno(data_lines, pidx)
        cl_full = n_clusters(data_lines, clusters)

        # Distinct, deterministic per-pair seed in the subsampling namespace.
        seed = SUBSAMPLE_SEED_SALT + SPECIES_SEEDS.get(species_dir, 300) + zlib.crc32(cohort_file.encode())
        rng = random.Random(seed)

        if n_full <= cap:
            new_lines = data_lines
            action = "copy"
            n_copied += 1
        else:
            new_lines = stratified_subsample(
                data_lines, pidx, clusters, cap, rng, args.floor
            )
            action = "subsample"
            n_written += 1

        n_sub, s_sub, r_sub = count_pheno(new_lines, pidx)
        cl_sub = n_clusters(new_lines, clusters)

        manifest.append(
            dict(
                species=species_dir,
                drug=pathlib.Path(cohort_file).stem,
                action=action,
                cap=cap,
                seed=seed,
                n_full=n_full, n_sub=n_sub,
                R_full=r_full, R_sub=r_sub,
                S_full=s_full, S_sub=s_sub,
                clusters_full=cl_full, clusters_sub=cl_sub,
            )
        )

        # Build the output index row with updated counts.
        out_row = list(row)
        for name, val in (("n_total", n_sub), ("n_susceptible", s_sub), ("n_resistant", r_sub)):
            if name in col:
                out_row[col[name]] = str(val)
        out_index_rows.append(out_row)

        if args.write:
            dst = out_dir / cohort_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(dst, "w") as fh:
                fh.write("\n".join(new_lines) + "\n")

    # Write index + manifest.
    if args.write:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "index.tsv", "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(idx_header)
            w.writerows(out_index_rows)
        man_cols = list(manifest[0].keys()) if manifest else []
        with open(out_dir / "subsample_manifest.tsv", "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(man_cols)
            for m in manifest:
                w.writerow([m[c] for c in man_cols])

    # Report.
    print(f"{'MODE: WRITE' if args.write else 'MODE: DRY-RUN (use --write to apply)'}")
    print(f"index      : {index_path}")
    print(f"out-dir    : {out_dir}")
    print(f"targets    : {', '.join(sorted(targets))}")
    print(f"caps       : {caps}")
    print(f"pairs      : {len(manifest)}  (subsampled={n_written}, copied-whole={n_copied})")
    print()
    hdr = f"{'species':<28}{'drug':<28}{'act':<10}{'full->sub':>16}{'R full->sub':>16}{'clusters':>16}"
    print(hdr)
    print("-" * len(hdr))
    for m in manifest:
        print(
            f"{m['species']:<28}{m['drug']:<28}{m['action']:<10}"
            f"{str(m['n_full'])+'->'+str(m['n_sub']):>16}"
            f"{str(m['R_full'])+'->'+str(m['R_sub']):>16}"
            f"{str(m['clusters_full'])+'->'+str(m['clusters_sub']):>16}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
