"""
Data loading utilities for the AMR benchmark pipeline.

Handles reading gzipped TSV feature matrices, phenotype cohort files,
and PopPUNK cluster assignments.  Intersects sample IDs across all
sources and returns ML-ready arrays.
"""

from __future__ import annotations

import gzip
import logging
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from .config import ClusterConfig, ExperimentConfig, PhenotypeConfig, RepresentationConfig

log = logging.getLogger(__name__)


def _open_maybe_gz(path: pathlib.Path):
    """Return a text-mode file handle, transparently decompressing .gz."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path)


def load_phenotype(
    cfg: PhenotypeConfig,
    base: pathlib.Path,
) -> Tuple[Dict[str, int], Dict[str, dict]]:
    """Load phenotype TSV and return {sample_id: label_int} plus metadata."""
    path = cfg.resolved_path(base)
    labels: Dict[str, int] = {}
    meta: Dict[str, dict] = {}
    pos = cfg.positive_class.lower()

    with open(path) as fh:
        header = fh.readline().strip().split("\t")
        label_idx = header.index(cfg.label_column)
        for line in fh:
            parts = line.strip().split("\t")
            sid = parts[0]
            raw_label = parts[label_idx].strip().lower()
            labels[sid] = 1 if raw_label == pos else 0
            meta[sid] = {h: parts[i] for i, h in enumerate(header)}

    log.info("Loaded %d phenotype labels from %s", len(labels), path.name)
    return labels, meta


def load_clusters(
    cfg: Optional[ClusterConfig],
    base: pathlib.Path,
) -> Dict[str, int]:
    """Load PopPUNK cluster assignments.  Returns {sample_id: cluster_int}."""
    if cfg is None:
        return {}

    path = cfg.resolved_path(base)
    clusters: Dict[str, int] = {}
    with open(path) as fh:
        header = fh.readline().strip().split(",")
        id_idx = header.index(cfg.id_column)
        cl_idx = header.index(cfg.cluster_column)
        for line in fh:
            parts = line.strip().split(",")
            clusters[parts[id_idx]] = int(parts[cl_idx])

    log.info("Loaded %d cluster assignments from %s", len(clusters), path.name)
    return clusters


def load_feature_matrix(
    rep: RepresentationConfig,
    base: pathlib.Path,
    keep_samples: Optional[set] = None,
) -> Tuple[List[str], List[str], sparse.csr_matrix]:
    """
    Stream-load a tab-separated binary feature matrix (optionally gzipped).

    Returns (sample_ids, feature_names, X_sparse).

    Parameters
    ----------
    rep : RepresentationConfig
    base : pathlib.Path
    keep_samples : optional set of sample ids to retain (pre-filter)
    """
    path = rep.resolved_path(base)
    log.info("Loading feature matrix from %s …", path.name)

    sample_ids: List[str] = []
    rows_data: List[np.ndarray] = []

    with _open_maybe_gz(path) as fh:
        header_line = fh.readline().strip()
        parts = header_line.split("\t")
        feature_names = parts[1:]

        for line in fh:
            fields = line.split("\t", 1)
            sid = fields[0]
            if keep_samples is not None and sid not in keep_samples:
                continue
            vals = np.fromstring(fields[1], dtype=np.int8, sep="\t")
            sample_ids.append(sid)
            rows_data.append(vals)

    X = np.vstack(rows_data)
    log.info(
        "  Raw matrix: %d samples x %d features", X.shape[0], X.shape[1]
    )

    X_sparse = sparse.csr_matrix(X)
    return sample_ids, feature_names, X_sparse


def load_experiment_data(
    cfg: ExperimentConfig,
    representation_name: str,
) -> Dict:
    """
    High-level loader: intersect feature matrix, phenotypes, and clusters.

    Returns a dict with keys:
        X       - scipy sparse matrix (n_samples, n_features)
        y       - numpy array of int labels
        samples - list of sample id strings (matching row order)
        features - list of feature name strings
        clusters - numpy array of cluster ints (or None)
        meta    - dict of per-sample metadata
    """
    base = cfg.base_dir

    rep = next(
        (r for r in cfg.representations if r.name == representation_name),
        None,
    )
    if rep is None:
        available = [r.name for r in cfg.representations]
        raise ValueError(
            f"Representation '{representation_name}' not found. "
            f"Available: {available}"
        )

    labels, meta = load_phenotype(cfg.phenotype, base)
    cluster_map = load_clusters(cfg.clusters, base)

    pheno_set = set(labels)
    sample_ids, feature_names, X = load_feature_matrix(
        rep, base, keep_samples=pheno_set,
    )

    common = set(sample_ids) & pheno_set
    if cluster_map:
        common &= set(cluster_map)
    common = sorted(common)

    if not common:
        raise RuntimeError("No overlapping samples across matrix / phenotype / clusters")

    idx_map = {sid: i for i, sid in enumerate(sample_ids)}
    keep_idx = [idx_map[s] for s in common]

    X_final = X[keep_idx]
    y = np.array([labels[s] for s in common], dtype=np.int8)
    clusters_arr = (
        np.array([cluster_map[s] for s in common], dtype=np.int32)
        if cluster_map else None
    )
    meta_final = {s: meta[s] for s in common}

    log.info(
        "Experiment data ready: %d samples, %d features, %d R / %d S",
        len(common), X_final.shape[1], int(y.sum()), int((1 - y).sum()),
    )

    return {
        "X": X_final,
        "y": y,
        "samples": common,
        "features": feature_names,
        "clusters": clusters_arr,
        "meta": meta_final,
    }
