"""
Data loading utilities for the AMR benchmark pipeline.

Handles reading gzipped TSV feature matrices, phenotype cohort files,
and PopPUNK cluster assignments.  Intersects sample IDs across all
sources and returns ML-ready arrays.

Storage policy
--------------
Feature matrices are kept as scipy CSR (int8 values, int32 indices when
possible) by default.  However, our unitig representations are 33 – 50 %
dense, and at that density CSR is *larger* than a plain int8 ndarray
(every non-zero pays for 4-byte indices).  Worse, when nnz exceeds
``np.iinfo(np.int32).max`` the CSR is forced to int64 indices, which
``RandomForestClassifier``/``SGDClassifier``/``GradientBoostingClassifier``
refuse to consume.

To handle both regimes correctly :func:`load_feature_matrix` measures
density and switches storage based on a configurable threshold (default
20 %): when the matrix is dense enough that the dense int8 form is
smaller and faster than the CSR, we keep it dense.  All downstream model
wrappers in this package already accept either layout via
``scipy.sparse.issparse(X)`` checks, so no changes are required at the
caller side.
"""

from __future__ import annotations

import gc
import gzip
import logging
import os
import pathlib
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import sparse

from .config import ClusterConfig, ExperimentConfig, PhenotypeConfig, RepresentationConfig

log = logging.getLogger(__name__)

#: Density threshold (fraction of non-zero cells) at which we prefer dense
#: int8 storage over CSR.  The break-even point in pure RAM terms is around
#: 1/(idx_bytes + value_bytes) = 1/5 = 20 % for int32-indexed CSR with int8
#: values; we honour that boundary by default and let users override via
#: the ``AMR_BENCHMARK_DENSE_DENSITY`` environment variable for
#: experimentation.
DEFAULT_DENSE_DENSITY = float(os.environ.get("AMR_BENCHMARK_DENSE_DENSITY", "0.20"))

#: Hard ceiling on dense materialisation; refuse to densify a matrix
#: bigger than this even if its density would justify it.  Override via
#: ``AMR_BENCHMARK_MAX_DENSE_BYTES``.  Default 200 GiB — enough for every
#: species we currently benchmark except Salmonella, which falls back to
#: int64 sparse and is documented as bigmem-only.
DEFAULT_MAX_DENSE_BYTES = int(
    os.environ.get("AMR_BENCHMARK_MAX_DENSE_BYTES", str(200 * 1024 ** 3))
)


FeatureMatrix = Union[sparse.csr_matrix, np.ndarray]


def _open_maybe_gz(path: pathlib.Path):
    """Return a text-mode file handle, transparently decompressing .gz."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path)


def _downcast_csr_indices(M: sparse.spmatrix) -> sparse.spmatrix:
    """Force CSR ``indices``/``indptr`` to int32 whenever it is safe.

    SciPy promotes both arrays to int64 when ``max(M, N, nnz, M*N)``
    exceeds the int32 limit (≈2.15e9).  scikit-learn estimators that
    rely on Cython tree code (``RandomForestClassifier``,
    ``GradientBoostingClassifier``) and ``SGDClassifier`` reject
    int64-indexed sparse and raise ``ValueError``.  XGBoost, LightGBM
    and HistGradientBoosting are unaffected.

    Downcasting is lossless as long as the actual content fits, i.e.
    ``n_cols < 2**31`` and ``nnz < 2**31``.  Both hold trivially for
    every representation we ship: the largest unitigs matrix has ~1.5M
    features and well under 1B non-zeros.  We therefore convert the
    arrays in place when the format is CSR and skip otherwise.
    """
    if not sparse.issparse(M):
        return M
    if M.format != "csr":
        M = M.tocsr()
    int32_max = np.iinfo(np.int32).max
    if M.shape[1] >= int32_max or M.nnz >= int32_max:
        log.warning(
            "  CSR exceeds int32 capacity (n_cols=%d, nnz=%d); leaving "
            "int64 indices in place — sklearn RF/SGD will not run on this matrix.",
            M.shape[1], M.nnz,
        )
        return M
    if M.indices.dtype != np.int32:
        M.indices = M.indices.astype(np.int32, copy=False)
    if M.indptr.dtype != np.int32:
        M.indptr = M.indptr.astype(np.int32, copy=False)
    return M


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
) -> Dict[str, str]:
    """Load cluster assignments.  Returns {sample_id: cluster_label}.

    The cluster label is intentionally kept as a string.  PopPUNK and
    fastlin both emit non-numeric labels (e.g. PopPUNK subclusters
    ``32_63_297_314_694`` or fastlin sublineages ``4.3.2``); casting
    them to ``int`` would either fail outright or, worse, silently
    misparse via PEP 515 (``int("1_302") == 1302``).  The
    string-to-int remap happens in ``load_experiment_data`` after
    intersecting samples, so downstream code still receives a numeric
    array.
    """
    if cfg is None:
        return {}

    path = cfg.resolved_path(base)
    clusters: Dict[str, str] = {}
    with open(path) as fh:
        header = fh.readline().strip().split(",")
        id_idx = header.index(cfg.id_column)
        cl_idx = header.index(cfg.cluster_column)
        for line in fh:
            parts = line.strip().split(",")
            clusters[parts[id_idx]] = parts[cl_idx]

    log.info("Loaded %d cluster assignments from %s", len(clusters), path.name)
    return clusters


def load_feature_matrix(
    rep: RepresentationConfig,
    base: pathlib.Path,
    keep_samples: Optional[set] = None,
    dense_density: float = DEFAULT_DENSE_DENSITY,
    max_dense_bytes: int = DEFAULT_MAX_DENSE_BYTES,
) -> Tuple[List[str], List[str], FeatureMatrix]:
    """Stream-load a tab-separated binary feature matrix (optionally gzipped).

    Returns ``(sample_ids, feature_names, X)`` where ``X`` is either a
    ``scipy.sparse.csr_matrix`` (sparse representations such as gene
    presence/absence or pyseer patterns) or a contiguous int8
    ``np.ndarray`` (dense representations such as filtered unitig hits).

    The dense/sparse choice is made per-call based on the observed
    density:

    * If ``nnz / (n_samples * n_features) >= dense_density`` (default
      20 %) and the resulting dense buffer fits within ``max_dense_bytes``
      (default 200 GiB), the dense ``np.ndarray`` produced by
      ``np.vstack`` is returned directly — bypassing CSR allocation
      altogether.
    * Otherwise we build a CSR.  ``_downcast_csr_indices`` is then
      applied by :func:`load_experiment_data` to keep the indices in
      int32 wherever it is safe.

    Parameters
    ----------
    rep : RepresentationConfig
    base : pathlib.Path
    keep_samples : optional set of sample ids to retain (pre-filter).
    dense_density : float
        Density above which dense storage is preferred.  Override via
        ``AMR_BENCHMARK_DENSE_DENSITY``.
    max_dense_bytes : int
        Hard cap on dense materialisation; falls back to CSR if the
        dense buffer would exceed this.  Override via
        ``AMR_BENCHMARK_MAX_DENSE_BYTES``.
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
    # Free the per-row buffers immediately; np.vstack already copied the
    # data into a contiguous ndarray, so keeping ``rows_data`` alive just
    # doubles peak RAM.  An explicit ``gc.collect`` makes the release
    # observable to the kernel before we potentially allocate a large
    # CSR companion.
    del rows_data
    gc.collect()

    n_samples, n_features = X.shape
    nnz = int(np.count_nonzero(X))
    density = nnz / (n_samples * n_features) if n_samples and n_features else 0.0
    dense_bytes = X.nbytes  # int8 → exactly n_samples * n_features
    sparse_bytes_int32 = nnz * (1 + 4) + (n_samples + 1) * 4  # values + indices + indptr
    log.info(
        "  Raw matrix: %d samples x %d features (nnz=%d, density=%.2f%%, "
        "dense=%.1f GiB, csr32≈%.1f GiB)",
        n_samples,
        n_features,
        nnz,
        100.0 * density,
        dense_bytes / 1024 ** 3,
        sparse_bytes_int32 / 1024 ** 3,
    )

    if density >= dense_density and dense_bytes <= max_dense_bytes:
        log.info(
            "  Storing as DENSE int8 ndarray (density %.1f%% >= threshold "
            "%.1f%%, %.1f GiB <= cap %.1f GiB)",
            100.0 * density,
            100.0 * dense_density,
            dense_bytes / 1024 ** 3,
            max_dense_bytes / 1024 ** 3,
        )
        return sample_ids, feature_names, X

    if density >= dense_density and dense_bytes > max_dense_bytes:
        log.warning(
            "  Density %.1f%% would justify dense storage but %.1f GiB "
            "exceeds the %.1f GiB cap; falling back to CSR.  Set "
            "AMR_BENCHMARK_MAX_DENSE_BYTES to override.",
            100.0 * density,
            dense_bytes / 1024 ** 3,
            max_dense_bytes / 1024 ** 3,
        )

    X_sparse = sparse.csr_matrix(X)
    del X
    gc.collect()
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
    keep_idx = np.fromiter((idx_map[s] for s in common), dtype=np.int64, count=len(common))

    if sparse.issparse(X):
        X_final = X[keep_idx]
        X_final = _downcast_csr_indices(X_final)
    else:
        # Fancy indexing on an ndarray returns a copy already; this also
        # drops the larger pre-filter rows so the original array can be
        # collected.
        X_final = np.ascontiguousarray(X[keep_idx])
    del X
    gc.collect()
    y = np.array([labels[s] for s in common], dtype=np.int8)
    if cluster_map:
        # Map distinct cluster labels (strings) to stable int ids so
        # downstream consumers (e.g. StratifiedGroupKFold) get a
        # numeric array.  Sorting first keeps ids reproducible across
        # runs.
        unique_labels = sorted({cluster_map[s] for s in common})
        label_to_id = {lbl: i for i, lbl in enumerate(unique_labels)}
        clusters_arr = np.array(
            [label_to_id[cluster_map[s]] for s in common], dtype=np.int32,
        )
        log.info(
            "  Mapped %d distinct cluster labels to int ids (e.g. %r → %d)",
            len(unique_labels),
            unique_labels[0],
            0,
        )
    else:
        clusters_arr = None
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
