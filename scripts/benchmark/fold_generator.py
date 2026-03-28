"""
Cross-validation fold generators for the AMR benchmark pipeline.

Supports:
  - random        : StratifiedKFold
  - lineage_aware : custom grouped split using PopPUNK cluster IDs
  - phylogeny_aware : (stub) tree-based splits for future IQ-TREE integration
"""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

log = logging.getLogger(__name__)

FoldList = List[Tuple[np.ndarray, np.ndarray]]


def generate_folds(
    strategy: str,
    y: np.ndarray,
    n_folds: int = 10,
    random_seed: int = 42,
    groups: Optional[np.ndarray] = None,
) -> FoldList:
    """
    Generate CV folds using the specified strategy.

    Parameters
    ----------
    strategy : one of "random", "lineage_aware", "phylogeny_aware"
    y : label array (0/1)
    n_folds : number of folds
    random_seed : for reproducibility
    groups : cluster/group array (required for lineage_aware)

    Returns
    -------
    list of (train_indices, test_indices) tuples
    """
    if strategy == "random":
        return _random_folds(y, n_folds, random_seed)
    elif strategy == "lineage_aware":
        if groups is None:
            raise ValueError("lineage_aware CV requires cluster/group labels")
        return _lineage_aware_folds(y, groups, n_folds, random_seed)
    elif strategy == "phylogeny_aware":
        return _phylogeny_aware_folds(y, n_folds, random_seed, groups)
    else:
        raise ValueError(f"Unknown CV strategy: {strategy}")


def _random_folds(y: np.ndarray, n_folds: int, seed: int) -> FoldList:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = [(train.copy(), test.copy()) for train, test in skf.split(np.zeros(len(y)), y)]
    log.info("Generated %d random stratified folds", len(folds))
    return folds


def _lineage_aware_folds(
    y: np.ndarray,
    groups: np.ndarray,
    n_folds: int,
    seed: int,
) -> FoldList:
    """
    Lineage-aware (homology-aware) folds: no PopPUNK cluster appears in
    both train and test within the same fold.  Uses StratifiedGroupKFold
    where groups = cluster IDs.
    """
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_folds:
        log.warning(
            "Only %d unique clusters for %d folds — reducing n_folds to %d",
            len(unique_groups), n_folds, len(unique_groups),
        )
        n_folds = len(unique_groups)

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = [
        (train.copy(), test.copy())
        for train, test in sgkf.split(np.zeros(len(y)), y, groups)
    ]
    log.info("Generated %d lineage-aware folds (%d clusters)", len(folds), len(unique_groups))
    return folds


def _phylogeny_aware_folds(
    y: np.ndarray,
    n_folds: int,
    seed: int,
    groups: Optional[np.ndarray] = None,
) -> FoldList:
    """
    Phylogeny-aware folds (stub).

    Full implementation requires a Newick tree from IQ-TREE.  For now,
    falls back to lineage_aware if groups are available, otherwise random.
    """
    log.warning(
        "phylogeny_aware CV is not yet fully implemented; "
        "falling back to lineage_aware (if clusters available) or random"
    )
    if groups is not None:
        return _lineage_aware_folds(y, groups, n_folds, seed)
    return _random_folds(y, n_folds, seed)


def save_folds(folds: FoldList, path: pathlib.Path) -> None:
    """Persist fold indices as JSON for reproducibility."""
    data = [
        {"train": train.tolist(), "test": test.tolist()}
        for train, test in folds
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(data, fh)
    log.info("Saved %d folds to %s", len(folds), path)


def load_folds(path: pathlib.Path) -> FoldList:
    """Load previously saved fold indices."""
    with open(path) as fh:
        data = json.load(fh)
    folds = [
        (np.array(d["train"], dtype=int), np.array(d["test"], dtype=int))
        for d in data
    ]
    log.info("Loaded %d folds from %s", len(folds), path)
    return folds
