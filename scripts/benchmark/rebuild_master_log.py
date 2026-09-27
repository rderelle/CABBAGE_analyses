#!/usr/bin/env python3
"""
Reconstruct master_log.tsv from the output directory tree.

Walks ``results/{species}/{antibiotic}/{rep}/{model}/{cv_strat}/{run_id}/``
directories, reads ``predictions.csv`` and ``config_snapshot.yaml``, recomputes
metrics, and writes a fresh ``master_log.tsv``.

This is a safety net: if the master log is ever lost, corrupted, or out of
sync with the actual run artifacts, this script regenerates it from the
ground truth stored alongside each run.

Usage:
    python rebuild_master_log.py --results-dir results/
    python rebuild_master_log.py --results-dir results/ --output rebuilt_master_log.tsv
    # Drop XGBoost runs from the rebuilt log without deleting them on disk:
    python rebuild_master_log.py --results-dir results/ --exclude-models xgboost
"""

from __future__ import annotations

import argparse
import collections
import csv
import logging
import pathlib
import sys
from typing import Dict, List, Optional

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from benchmark.evaluate import compute_metrics
from benchmark.logger import MASTER_LOG_COLUMNS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

DEPTH_SPECIES = 0
DEPTH_ANTIBIOTIC = 1
DEPTH_REP = 2
DEPTH_MODEL = 3
DEPTH_CV = 4
DEPTH_RUN = 5


def _iter_run_dirs(
    results_dir: pathlib.Path,
    exclude_models: Optional[set] = None,
):
    """Yield (species, antibiotic, rep, model, cv_strat, run_id, run_path).

    ``exclude_models`` (if given) drops directory subtrees whose ``model``
    segment exactly matches a name in the set.  Matching happens at the
    directory level, so the entire ``.../<model>/`` subtree is skipped —
    no predictions.csv is read, no metrics are recomputed, the runs stay
    on disk untouched.  Use this to hide e.g. legacy XGBoost runs from
    the master log without deleting them.
    """
    exclude_models = exclude_models or set()
    for species_d in sorted(results_dir.iterdir()):
        if not species_d.is_dir() or species_d.name in ("run_logs",):
            continue
        for ab_d in sorted(species_d.iterdir()):
            if not ab_d.is_dir():
                continue
            for rep_d in sorted(ab_d.iterdir()):
                if not rep_d.is_dir():
                    continue
                for model_d in sorted(rep_d.iterdir()):
                    if not model_d.is_dir():
                        continue
                    if model_d.name in exclude_models:
                        continue
                    for cv_d in sorted(model_d.iterdir()):
                        if not cv_d.is_dir():
                            continue
                        for run_d in sorted(cv_d.iterdir()):
                            if not run_d.is_dir():
                                continue
                            yield (
                                species_d.name,
                                ab_d.name,
                                rep_d.name,
                                model_d.name,
                                cv_d.name,
                                run_d.name,
                                run_d,
                            )


def _load_snapshot(run_path: pathlib.Path) -> dict:
    snap = run_path / "config_snapshot.yaml"
    if snap.exists():
        try:
            with open(snap) as fh:
                return yaml.safe_load(fh) or {}
        except yaml.YAMLError:
            try:
                with open(snap) as fh:
                    return yaml.load(fh, Loader=yaml.UnsafeLoader) or {}
            except yaml.YAMLError:
                log.warning("Could not parse %s, skipping snapshot", snap)
    return {}


def _rebuild_fold_rows(
    species: str,
    antibiotic: str,
    rep: str,
    model: str,
    cv_strat: str,
    run_id: str,
    run_path: pathlib.Path,
) -> List[Dict]:
    pred_path = run_path / "predictions.csv"
    if not pred_path.exists():
        return []

    snapshot = _load_snapshot(run_path)
    random_seed = snapshot.get("experiment", {}).get("random_seed", "")
    resampling = snapshot.get("evaluation", {}).get("resampling", "") or ""

    with open(pred_path, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        has_prob = "y_prob" in fieldnames
        fold_data: Dict[int, list] = collections.defaultdict(list)
        for row in reader:
            fold_data[int(row["fold"])].append(row)

    rows = []
    for fold_idx in sorted(fold_data):
        entries = fold_data[fold_idx]
        y_true = np.array([int(e["y_true"]) for e in entries])
        y_pred = np.array([int(e["y_pred"]) for e in entries])
        y_prob: Optional[np.ndarray] = None
        if has_prob:
            try:
                y_prob = np.array([float(e["y_prob"]) for e in entries])
            except (ValueError, KeyError):
                pass

        # Recompute the FULL metric set from disk. `compute_metrics`'s default
        # list omits `f1_macro` (the primary metric for cross-method
        # comparison), so we must request it explicitly here — otherwise every
        # rebuilt row gets f1_macro = nan regardless of what's in predictions.
        metrics = compute_metrics(
            y_true, y_pred, y_prob,
            requested=[
                "accuracy", "precision", "recall", "f1", "f1_macro",
                "auroc", "auprc", "mcc", "specificity",
            ],
        )

        row = {
            "run_id": run_id,
            "timestamp": "",
            "species": species,
            "antibiotic": antibiotic,
            "representation": rep,
            "model": model,
            "cv_strategy": cv_strat,
            "fold": fold_idx,
            "n_train": "",
            "n_test": len(entries),
            "n_features": "",
            "random_seed": random_seed,
            "resampling": resampling,
            "train_time_s": "",
            "notes": "rebuilt",
        }
        for m in [
            "accuracy", "precision", "recall", "f1", "f1_macro",
            "auroc", "auprc", "mcc", "specificity",
        ]:
            row[m] = f"{metrics.get(m, float('nan')):.4f}"

        rows.append(row)
    return rows


def rebuild(
    results_dir: pathlib.Path,
    output: Optional[pathlib.Path] = None,
    exclude_models: Optional[set] = None,
) -> None:
    out_path = output or (results_dir / "master_log.tsv")
    all_rows: List[Dict] = []

    if exclude_models:
        log.info("Excluding models from rebuild: %s", sorted(exclude_models))

    for species, ab, rep, model, cv, run_id, run_path in _iter_run_dirs(
        results_dir, exclude_models=exclude_models,
    ):
        fold_rows = _rebuild_fold_rows(species, ab, rep, model, cv, run_id, run_path)
        if fold_rows:
            log.info(
                "  %s/%s/%s/%s/%s/%s: %d folds",
                species, ab, rep, model, cv, run_id, len(fold_rows),
            )
            all_rows.extend(fold_rows)

    if not all_rows:
        log.warning("No prediction data found under %s", results_dir)
        return

    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MASTER_LOG_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(all_rows)

    log.info("Wrote %d rows to %s", len(all_rows), out_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild master_log.tsv from output directory artifacts"
    )
    parser.add_argument("--results-dir", "-d", required=True)
    parser.add_argument(
        "--output", "-o", default=None,
        help="Output file (default: {results-dir}/master_log.tsv)",
    )
    parser.add_argument(
        "--exclude-models", nargs="*", default=None,
        metavar="MODEL",
        help="Skip these model directories (e.g. 'xgboost').  The on-disk "
             "runs are NOT deleted — they simply do not contribute rows to "
             "the rebuilt master log.  Useful for hiding deprecated model "
             "choices without giving up the ability to revisit them later.",
    )
    args = parser.parse_args()
    rdir = pathlib.Path(args.results_dir)
    out = pathlib.Path(args.output) if args.output else None
    excluded = set(args.exclude_models) if args.exclude_models else None
    rebuild(rdir, out, exclude_models=excluded)


if __name__ == "__main__":
    main()
