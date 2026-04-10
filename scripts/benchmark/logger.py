"""
Structured logging for the AMR benchmark pipeline.

Maintains an append-only master_log.tsv with one row per fold, and
writes per-run artifacts (predictions, fold indices, config snapshot).

Concurrency safety: during a run, fold rows are written to a per-run
log file (``run_logs/{run_id}.tsv``).  At experiment end the caller
invokes ``flush_to_master()`` which appends those rows to
``master_log.tsv`` under an exclusive file lock, so parallel Slurm
jobs sharing the same ``results_dir`` cannot corrupt the master.
"""

from __future__ import annotations

import collections
import csv
import datetime
import fcntl
import json
import logging
import pathlib
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

log = logging.getLogger(__name__)

MASTER_LOG_COLUMNS = [
    "run_id", "timestamp", "species", "antibiotic", "representation",
    "model", "cv_strategy", "fold", "n_train", "n_test", "n_features",
    "random_seed", "resampling",
    "accuracy", "precision", "recall", "f1", "f1_macro",
    "auroc", "auprc", "mcc", "specificity",
    "train_time_s", "notes",
]


def _ensure_master_log(path: pathlib.Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(MASTER_LOG_COLUMNS)


def generate_run_id() -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    short = uuid.uuid4().hex[:8]
    return f"{ts}_{short}"


def get_completed_folds(
    predictions_csv: pathlib.Path,
    n_folds: int,
) -> Set[int]:
    """Return the set of fold indices that are fully written in *predictions_csv*.

    Uses ``fold_indices.json`` (expected alongside *predictions_csv*) to
    determine the expected test-set size per fold.  This handles
    lineage-aware CV where fold sizes can differ significantly.

    Falls back to mode-based detection when fold_indices is unavailable.
    """
    if not predictions_csv.exists():
        return set()
    try:
        with open(predictions_csv, "r", newline="") as fh:
            reader = csv.DictReader(fh)
            counts: Dict[int, int] = collections.Counter()
            for row in reader:
                counts[int(row["fold"])] += 1
    except (KeyError, ValueError):
        return set()

    if not counts:
        return set()

    fold_indices_path = predictions_csv.parent / "fold_indices.json"
    if fold_indices_path.exists():
        try:
            with open(fold_indices_path) as fh:
                fold_data = json.load(fh)
            expected_per_fold = {i: len(d["test"]) for i, d in enumerate(fold_data)}
            return {
                f for f, c in counts.items()
                if c >= expected_per_fold.get(f, c)
            }
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    expected = collections.Counter(counts.values()).most_common(1)[0][0]
    return {f for f, c in counts.items() if c >= expected}


def find_existing_run(
    results_dir: pathlib.Path,
    species: str,
    antibiotic: str,
    representation: str,
    model: str,
    cv_strategy: str,
    n_folds: int,
) -> Tuple[Optional[str], Set[int]]:
    """Scan for the most recent run directory and its completed folds.

    Returns ``(run_id, completed_fold_set)``.  If no prior run exists
    returns ``(None, set())``.
    """
    combo_dir = (
        results_dir / species / antibiotic
        / representation / model / cv_strategy
    )
    if not combo_dir.is_dir():
        return None, set()

    best_run_id: Optional[str] = None
    best_folds: Set[int] = set()
    for run_dir in sorted(combo_dir.iterdir(), reverse=True):
        if not run_dir.is_dir():
            continue
        pred = run_dir / "predictions.csv"
        done = get_completed_folds(pred, n_folds)
        if len(done) > len(best_folds):
            best_run_id = run_dir.name
            best_folds = done
        if len(best_folds) == n_folds:
            break
    return best_run_id, best_folds


def discard_incomplete_folds(
    predictions_csv: pathlib.Path,
    complete_folds: Set[int],
) -> None:
    """Rewrite *predictions_csv* keeping only rows for *complete_folds*."""
    if not predictions_csv.exists():
        return
    with open(predictions_csv, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames
        rows = [r for r in reader if int(r["fold"]) in complete_folds]
    with open(predictions_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class BenchmarkLogger:
    """Handles all logging I/O for a single experiment run."""

    def __init__(self, results_dir: pathlib.Path, run_id: Optional[str] = None):
        self.results_dir = results_dir
        self.run_id = run_id or generate_run_id()
        self.master_log = results_dir / "master_log.tsv"
        _ensure_master_log(self.master_log)

        run_logs_dir = results_dir / "run_logs"
        run_logs_dir.mkdir(parents=True, exist_ok=True)
        self._run_log = run_logs_dir / f"{self.run_id}.tsv"
        with open(self._run_log, "w", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(MASTER_LOG_COLUMNS)

    def run_dir(
        self,
        species: str,
        antibiotic: str,
        representation: str,
        model: str,
        cv_strategy: str,
    ) -> pathlib.Path:
        d = (
            self.results_dir / species / antibiotic
            / representation / model / cv_strategy / self.run_id
        )
        d.mkdir(parents=True, exist_ok=True)
        return d

    def log_fold(
        self,
        species: str,
        antibiotic: str,
        representation: str,
        model: str,
        cv_strategy: str,
        fold: int,
        n_train: int,
        n_test: int,
        n_features: int,
        random_seed: int,
        resampling: Optional[str],
        metrics: Dict[str, float],
        train_time_s: float,
        notes: str = "",
    ) -> None:
        """Append one fold result row to the master log."""
        row = {
            "run_id": self.run_id,
            "timestamp": datetime.datetime.now().isoformat(),
            "species": species,
            "antibiotic": antibiotic,
            "representation": representation,
            "model": model,
            "cv_strategy": cv_strategy,
            "fold": fold,
            "n_train": n_train,
            "n_test": n_test,
            "n_features": n_features,
            "random_seed": random_seed,
            "resampling": resampling or "",
            "train_time_s": f"{train_time_s:.2f}",
            "notes": notes,
        }
        for m in ["accuracy", "precision", "recall", "f1", "f1_macro",
                   "auroc", "auprc", "mcc", "specificity"]:
            row[m] = f"{metrics.get(m, float('nan')):.4f}"

        with open(self._run_log, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=MASTER_LOG_COLUMNS, delimiter="\t")
            writer.writerow(row)

    def save_predictions(
        self,
        run_path: pathlib.Path,
        sample_ids: List[str],
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray],
        fold_indices: List[int],
        fold_number: int = 0,
    ) -> None:
        """Save per-sample predictions for a single fold."""
        pred_path = run_path / "predictions.csv"
        write_header = not pred_path.exists()

        with open(pred_path, "a", newline="") as fh:
            writer = csv.writer(fh)
            if write_header:
                cols = ["sample_id", "fold", "y_true", "y_pred"]
                if y_prob is not None:
                    cols.append("y_prob")
                writer.writerow(cols)
            for i, idx in enumerate(fold_indices):
                row = [sample_ids[idx], fold_number, int(y_true[i]), int(y_pred[i])]
                if y_prob is not None:
                    row.append(f"{y_prob[i]:.4f}")
                writer.writerow(row)

    def save_config_snapshot(self, run_path: pathlib.Path, raw_config: Dict[str, Any]) -> None:
        """Save a copy of the experiment config used for this run."""
        out = run_path / "config_snapshot.yaml"
        import copy
        import yaml
        clean = copy.deepcopy(raw_config)
        clean.pop("_base_dir", None)
        with open(out, "w") as fh:
            yaml.dump(clean, fh, default_flow_style=False)

    def resume_run_log(self, run_id: str) -> None:
        """Switch the per-run log to an existing run_id and append.

        If the per-run log already exists from a previous job, new fold
        rows are appended and ``flush_to_master`` only flushes the NEW
        rows (those added after the snapshot count taken here).
        """
        self.run_id = run_id
        run_logs_dir = self.results_dir / "run_logs"
        run_logs_dir.mkdir(parents=True, exist_ok=True)
        self._run_log = run_logs_dir / f"{run_id}.tsv"
        if self._run_log.exists():
            with open(self._run_log, "r", newline="") as fh:
                reader = csv.reader(fh, delimiter="\t")
                next(reader, None)
                self._prev_row_count = sum(1 for _ in reader)
        else:
            self._prev_row_count = 0
            with open(self._run_log, "w", newline="") as fh:
                writer = csv.writer(fh, delimiter="\t")
                writer.writerow(MASTER_LOG_COLUMNS)

    def flush_to_master(self) -> None:
        """Append per-run log rows to master_log.tsv under an exclusive lock.

        Only rows added since this logger was created (or since
        ``resume_run_log`` was called) are flushed, so previously
        flushed rows from an earlier job are not duplicated.
        The per-run file (``run_logs/{run_id}.tsv``) is kept as a backup.
        """
        if not self._run_log.exists():
            return

        skip = getattr(self, "_prev_row_count", 0)

        with open(self._run_log, "r", newline="") as src:
            reader = csv.reader(src, delimiter="\t")
            next(reader, None)  # skip header
            all_rows = list(reader)

        new_rows = all_rows[skip:]
        if not new_rows:
            return

        _ensure_master_log(self.master_log)

        with open(self.master_log, "a", newline="") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                writer = csv.writer(fh, delimiter="\t")
                for row in new_rows:
                    writer.writerow(row)
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

        log.info(
            "Flushed %d new fold rows to %s (backup: %s)",
            len(new_rows), self.master_log, self._run_log,
        )
