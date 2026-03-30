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

import csv
import datetime
import fcntl
import json
import logging
import pathlib
import uuid
from typing import Any, Dict, List, Optional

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
        import yaml
        with open(out, "w") as fh:
            yaml.dump(raw_config, fh, default_flow_style=False)

    def flush_to_master(self) -> None:
        """Append per-run log rows to master_log.tsv under an exclusive lock.

        The per-run file (``run_logs/{run_id}.tsv``) is kept as a backup.
        """
        if not self._run_log.exists():
            return

        with open(self._run_log, "r", newline="") as src:
            reader = csv.reader(src, delimiter="\t")
            next(reader, None)  # skip header
            data_rows = list(reader)

        if not data_rows:
            return

        _ensure_master_log(self.master_log)

        with open(self.master_log, "a", newline="") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                writer = csv.writer(fh, delimiter="\t")
                for row in data_rows:
                    writer.writerow(row)
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

        log.info(
            "Flushed %d fold rows to %s (backup: %s)",
            len(data_rows), self.master_log, self._run_log,
        )
