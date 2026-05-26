#!/usr/bin/env python3
"""
Report completion status for all (representation x model x cv_strategy)
combinations defined in a YAML config, by scanning the output directory.

Usage:
    python check_progress.py --config config.yaml --results-dir results/
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from benchmark.config import load_config
from benchmark.logger import get_completed_folds


def check(
    config_path: pathlib.Path,
    results_dir: pathlib.Path,
) -> None:
    if not config_path.is_file():
        sys.exit(f"ERROR: --config '{config_path}' not found.")
    if config_path.suffix.lower() not in {".yaml", ".yml"}:
        sys.exit(
            f"ERROR: --config must be the experiment YAML "
            f"(e.g. Staphylococcus_aureus_ciprofloxacin.yaml), not "
            f"'{config_path}'.  Pass the .yaml file the run was "
            f"submitted with — not the .slurm script."
        )
    cfg = load_config(str(config_path))

    total_combos = 0
    complete_combos = 0
    partial_combos = 0
    missing_combos = 0

    for rep in cfg.representations:
        print(f"\n{cfg.species} / {cfg.antibiotic} / {rep.name}:")

        for model_cfg in cfg.models:
            for cv_strat in cfg.cv_strategies:
                total_combos += 1
                combo_dir = (
                    results_dir / cfg.species / cfg.antibiotic
                    / rep.name / model_cfg.name / cv_strat
                )
                if not combo_dir.is_dir():
                    print(
                        f"  {model_cfg.name:25s} | {cv_strat:15s}: "
                        f"  0/{cfg.n_folds} folds  MISSING"
                    )
                    missing_combos += 1
                    continue

                best_count = 0
                best_run = None
                for run_dir in sorted(combo_dir.iterdir(), reverse=True):
                    if not run_dir.is_dir():
                        continue
                    pred = run_dir / "predictions.csv"
                    done = get_completed_folds(pred, cfg.n_folds)
                    if len(done) > best_count:
                        best_count = len(done)
                        best_run = run_dir.name
                    if best_count == cfg.n_folds:
                        break

                if best_count == cfg.n_folds:
                    tag = "COMPLETE"
                    complete_combos += 1
                elif best_count > 0:
                    tag = f"PARTIAL (run_id={best_run})"
                    partial_combos += 1
                else:
                    tag = "MISSING"
                    missing_combos += 1

                print(
                    f"  {model_cfg.name:25s} | {cv_strat:15s}: "
                    f"{best_count:3d}/{cfg.n_folds} folds  {tag}"
                )

    print(f"\n--- Summary ---")
    print(f"Total combos:    {total_combos}")
    print(f"  Complete:      {complete_combos}")
    print(f"  Partial:       {partial_combos}")
    print(f"  Missing:       {missing_combos}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check benchmark progress against a config file",
    )
    parser.add_argument("--config", "-c", required=True, help="YAML config")
    parser.add_argument("--results-dir", "-o", required=True, help="Results root dir")
    args = parser.parse_args()
    check(pathlib.Path(args.config), pathlib.Path(args.results_dir))


if __name__ == "__main__":
    main()
