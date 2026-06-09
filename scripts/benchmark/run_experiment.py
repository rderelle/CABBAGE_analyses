#!/usr/bin/env python3
"""
CLI entry point for the AMR benchmark pipeline.

Usage:
    python run_experiment.py --config path/to/config.yaml [--results-dir results/]

Can also be invoked by absolute path on HPC:
    python /path/to/CABBAGE_analyses/scripts/benchmark/run_experiment.py --config ...
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys

# Allow running by absolute path without package install
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from benchmark.config import load_config
from benchmark.runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CABBAGE AMR Benchmark Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        required=True,
        help="Path to YAML experiment config file",
    )
    parser.add_argument(
        "--results-dir", "-o",
        default="results",
        help="Root directory for benchmark outputs (default: results/)",
    )
    parser.add_argument(
        "--variance-threshold",
        type=float,
        default=0.0,
        help="Drop features with variance below this value (default: 0 = keep all)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Override the auto-generated run ID",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from previous run: skip already-completed folds and "
             "combos, reuse existing run_ids where applicable.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    cfg = load_config(args.config)
    results_dir = pathlib.Path(args.results_dir)

    run_id = run_experiment(
        cfg,
        results_dir=results_dir,
        variance_threshold=args.variance_threshold,
        run_id=args.run_id,
        resume=args.resume,
    )

    print(f"\nBenchmark complete. run_id={run_id}")
    print(f"Results: {results_dir}")
    print(f"Master log: {results_dir / 'master_log.tsv'}")


if __name__ == "__main__":
    main()
