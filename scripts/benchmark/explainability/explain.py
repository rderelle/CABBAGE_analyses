"""
CLI entry-point for the explainability layer.

Usage examples::

    # 1) Single run, default knobs (200 samples, top-1000 features, all folds)
    python -m benchmark.explainability.explain --run <run_dir>

    # 2) Subset of folds
    python -m benchmark.explainability.explain --run <run_dir> --folds 0,1

    # 3) Shortcut: pick the canonical run by (species, drug, model)
    python -m benchmark.explainability.explain \
        --results /projects/.../benchmark_results \
        --species Neisseria_gonorrhoeae --drug penicillin --model xgboost

    # 4) Batch via master_log
    python -m benchmark.explainability.explain \
        --master-log /projects/.../master_log.tsv \
        --where "f1 >= 0.85 AND model in ('xgboost','lightgbm','random_forest')" \
        --top-n 20

    # 6) Full test fold + all features (use on a fat node; add --allow-large-shap if the
    #    CLI estimates > ~32 GiB dense working set)
    python -m benchmark.explainability.explain --run <run_dir> \\
        --full-test --no-feature-cap --allow-large-shap --force

The CLI never modifies anything outside ``<run_dir>/explanations/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import cli_filters, plots, replay, router, summary
from .result import SHAPResult

log = logging.getLogger("benchmark.explainability")

# Rough dense buffer budget (shap values + X_subset + transient copies).
_LARGE_SHAP_BYTES_SOFT = 2 * 1024**3   # warn above this
_LARGE_SHAP_BYTES_HARD = 32 * 1024**3  # abort unless --allow-large-shap


# ── argument parsing ─────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="benchmark.explainability.explain",
        description="Generate SHAP explanations for finished benchmark runs.",
    )

    target = p.add_argument_group("Target selection (pick one)")
    target.add_argument(
        "--run", type=Path,
        help="Path to a single benchmark run directory.",
    )
    target.add_argument(
        "--master-log", type=Path,
        help="Path to master_log.tsv; combined with --where / --top-n.",
    )
    target.add_argument(
        "--results", type=Path,
        help="Root benchmark_results directory; used by --species/--drug/--model "
        "shortcut and by --master-log to resolve run paths.",
    )
    target.add_argument("--species", help="Species shortcut (uses latest run_id).")
    target.add_argument("--drug", help="Antibiotic shortcut.")
    target.add_argument("--representation", help="Representation shortcut (default: variants).")
    target.add_argument("--model", help="Model name shortcut.")
    target.add_argument("--cv-strategy", default="random", help="(default: random)")

    flt = p.add_argument_group("Master-log filtering")
    flt.add_argument("--where", help="SQL-ish predicate, see cli_filters.py for syntax.")
    flt.add_argument("--top-n", type=int, default=None,
                     help="Keep top-N rows after sorting by --sort-by.")
    flt.add_argument("--sort-by", default="f1",
                     help="Column used for --top-n ordering (default: f1).")

    knobs = p.add_argument_group("Explanation knobs")
    knobs.add_argument("--folds", default=None,
                       help="Comma-separated fold indices (default: all).")
    knobs.add_argument("--max-samples", type=int, default=200,
                       help="Stratified subsample size from X_test (ignored if --full-test).")
    knobs.add_argument("--top-features", type=int, default=1000,
                       help="Keep top-K features per fold by mean |SHAP| (ignored if "
                       "--no-feature-cap).")
    knobs.add_argument(
        "--full-test",
        action="store_true",
        help="Explain every row in the test fold (no subsampling). Overrides --max-samples.",
    )
    knobs.add_argument(
        "--no-feature-cap",
        action="store_true",
        help="Keep all features after SHAP (no top-K projection). Overrides --top-features. "
        "Can use enormous RAM on wide matrices; see --allow-large-shap.",
    )
    knobs.add_argument(
        "--allow-large-shap",
        action="store_true",
        help="Required when the estimated dense SHAP working set would exceed ~32 GiB "
        "(full test × full features). Prevents accidental OOM on login nodes.",
    )
    knobs.add_argument("--background-size", type=int, default=100,
                       help="Background dataset size for Linear/Kernel engines.")
    knobs.add_argument("--engine", default=None,
                       choices=sorted(router.KNOWN_ENGINES),
                       help="Override the auto-routed engine.")
    knobs.add_argument("--time-budget", type=float, default=1800.0,
                       help="Kernel engine: abort if projected runtime exceeds this (s).")
    knobs.add_argument("--seed", type=int, default=0,
                       help="Subsampling RNG seed (does NOT change model fit).")

    qa = p.add_argument_group("Replay sanity-check")
    qa.add_argument("--min-agreement", type=float, default=0.99,
                    help="Required predictions.csv agreement (default: 0.99).")
    qa.add_argument("--allow-mismatch", action="store_true",
                    help="Downgrade agreement failure to a warning.")

    out = p.add_argument_group("Output")
    out.add_argument("--output-subdir", default="explanations",
                     help="Sub-directory under the run dir to write to.")
    out.add_argument("--skip-plots", action="store_true",
                     help="Don't generate beeswarm/bar/dependence PNGs.")
    out.add_argument("--skip-summary", action="store_true",
                     help="Don't write top_features.tsv.")
    out.add_argument("--top-n-summary", type=int, default=200,
                     help="Top-N rows in top_features.tsv (default: 200).")
    out.add_argument("--force", action="store_true",
                     help="Re-explain even if explanations/ already exists.")

    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return p


# ── target resolution ───────────────────────────────────────────────────

def _resolve_shortcut_runs(args) -> List[Path]:
    """Resolve --species/--drug/--model into one or more run directories."""
    if not (args.species or args.drug or args.model):
        return []
    if not args.results:
        raise SystemExit(
            "--species/--drug/--model shortcut requires --results <benchmark_results>"
        )
    rep = args.representation or "variants"
    cv = args.cv_strategy or "random"
    base = Path(args.results) / args.species / args.drug / rep / args.model / cv
    if not base.is_dir():
        raise SystemExit(f"Shortcut path does not exist: {base}")
    # Pick the latest run by mtime (deterministic enough for an interactive helper).
    runs = sorted(
        (p for p in base.iterdir() if p.is_dir() and (p / "config_snapshot.yaml").exists()),
        key=lambda p: p.stat().st_mtime,
    )
    if not runs:
        raise SystemExit(f"No completed runs under {base}")
    return [runs[-1]]


def _resolve_master_log_runs(args) -> List[Path]:
    if not args.master_log:
        return []
    if not args.results:
        raise SystemExit("--master-log requires --results <benchmark_results>")
    rows = cli_filters.select_runs(
        args.master_log, args.where, args.top_n, sort_by=args.sort_by,
    )
    return cli_filters.runs_to_dirs(rows, args.results)


def _resolve_targets(args) -> List[Path]:
    if args.run:
        return [Path(args.run)]
    runs = _resolve_shortcut_runs(args)
    if runs:
        return runs
    runs = _resolve_master_log_runs(args)
    if runs:
        return runs
    raise SystemExit(
        "No target selected.  Pass --run, --species/--drug/--model, or "
        "--master-log/--where."
    )


# ── one-run explanation ─────────────────────────────────────────────────

def _effective_explain_knobs(replay_obj, args) -> tuple[int, int]:
    """Resolve ``--full-test`` / ``--no-feature-cap`` into concrete integers."""
    n_test = len(replay_obj.samples_test)
    n_feat = int(replay_obj.n_features_full)
    max_s = n_test if args.full_test else int(args.max_samples)
    top_k = n_feat if args.no_feature_cap else int(args.top_features)
    return max_s, top_k


def _estimate_dense_shap_bytes(n_samples: int, n_features: int, engine: str) -> int:
    """Conservative float32 footprint for tree/linear SHAP paths (order of magnitude)."""
    # Tree / linear: full shap matrix + densified X + copies → ×4 margin.
    per_matrix = int(n_samples) * int(n_features) * 4
    return per_matrix * 4 if engine == router.ENGINE_TREE else per_matrix * 3


def _check_shap_memory_budget(
    n_samples: int,
    n_features: int,
    engine: str,
    *,
    allow_large: bool,
) -> None:
    if engine == router.ENGINE_KOVER_RULES:
        # Output is n_test × n_rules (rules ≪ features); never gated here.
        return
    est = _estimate_dense_shap_bytes(n_samples, n_features, engine)
    gib = est / 1024**3
    if est > _LARGE_SHAP_BYTES_SOFT:
        log.warning(
            "  Estimated dense explanation working set ≈ %.1f GiB "
            "(~%d samples × %d features, engine=%s).",
            gib, n_samples, n_features, engine,
        )
    if est > _LARGE_SHAP_BYTES_HARD and not allow_large:
        raise SystemExit(
            f"Refusing to allocate ~{gib:.1f} GiB for SHAP without --allow-large-shap. "
            "Use subsampling (--max-samples / default), projection (--top-features), "
            "or submit on a fat node and pass --allow-large-shap explicitly."
        )


def _parse_folds_arg(value: Optional[str], available: List[int]) -> List[int]:
    if not value:
        return list(available)
    out = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(int(token))
    bad = [f for f in out if f not in available]
    if bad:
        raise SystemExit(
            f"Folds {bad} not available; have {available}"
        )
    return out


def _dispatch_engine(
    engine: str,
    *,
    replay_obj,
    run_dir: Path,
    args,
    rng: np.random.Generator,
    max_samples: int,
    top_features: int,
) -> SHAPResult:
    if engine == router.ENGINE_TREE:
        from .explainers.tree import explain_tree
        return explain_tree(
            replay=replay_obj,
            max_samples=max_samples,
            top_features=top_features,
            rng=rng,
        )
    if engine == router.ENGINE_LINEAR:
        from .explainers.linear import explain_linear
        return explain_linear(
            replay=replay_obj,
            max_samples=max_samples,
            top_features=top_features,
            background_size=args.background_size,
            rng=rng,
        )
    if engine == router.ENGINE_KERNEL:
        from .explainers.kernel import explain_kernel
        return explain_kernel(
            replay=replay_obj,
            max_samples=max_samples,
            top_features=top_features,
            background_size=args.background_size,
            rng=rng,
            time_budget_seconds=args.time_budget,
        )
    if engine == router.ENGINE_KOVER_RULES:
        from .explainers.kover_rules import explain_kover_rules
        return explain_kover_rules(
            replay=replay_obj,
            run_dir=run_dir,
            top_features=top_features,
        )
    if engine == router.ENGINE_LIME:
        raise SystemExit(
            "LIME engine is deferred to v2.  Use --engine tree/linear/kernel."
        )
    raise ValueError(f"Unknown engine: {engine}")


def explain_run(run_dir: Path, args) -> dict:
    """Explain all selected folds of a single run.  Returns the manifest."""
    run_dir = run_dir.resolve()
    out_dir = run_dir / args.output_subdir
    if out_dir.exists() and not args.force:
        if (out_dir / "manifest.json").exists():
            log.info(
                "  %s already present; skip (use --force to overwrite)",
                out_dir,
            )
            with open(out_dir / "manifest.json") as fh:
                return json.load(fh)
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = replay.parse_run_dir(run_dir)
    cfg = replay.load_snapshot(run_dir)
    engine = router.route_model(parts["model"], override=args.engine)
    folds = _parse_folds_arg(args.folds, replay.available_folds(run_dir))

    log.info(
        "=== Explain %s/%s/%s/%s/%s | engine=%s | folds=%s | full_test=%s "
        "no_feature_cap=%s ===",
        parts["species"], parts["drug"], parts["rep"],
        parts["model"], parts["cv"], engine, folds,
        args.full_test,
        args.no_feature_cap,
    )

    results: List[SHAPResult] = []
    per_fold_runtime = []
    rng = np.random.default_rng(args.seed)

    for fold_idx in folds:
        t_fold = time.time()
        replay_obj = replay.replay_fold(
            run_dir, fold_idx,
            min_agreement=args.min_agreement,
            allow_mismatch=args.allow_mismatch,
        )
        max_samples, top_features = _effective_explain_knobs(replay_obj, args)
        _check_shap_memory_budget(
            max_samples,
            top_features,
            engine,
            allow_large=bool(args.allow_large_shap),
        )
        if args.full_test or args.no_feature_cap:
            log.info(
                "  Fold %d effective knobs: max_samples=%d, top_features=%d "
                "(n_test=%d, n_features_full=%d)",
                fold_idx, max_samples, top_features,
                len(replay_obj.samples_test), replay_obj.n_features_full,
            )
        try:
            res = _dispatch_engine(
                engine,
                replay_obj=replay_obj,
                run_dir=run_dir,
                args=args,
                rng=rng,
                max_samples=max_samples,
                top_features=top_features,
            )
        except RuntimeError as e:
            log.warning("  Fold %d skipped: %s", fold_idx, e)
            continue
        res.save(out_dir / f"shap_values_fold{fold_idx}.npz")
        results.append(res)
        per_fold_runtime.append({
            "fold": int(fold_idx),
            "engine_runtime_s": float(res.runtime_seconds),
            "replay_train_time_s": float(replay_obj.train_time_seconds),
            "total_s": float(time.time() - t_fold),
            "agreement": float(replay_obj.agreement),
            "max_samples": int(max_samples),
            "top_features": int(top_features),
            "shap_shape": [int(res.shap_values.shape[0]), int(res.shap_values.shape[1])],
        })
        # Allow gc between folds — wide-matrix runs accumulate memory fast.
        del replay_obj

    if not results:
        raise SystemExit("All folds failed; nothing to write.")

    if not args.skip_summary:
        summary.write_top_features_tsv(
            results, out_dir / "top_features.tsv", top_n=args.top_n_summary,
        )

    if not args.skip_plots:
        try:
            plot_top_n = min(20, int(results[0].shap_values.shape[1]))
            plots.render_all(results, out_dir, top_n=plot_top_n)
        except Exception as exc:  # noqa: BLE001 — plots must never block the artefact
            log.warning("  Plot rendering failed (non-fatal): %s", exc)

    manifest = {
        "run_dir": str(run_dir),
        "engine": engine,
        "model_name": parts["model"],
        "representation": parts["rep"],
        "species": parts["species"],
        "drug": parts["drug"],
        "cv_strategy": parts["cv"],
        "folds_explained": [int(r.fold_idx) for r in results],
        "full_test": bool(args.full_test),
        "no_feature_cap": bool(args.no_feature_cap),
        "allow_large_shap": bool(args.allow_large_shap),
        "n_samples_explained": int(results[0].shap_values.shape[0]),
        "top_features_stored": int(results[0].shap_values.shape[1]),
        "max_samples_cli": int(args.max_samples),
        "top_features_cli": int(args.top_features),
        "background_size": int(args.background_size),
        "min_agreement": float(args.min_agreement),
        "per_fold": per_fold_runtime,
        "versions": _env_versions(),
        "command_line": " ".join(sys.argv),
        "config_random_seed": int(cfg.random_seed),
    }
    with open(out_dir / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    log.info("  Wrote manifest.json (%d fold result(s))", len(results))
    return manifest


def _env_versions() -> dict:
    """Snapshot package versions so a paper can reproduce the explanations."""
    info = {"python": platform.python_version()}
    for mod in ["numpy", "scipy", "pandas", "sklearn", "xgboost", "lightgbm",
                "shap", "matplotlib"]:
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except ImportError:
            info[mod] = "not-installed"
    return info


# ── entry ───────────────────────────────────────────────────────────────

def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    targets = _resolve_targets(args)
    log.info("Resolved %d run target(s).", len(targets))

    failed: List[Path] = []
    for run in targets:
        try:
            explain_run(run, args)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001 — keep going across runs
            log.error("Run failed: %s — %s", run, exc, exc_info=True)
            failed.append(run)

    if failed:
        log.warning(
            "%d run(s) failed: %s", len(failed),
            ", ".join(str(p) for p in failed),
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
