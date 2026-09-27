#!/usr/bin/env python3
"""Back-fill benchmark sentinels for `(species, drug)` pairs that already have
complete results on disk.

For every `(species, drug)` pair in the cohort index, writes a sentinel
under `<results_dir>/.snakemake/sentinels/<species>/<drug>.done` *iff* the
active preset's expected `(representation, model)` cross-product is fully
present.

**Source of truth**

By default the script walks the per-fold `predictions.csv` tree directly:

    <results_dir>/<species>/<drug>/<rep>/<model>/<cv>/<run_id>/predictions.csv

A (rep, model) is considered "done" iff at least one `predictions.csv`
exists under that path. This is the ground truth — `master_log.tsv` can
fall behind disk when runs finish but the log isn't updated. Pass
``--source master-log`` to fall back to the master_log lookup if you have
a reason to trust it (e.g. comparing two presets that share results).

Pairs with partial coverage are reported but not claimed, so the next
`snakemake benchmark` run will pick them up and finish them. Pass
``--show-missing`` to see exactly which tuples are absent.

Usage:

    cd CABBAGE_analyses/workflow
    python scripts/claim_existing_results.py [--preset NAME] [--dry-run]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import textwrap

import yaml

# Allow running as `python scripts/claim_existing_results.py` from workflow/.
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sentinels import (  # noqa: E402
    canon_rep,
    expected_tuples,
    incomplete_cells_on_disk,
    index_master_log,
    missing_tuples,
    write_sentinel,
)


# ---------------------------------------------------------------------------
# Disk walk — ground truth for "has this (rep, model) been trained?"
#
# Layout produced by `scripts/benchmark/run_experiment.py`:
#
#   <results_dir>/<species>/<drug>/<rep>/<model>/<cv>/<run_id>/predictions.csv
#
# We don't care about cv_strategy / run_id / fold for completeness — one
# predictions.csv anywhere under the (rep, model) leaf is enough.
# ---------------------------------------------------------------------------
def observed_tuples_on_disk(
    results_dir: pathlib.Path, species: str, drug: str,
) -> set[tuple[str, str]]:
    pair_dir = results_dir / species / drug
    observed: set[tuple[str, str]] = set()
    if not pair_dir.is_dir():
        return observed
    for rep_dir in pair_dir.iterdir():
        if not rep_dir.is_dir():
            continue
        rep = rep_dir.name
        for model_dir in rep_dir.iterdir():
            if not model_dir.is_dir():
                continue
            model = model_dir.name
            # Look for at least one predictions.csv anywhere below.
            found = next(model_dir.rglob("predictions.csv"), None)
            if found is not None:
                observed.add((rep, model))
    return observed


# ---------------------------------------------------------------------------
# Lightweight, dependency-free replicas of common.smk's preset / cohort
# helpers. Keeping these here lets the script run outside Snakemake.
# ---------------------------------------------------------------------------
WORKFLOW_DIR = HERE.parent          # workflow/
CONFIG_DIR = WORKFLOW_DIR / "config"
REPO_ROOT = WORKFLOW_DIR.parent


def _load_yaml(path: pathlib.Path) -> dict:
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


_CORE_GROUPS = {"rf": ["random_forest"], "none": []}
_LR_GROUPS = {
    "fast":    ["sgd_log_loss"],
    "classic": ["logistic_regression"],
    "both":    ["sgd_log_loss", "logistic_regression"],
    "none":    [],
}
_GB_GROUPS = {
    "fast":         ["lightgbm"],
    "fast+xgboost": ["lightgbm", "xgboost"],
    "hist":         ["hist_gradient_boosting"],
    "all":          ["lightgbm", "xgboost", "hist_gradient_boosting"],
    "none":         [],
}


def load_preset(name: str) -> dict:
    raw = _load_yaml(CONFIG_DIR / "presets.yaml")
    if name not in raw.get("presets", {}):
        known = ", ".join(sorted(raw.get("presets", {}))) or "(none)"
        sys.exit(
            f"ERROR: preset '{name}' not found in {CONFIG_DIR/'presets.yaml'}. "
            f"Known: {known}"
        )
    return dict(raw["presets"][name])


_AMRRULES_DEFAULT_SPECIES = {"Neisseria_gonorrhoeae"}


def _amrrules_species_set(preset: dict) -> set[str] | None:
    val = preset.get("amrrules_species")
    if val is None:
        return set(_AMRRULES_DEFAULT_SPECIES)
    if isinstance(val, str):
        return None if val.upper() == "ALL" else {val}
    if isinstance(val, list):
        if any(str(v).upper() == "ALL" for v in val):
            return None
        return set(val)
    sys.exit(
        f"ERROR: bad amrrules_species {val!r}; expected null, 'ALL', or a list."
    )


def preset_model_names(preset: dict) -> list[str]:
    models: list[str] = []
    models += _CORE_GROUPS[preset["core"]]
    models += _LR_GROUPS[preset["lr"]]
    models += _GB_GROUPS[preset["gb"]]
    models += list(preset["externals"])
    drop = set(preset.get("exclude_models") or [])
    return [m for m in models if m not in drop]


def preset_models_for_species(preset: dict, species: str) -> list[str]:
    models = preset_model_names(preset)
    if "amrrules" in models:
        allowed = _amrrules_species_set(preset)
        if allowed is not None and species not in allowed:
            models = [m for m in models if m != "amrrules"]
    return models


def preset_reps_for_species(preset: dict, species: str, manifest: dict) -> list[str]:
    available_raw = manifest.get(species, [])
    available = {("snps" if r == "variants" else r) for r in available_raw}
    if preset.get("include_representations"):
        wanted = {
            ("snps" if r == "variants" else r)
            for r in preset["include_representations"]
        }
        keep = available & wanted
    else:
        keep = set(available)
    drop_map = preset.get("exclude_reps_per_species") or {}
    drop = {
        ("snps" if r == "variants" else r)
        for r in drop_map.get(species, [])
    }
    return sorted(keep - drop)


def load_cohort_pairs(cohort_index: pathlib.Path) -> list[tuple[str, str]]:
    import csv
    pairs: list[tuple[str, str]] = []
    with open(cohort_index) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            cf = row.get("cohort_file") or ""
            parts = cf.split("/", 1)
            if len(parts) != 2 or not parts[1].endswith(".tsv"):
                continue
            pairs.append((parts[0], parts[1][:-len(".tsv")]))
    return pairs


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--preset",
        help="Preset name (defaults to config.yaml's `preset:` key).",
    )
    ap.add_argument(
        "--source", choices=("disk", "master-log"), default="disk",
        help="Where to look for finished (rep, model) tuples. 'disk' (default) "
             "walks the predictions.csv tree; 'master-log' reads "
             "<results_dir>/master_log.tsv (faster, but can be stale).",
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help="Report what would be claimed without writing sentinels.",
    )
    ap.add_argument(
        "--show-missing", action="store_true",
        help="For each partial pair, list the missing (rep, model) tuples.",
    )
    args = ap.parse_args(argv)

    main_cfg = _load_yaml(CONFIG_DIR / "config.yaml")
    preset_name = args.preset or main_cfg["preset"]
    preset = load_preset(preset_name)
    species_cfg = main_cfg["species"]

    data_root = pathlib.Path(main_cfg["data_root"]).resolve()
    results_dir = (data_root / preset["results_dir"]).resolve()
    configs_dir = (data_root / preset["configs_dir"]).resolve()
    sentinel_root = results_dir / ".snakemake" / "sentinels"
    master_log = results_dir / "master_log.tsv"
    cohort_index = data_root / "cohorts" / "index.tsv"

    if not cohort_index.exists():
        sys.exit(f"ERROR: cohort index missing: {cohort_index}")

    if args.source == "master-log" and not master_log.exists():
        sys.exit(f"ERROR: --source master-log requested but {master_log} is missing.")

    manifest = (_load_yaml(CONFIG_DIR / "representations.yaml").get("species") or {})
    pairs = load_cohort_pairs(cohort_index)
    log_index: dict[tuple[str, str], set[tuple[str, str]]] = (
        index_master_log(master_log) if args.source == "master-log" else {}
    )

    print(textwrap.dedent(f"""
        Preset            : {preset_name}
        Source            : {args.source}
        Data root         : {data_root}
        Results dir       : {results_dir}
        Master log        : {master_log}{" (used)" if args.source == "master-log" else " (ignored)"}
        Sentinel root     : {sentinel_root}
        Cohort pairs      : {len(pairs)}
        Active species    : {len(species_cfg)}
        Models (global)   : {preset_model_names(preset)}
        amrrules species  : {sorted(_amrrules_species_set(preset)) if _amrrules_species_set(preset) is not None else 'ALL'}
    """).strip())
    print()

    claimed = 0
    partial = 0
    nothing = 0
    skipped_inactive = 0
    for species, drug in pairs:
        if species not in species_cfg:
            skipped_inactive += 1
            continue
        sentinel = sentinel_root / species / f"{drug}.done"

        # ── Preferred: fold/CV-granular disk check via the pair's config ──
        # This is the same check the workflow's `sentinels.py` now enforces,
        # so `claim` can never write a sentinel the workflow would consider
        # incomplete (the "over-claim" bug). Falls back to the legacy coarse
        # check only for --source master-log or if the config YAML is absent.
        config_path = configs_dir / species / f"{species}_{drug}.yaml"
        if args.source == "disk" and config_path.is_file():
            _, _, n_folds, incomplete, cells = incomplete_cells_on_disk(
                results_dir, config_path,
            )
            total = len(cells)
            if not incomplete:
                if not args.dry_run:
                    cell_set = set(cells)
                    write_sentinel(
                        sentinel,
                        preset_name=preset_name,
                        species=species,
                        drug=drug,
                        expected=cell_set,
                        observed=cell_set,
                        source="claim",
                    )
                print(f"  CLAIM  {species:32s} {drug:32s}  "
                      f"({total} cells x {n_folds} folds)")
                claimed += 1
            elif len(incomplete) < total:
                partial += 1
                print(f"  partial {species:31s} {drug:32s}  "
                      f"({total - len(incomplete)}/{total} cells)")
                if args.show_missing:
                    for rep, model, cv, got in sorted(incomplete):
                        print(f"            missing: {rep:12s} {model:16s} "
                              f"{cv:13s} {got}/{n_folds} folds")
            else:
                nothing += 1
            continue

        # ── Legacy: coarse (rep, model) check (master-log source, or no config) ──
        reps = preset_reps_for_species(preset, species, manifest)
        models = preset_models_for_species(preset, species)
        if not reps or not models:
            nothing += 1
            continue
        expected = expected_tuples(reps, models)
        if args.source == "disk":
            observed = observed_tuples_on_disk(results_dir, species, drug)
        else:
            observed = log_index.get((species, drug), set())
        missing = missing_tuples(expected, observed)

        if not missing:
            if not args.dry_run:
                write_sentinel(
                    sentinel,
                    preset_name=preset_name,
                    species=species,
                    drug=drug,
                    expected=expected,
                    observed=observed,
                    source="claim",
                )
            print(f"  CLAIM  {species:32s} {drug:32s}  "
                  f"({len(expected)} tuples)")
            claimed += 1
        elif observed & expected:
            partial += 1
            print(f"  partial {species:31s} {drug:32s}  "
                  f"({len(observed & expected)}/{len(expected)})")
            if args.show_missing:
                for rep, model in sorted(missing):
                    print(f"            missing: {rep:12s}  {model}")
        else:
            nothing += 1

    print()
    verb = "WOULD CLAIM" if args.dry_run else "CLAIMED"
    print(f"  {verb}: {claimed}")
    print(f"  PARTIAL : {partial}")
    print(f"  EMPTY   : {nothing}")
    print(f"  INACTIVE: {skipped_inactive}  (species not in config.species)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
