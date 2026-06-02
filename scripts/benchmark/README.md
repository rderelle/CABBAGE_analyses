# CABBAGE AMR benchmark package

This is the core machine-learning benchmark pipeline for CABBAGE: it trains
and evaluates AMR genotype→phenotype models across species, drugs, genomic
representations, model families, and cross-validation strategies, and logs
everything to a single append-only `master_log.tsv`.

> **Snakemake vs. running this directly.** The workflow under
> `../../workflow/` is a *thin orchestration layer* that only ever *calls*
> the scripts in this package with the same arguments you would type by
> hand. Nothing here imports Snakemake, so the pipeline remains fully
> usable on its own. If you just want to run one experiment quickly — or
> bypass the orchestrator entirely — the manual flow documented below
> still works exactly as it always has. See the workflow README's
> [“Coming from the old system?”](../../workflow/README.md) section for the
> line-for-line translation between the two.

---

## Table of contents

1. [Directory layout](#directory-layout)
2. [Module reference](#module-reference)
   - [Core pipeline](#core-pipeline-package-root)
   - [`models/` — model wrappers](#models--model-wrappers)
   - [`slurm/` & `pbs/` — launching](#slurm--pbs--launching-the-pre-snakemake-way)
   - [`visualisation/` — figures](#visualisation--figures)
   - [`explainability/` — SHAP](#explainability--shap)
3. [Running it the old (manual) way](#running-it-the-old-manual-way)
4. [Output layout & logging](#output-layout--logging)
5. [The experiment config (YAML)](#the-experiment-config-yaml)
6. [See also](#see-also)

---

## Directory layout

```
benchmark/
├── run_experiment.py        # CLI entry point  (python run_experiment.py --config ...)
├── runner.py                # orchestration core: rep × model × cv loop, resume, memory mgmt
├── config.py                # load + validate the experiment YAML into typed dataclasses
├── data_loader.py           # read gzipped TSV matrices, phenotypes, PopPUNK clusters
├── fold_generator.py        # CV fold builders (random / lineage_aware / phylogeny_aware)
├── evaluate.py              # classification metrics (accuracy, f1, auroc, mcc, ...)
├── logger.py                # append-only master_log.tsv + per-run artifacts (flock-safe)
├── check_progress.py        # scan results dir, report which combos are done/partial/missing
├── rebuild_master_log.py    # regenerate master_log.tsv from on-disk run artifacts
│
├── models/                  # model implementations (see table below)
├── slurm/                   # SLURM launch scripts + config generator (manual flow)
├── pbs/                     # PBS equivalents of the SLURM launchers
├── visualisation/           # figure generation from master_log.tsv  (has its own README)
└── explainability/          # opt-in SHAP layer over finished runs   (has its own README)
```

---

## Module reference

### Core pipeline (package root)

| Module | What it does |
| --- | --- |
| `run_experiment.py` | CLI entry point. Parses `--config` / `--results-dir`, loads the YAML, and calls `runner.run_experiment`. Runnable by absolute path on HPC without installing the package. |
| `runner.py` | The orchestration core. For each (representation × model × cv_strategy) it loads features+labels+clusters, builds/loads folds, trains and evaluates per fold, and logs results. Supports `resume=True` (skips folds already on disk, so jobs can chain across SLURM time limits) and emits `Memory:` diagnostics plus an `int8→float32` pre-cast policy for wide-matrix species. |
| `config.py` | Loads, validates, and exposes the experiment YAML as typed dataclasses (`ExperimentConfig`, `RepresentationConfig`, `PhenotypeConfig`, `ClusterConfig`). Defines the valid CV strategies, metrics, and resampling options. |
| `data_loader.py` | Reads gzipped TSV feature matrices, phenotype cohort files, and PopPUNK cluster assignments; intersects sample IDs across sources and returns ML-ready arrays. Auto-switches between scipy CSR and dense `int8` based on matrix density. |
| `fold_generator.py` | Builds CV folds: `random` (StratifiedKFold), `lineage_aware` (grouped split on PopPUNK cluster IDs), and a `phylogeny_aware` stub reserved for future tree-based splits. |
| `evaluate.py` | `compute_metrics()` — accuracy, precision, recall, f1, f1_macro, auroc, auprc, mcc, specificity from `(y_true, y_pred[, y_prob])`. |
| `logger.py` | Structured logging. Writes one row per fold; during a run rows go to a per-run log, then `flush_to_master()` appends them to `master_log.tsv` under an exclusive `fcntl` lock so parallel jobs sharing a results dir can't corrupt it. Also writes per-run artifacts (predictions, fold indices, config snapshot). |
| `check_progress.py` | Scans the results dir for a given config and reports how many (rep × model × cv) combos are complete / partial / missing. Pass it the experiment `.yaml`, not the `.slurm` script. |
| `rebuild_master_log.py` | Safety net: walks the results tree, reads each `predictions.csv` + `config_snapshot.yaml`, recomputes metrics, and writes a fresh `master_log.tsv`. Supports `--exclude-models` to drop families from the rebuilt log without deleting them on disk. |

### `models/` — model wrappers

Every model subclasses `BaseModel` and auto-registers under a string name, so
the YAML just references it (e.g. `model: random_forest`).

| Module | What it does |
| --- | --- |
| `base.py` | Abstract `BaseModel` interface: all models implement `fit()` / `predict()`; `predict_proba()` is optional (needed for AUROC/AUPRC). |
| `registry.py` | String-name → model-class registry, populated by the `@register("name")` decorator or `register_model()`. |
| `sklearn_models.py` | Wrappers for scikit-learn estimators: random_forest, gradient_boosting, hist_gradient_boosting, logistic_regression, sgd_log_loss, mlp, svm (plus xgboost/lightgbm where installed). Each auto-registers. |
| `custom.py` | Template for user-defined models (TensorFlow / PyTorch patterns) — subclass `BaseModel` and `@register(...)`. |
| `kover_wrapper.py` | Runs Kover (interpretable SCM/CART rule models) in its own container (Docker or Singularity), parses the learned rules, and applies them to our test set so fold metrics stay comparable. |
| `kover_data_prep.py` | Converts our `samples × features` matrices to Kover's transposed `features × samples` TSV + metadata format. |
| `resfinder_wrapper.py` | Database-based ResFinder predictions (no training). Two modes: pre-cached (recommended) or live per-assembly calls. |
| `resfinder_prerun.py` | Runs ResFinder once per species over all assemblies and caches R/S calls for every antibiotic (parallelised across samples). |
| `amrrules_wrapper.py` | Reads pre-computed AMRrules genome summaries and returns binary R/S; supports `clinical_category` (S/I/R) and `phenotype` (wildtype/nonwildtype) modes. |

### `slurm/` & `pbs/` — launching (the pre-Snakemake way)

These are the original launchers. They still work; Snakemake just wraps them.

| Script | What it does |
| --- | --- |
| `slurm/generate_configs.py` | Generates one experiment YAML per (species, drug) from `cohorts/index.tsv`, including all available representations. Model-selection knobs (`--core`, `--lr`, etc.) compose the final `models:` list; `--layout by-species` nests configs per species. |
| `slurm/launch_all.sh` | Master launcher: submits one `sbatch` per config YAML found (recursively) under a config dir. Supports `--results-dir`, `--species` (filter), `--resume`, and `--dry-run`. One job per YAML keeps failures isolated. |
| `slurm/run_species_drug.sh` | SLURM job template for a single experiment: `sbatch run_species_drug.sh <config.yaml> [results_dir] [--resume]`. Extra positional args are forwarded to `run_experiment.py`. |
| `slurm/run_benchmark.sh` | Simpler single-job SLURM template (smaller default resources). |
| `slurm/build_amrrules_cache.py` | Builds the unified `amrrules_predictions.tsv` per species from AMRrules `*_genome_summary.tsv` files, for the AMRrules wrapper to read at benchmark time. |
| `slurm/example_configs/` | A worked example YAML (`Staphylococcus_aureus_ciprofloxacin.yaml`). |
| `pbs/launch_all.pbs.sh`, `pbs/run_species_drug.pbs` | PBS equivalents of the two SLURM launchers, for PBS clusters. |

### `visualisation/` — figures

Generates all benchmark figures from `master_log.tsv` and per-run
`predictions.csv` files. `build_v3_figures.py` is the one-shot driver for the
full figure tree; `plot_metrics.py`, `plot_comparison.py`, `plot_roc.py`,
`list_runs.py`, and `recompute_metrics.py` are the building blocks, with
shared styling/loading in `log_utils.py`. **See
[`visualisation/README.md`](visualisation/README.md) for the full reference.**

### `explainability/` — SHAP

Opt-in interpretation layer that *consumes* finished run artifacts (it does
not touch `runner.py`). It re-fits each fold deterministically from the config
snapshot + fold indices, sanity-checks against `predictions.csv`, then routes
to the right SHAP engine per model. **See
[`explainability/README.md`](explainability/README.md) for the full
reference.**

---

## Running it the old (manual) way

A full pre-Snakemake run, end to end:

```bash
# 0. (once) activate the conda env with sklearn / scipy / pandas / xgboost / lightgbm
conda activate amr_benchmark      # or mlamr39, depending on the cluster

# 1. Generate one experiment YAML per (species, drug)
python slurm/generate_configs.py \
    --index cohorts/index.tsv \
    --representations-dir representations/ \
    --clustering-dir clustering/ \
    --out benchmark_configs/ \
    --layout by-species

# 2a. Submit everything — one SLURM job per config (failures stay isolated)
bash slurm/launch_all.sh --resume benchmark_configs/
#    …optionally filter to a species:
bash slurm/launch_all.sh --species Neisseria_gonorrhoeae --resume benchmark_configs/
#    …or preview without submitting:
bash slurm/launch_all.sh --dry-run benchmark_configs/

# 2b. …or run a single (species, drug) pair directly
sbatch slurm/run_species_drug.sh \
    benchmark_configs/Neisseria_gonorrhoeae/Neisseria_gonorrhoeae_penicillin.yaml \
    /projects/b35bt/public/mnsubuga/benchmark_results --resume

# 2c. …or run on a workstation with no scheduler at all
python run_experiment.py \
    --config benchmark_configs/Neisseria_gonorrhoeae/Neisseria_gonorrhoeae_penicillin.yaml \
    --results-dir results/

# 3. Check progress for a config
python check_progress.py --config <that_config.yaml> --results-dir results/

# 4. Build figures from the master log
python visualisation/build_v3_figures.py --master-log results/master_log.tsv --out-root results/figures/v3

# 5. (optional) Explain the best runs with SHAP
python -m benchmark.explainability.explain --run <run_dir> --max-samples 200
```

If the master log is ever lost or corrupted, rebuild it from the run
artifacts:

```bash
python rebuild_master_log.py --results-dir results/
```

---

## Output layout & logging

Each fold of each combination writes under:

```
<results_dir>/<species>/<antibiotic>/<representation>/<model>/<cv_strategy>/<run_id>/
    predictions.csv          # y_true, y_pred, y_prob per test sample
    fold_indices.json        # exact train/test indices (reproducibility / SHAP replay)
    config_snapshot.yaml     # the resolved config used for this run
```

and one row per fold is appended to the shared `<results_dir>/master_log.tsv`
(columns: run_id, timestamp, species, antibiotic, representation, model,
cv_strategy, fold, n_train/n_test/n_features, random_seed, resampling, the
metric columns, train_time_s, notes). Writes are serialized with an exclusive
file lock so multiple parallel jobs can share one results dir safely.

---

## The experiment config (YAML)

Each run is driven by a single YAML with five required top-level keys —
`experiment`, `data`, `cv`, `models`, `evaluation`. `slurm/generate_configs.py`
writes these for you; `slurm/example_configs/` has a worked example. Key fields:

- **`data.representations`** — list of `{name, path}` feature matrices
  (e.g. `variants`, `unitigs`, `gene_pa`). `name` is what shows up in
  `master_log.tsv` and plots, so keep it consistent.
- **`cv.strategy`** — one of `random`, `lineage_aware`, `phylogeny_aware`.
- **`models`** — list of `{name, params}`; `name` must match a registered
  model (see `models/registry.py`).
- **`evaluation.metrics`** — subset of the valid metrics in `evaluate.py`.

See `config.py` for the full schema and validation rules.

---

## See also

- [`../../workflow/README.md`](../../workflow/README.md) — the Snakemake
  orchestration layer and the old→new command translation table
- [`visualisation/README.md`](visualisation/README.md) — figure outputs in detail
- [`explainability/README.md`](explainability/README.md) — SHAP inputs / outputs
