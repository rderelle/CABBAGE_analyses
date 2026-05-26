# `scripts/benchmark/visualisation/` — visualization module

All the plotting + downstream analysis that turns the per-fold
benchmark outputs into ready figures lives here. This README
documents what each script does, what it expects as input, and how to
call it. There is **one entry point** for the
full pipeline (`build_v3_figures.py`) and a handful of single-purpose
scripts you can run on their own when you want a specific cut.

## Folder layout

```text
scripts/benchmark/visualisation/
├── README.md                       # this file
├── __init__.py
├── log_utils.py                    # shared loaders, palettes, CLI filters
├── build_v3_figures.py             # MAIN DRIVER — builds the v3 tree
├── plot_metrics.py                 # box/bar charts per species (& per drug)
├── plot_comparison.py              # species + facet-by-rep grids + heatmap
├── plot_roc.py                     # standalone ROC tool from predictions.csv
├── recompute_metrics.py            # rebuild f1_macro etc. from predictions
├── list_runs.py                    # quick inventory of runs in master_log
├── ast_stratification/             # AST-method stratification module
│   ├── README.md
│   ├── __init__.py
│   └── stratify_by_ast.py
└── results/
    ├── benchmark_results/          # PER-FOLD PREDICTIONS (input)
    ├── master_log_v3.tsv           # MASTER LOG (input)
    ├── rebuilt_master_log_2.tsv    # raw master log before recompute
    └── figures/v3/                 # OUTPUT TREE
        ├── data/                   # provenance: copy of master log + README
        ├── by_species/<sp>/<metric>/        # main per-species figures
        ├── by_antibiotic/<sp>/<ab>/<metric>/  # per-drug drilldown
        └── ast_strat/              # AST-method stratification outputs
```

## Inputs

Every script in this folder ultimately reads from one of two sources.

### 1. The per-fold predictions tree

```text
results/benchmark_results/<species>/<antibiotic>/<representation>/<model>/<cv>/<run_id>/predictions.csv
```

Each `predictions.csv` has one row per (sample, fold) of the form

```text
sample_id,fold,y_true,y_pred,y_prob
SAMD00099409,0,0,0,0.0000
...
```

Species are folder-named with an underscore (`Neisseria_gonorrhoeae`).
Representations are `variants`, `unitigs`, `gene_pa`, `gene_cn`. Models
include `lightgbm`, `xgboost`, `random_forest`, `sgd_log_loss`, `kover`,
`amrrules` (N. gonorrhoeae only), `resfinder`. CV strategies are
`random` and `lineage_aware` (rendered as "strain-aware" in every
figure). Each `<run_id>` also has a `config_snapshot.yaml` and
`fold_indices.json` for provenance.

### 2. The master log

A flat TSV (`results/master_log_v3.tsv`) with one row per (run_id,
species, antibiotic, representation, model, cv_strategy, fold) and one
column per metric (`accuracy`, `precision`, `recall`, `f1`, `f1_macro`,
`auroc`, `auprc`, `mcc`, `specificity`). Built from
`rebuilt_master_log_2.tsv` by `recompute_metrics.py` to fill in
`f1_macro` and friends.

### 3. (AST stratification only) The cohort master file

`master_file_v*.tsv.gz` at the workspace root (defaults to
`master_file_v4.tsv.gz`), providing `(#biosample, taxo, antibiotic,
AST_method, phenotype, country, year, database)`. The AST stratification
module joins predictions to this file on the biosample id and the
antibiotic. Any version with that schema works — override with
`--master-file` if you regenerate it.

## Quick start

Generate every figure from scratch, end-to-end, from the workspace root:

```bash
python scripts/benchmark/visualisation/build_v3_figures.py \
    --master-log scripts/benchmark/visualisation/results/master_log_v3.tsv \
    --out-root   scripts/benchmark/visualisation/results/figures/v3
```

That writes the `by_species/`, `by_antibiotic/`, `ast_strat/`, and
`data/` subtrees and prints the resulting tree at the end.

If you've just collected fresh predictions and need to (re)build the
master log first:

```bash
python scripts/benchmark/visualisation/recompute_metrics.py \
    --benchmark-results scripts/benchmark/visualisation/results/benchmark_results \
    --master-log        scripts/benchmark/visualisation/results/rebuilt_master_log_2.tsv \
    --out               scripts/benchmark/visualisation/results/master_log_v3.tsv
```

## Scripts

### `build_v3_figures.py` — main driver

Runs every relevant script with the right arguments and assembles the
`results/figures/v3/` tree.

| Knob | Default | What it does |
| --- | --- | --- |
| `--master-log` | (required) | Path to `master_log_v3.tsv` |
| `--out-root` | (required) | Root output directory |
| `--predictions-dir` | `<master-log dir>/benchmark_results` | Per-fold predictions tree. Passed to plotting scripts via the `CABBAGE_PREDICTIONS_ROOT` env var so figure titles can show isolate-level sample sizes. |
| `--metrics` | `f1_macro f1` | Each gets its own subtree under `by_species/<sp>/` |
| `--species` | all | Subset to one or more species |
| `--complete` / `--include-incomplete` | `--complete` (on) | Species-aware completeness filter (don't penalise N. gono for having `amrrules`) |
| `--skip-by-species` | off | Skip the `by_species/` tree |
| `--skip-by-antibiotic` | off | Skip the `by_antibiotic/` tree |
| `--skip-ast` | off | Skip the AST stratification step |
| `--master-file` | `master_file_v4.tsv.gz` | Cohort master used by the AST step (any `master_file_v*.tsv.gz` with the same schema) |

### `plot_metrics.py` — box / bar charts

Per-species (or per-drug) box and bar charts for any single metric.
Produces:

| File | What |
| --- | --- |
| `metrics_boxplot_overview.png` | Per-metric box plots grouped by model (summary view; merges CV + drug) |
| `metrics_boxplot_split_by_cv.png` | Same shape, but random vs strain-aware boxes side-by-side |
| `metrics_barplot.png` | Mean ± std bar charts, split by CV when both present |
| `model_comparison_<metric>.png` | Per-representation panel of model boxes |
| `metrics_by_antibiotic_<metric>.png` | Faceted boxplot — one panel per antibiotic, CV explicit via colour |

CLI knobs: every filter knob from `log_utils.add_filter_args` plus
`--metric` and `--out`. Run from the workspace root:

```bash
python scripts/benchmark/visualisation/plot_metrics.py \
    --master-log scripts/benchmark/visualisation/results/master_log_v3.tsv \
    --out        scripts/benchmark/visualisation/results/figures/v3/by_species/Neisseria_gonorrhoeae/f1_macro/ \
    --metric     f1_macro \
    --species    Neisseria_gonorrhoeae
```

### `plot_comparison.py` — species + facet-by-rep grids + heatmap

The figure family that lives in the `by_species/` tree:

| File | What |
| --- | --- |
| `species_grid_boxplot.png` | One panel per metric, boxes per species |
| `antibiotic_grid_boxplot_<layout>_<metric>.png` | Antibiotic-level boxplots in `side_by_side` / `facet` / `overlay` layout (legacy) |
| `rep_drug_facet_<metric>.png` | **The chosen v3 layout** — rows = drugs, columns = representations, cell = boxes per (model, CV) |
| `grand_heatmap.png` | (species+drug) × model heatmap of the chosen metric |
| `representation_comparison.png` | Representation effect across species |
| `cv_strategy_comparison.png` | random vs strain-aware bar comparison |
| `coverage_report.tsv` | Which (species, antibiotic, representation) groups are fully populated |

CLI knobs (same filtering as `plot_metrics.py`) plus:

| Knob | Default | What |
| --- | --- | --- |
| `--metric` | `f1` | Which metric to plot (`f1_macro` for v3) |
| `--cv-layout` | `side_by_side` | One of `side_by_side` / `facet` / `overlay` / `facet_by_rep` / `all`. The v3 driver passes `facet_by_rep`. |

### `recompute_metrics.py` — rebuild missing metrics from predictions

Walks the predictions tree, recomputes per-fold metrics that depend only
on `(y_true, y_pred[, y_prob])`, and merges them into a master log on
`(species, antibiotic, representation, model, cv_strategy, fold)`. Use
this whenever you regenerate predictions, since the raw master log can
have `f1_macro` etc. as NaN.

| Knob | Default | What |
| --- | --- | --- |
| `--benchmark-results` | (required) | Predictions root |
| `--master-log` | (required) | Input master log to augment |
| `--out` | (required) | Path for the patched master log |
| `--overwrite` | off | Overwrite existing non-NaN metric cells |

### `plot_roc.py` — standalone ROC tool

Per-model ROC curves with per-fold traces and a mean curve, built
directly from one or more `predictions.csv` files. Not part of the v3
driver; useful for ad-hoc inspection of a single species/drug.

| Knob | Default | What |
| --- | --- | --- |
| `--predictions-dir` | (required) | Predictions root or single run dir |
| `--out` | `figures` | Output dir |
| `--species` / `--antibiotic` / `--representation` / `--model` / `--cv-strategy` | none | Subset the tree |

### `list_runs.py` — inventory of runs

Quick stdout-only inventory:

```bash
python scripts/benchmark/visualisation/list_runs.py --master-log scripts/benchmark/visualisation/results/master_log_v3.tsv
```

Lists every `run_id` with its timestamp, species, antibiotic, models,
and representations, and warns about duplicate (species, antibiotic,
representation, model, cv_strategy) combos so you know when to pass
`--latest` to deduplicate.

### `ast_stratification/` — AST-method stratification

A self-contained module that joins predictions to the cohort AST method
(broth / agar / Etest / disk) and tests whether models are equally
accurate across AST strata. See `ast_stratification/README.md` for the
full documentation, CLI, and headline biology finding.

Quick run:

```bash
python scripts/benchmark/visualisation/ast_stratification/stratify_by_ast.py
```

### `log_utils.py` — shared library

Not run directly. Contains:

- The metric / column constants used by every script.
- `CV_STRATEGY_PALETTE` (teal random, coral strain-aware) and
  `REP_PALETTE` (Wes-Anderson-inspired) — the manuscript-wide colours.
- `cv_label()` — the canonical "lineage_aware" → "strain-aware" rename.
- `draw_chance_line()` / `chance_line()` — the dashed 0.5 reference.
- `dataset_size_label()` / `dataset_facts()` — the "n = N isolates
  (R = a, S = b)" labels (uses the predictions root from the
  `CABBAGE_PREDICTIONS_ROOT` env var when available).
- `add_filter_args(parser)` and `load_from_args(args)` — the central
  CLI filter machinery shared by every plot script.
- `_keep_complete_groups()` — species-aware completeness filter.

## CLI conventions

All scripts:

- Default to `--metric f1_macro` for the v3 figures.
- Honour the same `add_filter_args` flags (`--latest`, `--complete-only`,
  `--include-incomplete`, `--run-ids`, `--exclude-runs`, `--species`,
  `--antibiotic`, `--model`, `--representation`, `--cv-strategy`).
- Render `lineage_aware` as "strain-aware" everywhere in titles, legends
  and tick labels (via `cv_label()`).
- Draw a dashed chance line at 0.5 (or 0 for MCC) on every metric panel.
- Save PNGs at journal resolution with `journal_style()` applied via
  `matplotlib.rcParams`.

## What was removed in this clean-up

To make the module easier to live with, the following were deleted:

- `plot_heatmap.py` (Hu-style Figure 3 heatmaps) — superseded by
  `plot_comparison.py:plot_grand_heatmap`.
- `plot_performance_change.py` (Hu-style Figure 4 random-vs-strain
  before/after) — not used in the manuscript narrative.
- `export_to_r.py` — the R plotting branch was dropped; everything is
  Matplotlib.
- `results/figures/v3/hu_style/` — output tree of the above.
- `results/figures/v3/cv_layout_samples/` — exploratory samples used to
  pick `facet_by_rep` as the chosen CV layout; no longer needed.
