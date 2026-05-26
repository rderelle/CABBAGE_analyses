# AST-method stratification

A standalone module that asks one question of the existing benchmark
outputs:

> Within a single benchmark configuration (species × antibiotic ×
> representation × model × CV strategy), is the model equally accurate
> on isolates whose resistance label was determined by **broth
> dilution** vs **agar dilution** vs **gradient strip / Etest** vs
> **disk diffusion**?

This is purely additive — nothing in the rest of the viz pipeline is
touched. The module only reads the per-fold predictions written by the
main benchmark and the cohort master file.

## Inputs

| Input | Default path (workspace-relative) | Description |
| --- | --- | --- |
| Per-fold predictions | `scripts/benchmark/viz/results/benchmark_results/<species>/<antibiotic>/<rep>/<model>/<cv>/<run_id>/predictions.csv` | One row per (sample, fold) with `sample_id, fold, y_true, y_pred, y_prob`. |
| Cohort master file | `master_file_v2.tsv.gz` (any `master_file_v*.tsv.gz`) | Tab-separated. Columns used: `#biosample`, ` taxo`, `antibiotic`, `AST_method`, `phenotype`. Carries the original AST method for each isolate × drug. |

The script joins predictions to the master file on
`(sample_id == #biosample, species, antibiotic)`. Rows whose AST method
is blank in the master file are dropped (the whole point of the module
is to compare named AST methods).

## Outputs (written to `--out`, default `scripts/benchmark/viz/results/figures/v3/ast_strat/`)

| File | Content |
| --- | --- |
| `stratified_by_ast.tsv` | One row per `(species, antibiotic, representation, model, cv_strategy, ast_method)` with `n`, `accuracy`, 95 % Wilson `ci_lo` / `ci_hi`, `f1` (resistant), `n_R`, `n_S`. |
| `ast_significance.tsv` | One row per benchmark cell with χ² / Fisher p-value, BH-adjusted p-value, Cramér's V effect size, and the accuracy spread across AST methods. AST methods contributing fewer than `--min-cell` predictions in the cell are excluded from the test. |
| `ast_accuracy_<species>[_<rep>].png` | Antibiotic × model grid. Two bars per AST method (random vs strain-aware CV) with 95 % Wilson error bars. Adjusted-p + Cramér's V annotated per panel. |
| `README.md` (in `--out`) | The headline biology write-up that lives alongside the data files. |

## CLI knobs

```text
--master-file        path to master_file_v*.tsv.gz (workspace-relative,
                     defaults to master_file_v2.tsv.gz)
--predictions-dir    root of the predictions tree
--out                output directory for TSVs + PNGs
--species            subset (default: Neisseria_gonorrhoeae + Staphylococcus_aureus)
--antibiotic         subset (default: every drug present in the tree)
--min-cell           drop AST methods with fewer than this many predictions
                     in a cell before running the χ² test (default: 20)
--per-rep            produce one figure per representation instead of one
                     figure at --rep
--rep                single representation to plot when not in --per-rep mode
                     (default: variants)
```

## Run

From the workspace root:

```bash
python scripts/benchmark/viz/ast_stratification/stratify_by_ast.py
# all defaults: variants only, both N. gono + S. aureus

python scripts/benchmark/viz/ast_stratification/stratify_by_ast.py --per-rep
# one figure per representation per species

python scripts/benchmark/viz/ast_stratification/stratify_by_ast.py \
    --species Neisseria_gonorrhoeae --antibiotic azithromycin
# the marquee N. gono azithromycin AST-method gap
```

## Statistical notes

- The contingency table per benchmark cell is `AST_method × {correct,
  incorrect}` where `correct = (y_pred == y_true)`.
- Fisher exact is used when the cell reduces to 2 × 2; χ² of independence
  otherwise. Cramér's V is reported alongside p-values as a
  distribution-free effect size.
- BH (Benjamini-Hochberg) FDR adjustment is applied across all benchmark
  cells that pass the `--min-cell` filter.
- For rule-based methods (`amrrules`, `resfinder`, sometimes `kover`),
  predictions can be CV-strategy invariant; we still report the χ² result
  per `cv_strategy` for symmetry — they will coincide.
