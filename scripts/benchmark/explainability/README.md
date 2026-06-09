# Explainability layer (SHAP-first)

Opt-in interpretation layer for finished benchmark runs.  The training
loop (`runner.py`) is **not modified** — this package only *consumes*
the artefacts already written under
`benchmark_results/<species>/<drug>/<rep>/<model>/<cv>/<run_id>/`.

## What it produces

For each run a sibling `explanations/` directory:

```
explanations/
  manifest.json                  # engine, sample budget, runtimes, package versions
  shap_values_fold0.npz          # SHAP + X_subset + sample_ids + y, projected to top-K
  shap_values_fold1.npz
  ...
  top_features.tsv               # cross-fold aggregate, paper-ready
  shap_summary_bar.png           # top-N mean |SHAP| bars
  shap_summary_beeswarm.png      # top-N beeswarm coloured by feature value
  shap_dependence_top5.png       # 1x5 SHAP-vs-value panel
```

`top_features.tsv` columns:

| column            | meaning                                                                     |
|-------------------|-----------------------------------------------------------------------------|
| `feature_name`    | exact feature name from the rep matrix                                       |
| `mean_abs_shap`   | mean of (mean \|SHAP\| within fold) over folds that had this feature        |
| `sign_consistency`| fraction of folds where the per-fold mean SHAP has the same sign (in [0, 1])|
| `prevalence_R`    | fraction of explained resistant samples where the feature is non-zero       |
| `prevalence_S`    | fraction of explained susceptible samples where the feature is non-zero     |
| `n_folds_in_topk` | number of folds in which this feature survived the top-K projection         |

## Engines (auto-routed by model)

| model                                           | engine        | back-end                                |
|-------------------------------------------------|---------------|-----------------------------------------|
| `random_forest`, `gradient_boosting`            | `tree`        | `shap.TreeExplainer` (exact)            |
| `xgboost`                                       | `tree`        | XGBoost's native `pred_contribs` (exact, sidesteps the shap 0.49 / xgb 3.x `base_score` parsing bug) |
| `lightgbm`                                      | `tree`        | LightGBM's native `pred_contrib`        |
| `logistic_regression`, `sgd_log_loss`           | `linear`      | `shap.LinearExplainer` (matrix multiply)|
| `hist_gradient_boosting`, `mlp`, `svm`          | `kernel`      | `shap.KernelExplainer` + k-means background, with pre-flight runtime budget |
| `kover`                                         | `kover_rules` | SCM rule summariser (reads `kover_rules_foldN.json`) |
| `resfinder`, `amrrules`                         | _unsupported_ | rule catalogs — interpret the catalog directly |

LIME is intentionally **deferred to v2**; the `lime` engine slot is
reserved in the router for a future plugin.

## Usage

```bash
# Single run, default knobs (200 samples, top-1000 features, all folds)
python -m benchmark.explainability.explain \
    --run /projects/.../benchmark_results/<species>/<drug>/<rep>/<model>/<cv>/<run_id>

# Subset of folds
python -m benchmark.explainability.explain --run <run_dir> --folds 0,1

# Shortcut: pick the latest run by (species, drug, model)
python -m benchmark.explainability.explain \
    --results /projects/.../benchmark_results \
    --species Neisseria_gonorrhoeae --drug penicillin --model xgboost \
    --representation variants --cv-strategy random

# Batch via master_log query
python -m benchmark.explainability.explain \
    --results /projects/.../benchmark_results \
    --master-log /projects/.../master_log.tsv \
    --where "f1 >= 0.85 AND model in ('xgboost','lightgbm','random_forest')" \
    --top-n 20

# Force a specific engine (cross-check a tree model with kernel)
python -m benchmark.explainability.explain --run <run_dir> --engine kernel --max-samples 50
```

### Important knobs

| flag                 | default | purpose                                                                  |
|----------------------|---------|--------------------------------------------------------------------------|
| `--max-samples`      | 200     | Stratified subsample size from `X_test` (caps SHAP memory). Ignored if `--full-test`. |
| `--top-features`     | 1000    | Keep top-K features per fold by mean \|SHAP\| (caps `.npz` size). Ignored if `--no-feature-cap`. |
| `--full-test`        | off     | Use every test-row in the fold (same as `--max-samples` ≥ fold test size). |
| `--no-feature-cap`   | off     | Keep **all** columns in the SHAP matrix (same as `--top-features` ≥ `n_features`). |
| `--allow-large-shap` | off     | Allow estimated dense working set above ~32 GiB (otherwise the CLI exits to avoid OOM). |
| `--background-size`  | 100     | Background set size for Linear / Kernel engines.                         |
| `--time-budget`      | 1800s   | Kernel: abort if projected runtime exceeds this (s).                     |
| `--min-agreement`    | 0.99    | Required `predictions.csv` agreement on re-fit (sanity check).           |
| `--allow-mismatch`   | off     | Downgrade agreement failure to a warning.                                 |
| `--engine`           | auto    | Override routing (`tree`/`linear`/`kernel`/`kover_rules`).                |
| `--force`            | off     | Re-explain even if `explanations/` already exists.                       |

`manifest.json` records `full_test`, `no_feature_cap`, `n_samples_explained` and `top_features_stored` (actual array width), plus CLI defaults in `max_samples_cli` / `top_features_cli`. Each `per_fold` entry includes `max_samples`, `top_features`, and `shap_shape`.

## Full test set and full feature width

* `--full-test` — explain every row in the test fold (overrides `--max-samples`).
* `--no-feature-cap` — keep every feature column in the SHAP matrix (overrides `--top-features`). Tree and linear engines allocate a full-width SHAP matrix in RAM before projection, so wide unitig runs need a large-memory node.

When the conservative estimate of the dense float32 working set exceeds ~32 GiB, the CLI exits unless you also pass `--allow-large-shap`. Between ~2 GiB and ~32 GiB you get a warning only.

## How replay works (no estimator persistence)

The runner does *not* pickle trained models (a 10 M-feature RF is 5-10 GB
per fold).  Instead we re-fit each fold deterministically from
`config_snapshot.yaml` + `fold_indices.json`, then sanity-check the
re-fit prediction vector against `predictions.csv`.  We refuse to emit
explanations if agreement drops below `--min-agreement` (cohort drift
or version mismatch would otherwise produce misleading attributions).

Layer 2 pre-cast (`int8 → float32`) from `runner.py` is reused via the
same helper, so memory behaviour at re-fit matches the original run.

## Memory and runtime guardrails

* **Subsample first, project second**.  `shap_values` on a full
  10 M-feature × 3 500-row test set would need 140 GB; with the defaults
  we hold 200 × 10 M × 4 B ≈ 8 GB transient, then store
  200 × 1 000 × 4 B ≈ 0.8 MB.
* **Native TreeSHAP for XGBoost/LightGBM** avoids the shap dependency
  drift entirely and runs in tens of milliseconds even at 200 k features.
* **Kernel engine pre-flight**.  Estimates `nsamples × n_explained × predict_cost`
  and aborts with a clear message before launching a multi-hour run.
* **Stratified subsampling** on `y_test` keeps R/S balance ~50:50 in
  the explained set so attributions are not dominated by the majority
  class.

## Smoke-test reproducer

```bash
# This run is the fastest in master_log.tsv (~0.86s train, F1=0.989).
python -m benchmark.explainability.explain \
    --run /projects/b35bt/public/mnsubuga/benchmark_results/\
Neisseria_gonorrhoeae/penicillin/variants/xgboost/random/20260507_193546_e988095b \
    --max-samples 50 --top-features 200 --folds 0 --force
```

Expected outcome on a login node with 4 OMP threads:
* `Re-fit prediction agreement (fold 0): 100.00% over 601 test rows`
* `SHAP computation: < 1.0s`
* All five files in `explanations/` written.
