# AST-method stratification

What we did
-----------

For every benchmark configuration (species × antibiotic × representation ×
model × CV strategy) we joined the per-fold `predictions.csv` files under
`benchmark_results/` to the cohort master file (`master_file_v4.tsv.gz`),
which carries the original AST method (`broth dilution`, `agar dilution`,
`gradient strip` aka Etest, `disk diffusion`) that produced the
resistant/susceptible label. We then asked:

> Within a single benchmark configuration, is the model equally accurate
> on isolates labelled by different AST methods?

Each benchmark cell becomes a contingency table of AST_method ×
{correct, incorrect}. We run a χ² (or Fisher exact for 2 × 2) test of
independence, drop AST methods with fewer than 20 predictions in that
cell, and BH-adjust p-values across cells. Cramér's V is reported as a
distribution-free effect size.

Outputs
-------

- `stratified_by_ast.tsv` — per (sp, ab, rep, model, cv, AST_method) we
  store n, accuracy with a 95 % Wilson CI, F1 (resistant class), and the
  R/S breakdown.
- `ast_significance.tsv` — one row per benchmark cell with χ²/Fisher
  p-value, BH-adjusted p-value, Cramér's V and the accuracy spread
  across AST methods.
- `ast_accuracy_<species>_<rep>.png` — antibiotic × model grid; bars per
  AST method × CV strategy with Wilson CIs and adjusted-p annotation.

Headline numbers (variants + lineage-aware CV)
----------------------------------------------

| Species | combos tested | BH p<0.05 | non-trivial V ≥ 0.20 | median acc gap |
| --- | --- | --- | --- | --- |
| *N. gonorrhoeae* | 280 | 242 (86 %) | 38 | 0.07 |
| *S. aureus* | 422 | 283 (67 %) | 166 | 0.07 |

Striking finding
----------------

For **N. gonorrhoeae azithromycin**, every model (rule-based and ML
alike) scores ≈0.92–0.96 accuracy on Etest- and agar-dilution-labelled
isolates and collapses to ≈0.29–0.33 on broth-dilution-labelled
isolates. The size of the gap (≈0.64) is independent of the
representation and the modelling family, which is consistent with a
systematic discordance between the broth-dilution azithromycin labels
in this cohort and the genotype-predicted phenotype — not a model
failure. Two practical implications:

1. The "broth" stratum should be flagged before pooling labels for
   azithromycin (and re-examined for breakpoint drift / category
   re-assignment).
2. For the manuscript, reporting macro-averaged accuracy across all AST
   methods masks the structure of the error; the per-AST view is what a
   clinical microbiology reviewer will want to see.

For **S. aureus** the gaps are smaller (median ≈0.07) but still
significant for two-thirds of cells: broth-dilution-labelled isolates
are usually predicted with slightly higher accuracy than
disk-diffusion-labelled isolates. This is a reasonable proxy for the
finer MIC quantitation that broth dilution provides.

How to reproduce
----------------

```bash
python scripts/benchmark/viz/stratify_by_ast.py
# add --per-rep for one figure per representation
# add --species ... and --antibiotic ... to restrict
```
