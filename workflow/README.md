# CABBAGE Snakemake workflow

A thin Snakemake orchestration layer around the existing CABBAGE benchmark
scripts. The scripts under `../scripts/` are unchanged — the workflow just
*calls* them with the same arguments collaborators already use today. What
it adds:

- a single `snakemake <target>` entry point per stage,
- per-(species, drug) tracking, so each pair is its own job and is never
re-run once finished,
- file-presence resume, so existing results, representations, and
cohorts are honoured automatically,
- named **presets** that bundle "which reps × which models × where output
goes" and drop each variant into its own `configs_dir` / `results_dir`,
- profile-driven submission for SLURM and PBS, with `species_resources.yaml`
as the single source of mem/cpu/partition hints.

---

## Table of contents

1. [Directory layout](#directory-layout)
2. [One-time setup](#one-time-setup)
3. [Where every output lands](#where-every-output-lands)
4. [Quick start](#quick-start)
5. [Reading the command lines](#reading-the-command-lines)
6. [What each target actually does](#what-each-target-actually-does)
7. [Running just **one** (species, drug) pair](#running-just-one-species-drug-pair)
8. [Smoke walkthrough on a clean slate](#smoke-walkthrough-on-a-clean-slate)
9. [Coming from the old system?](#coming-from-the-old-system)
10. [Migrating an existing data tree](#migrating-an-existing-data-tree)
11. [Targeting SHAP runs](#targeting-shap-runs)
12. [Running on SLURM vs PBS](#running-on-slurm-vs-pbs)
13. [Presets](#presets)
14. [Targets reference](#targets-reference)
15. [How rebuilds are gated](#how-rebuilds-are-gated)
16. [Adding a new species / preset](#adding-a-new-species--preset)
17. [Profiles](#profiles)

---

## Directory layout

```
workflow/
├── Snakefile                       # top-level entry point
├── config/
│   ├── config.yaml                 # data_root, species list, conda envs, cohort flags
│   ├── species_resources.yaml      # per-species cpu/mem/runtime/partition hints
│   ├── representations.yaml        # which reps each species has on disk
│   └── presets.yaml                # named experiment recipes
├── rules/
│   ├── common.smk                  # shared helpers (preset, paths, sentinels)
│   ├── cohorts.smk                 # `cohorts` checkpoint
│   ├── representations.smk         # snps / unitigs / gene_pa / gene_cn
│   ├── clustering.smk              # fastlin (Mtb); PopPUNK is external
│   ├── benchmark.smk               # generate_configs (checkpoint) + benchmark_one
│   ├── figures.smk                 # build_v3_figures wrapper
│   └── explain.smk                 # opt-in SHAP rule
├── scripts/
│   ├── sentinels.py                # shared sentinel verify/write logic
│   ├── claim_existing_results.py   # back-fill sentinels for completed pairs
│   └── pbs_submit.sh               # qsub wrapper for the PBS profile
└── profiles/
    ├── slurm/config.yaml           # native SLURM executor
    ├── pbs/config.yaml             # qsub via cluster-generic plugin
    └── local/config.yaml           # serial local execution
```

## One-time setup

Create the Snakemake-only environment (the orchestrator itself; rule
environments are activated automatically per rule via `conda:` directives):

```bash
mamba create -n snakemake -c conda-forge -c bioconda \
    'snakemake>=9' snakemake-executor-plugin-slurm

# Optional: PBS-via-cluster-generic on PBS sites
mamba install -n snakemake -c bioconda snakemake-executor-plugin-cluster-generic

conda activate snakemake
```

The rule conda envs themselves (`amr_benchmark`, `bcalm`, `snippy-4.6`,
`resfinder`, `fastlin`) must already exist on the cluster — see
`config/config.yaml::conda_envs` for the names the rules expect.

---

## Where every output lands

Everything writes under `data_root` (`config/config.yaml::data_root`).
Two of those paths come from the active **preset**, so they change when
you switch presets:

```
<data_root>/                                # e.g. /projects/b35bt/public/mnsubuga
├── cohorts/                                # always here, shared by every preset
│   ├── index.tsv                           #   canonical (species, drug) list
│   ├── <species>/<drug>.tsv                #   one cohort file per pair
│   └── <species>/assemblies_input.tsv      #   per-species assembly manifest
│
├── representations/<species>/              # always here, shared by every preset
│   ├── variants/matrix/snp_matrix.raw.tsv.gz   # built by `snps_rep`
│   ├── unitigs/patterns/patterns.samples.tsv.gz # built by `unitigs_rep`
│   ├── gene_pa/gene_pa_matrix.tsv.gz       #   built by `gene_pa_rep`
│   └── gene_cn/gene_cn_matrix.tsv.gz       #   built by `gene_cn_rep`
│
├── clustering/<species>/                   # always here, shared by every preset
│   ├── poppunk_clusters/poppunk_clusters_clusters.csv      # external
│   └── fastlin_clusters/fastlin_clusters_clusters.csv      # built (Mtb only)
│
├── amrrules_cache/<species>/...            # external cache, shared
├── resfinder_cache/<species>/...           # external cache, shared
│
├── <preset.configs_dir>/                   # PER-PRESET ─────────────────
│   └── <species>/<species>_<drug>.yaml     #   one yaml per (species, drug)
│
└── <preset.results_dir>/                   # PER-PRESET ─────────────────
    ├── master_log.tsv                      #   every fold's metrics appended
    ├── <species>/<drug>/<rep>/<model>/
    │   └── <cv>/<run_id>/predictions.csv   #   per-fold predictions (ground truth)
    ├── .snakemake/sentinels/<species>/
    │   └── <drug>.done                     #   per-pair completion marker (sentinel)
    ├── .snakemake/explain.done             #   marker for the `explain` rule
    └── figures/v3/                         #   built by `figures` rule
        ├── data/master_log.tsv             #   provenance copy + README
        ├── by_species/<sp>/<metric>/       #   box/bar/heatmap plots
        ├── by_antibiotic/<sp>/<ab>/<metric>/
        └── ast_strat/                      #   AST-method stratification
```

The two "per-preset" directories are the `configs_dir` and `results_dir`
fields in each preset (see `config/presets.yaml`). For the `default`
preset they're `benchmark_configs/` and `benchmark_results/`; the
`unitigs_rf` preset uses `benchmark_configs_unitigs_rf/` and
`benchmark_results_unitigs_rf/`; and so on. **Switching preset never
overwrites another preset's results.**

To redirect a preset's output dirs for one invocation (without editing
`presets.yaml`), pass `--config configs_dir_override=... results_dir_override=...`
on the command line. The paths are relative to `data_root`. Useful for
smoke runs against a real-but-disposable result tree.

---

## Quick start

```bash
cd CABBAGE_analyses/workflow
conda activate snakemake

# Sanity check: rules parse, the active preset resolves to sensible paths
snakemake show_config --quiet

# Dry-run the whole pipeline for the active preset
snakemake -n all

# Switch presets without editing files
snakemake -n all --config preset=unitigs_rf

# Build (or honor existing) cohorts / representations / clusters
snakemake cohorts_only -c 4
snakemake representations -c 4               # uses already-built matrices
snakemake clusters -c 4

# Generate per-(species, drug) YAML configs for the active preset
snakemake generate_configs -c 1

# Back-fill sentinels for fully-complete (species, drug) pairs on disk
python scripts/claim_existing_results.py --dry-run        # report only
python scripts/claim_existing_results.py                   # claim
python scripts/claim_existing_results.py --show-missing    # see partials

# Run the full fan-out on a cluster (one job per remaining pair)
snakemake all --profile profiles/slurm

# Opt-in: SHAP explanations on top-N runs (not in `all`)
snakemake explain --profile profiles/slurm
```

## Reading the command lines


| Flag                 | Meaning                                                                                                                                                                                       |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `-c N` / `--cores N` | Max CPU cores Snakemake may use **locally**. Ignored under `--profile profiles/slurm`/`pbs` because each job goes to the scheduler. Use it for `cohorts_only`, dry-runs, and local debugging. |
| `-n`                 | Dry-run: print what would happen, write nothing.                                                                                                                                              |
| `--profile <dir>`    | Apply `<dir>/config.yaml` as default CLI options (`profiles/slurm` / `profiles/pbs` / `profiles/local`).                                                                                      |
| `--config key=value` | Override a config key. Recognised: `preset`, `configs_dir_override`, `results_dir_override`, and all `explain_`* knobs.                                                                       |
| `--forceall <rule>`  | Force `<rule>` to run even if its outputs look up-to-date. Useful for `figures` / `explain` after changing config knobs.                                                                      |
| `--forcerun <rule>`  | Only re-run that one rule (don't propagate to downstream). Used in `snakemake cohorts --forcerun cohorts` when re-cohorting on purpose.                                                       |
| `--touch -c 1`       | Mark every output file as just-built without running anything. Used once after a fresh checkout to bless existing files.                                                                      |


## What each target actually does

Every rule uses **file presence** to decide whether to do work — never a
flag like `--regenerate`. Each rule looks at its canonical output file
and skips if that file exists and nothing upstream is newer:


| Target             | Looks at...                                                                                    | Skips when...                                                                 |
| ------------------ | ---------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `cohorts_only`     | `cohorts/index.tsv`                                                                            | the index already exists (force with `--forcerun cohorts`)                    |
| `representations`  | `representations/<sp>/<rep>/...` canonical file per rep                                        | every preset-requested matrix is on disk                                      |
| `clusters`         | `clustering/<sp>/.../<...>_clusters.csv`                                                       | PopPUNK CSVs are already-on-disk (external); fastlin is built only if missing |
| `generate_configs` | the timestamps of `cohorts/index.tsv`, every rep matrix, every cluster CSV vs `<configs_dir>/` | nothing upstream is newer than `<configs_dir>/`                               |
| `benchmark_one`    | `<results_dir>/.snakemake/sentinels/<species>/<drug>.done`                                     | that sentinel file exists (≡ the pair is complete)                            |
| `benchmark`        | the *set* of all per-pair sentinels                                                            | every (species, drug) pair already has a sentinel                             |
| `figures`          | `<figures_root>/data/master_log.tsv` vs `master_log.tsv`                                       | figures are newer than the master log                                         |
| `explain`          | `<results_dir>/.snakemake/explain.done` vs `master_log.tsv`                                    | the marker is newer than the master log (force with `--forceall explain`)     |


So in particular:

- `snakemake representations` on a fully-populated `representations/`
tree is a **no-op** — it does not regenerate; it does not overwrite.
- `snakemake benchmark` will skip every (species, drug) that already has
a sentinel and only schedule the rest.
- `snakemake figures` always rebuilds the full figure tree (the wrapping
script doesn't have a partial-build mode), but only re-runs when
`master_log.tsv` is newer than its previous output.

---

## Running just *one* (species, drug) pair

The shortest way is the `**bm` helper rule**: pass the pair on the
command line via `--config`, and snakemake figures out the sentinel
path and dispatches exactly that one `benchmark_one` job.

```bash
# Active preset (whatever config.yaml::preset is) — one pair
snakemake bm --profile profiles/slurm \
    --config species=Neisseria_gonorrhoeae drug=azithromycin

# Switch presets too: send the same pair through the smoke preset
snakemake bm --profile profiles/slurm \
    --config preset=smoke species=Neisseria_gonorrhoeae drug=azithromycin

# Override result dirs without touching presets.yaml
snakemake bm --profile profiles/slurm --config \
    species=Neisseria_gonorrhoeae drug=azithromycin \
    results_dir_override=benchmark_results_smoke_$(date +%Y%m%d) \
    configs_dir_override=benchmark_configs_smoke_$(date +%Y%m%d)
```

You can also target the sentinel path directly if you prefer
file-as-target semantics. The path must use the **same prefix as
`config/config.yaml::data_root`** — for our cluster that's the
symlink form `/projects/b35bt/public/mnsubuga/...`, not the resolved
`/lfs1i3/...` form. (Snakemake compares targets to rule outputs by
string, not by `realpath`.)

```bash
snakemake \
    "/projects/b35bt/public/mnsubuga/benchmark_results_smoke/.snakemake/sentinels/Neisseria_gonorrhoeae/azithromycin.done" \
    --profile profiles/slurm --config preset=smoke
```

Force-rerun a pair that's already finished:

```bash
# Delete the sentinel and ask snakemake to fire it again. run_experiment.py
# uses --resume internally, so already-trained (rep, model) combos are
# kept and only missing ones are added.
rm -f /projects/b35bt/public/mnsubuga/benchmark_results/.snakemake/sentinels/Escherichia_coli/amikacin.done
snakemake bm --profile profiles/slurm \
    --config species=Escherichia_coli drug=amikacin
```

> If the sentinel already exists, snakemake will print "Nothing to be
> done" and exit without submitting. This is the same idea as the old
> `if [ -f predictions.csv ] then skip` guard, lifted to the pair level.

How does the sentinel get there in the first place?

- For pairs you just trained, `benchmark_one` writes the sentinel itself
after `run_experiment.py` finishes — but *only if* every expected
(representation, model) combo for the active preset has a
`predictions.csv` on disk.
- For pairs that were complete before you adopted Snakemake, run
`python scripts/claim_existing_results.py` to back-fill sentinels
(see [Migrating an existing data tree](#migrating-an-existing-data-tree)).

---

## Smoke walkthrough on a clean slate

If you just want to confirm the workflow end-to-end fires a real job and
writes a sentinel — without touching the main results tree — use the
`smoke` preset. It only trains random_forest on `gene_pa` plus the two
external rule-based tools, with 2 folds, and writes to its own dirs
(`benchmark_configs_smoke/` and `benchmark_results_smoke/`).

```bash
cd CABBAGE_analyses/workflow
conda activate snakemake

# 1. Confirm the preset resolves (no jobs run, no files written)
snakemake show_config --quiet --config preset=smoke

# 2. Build (or honor existing) cohorts
snakemake cohorts_only -c 4 --config preset=smoke

# 3. Bless anything already on disk so snakemake doesn't try to rebuild
#    representations / cluster CSVs you've already produced.
snakemake representations clusters --touch -c 1 --config preset=smoke

# 4. Generate the smoke preset's per-(species, drug) yaml files
snakemake generate_configs -c 1 --config preset=smoke

# 5. Fire ONE (species, drug) end-to-end through SLURM to validate the
#    cluster hook-up. Pick a small species/drug — Neisseria has the
#    cheapest cohorts. The `bm` helper picks the right sentinel path.
snakemake bm --profile profiles/slurm \
    --config preset=smoke species=Neisseria_gonorrhoeae drug=azithromycin

# 6. When happy, launch the rest of the smoke fan-out
snakemake all --profile profiles/slurm --config preset=smoke

# 7. Build figures from the smoke run
snakemake figures --profile profiles/slurm --config preset=smoke

# 8. Throw the smoke run away
rm -r /projects/b35bt/public/mnsubuga/benchmark_results_smoke \
      /projects/b35bt/public/mnsubuga/benchmark_configs_smoke
```

You can do the same thing against a custom dir without defining a new
preset, by overriding the `default` preset's output paths:

```bash
snakemake all --profile profiles/slurm --config \
    results_dir_override=benchmark_results_smoke_$(date +%Y%m%d) \
    configs_dir_override=benchmark_configs_smoke_$(date +%Y%m%d)
```

Both forms leave your real `benchmark_results/` untouched.

---

## Coming from the old system?

If you're used to the manual SLURM / PBS flow:

```bash
python scripts/benchmark/slurm/generate_configs.py \
    --index cohorts/index.tsv \
    --representations-dir representations/ ...        # many flags
sbatch scripts/benchmark/slurm/launch_all.slurm.sh \
    --configs benchmark_configs/ --resume             # one job per species

# …or for a single pair…
sbatch scripts/benchmark/slurm/run_species_drug.sh \
    benchmark_configs/N_gonorrhoeae/N_gonorrhoeae_penicillin.yaml
```

…here's the line-for-line translation:


| Old workflow                                             | New workflow                                                                                            |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Edit `master_file_v*.tsv.gz`                             | Bump `master_file:` in `config/config.yaml` then `snakemake cohorts --forcerun cohorts -c 4`            |
| Hand-curate cohort flags                                 | Edit `cohorts.flags:` in `config/config.yaml`                                                           |
| Decide which model families to run                       | Pick a preset (or copy `default:` in `config/presets.yaml`)                                             |
| `python scripts/benchmark/slurm/generate_configs.py ...` | `snakemake generate_configs -c 1`                                                                       |
| `sbatch launch_all.slurm.sh --configs ... --resume`      | `snakemake benchmark --profile profiles/slurm` (one SLURM job per pair, all dispatched in parallel)     |
| `sbatch run_species_drug.sh <yaml>`                      | `snakemake bm --profile profiles/slurm --config species=<sp> drug=<ab>`                                 |
| `qsub launch_all.pbs.sh ...`                             | `snakemake benchmark --profile profiles/pbs`                                                            |
| Re-build figures with `build_v3_figures.py`              | `snakemake figures --profile profiles/slurm`                                                            |
| Run SHAP with `explain.py --master-log ... --top-n 5`    | `snakemake explain --profile profiles/slurm`                                                            |
| Check which (species, drug) pairs are "done"             | `python scripts/claim_existing_results.py --dry-run`                                                    |
| Re-run only a failed pair                                | Delete its sentinel, then re-target it (see "Running just one (species, drug) pair") or run `benchmark` |


The actual scripts under `../scripts/` are unchanged, so the manual
`sbatch ... <yaml>` flow still works exactly as before if you ever need
to bypass Snakemake.

---

## Migrating an existing data tree

The first time you point the workflow at a `data_root` that already
contains cohorts, representations, and benchmark results, two one-time
commands stop Snakemake from offering to redo finished work:

```bash
# 1. Bless everything Snakemake would otherwise try to rebuild based on
#    file mtimes (representations, clusters, cohort index)
snakemake cohorts_only representations clusters --touch -c 1

# 2. Walk benchmark_results/ and write a sentinel for every (species, drug)
#    pair that has *complete* (rep, model) coverage for the active preset.
python scripts/claim_existing_results.py
```

### What "claim" actually does (and doesn't)

`claim_existing_results.py` walks the `predictions.csv` tree on disk —
which is what `run_experiment.py` writes for every fold and is the
single source of truth. For each (species, drug) pair in the cohort
index it computes the **expected** (representation, model) cross-product
from the active preset, then compares that to what's on disk:


| Pair state                                         | Script behaviour                               | Sentinel written? |
| -------------------------------------------------- | ---------------------------------------------- | ----------------- |
| Every expected (rep, model) has `predictions.csv`  | `CLAIM`                                        | yes               |
| Some expected (rep, model) missing                 | `partial` (pass `--show-missing` to enumerate) | no                |
| Nothing on disk at all, or no expected reps/models | `EMPTY`                                        | no                |
| Species not in `config/config.yaml::species`       | `INACTIVE`                                     | no                |


**Partial pairs are intentional**: the next `snakemake benchmark` (or a
targeted sentinel invocation) will pick them up. Because
`run_experiment.py` is called with `--resume`, only the missing
(rep, model) combos are trained — already-finished ones are left alone.
This means after `claim` you'll typically see jobs scheduled to **finish**
some pairs, never to **redo** them.

If you only get sentinels for a couple of species after running claim,
that's expected when the rest are partial — running `snakemake benchmark`
will fill in the gaps and write the missing sentinels.

### A note on `master_log.tsv`

`master_log.tsv` is a *summary* of `predictions.csv` files. It can lag
disk if the workflow was interrupted mid-write, or if results were moved
or deleted. To refresh it from the predictions tree (e.g. before
redrawing figures):

```bash
python ../scripts/benchmark/visualisation/recompute_metrics.py \
    --benchmark-results /projects/b35bt/public/mnsubuga/benchmark_results \
    --master-log        /projects/b35bt/public/mnsubuga/benchmark_results/master_log.tsv \
    --out               /projects/b35bt/public/mnsubuga/benchmark_results/master_log.refreshed.tsv \
    --overwrite
```

This only *patches existing rows* — it does not append rows for runs
that were never logged. If a (rep, model) was trained but missed the log
write, the right fix is to re-run its `benchmark_one`; the sentinel
verification will catch the gap.

---

## Targeting SHAP runs

`explain.py` has three mutually-exclusive selection modes; the rule
exposes all of them via `--config`, so you never have to edit a snakefile
to target a specific run, fold, or model.


| Mode (precedence)        | Config knobs                                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------ |
| 1. Single run dir        | `explain_run=/abs/path/to/run_<timestamp>`                                                                               |
| 2. Species/drug shortcut | `explain_species=` + `explain_drug=` + `explain_model=` + (opt) `explain_representation=` + (opt) `explain_cv_strategy=` |
| 3. Master-log batch      | `explain_where='f1>=0.9 AND model in ("xgboost","lightgbm")'` + (opt) `explain_top_n=` + `explain_sort_by=`              |


Plus knobs that apply on top of whichever mode you picked:


| Config knob                     | Forwarded to          |
| ------------------------------- | --------------------- |
| `explain_folds=0,1`             | `--folds 0,1`         |
| `explain_max_samples=200`       | `--max-samples 200`   |
| `explain_top_features=1000`     | `--top-features 1000` |
| `explain_full_test=true`        | `--full-test`         |
| `explain_no_feature_cap=true`   | `--no-feature-cap`    |
| `explain_allow_large_shap=true` | `--allow-large-shap`  |
| `explain_force=true`            | `--force`             |
| `explain_extra=['--seed','42']` | passthrough           |


Examples:

```bash
# Default: top-5 runs across master_log
snakemake explain --profile profiles/slurm

# All folds of one (species, drug, model)
snakemake explain --profile profiles/slurm \
    --config explain_species=Neisseria_gonorrhoeae \
             explain_drug=penicillin \
             explain_model=xgboost

# Just fold 0 of a specific run directory
snakemake explain --profile profiles/slurm --forceall explain \
    --config explain_run=/abs/.../run_2025-01-01_00-00-00 \
             explain_folds=0

# Top-20 from a master_log filter
snakemake explain --profile profiles/slurm \
    --config explain_top_n=20 \
             explain_where='species=="Escherichia_coli" and f1>0.9'
```

The rule writes a marker at `<results_dir>/.snakemake/explain.done`,
so Snakemake skips re-runs unless the master log has changed. **To
re-run with different knobs, either delete that marker or pass
`--forceall explain`.**

---

## Where logs go while jobs run

There are three log files per job and each lives in its own place. **The
rule's own log file is the one you usually want for `run_experiment.py`
output** (per-fold metrics, memory tracking, errors). It's always there,
never auto-deleted, and organised by species/drug:

| File                                                                              | Written by                       | Contents                                                                                                                                          | Lifetime                |
| --------------------------------------------------------------------------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| **`workflow/logs/benchmark/<sp>/<drug>.log`** ← *the one you usually want*        | the rule's `log:` directive      | `run_experiment.py`'s stdout+stderr (per-fold F1/AUC/MCC, RAM peaks, tracebacks on failure). Each invocation appends after a `=== SESSION START …` line. | persistent              |
| `.snakemake/slurm_logs/rule_benchmark_one/<sp>_<drug>/<jobid>.log`                | snakemake SLURM plugin           | same content plus SLURM's own header (node, jobid)                                                                                                | persistent (see note)   |
| PBS: `logs/benchmark_one.<jobid>.qsub.out`                                        | `workflow/scripts/pbs_submit.sh` | same content plus PBS header                                                                                                                      | persistent              |
| `.snakemake/log/<timestamp>.snakemake.log`                                        | snakemake itself                 | orchestrator log: which jobs were submitted, their statuses, the SLURM jobid → rule mapping                                                       | persistent              |

> By default the SLURM plugin **deletes successful job logs** (the
> misleading "Cleaning up SLURM log files older than 10 day(s)." line in
> the orchestrator log). Our profile sets
> `slurm-keep-successful-logs: true` so the SLURM-side copy survives too.
> Even if you remove that flag, the rule log
> (`workflow/logs/benchmark/...`) still has the same content.

Real-time look-ups while a job is running:

```bash
# Real-time progress for one pair — this is the file you usually want
tail -f logs/benchmark/Neisseria_gonorrhoeae/azithromycin.log

# What snakemake submitted and where it is now
tail -f .snakemake/log/$(ls -t .snakemake/log | head -1)

# The SLURM-plugin copy (same content, written from the compute node)
tail -f .snakemake/slurm_logs/rule_benchmark_one/Neisseria_gonorrhoeae_azithromycin/*.log

# What the scheduler thinks
squeue -u $USER -o "%i %P %j %T %M %l %R"      # SLURM
qstat -u $USER                                  # PBS

# Jump to the latest run in a log that has accumulated multiple sessions
grep -n 'SESSION START' logs/benchmark/Neisseria_gonorrhoeae/azithromycin.log | tail -1
```

Excerpt from a real `benchmark_one` log (2-fold smoke run):

```
=== SESSION START 2026-05-27T15:37:32+01:00 | preset=smoke | host=gn-067 | jobid=43412 ===
2026-05-27 15:37:33 [INFO] benchmark.runner: === Experiment 'Neisseria_gonorrhoeae_azithromycin' | run_id=20260527_153733_1b80127e | resume=True ===
2026-05-27 15:37:33 [INFO] benchmark.runner: --- Representation: gene_pa ---
2026-05-27 15:37:35 [INFO] benchmark.data_loader:   Raw matrix: 14622 samples x 7890 features (...)
2026-05-27 15:37:36 [INFO] benchmark.runner:     Model: random_forest
2026-05-27 15:37:54 [INFO] benchmark.runner:       Fold 0: F1=0.521  AUC=0.936  MCC=0.555  (14.5s)
2026-05-27 15:38:12 [INFO] benchmark.runner:       Fold 1: F1=0.560  AUC=0.929  MCC=0.569  (14.3s)
2026-05-27 15:38:12 [INFO] benchmark.runner:     gene_pa | random | random_forest  =>  F1=0.540±0.028  AUC=0.933±0.005  MCC=0.562±0.010
...
=== SESSION END   2026-05-27T15:38:46+01:00 ===
```

If a job fails, the traceback lands at the bottom of the latest
`SESSION START`/`SESSION END` block in the same file — search for
`ERROR`, `Traceback`, or just read from the latest session marker.

## Long runs: detaching from the terminal

When you run `snakemake all --profile profiles/slurm`, the snakemake
**orchestrator** stays in your shell. It submits SLURM/PBS jobs, polls
their status, and writes the sentinel when each pair finishes. **Closing
the terminal kills the orchestrator** even though the SLURM job
continues on the compute node — which means:

- the training output (`predictions.csv`, `master_log.tsv`) still gets
written by `run_experiment.py` on the compute node,
- but the **sentinel file never gets written** because no one observed
the success,
- downstream rules (e.g. `figures`) won't fire automatically.

If you re-run `snakemake benchmark` later, it'll either re-submit the
pair (cheap — `run_experiment.py` uses `--resume` and skips finished
folds) or you can back-fill sentinels with
`python scripts/claim_existing_results.py`.

For long campaigns, **always launch the orchestrator inside `tmux` (or
`screen`, or `nohup`)** so it survives ssh disconnects:

```bash
# Named tmux session that survives ssh disconnect
tmux new -s cabbage
conda activate snakemake
snakemake all --profile profiles/slurm
# detach with Ctrl-b d ; close the terminal safely
# reattach later:
tmux attach -t cabbage
```

Or `nohup`:

```bash
nohup snakemake all --profile profiles/slurm > snakemake.out 2>&1 &
disown
tail -f snakemake.out
```

## Running on SLURM vs PBS

The profile decides everything — your snakemake invocation is identical:

```bash
# SLURM
snakemake all --profile profiles/slurm

# PBS
snakemake all --profile profiles/pbs

# One pair, either scheduler (uses the bm helper rule):
snakemake bm --profile profiles/slurm \
    --config species=Neisseria_gonorrhoeae drug=penicillin
```

### Where the resources come from

Each rule pulls cpu/mem/runtime/partition from
`config/species_resources.yaml`. That file has two blocks:

- `default:` — values used by the light rules (cohorts, generate_configs,
  gene matrices, fastlin clusters, figures, explain). 64 cpus / 32 GiB /
  4 h, `slurm_partition: genoa`, `pbs_cpu_type: icelake`.
- `species:` — per-species overrides used by the heavy rules (`snps_rep`,
  `unitigs_rep`, `benchmark_one`). CPUs stay at 64; memory climbs with
  cohort size. All species go to the `genoa` partition on this cluster
  (the only one with >256 GB of RAM).

Inspect what partitions actually exist on your cluster before submitting:

```bash
sinfo -o "%P %m %c %D"        # SLURM: partition / mem / cpus / nodes
qstat -Q                       # PBS queues (or `pbsnodes -av` for cpu_type)
```

Then edit `slurm_partition` / `pbs_cpu_type` in `species_resources.yaml`
to match — see the comment block at the top of that file for the layout
the defaults assume.

### Partitions vs cpu_type

SLURM and PBS pick the node class differently — both keys are stored
side-by-side in `species_resources.yaml`:


| Scheduler | Field                      | How the profile uses it                  |
| --------- | -------------------------- | ---------------------------------------- |
| SLURM     | `slurm_partition: "genoa"` | becomes `--partition=genoa`              |
| PBS       | `pbs_cpu_type: "icelake"`  | becomes `-l select=...:cpu_type=icelake` |


PBS clusters don't have SLURM's "partition" concept; instead `cpu_type=`
inside `-l select=...` pins jobs to a node class.
`workflow/scripts/pbs_submit.sh` is a small qsub wrapper that builds the
final `-l` line (and converts `runtime` minutes → `HH:MM:SS`).

To change scheduler hints for one species, edit that species' block. To
change them globally, edit `default:`.

---

## Presets

A preset bundles "which reps × which models × where output goes" into a
named recipe in `config/presets.yaml`. Field-for-field it mirrors the
flags of `scripts/benchmark/slurm/generate_configs.py`, so any preset
maps to a reproducible CLI invocation.


| Preset           | Reps                         | Models                                                      |
| ---------------- | ---------------------------- | ----------------------------------------------------------- |
| `default`        | all 4 (filtered per species) | rf + sgd_log_loss + lightgbm + kover + resfinder + amrrules |
| `no_unitigs`     | snps + gene_pa + gene_cn     | rf + sgd_log_loss + lightgbm + kover + resfinder + amrrules |
| `unitigs_all`    | unitigs                      | rf + sgd_log_loss + lightgbm + kover + resfinder + amrrules |
| `unitigs_rf`     | unitigs                      | random_forest only                                          |
| `snps_only`      | snps                         | rf + sgd_log_loss + lightgbm + kover                        |
| `externals_only` | all (whitelist=null)         | resfinder + amrrules (no ML training)                       |
| `smoke`          | gene_pa (2 folds)            | random_forest + resfinder + amrrules                        |


Each preset has its own `configs_dir` and `results_dir` (relative to
`data_root`), so two presets never overwrite each other. To define a
new preset, copy the `default:` block and edit the fields you care
about — see [Adding a new species / preset](#adding-a-new-species--preset).

### Phased runs: stay on one preset

Presets are **isolated by design** — each one has its own `results_dir`,
and Snakemake will not look across presets for matching outputs. If you
run `unitigs_rf` first and then switch to `default`, the unitigs+RF
results that `unitigs_rf` produced are **not** re-used by `default` —
they live in `benchmark_results_unitigs_rf/`, and `default` writes to
`benchmark_results/`.

This is intentional: two presets may differ in folds / seeds / cv
strategy / hyperparams, so their results are not always interchangeable.

The right pattern for "do unitigs first, then expand" is **stay on one
preset and change scope**, not switch presets:

```bash
# Day 1 — pick the full preset that's your end goal
export PRESET=default

# Phase 1: a couple of pairs to validate the cluster wiring
snakemake bm --profile profiles/slurm \
    --config preset=${PRESET} species=Neisseria_gonorrhoeae drug=penicillin

# Phase 2: more pairs, same preset, same results_dir
snakemake bm --profile profiles/slurm \
    --config preset=${PRESET} species=Staphylococcus_aureus drug=penicillin

# Phase N: open the floodgates — everything that's still missing
snakemake all --profile profiles/slurm --config preset=${PRESET}
```

Within an unfinished pair, `run_experiment.py --resume` skips folds /
(rep, model) combos that are already on disk, so nothing is recomputed.

When you *do* want separate presets:

- ablations (same pair under different model grids, both trees kept side-by-side),
- the `smoke` preset / `*_dir_override` for disposable test runs,
- sharing results with a collaborator who needs their own scratch.

### One-shot output-dir override

If you want to use an existing preset's configuration but redirect its
output to a fresh dir (for testing or A/B comparisons), pass
`results_dir_override=` and `configs_dir_override=` on the command line:

```bash
snakemake all --profile profiles/slurm --config \
    results_dir_override=benchmark_results_smoke_$(date +%Y%m%d) \
    configs_dir_override=benchmark_configs_smoke_$(date +%Y%m%d)

# Confirm where things will land before submitting:
snakemake show_config --quiet --config \
    results_dir_override=benchmark_results_smoke_today \
    configs_dir_override=benchmark_configs_smoke_today
```

Sentinels move into the new `results_dir` too, so the run is fully
isolated — `rm -r` the dir to throw it away without affecting any other
preset's results.

The `bm` helper rule also picks up these overrides:

```bash
snakemake bm --profile profiles/slurm --config \
    species=Neisseria_gonorrhoeae drug=azithromycin \
    results_dir_override=benchmark_results_smoke_today \
    configs_dir_override=benchmark_configs_smoke_today
```

---

## Targets reference


| Target             | What it does                                                                   |
| ------------------ | ------------------------------------------------------------------------------ |
| `all` *(default)*  | full pipeline: cohorts → reps → clusters → configs → benchmark → figures       |
| `show_config`      | print the resolved active preset + paths (no jobs run)                         |
| `cohorts_only`     | regenerate or honor `cohorts/index.tsv`                                        |
| `representations`  | build / honor every preset-requested matrix                                    |
| `clusters`         | build / honor every species' cluster CSV                                       |
| `generate_configs` | fan the active preset into per-(species, drug) YAMLs (checkpoint)              |
| `benchmark`        | one job per (species, drug) without a sentinel; sentinel verifies completeness |
| `bm`               | convenience: one pair only (`--config species=... drug=...`)                   |
| `figures`          | `build_v3_figures.py` over the active preset's `master_log.tsv` — by default waits for every benchmark pair to finish; pass `--config figures_partial=true` to render whatever is in the log right now |
| `explain`          | SHAP for top-N runs or a specific run (opt-in; not in `all`)                   |


## How rebuilds are gated

The point of adopting Snakemake here is orchestration, not re-running
every matrix the cluster previously produced. Each rule decides for
itself what counts as a meaningful change:

- `**cohorts*`* marks `master_file_v*.tsv.gz` and `scripts/cohorts.py` as
`[ancient()](https://snakemake.readthedocs.io/en/stable/snakefiles/rules.html#ancient-files)`:
routine edits do not trigger re-cohorting. Force it with
`snakemake cohorts --forcerun cohorts -c 4`.
- **representations / clustering** check for the presence of their
canonical output file (e.g. `representations/<sp>/variants/matrix/snp_matrix.raw.tsv.gz`)
and skip if present. Wrapping scripts and per-species upstream inputs
(reference genomes, pangenome `.Rtab`/`clusters.json`) are also
`ancient()`.
- **benchmark** writes a per-(species, drug) **sentinel** under
`<results_dir>/.snakemake/sentinels/` once `master_log.tsv` (or the
on-disk `predictions.csv` tree) has full coverage of the active preset's
expected (rep, model) tuples. The sentinel is what Snakemake tracks; an
already-complete pair never re-runs unless you delete it.
- **figures** depend on the full sentinel set by default, so they only
rebuild after every benchmark pair has finished (or been claimed from
existing results). For a mid-campaign snapshot, drop the dependency
with `--config figures_partial=true` — the script renders whatever
rows are currently in `master_log.tsv`.

---

## Adding a new species / preset

### A new species

1. Drop the species' assemblies under `<data_root>/atb_assemblies/...`
  (same layout as the existing species).
2. Add the species to the `species:` list in `config/config.yaml`.
3. Add an entry in `config/representations.yaml::species` listing which
  reps you expect to build (any of `snps`, `unitigs`, `gene_pa`,
   `gene_cn`).
4. Add a block in `config/species_resources.yaml::species` with the
  right cpu/mem/runtime/partition tier.
5. If the species needs a reference genome for SNP calling, set
  `species_inputs.<species>.reference` in `config/config.yaml`. Same
   for `pangenome_rtab` / `pangenome_clusters` if you want gene matrices.
6. Run `snakemake cohorts --forcerun cohorts -c 4` to include the new
  species, then `snakemake all --profile profiles/slurm`.

### A new preset

Copy the `default:` block in `config/presets.yaml`, rename it, edit
fields, and pick unique `configs_dir` / `results_dir` paths. Then:

```bash
snakemake show_config --quiet --config preset=my_new_preset
snakemake -n all --config preset=my_new_preset
snakemake all --config preset=my_new_preset --profile profiles/slurm
```

---

## Profiles


| Profile          | Use when                                      |
| ---------------- | --------------------------------------------- |
| `profiles/slurm` | SLURM cluster (default for most CABBAGE work) |
| `profiles/pbs`   | PBS cluster                                   |
| `profiles/local` | debugging on a workstation; no scheduler      |


A profile is just default CLI flags packaged in a YAML — override any
of them on the command line as usual.

---

## See also

- `../scripts/benchmark/README.md` — benchmark module reference & pre-Snakemake (manual) usage
- `../scripts/benchmark/visualisation/README.md` — figure outputs in detail
- `../scripts/benchmark/explainability/README.md` — SHAP inputs / outputs

