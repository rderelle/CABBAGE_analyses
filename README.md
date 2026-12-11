# CABBAGE analyses

End-to-end pipeline for bacterial antimicrobial resistance (AMR) genomic feature
generation, strain clustering, and machine-learning benchmarking.

It takes bacterial assemblies from end to end: build **per-(species, drug)
cohorts** from the master phenotype file → turn each species' genomes into
several **genomic feature matrices** (SNP/variant, unitig, gene
presence/absence, gene copy-number) → assign **lineage clusters** for
population-aware cross-validation → run a reproducible **ML benchmark**
across representations × models × CV strategies → produce **figures** and
**SHAP explanations**. A thin **Snakemake workflow** wraps all of this so
the whole thing runs with one command per stage, but every script is still
runnable directly (see [Snakemake workflow](#snakemake-workflow-orchestration)).

### Pipeline at a glance

```
                        master_file_vX.tsv.gz  (phenotypes)
                                  │
                                  ▼
                       ┌──────────────────────┐
                       │  cohorts.py           │  Layer 0 — per-(species, drug) cohorts
                       └──────────┬───────────┘
                                  │  assemblies_input.tsv  +  per-drug R/S labels
            ┌────────────────┬────┴───────────┬────────────────┐
            ▼                ▼                ▼                ▼
      ┌───────────┐   ┌───────────┐    ┌───────────┐   ┌───────────┐
      │  snps/    │   │ unitigs/  │    │  genes/   │   │clustering/│  Layer 1 — representations
      │ variants  │   │ unitigs   │    │gene_pa/cn │   │ lineages  │   (+ lineage labels)
      └─────┬─────┘   └─────┬─────┘    └─────┬─────┘   └─────┬─────┘
            └────────────────┴───────┬────────┴────────────────┘
                                     ▼
                       ┌──────────────────────┐
                       │  scripts/benchmark/   │  Layer 2 — ML benchmark
                       │  rep × model × cv     │  → master_log.tsv + per-run artifacts
                       └──────────┬───────────┘
                            ┌─────┴─────┐
                            ▼           ▼
                   ┌──────────────┐ ┌──────────────────┐
                   │visualisation/│ │ explainability/  │  Layer 3 — figures & SHAP
                   └──────────────┘ └──────────────────┘

   workflow/  ── Snakemake orchestrator wrapping every layer above ──▶ (SLURM / PBS / local)
```

### Repository layout

| Path | Purpose | Detailed docs |
| --- | --- | --- |
| `scripts/cohorts.py` | Build per-(species, drug) cohorts from the master phenotype file | [below](#cohort-stratification-species--antibiotic) |
| `scripts/snps/` | SNP/variant presence-absence matrix (snippy) | [below](#snp-calling--snp-presenceabsence-matrix) |
| `scripts/unitigs/` | Unitig presence-absence matrix (BCALM2 / unitig-caller) | [below](#unitig-presenceabsence-matrix-pattern-collapsed) |
| `scripts/genes/` | Gene presence-absence + gene copy-number matrices (pangenome) | [below](#gene-matrices-presenceabsence--copy-number) |
| `scripts/clustering/` | Lineage cluster labels for lineage-aware CV (PopPUNK / fastlin) | [below](#lineage-clustering) |
| `scripts/benchmark/` | The ML benchmark pipeline (training, evaluation, logging) | [`scripts/benchmark/README.md`](scripts/benchmark/README.md) |
| `scripts/benchmark/visualisation/` | Figures from `master_log.tsv` | [`visualisation/README.md`](scripts/benchmark/visualisation/README.md) |
| `scripts/benchmark/explainability/` | Opt-in SHAP layer over finished runs | [`explainability/README.md`](scripts/benchmark/explainability/README.md) |
| `scripts/utils/` | Helpers: feature-threshold sweep, cluster-transfer packaging | [below](#utilities) |
| `workflow/` | Snakemake orchestrator wrapping every layer | [`workflow/README.md`](workflow/README.md) |
| `master_file_vX.tsv.gz` | Master phenotype + provenance table (input to everything) | [below](#data) |

### Contents

1. [Data](#data)
2. [Cohort stratification](#cohort-stratification-species--antibiotic)
3. [SNP / variant matrix](#snp-calling--snp-presenceabsence-matrix)
4. [Gene matrices (presence/absence + copy-number)](#gene-matrices-presenceabsence--copy-number)
5. [Unitig matrix](#unitig-presenceabsence-matrix-pattern-collapsed)
6. [Lineage clustering](#lineage-clustering)
7. [ML benchmarking](#ml-benchmarking)
8. [Snakemake workflow](#snakemake-workflow-orchestration)
9. [Utilities](#utilities)

------------------------------------------------------------------------
### Data
Genome assemblies and proteomes from AllTheBacteria are expected under a user-specified data root (e.g. `/path/to/cabbagedata/`):<br/>

Genomic data are located in:
- ATB assembly files: `ATB_assemblies`
- ATB proteome files: `ATB_proteomes`

These 2 directories contain 10 subdirectories, named 0 to 9, which correspond to the last digit of the biosample ID (eg, the assembly of `SAMD00499420` is stored in the directory `ATB_assemblies/0`).<br/>

Note: for some biosample IDs, the proteome files is not available.<br/>

The master file containing all biosample information is `master_file_vX.tsv.gz` (`X` being the versioning), located in this repo. The selection of entries was done from the PrecisionAMR database as follows:
- ignored entries added since CABBAGE
- only considered species belonging to {'Salmonella enterica','Escherichia coli','Klebsiella pneumoniae','Neisseria gonorrhoeae', 'Streptococcus pneumoniae','Staphylococcus aureus','Mycobacterium tuberculosis'}
- only considered biosample IDs with an ATB assembly
- only considered entries with either a non-conflicting CLSI/EUCAST updated phenotype or a phenotype (if both, the updated phenotype was selected)

Master file versions:
- v2: initial set of CABBAGE entries
- v3: filtering based on ATB species call: some species names modified and some entries removed (see log file data_filtering/log_00_change_v2_to_v3.tsv)
- v4: filtering based on QC metrics: some entries removed (see log file data_filtering/log_01_filtering_QC_v3_v4.tsv)

------------------------------------------------------------------------

### Cohort stratification (species + antibiotic)

Every downstream analysis (representations, ML) is run **per species**
because the genetic architecture of resistance varies across organisms.
Within each species, samples are further split by **antibiotic** to form
individual prediction cohorts.

The `scripts/cohorts.py` module reads the master phenotype file (v1 or
v2, plain TSV or gzipped) and produces:

```
cohorts/
├── index.tsv                              # retained cohort summary
├── all_combinations.tsv                   # every combo with counts + filter fate
├── filtering_report.txt                   # step-by-step filtering narrative
├── Salmonella_enterica/
│   ├── samples.tsv                        # all unique biosamples for species
│   ├── assemblies_input.tsv               # 2-col TSV for pipelines
│   ├── tetracycline.tsv                   # per-drug cohort (R vs S)
│   └── ...
└── ...
```

**Species-level files** (Layer 1 — representation pipelines):

- `samples.tsv` — every unique biosample for the species.
- `assemblies_input.tsv` — headerless 2-column TSV (`isolate<TAB>path`)
  consumable by `snps/pipeline.py --infile` and `unitigs/pipeline.py
  --infile`.  Only written when `--assemblies-root` is provided.

**Antibiotic cohort files** (Layer 2 — ML benchmarking):

Each file is a TSV with columns `biosample`, `phenotype`, `country`,
`year`, and (optionally) `assembly_path`.  By default, phenotypes are
binary (susceptible / resistant only; intermediate and other classes are
excluded).

**Summary files:**

- `index.tsv` — retained cohorts with total counts, S/R counts,
  PATRIC-sourced counts, unique samples, and tier (patric_baseline or
  cabbage_enriched).
- `all_combinations.tsv` — every species-drug combo found in the master
  file with counts and whether it was retained or filtered out.
- `filtering_report.txt` — step-by-step log of what was dropped at each
  stage, per-species breakdown, and a paper-ready paragraph.

#### Combination selection

Species-drug combinations are selected in two tiers:

1. **PATRIC baseline** (`--patric-min 500`) — combinations with >= 500
   R+S entries sourced from PATRIC, enabling direct comparison with
   prior benchmarks.
2. **CABBAGE enriched** (`--include-cabbage-enriched`) — combinations
   below the PATRIC threshold but with substantial total data in
   CABBAGE (e.g., bedaquiline, delamanid for *M. tuberculosis*).

#### Usage

``` bash
# Recommended: PATRIC baseline + CABBAGE enriched, binary R vs S, min 100 per class
python scripts/cohorts.py \
    --master master_file_v2.tsv -o cohorts/ \
    --binary --patric-min 500 --include-cabbage-enriched \
    --min-per-class 100

# Without PATRIC selection (all combos, all phenotypes)
python scripts/cohorts.py \
    --master master_file_v2.tsv -o cohorts/ --no-binary

# Single species
python scripts/cohorts.py \
    --master master_file_v2.tsv -o cohorts/ \
    --binary --species "Klebsiella pneumoniae"

# With assembly path resolution
python scripts/cohorts.py \
    --master master_file_v2.tsv -o cohorts/ \
    --binary --patric-min 500 --include-cabbage-enriched \
    --min-per-class 100 \
    --assemblies-root /path/to/cabbagedata/ATB_assemblies
```

| Flag                         | Description                                                                                    |
| ---------------------------- | ---------------------------------------------------------------------------------------------- |
| `--master`                   | Master phenotype TSV or TSV.GZ (required).                                                     |
| `-o / --outdir`              | Output directory (required).                                                                   |
| `--binary / --no-binary`     | Keep only R vs S (default: on).                                                                |
| `--patric-min N`             | Keep combos with >= N R+S rows in PATRIC.                                                      |
| `--include-cabbage-enriched` | Also include combos below PATRIC threshold but with >= `--cabbage-enriched-min` total entries. |
| `--cabbage-enriched-min N`   | Minimum total R+S for CABBAGE-enriched tier (default: 500).                                    |
| `--min-samples N`            | Drop cohorts with fewer than N total entries.                                                  |
| `--min-per-class N`          | Require >= 2 classes each with >= N entries.                                                   |
| `--species`                  | Restrict to one species.                                                                       |
| `--antibiotic`               | Restrict to one antibiotic.                                                                    |
| `--assemblies-root`          | Resolve assembly paths and write `assemblies_input.tsv`.                                       |

------------------------------------------------------------------------

### SNP calling + SNP presence/absence matrix

Requirements: snippy >= 4.6 (bioconda).

The SNP pipeline lives in `scripts/snps/` with three modules:

| Module        | Role                                                                              |
| ------------- | --------------------------------------------------------------------------------- |
| `call.py`     | Step 1 — Run Snippy per isolate (parallel), filter by VCF INFO `TYPE`               |
| `matrix.py`   | Step 2 — Build raw matrix, apply site-level filtering, collapse co-occurring SNPs |
| `pipeline.py` | Orchestrator — runs both steps end-to-end                                         |

**Key improvements over the original single-file `snps.py`:**

- **Parallel Snippy execution** via `ProcessPoolExecutor` (like the unitig pipeline)
- **Configurable INFO `TYPE` filter** — default keeps **snp**, **ins**, and
  **del** (Snippy labels); use **`--only-snps`** for SNPs only, or
  **`--variant-types`** for e.g. `mnp` / `complex`
- **Site-level filtering** (`--min-present`, `--min-absent`) removes singletons
  and near-constant sites before ML
- **Pattern collapsing** — co-occurring SNPs with identical presence/absence
  vectors are merged into a single pattern (same logic as unitig patterns)
- **Summary report** + gzip companion outputs for all large files
- **AF threshold default = 0.8** (AO/DP) — use **`--freq-threshold 0.0`**
  if you want to retain low-support calls (e.g. assembly pseudo-read mode)

#### Full pipeline (recommended)

``` bash
python scripts/snps/pipeline.py \
    --infile assemblies_input.tsv -r ref.fasta \
    -o snp_output/ -t 64 --min-present 2 --min-absent 2
```



`-t` is the total CPU budget.  Step 1 automatically partitions into
parallel Snippy jobs (4 threads each by default), so `-t 64` runs 16
isolates concurrently.

Creates:

```
snp_output/
├── calls/                         # per-isolate filtered SNP TSVs
│   ├── SAMN1.snps.filtered.tsv
│   └── ...
└── matrix/
    ├── snp_matrix.raw.tsv(.gz)    # unfiltered matrix (all sites)
    ├── snp_matrix.tsv(.gz)        # filtered + collapsed ML-ready matrix
    ├── snp_matrix.pattern_map.tsv # pattern_id → snp_id mapping
    ├── snp_matrix.pattern_stats.tsv
    └── snp_matrix.summary.txt     # processing summary
```

#### Running steps individually

``` bash
# Step 1: Parallel Snippy calling
python scripts/snps/call.py \
    --infile assemblies_input.tsv -r ref.fasta \
    -o snp_output/calls -t 64 --resume

# Step 2: Build matrix with filtering
python scripts/snps/matrix.py \
    --indir snp_output/calls -o snp_output/matrix \
    --min-present 2 --min-absent 2
```

| Flag                   | Description                                                      |
| ---------------------- | ---------------------------------------------------------------- |
| `--indir` / `--infile` | Assemblies directory or 2-col TSV (`isolate<TAB>path`).          |
| `-r / --ref`           | Reference genome FASTA (required for `call`).                    |
| `-t / --threads`       | Total CPU budget (auto-partitioned for Step 1).                  |
| `--freq-threshold`     | AF filter on top of snps.filt.vcf (default: **0.8**).          |
| `--only-snps`          | Keep only `TYPE=snp` (default: snp + ins + del).                 |
| `--variant-types LIST` | Override allowed INFO types, e.g. `snp,mnp,ins,del,complex`.   |
|                        | (Replaces the old “keep everything” `--include-indels` mode.)    |
| `--min-present K`      | Keep sites present in >= K samples (default: 1).                 |
| `--min-absent A`       | Keep sites absent in >= A samples (default: 0).                  |
| `--no-collapse`        | Skip pattern collapsing (keep individual SNP sites).             |
| `--resume`             | Skip isolates/matrices that already exist.                       |



------------------------------------------------------------------------

### Gene matrices (presence/absence + copy-number)

Requirement: none (the pangenome itself is built upstream by Panaroo /
PanTA / PIRATE / Roary; these scripts only post-process its output).

The gene representations live in `scripts/genes/` and turn a pangenome
into ML-ready matrices compatible with the benchmark's
`data_loader.load_feature_matrix` (samples × features, gzip companion):

| Module      | Input                              | Output representation                          |
| ----------- | ---------------------------------- | ---------------------------------------------- |
| `gene_pa.py`| `gene_presence_absence.Rtab`       | `gene_pa` — binary presence/absence, **pattern-collapsed** like SNPs/unitigs |
| `gene_cn.py`| PanTA `clusters.json`              | `gene_cn` — integer **copy-number** per gene cluster |

Both apply the same prevalence filtering (`--min-present` / `--min-absent`)
used elsewhere in the repo, and write `<prefix>.tsv(.gz)` plus
`*.pattern_map`/`*.cluster_map`, `*_stats`, and a `*.summary.txt`.

``` bash
# Gene presence/absence: collapse a pangenome Rtab into ML-ready patterns
python scripts/genes/gene_pa.py \
    --input gene_presence_absence.Rtab \
    -o representations/<Species>/gene_pa \
    --min-present 2 --min-absent 2 --gzip-outputs

# Gene copy-number: build an integer CN matrix from PanTA clusters.json
python scripts/genes/gene_cn.py \
    --clusters clusters.json \
    -o representations/<Species>/gene_cn \
    --min-present 2 --min-absent 2 --gzip-outputs
```

`gene_pa` collapses genes with identical presence/absence vectors into a
single pattern (`--no-collapse` to disable). `gene_cn` keeps integer
counts and only collapses with an explicit `--collapse` (rarely useful,
since integer profiles are far more diverse than binary ones).

------------------------------------------------------------------------

### Unitig presence/absence matrix (pattern-collapsed)

Requirements: unitig-caller (bioconda or pip).  BCALM2 (bioconda) is
optional — only needed when running the full 3-step pipeline.

``` bash
conda install -c bioconda unitig-caller    # required
conda install -c bioconda bcalm            # optional (for full pipeline)
```

The unitig pipeline lives in `scripts/unitigs/` and has two modes:
a **direct mode** (unitig-caller only, 2 steps) and a **full mode**
(BCALM2 + unitig-caller, 3 steps).  Both produce the same final matrix.
Steps can also be run individually.

Same `--indir` / `--infile` input logic as the SNP and gene matrix
pipelines.

#### What are patterns?

BCALM2 decomposes each assembly into **unitigs** — maximal non-branching
paths in the de Bruijn graph.  After building a population-wide coloured
de Bruijn graph and calling presence/absence per sample, the raw matrix
may contain millions of unitig rows.  Many of these are uninformative
for ML (too rare, too common, or perfectly redundant).

The **patterns** step applies two filters and then collapses what
remains:

1. **Prevalence filter** — remove unitigs present in fewer than
   `--min-present` samples (e.g., singletons) or absent in fewer than
   `--min-absent` samples (e.g., near-constant features).
2. **Co-occurrence collapsing** — unitigs with *identical*
   presence/absence vectors across all samples carry the same
   information.  They are merged into a single **pattern**.  The
   mapping from each pattern back to its constituent unitigs is
   preserved in a side-car file, so no information is lost.

The result is a much smaller, ML-ready matrix where each column is a
"pattern" rather than a raw unitig.

#### Direct mode (`--skip-bcalm`, recommended for most users)

Passes raw assemblies straight to unitig-caller (Bifrost).  Faster and
simpler — no per-sample intermediates.

``` bash
python scripts/unitigs/pipeline.py \
    --infile assemblies.tsv -o unitig_output/ -t 48 \
    --skip-bcalm --min-present 2 --min-absent 2
```

Creates two subdirectories:

| Directory                 | Contents                                              |
| ------------------------- | ----------------------------------------------------- |
| `unitig_output/graph/`    | Coloured de Bruijn graph, `calls.rtab`, feature FASTA |
| `unitig_output/patterns/` | Filtered pattern matrix (ML-ready) + metadata         |

#### Full pipeline (with BCALM2)

Adds a per-sample BCALM2 step before unitig-caller.  Useful when you
need per-sample QC stats or fault isolation per isolate.

``` bash
python scripts/unitigs/pipeline.py \
    --indir assemblies/ -o unitig_output/ -t 48 \
    --min-present 2 --min-absent 2 --stats

# Or from a 2-column TSV mapping file
python scripts/unitigs/pipeline.py \
    --infile assemblies.tsv -o unitig_output/ -t 48 \
    --min-present 2 --min-absent 2 --stats --resume
```

`-t` is the total CPU budget.  Step 1 (BCALM2) automatically parallelises
across isolates — each job gets up to 4 threads, and the remaining CPUs
run concurrent jobs (e.g. `-t 48` → 12 jobs x 4 threads).  Steps 2-3
use the full thread count for `unitig-caller`.

This creates three subdirectories:

| Directory                 | Contents                                              |
| ------------------------- | ----------------------------------------------------- |
| `unitig_output/unitigs/`  | Per-sample unitig FASTAs from BCALM2 (subfolders)     |
| `unitig_output/graph/`    | Coloured de Bruijn graph, `calls.rtab`, feature FASTA |
| `unitig_output/patterns/` | Filtered pattern matrix (ML-ready) + metadata         |

Both modes produce the same ML-ready matrix at
`unitig_output/patterns/patterns.samples.tsv` (isolates x patterns, 0/1
values).

#### Step 1 — Unitig creation (`unitigs/`)

Each isolate gets its own subfolder:

```
unitig_output/unitigs/
├── SAMN1/
│   ├── SAMN1.unitigs.fa         # always created
│   ├── summary.tsv              # with --stats
│   └── histogram.tsv.gz         # with --histogram
├── SAMN2/
│   ├── SAMN2.unitigs.fa
│   ├── summary.tsv
│   └── histogram.tsv.gz
...
```

`summary.tsv` contains: unitig_count, base_count, kmer_count,
singletons, pct_single. Enable with `--stats` / disable with
`--no-stats`.

`histogram.tsv.gz` contains the unitig length distribution. Enable with
`--histogram` / disable with `--no-histogram`.

**Parallelism.** BCALM2 uses minimizer-based k-mer partitioning for
multi-threading — effective on large datasets but with diminishing
returns on small bacterial assemblies (~5 MB).  The pipeline
automatically splits `-t` into concurrent BCALM2 jobs (up to 4 threads
each).  When running `create.py` standalone
you have finer control:

``` bash
# HPC with 48 cores → 48 parallel single-threaded BCALM2 runs
python scripts/unitigs/create.py --infile assemblies.tsv -o unitigs/ -j 48

# Or fewer parallel jobs with 2 threads each (useful if I/O-bound)
python scripts/unitigs/create.py --infile assemblies.tsv -o unitigs/ -j 24 -t 2
```

`-j` / `--jobs` controls the number of isolates processed concurrently
and `-t` / `--threads-per-job` sets BCALM2's `nb-cores` per invocation.
The total CPU usage is at most `jobs × threads-per-job`.

#### Step 2 — Graph building + presence/absence calling (`graph/`)

By default the pipeline saves the Bifrost graph (`.gfa` + `.color.bfg`)
and extracts the unitig feature sequences into a FASTA:

```
unitig_output/graph/
├── calls.rtab            # P/A matrix (unitigs × training samples)
├── calls.unitigs.fa      # unitig sequences (= frozen feature set)
├── calls.gfa             # Bifrost graph (--save-graph, default: on)
└── calls.color.bfg       # per-sample colours
```

`calls.rtab` is the raw presence/absence matrix before any filtering.
`calls.unitigs.fa` preserves the exact feature set used in training —
this is the key file for scoring new data (see
[Validation on new data](#validation-on-new-data) below).

Use `--no-save-graph` in the pipeline if disk space is tight and you do
not need the graph files (the feature FASTA is always written).

#### Step 3 — Pattern filtering + collapsing (`patterns/`)

```
unitig_output/patterns/
├── patterns.rtab               # pattern matrix (patterns × samples, 0/1)
├── patterns.rtab.gz            # gzipped companion 
├── patterns.samples.tsv        # ML-ready matrix (isolates × patterns, 0/1)
├── patterns.samples.tsv.gz     # gzipped companion
├── patterns.pattern_map.tsv    # pattern_id → constituent unitig sequences
├── patterns.pattern_stats.tsv  # prevalence + number of unitigs per pattern
└── patterns.summary.txt        # human-readable processing summary
```

| File                             | Description                                                                                                                                                                |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `patterns.samples.tsv` (+ `.gz`) | ML-ready matrix: isolates × patterns, 0/1 values.  Sample-major layout loaded directly by `benchmark.data_loader.load_feature_matrix`.                            |
| `patterns.rtab` (+ `.gz`)        | The same matrix in reference (patterns × samples) layout — the raw pyseer/unitig-caller-style orientation before transposition.                                            |
| `patterns.pattern_map.tsv`       | Two columns: `pattern_id` and `unitig_id`.  Each pattern maps to one or more unitig sequences.  Use this to trace a significant pattern back to its biological components. |
| `patterns.pattern_stats.tsv`     | Three columns: `pattern_id`, `prevalence` (number of samples carrying it), `n_unitigs_in_pattern`.                                                                         |
| `patterns.summary.txt`           | Filter counts, collapse statistics, pattern size distribution.                                                                                                             |

#### Validation on new data

To score new isolates on the same feature space as the training set
(required for ML prediction), there are two `--query` modes.  Both take
`--unitigs` (the training feature FASTA) but differ in the input
population:

| Mode                                  | Input          | Columns in output | Use case                                                                   |
| ------------------------------------- | -------------- | ----------------- | -------------------------------------------------------------------------- |
| `--query --refs --unitigs`            | New assemblies | New samples       | Score new isolates on the training feature space (validation / deployment) |
| `--query --graph --colours --unitigs` | Existing graph | Training samples  | Re-query a different unitig set against the same training population       |

To score **new isolates**, create a plain text file listing one assembly
path per line (not a TSV, assemblies must be decompressed):

```
# new_refs.txt  (one decompressed assembly per line)
/path/to/new_sample_A.fa
/path/to/new_sample_B.fa
```

``` bash
# Score new samples against the training feature set
mkdir -p new_output
unitig-caller --query \
    --refs new_refs.txt \
    --unitigs unitig_output/graph/calls.unitigs.fa \
    --rtab --out new_output/new_calls \
    --kmer 31 --threads 8
```

To re-query a **different unitig set** against the training graph:

``` bash
# Query a custom unitig FASTA against the saved training graph
unitig-caller --query \
    --graph unitig_output/graph/calls.gfa \
    --colours unitig_output/graph/calls.color.bfg \
    --unitigs my_custom_unitigs.fa \
    --rtab --out requery_output/result \
    --threads 8
```

Both produce an `.rtab` with the same format — ready to run through
`patterns.py` with the same filters or feed directly into a trained
model.

**Important notes on unitig-caller CLI:**
- `--refs` expects a **plain text file** (one path per line), not a
  2-column TSV.  Assemblies must be decompressed (`.fa`, not `.fa.gz`).
- `--simple` mode (FM-index) only produces
  `.pyseer` format, not `.rtab`.

#### Running steps individually

``` bash
# Step 1: BCALM2 per assembly (k=31, abundance-min=1 for assemblies)
python scripts/unitigs/create.py --indir assemblies/ -o unitig_fastas/ -j 48 \
    --stats --histogram

# Step 2: Build graph + query presence/absence
python scripts/unitigs/graph.py --indir unitig_fastas/ -o graph_out/ -t 8 \
    --write-graph

# Step 3: Filter + collapse into patterns
python scripts/unitigs/patterns.py --input graph_out/calls.rtab -o patterns_out/ \
    --min-present 2 --min-absent 2
```

------------------------------------------------------------------------

### Lineage clustering

The benchmark's `lineage_aware` cross-validation needs a **population
structure label** per isolate so that folds split by lineage instead of
randomly (preventing optimistic leakage between near-clonal genomes).
These labels live under `clustering/` and are produced two ways:

- **PopPUNK** (external) — the default for most species; produces a
  `poppunk_clusters_clusters.csv` (`Taxon,Cluster`).
- **`scripts/clustering/fastlin_to_clusters.py`** — *M. tuberculosis* is
  not PopPUNK-compatible, so we use [fastlin](https://github.com/rderelle/fastlin)
  lineage calls as a proxy and convert them to the same CSV layout:

``` bash
python scripts/clustering/fastlin_to_clusters.py \
    --fastlin out_fastlin.txt \
    --out-dir clustering/Mycobacterium_tuberculosis
```

This emits `fastlin_clusters_clusters.csv` (same `Taxon,Cluster` schema as
PopPUNK, so the benchmark consumes either interchangeably) plus a
`fastlin_cluster_map.tsv` audit file. The resulting cluster column is what
`fold_generator.py` groups on for `cv.strategy: lineage_aware`.

------------------------------------------------------------------------

### ML benchmarking

`scripts/benchmark/` is the heart of the repo: a YAML-driven pipeline that
trains and evaluates AMR genotype→phenotype models across every
**representation × model × CV strategy** combination and logs one row per
fold to a single append-only `master_log.tsv`.

- **Representations:** `variants` (SNPs), `unitigs`, `gene_pa`, `gene_cn`
  (the Layer-1 matrices above).
- **Models:** scikit-learn (`random_forest`, `gradient_boosting`,
  `hist_gradient_boosting`, `logistic_regression`, `sgd_log_loss`, `mlp`,
  `svm`), `xgboost`/`lightgbm`, plus rule/database tools `kover`,
  `resfinder`, and `amrrules` — all behind one `BaseModel` interface.
- **CV strategies:** `random`, `lineage_aware` (uses the cluster labels
  above), and a `phylogeny_aware` stub.
- **Outputs:** per-run `predictions.csv`, `fold_indices.json`, and a
  `config_snapshot.yaml`, all under
  `<results>/<species>/<drug>/<rep>/<model>/<cv>/<run_id>/`.

``` bash
# Run one experiment directly (no scheduler)
python scripts/benchmark/run_experiment.py \
    --config benchmark_configs/<Species>/<Species>_<drug>.yaml \
    --results-dir results/
```

The full module-by-module reference and the pre-Snakemake (manual) launch
flow live in **[`scripts/benchmark/README.md`](scripts/benchmark/README.md)**.
Figures and SHAP have their own docs:
**[`visualisation/README.md`](scripts/benchmark/visualisation/README.md)** and
**[`explainability/README.md`](scripts/benchmark/explainability/README.md)**.

------------------------------------------------------------------------

### Snakemake workflow (orchestration)

`workflow/` is a thin [Snakemake](https://snakemake.readthedocs.io/) layer
that *calls* the scripts above with the same arguments collaborators
already use — it does not replace them. What it adds:

- a single `snakemake <target>` entry point per stage (`cohorts`,
  representations, `clustering`, `benchmark`, `figures`, `explain`),
- per-(species, drug) tracking, so each pair is its own job and is never
  re-run once finished,
- file-presence resume that honours existing cohorts/representations/results,
- named **presets** bundling "which reps × which models × where output goes",
- profile-driven submission for **SLURM** and **PBS** (and a local profile).

``` bash
# Dispatch one SLURM job per (species, drug) pair
snakemake benchmark --profile workflow/profiles/slurm

# Run a single pair
snakemake bm --profile workflow/profiles/slurm --config species=<sp> drug=<ab>
```

Because the underlying scripts are unchanged, the manual `sbatch ... <yaml>`
flow still works exactly as before. See
**[`workflow/README.md`](workflow/README.md)** for the full target reference
and the old→new command translation table.

------------------------------------------------------------------------

### Utilities

Small helpers under `scripts/utils/`:

| Script | Purpose |
| --- | --- |
| `threshold_sweep.py` | Preview how many features survive at different `--min-present` / `--min-absent` cut-offs across all `<species>/<representation>` matrices — reusing the existing `*_stats.tsv`/`summary.txt`, so it answers *"what do we lose at 5/5 or 10/10?"* **without** re-running any patterns pipeline. |
| `prepare_transfer_payload.sh` | Pack a transfer payload for cluster migration. `MODE=full` bundles data + caches + previous results + code; `MODE=code` packs only the repository (`workflow/` + `scripts/` + `master_file_v4.tsv.gz`) to upgrade an already-extracted payload without re-sending the data. |
