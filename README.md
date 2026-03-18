Official (but private) repo for the AMR genotype/phenotype heritability and ML benchmarking.

------------------------------------------------------------------------
### data
Everything is stored in `/rds/general/project/cabbagedata/live/`.<br/>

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
  consumable by `snps.py --infile`, `gene_matrix.py --infile`, and
  `unitigs/pipeline.py --infile`.  Only written when `--assemblies-root`
  is provided.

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
    --assemblies-root /rds/general/project/cabbagedata/live/ATB_assemblies
```

| Flag | Description |
|------|-------------|
| `--master` | Master phenotype TSV or TSV.GZ (required). |
| `-o / --outdir` | Output directory (required). |
| `--binary / --no-binary` | Keep only R vs S (default: on). |
| `--patric-min N` | Keep combos with >= N R+S rows in PATRIC. |
| `--include-cabbage-enriched` | Also include combos below PATRIC threshold but with >= `--cabbage-enriched-min` total entries. |
| `--cabbage-enriched-min N` | Minimum total R+S for CABBAGE-enriched tier (default: 500). |
| `--min-samples N` | Drop cohorts with fewer than N total entries. |
| `--min-per-class N` | Require >= 2 classes each with >= N entries. |
| `--species` | Restrict to one species. |
| `--antibiotic` | Restrict to one antibiotic. |
| `--assemblies-root` | Resolve assembly paths and write `assemblies_input.tsv`. |

------------------------------------------------------------------------

### SNP calling + SNP presence/absence matrix

Requirement: snippy (bioconda install).<br/>

The SNP calling and matrix construction are performed using the script
`snps.py` via its subcommands `call` and `matrix`.

##### Option A --- input as a directory (`--indir`)

When `--indir` is used, assembly filenames (minus extensions) become
sample names in the final matrix.

``` bash
# Step 1: SNP calling
./snps.py call --indir assemblies/ -r ref.fa -o out_snippy -t 8

# Resume SNP calling (if job stopped)
./snps.py call --indir assemblies/ -r ref.fa -o out_snippy -t 8 --resume

# Step 2: Build matrix
./snps.py matrix --indir out_snippy/ -o final_matrix.tsv
```

##### Option B --- input as a 2-column TSV mapping file (`--infile`)

If `--infile` is used, the TSV file must have **no header** and
contain: - column 1: sample/isolate name - column 2: path to the input
file

For `call`, column 2 must point to an **assembly** file:

biosample1`<TAB>`/path/to/assembly1.fas.gz\
biosample2`<TAB>`/path/to/assembly2.fas.gz\
biosample3`<TAB>`/path/to/assembly3.fas.gz

``` bash
# Step 1: SNP calling (from mapping file)
./snps.py call --infile assemblies.tsv -r ref.fa -o out_snippy -t 8

# Step 2: Build matrix (from mapping file)
# Here column 2 must point to the per-isolate filtered SNP TSV files.
./snps.py matrix --infile filtered_snps.tsv -o final_matrix.tsv
```

Example `filtered_snps.tsv` (no header), produced after running `call`:

biosample1`<TAB>`out_snippy/biosample1.snps.filtered.tsv\
biosample2`<TAB>`out_snippy/biosample2.snps.filtered.tsv\
biosample3`<TAB>`out_snippy/biosample3.snps.filtered.tsv

------------------------------------------------------------------------

### Gene presence/absence matrix

Requirement: none.

``` bash
# From a directory of gzipped proteomes (default: UniRef90 classification)
./gene_matrix.py --indir proteomes_gz/ -o gene_presence_absence.tsv

# From a directory using UniRef50 instead of UniRef90
./gene_matrix.py --indir proteomes_gz/ --uniref 50 -o gene_presence_absence.tsv

# From a 2-column mapping file (isolate<TAB>path_to_gzipped_fasta)
./gene_matrix.py --infile isolates_and_paths.tsv -o gene_presence_absence.tsv
```

Same logic for sample names with `--indir` and `--infile` as in
`snps.py`.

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

Same `--indir` / `--infile` input logic as `snps.py` and `gene_matrix.py`.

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

| Directory                | Contents                                              |
|--------------------------|-------------------------------------------------------|
| `unitig_output/graph/`   | Coloured de Bruijn graph, `calls.rtab`, feature FASTA |
| `unitig_output/patterns/`| Filtered pattern matrix (ML-ready) + metadata         |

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

| Directory                | Contents                                              |
|--------------------------|-------------------------------------------------------|
| `unitig_output/unitigs/` | Per-sample unitig FASTAs from BCALM2 (subfolders)     |
| `unitig_output/graph/`   | Coloured de Bruijn graph, `calls.rtab`, feature FASTA |
| `unitig_output/patterns/`| Filtered pattern matrix (ML-ready) + metadata         |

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
├── patterns.samples.tsv        # ML-ready matrix (isolates × patterns, 0/1)
├── patterns.pattern_map.tsv    # pattern_id → constituent unitig sequences
├── patterns.pattern_stats.tsv  # prevalence + number of unitigs per pattern
└── patterns.summary.txt        # human-readable processing summary
```

| File | Description |
|------|-------------|
| `patterns.samples.tsv` | The matrix you feed to ML.  Rows = isolates, columns = pattern IDs, values = 0/1. |
| `patterns.rtab` | Same data transposed (patterns as rows).  Useful for tools that expect the rtab convention. |
| `patterns.pattern_map.tsv` | Two columns: `pattern_id` and `unitig_id`.  Each pattern maps to one or more unitig sequences.  Use this to trace a significant pattern back to its biological components. |
| `patterns.pattern_stats.tsv` | Three columns: `pattern_id`, `prevalence` (number of samples carrying it), `n_unitigs_in_pattern`. |
| `patterns.summary.txt` | Filter counts, collapse statistics, pattern size distribution. |

#### Validation on new data

To score new isolates on the same feature space as the training set
(required for ML prediction), there are two `--query` modes.  Both take
`--unitigs` (the training feature FASTA) but differ in the input
population:

| Mode | Input | Columns in output | Use case |
|------|-------|-------------------|----------|
| `--query --refs --unitigs` | New assemblies | New samples | Score new isolates on the training feature space (validation / deployment) |
| `--query --graph --colours --unitigs` | Existing graph | Training samples | Re-query a different unitig set against the same training population |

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
