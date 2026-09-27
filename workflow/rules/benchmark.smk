# =============================================================================
# rules/benchmark.smk — generate per-(species, drug) configs and run them
# =============================================================================
#
# Two rules:
#
#   `generate_configs`  fans out the active preset into one YAML per
#                       (species, drug) pair under <configs_dir>/<species>/.
#                       Triggered when the preset, cohort index, reps, or
#                       cluster CSVs change.
#
#   `benchmark_one`     runs `scripts/benchmark/run_experiment.py` for a
#                       single (species, drug) pair with `--resume`, then
#                       verifies completeness against `master_log.tsv` and
#                       writes a per-pair sentinel.
#
# Sentinels live under
#   <results_dir>/.snakemake/sentinels/<species>/<drug>.done
# and contain a small JSON payload (preset, expected/observed tuples, time).
# The same module is reused by `scripts/claim_existing_results.py` to
# back-fill sentinels for pairs that were complete before the workflow
# existed.
# -----------------------------------------------------------------------------


# Helpers that depend on the preset's representations/cluster targets being
# satisfied first. We import them by reference so the lambdas re-evaluate
# after the cohorts checkpoint fires.

def _gen_configs_inputs(wildcards):
    return {
        "index":    str(COHORTS_INDEX),
        "reps":     _all_representation_targets(),
        "clusters": _all_cluster_targets(),
        "script":   str(ancient(SCRIPTS_DIR / "benchmark" / "slurm" / "generate_configs.py")),
    }


CONFIGS_DIR = PRESET["configs_dir"]
RESULTS_DIR = PRESET["results_dir"]
CONFIGS_MARKER = CONFIGS_DIR / ".generated"
MASTER_LOG = RESULTS_DIR / "master_log.tsv"


# -----------------------------------------------------------------------------
# generate_configs (checkpoint)
# -----------------------------------------------------------------------------
# This is a checkpoint because the exact set of YAMLs produced depends on the
# cohort index (which combos pass the cohort filters) and the active preset
# (which reps/models are included). Declaring the rule's output as the whole
# directory lets downstream rules ask Snakemake for a specific yaml via
# `checkpoints.generate_configs.get()` — only after the checkpoint has run.
# -----------------------------------------------------------------------------
checkpoint generate_configs:
    input:
        unpack(_gen_configs_inputs),
    output:
        configs_dir = directory(str(CONFIGS_DIR)),
    log:
        str(WORKFLOW_DIR / "logs" / "generate_configs.log"),
    conda:
        CONDA_ENVS["amr_benchmark"]
    threads: 1
    resources:
        mem_mb          = 4000,
        runtime         = 15,
        slurm_partition = default_resource("slurm_partition"),
        cpu_type        = default_resource("pbs_cpu_type"),
    params:
        representations_dir = str(REPRESENTATIONS_DIR),
        clustering_dir    = str(CLUSTERING_DIR),
        resfinder_cache   = str(RESFINDER_CACHE_DIR),
        amrrules_cache    = str(AMRRULES_CACHE_DIR),
        extra             = generate_configs_args(),
    shell:
        r"""
        mkdir -p {output.configs_dir} $(dirname {log})
        python {input.script} \
            --index {input.index} \
            --representations-dir {params.representations_dir} \
            --clustering-dir {params.clustering_dir} \
            --resfinder-cache-root {params.resfinder_cache} \
            --amrrules-cache-root {params.amrrules_cache} \
            --out {output.configs_dir} \
            --layout by-species \
            {params.extra} \
            > {log} 2>&1
        """


# -----------------------------------------------------------------------------
# benchmark_one — runs the actual ML for one (species, drug) and writes its
# sentinel only after master_log.tsv has rows for every expected
# (representation, model) tuple.
# -----------------------------------------------------------------------------
def _benchmark_reps_inputs(wildcards):
    """Per-species representation matrices that must exist before training."""
    return [
        str(representation_output(wildcards.species, r))
        for r in preset_representations_for_species(wildcards.species)
    ]


def _configs_dir_dep(wildcards):
    """Gate `benchmark_one` on the `generate_configs` checkpoint and return the
    configs *directory* as a dependency.

    Why the directory and not the specific yaml? `generate_configs` declares
    its output as `directory(CONFIGS_DIR)`. When a file path *inside* that
    directory is used as a rule `input`, Snakemake collapses it back to the
    whole directory — so `run_experiment.py` was handed the configs directory
    (`IsADirectoryError`) instead of one yaml. We therefore depend on the
    directory here (which correctly fires the checkpoint when configs are
    missing) and pass the specific yaml to run_experiment via `params.yaml`
    (a plain string, immune to the directory collapse).
    """
    return str(checkpoints.generate_configs.get().output.configs_dir)


rule benchmark_one:
    input:
        configs        = _configs_dir_dep,
        cohort         = COHORTS_DIR / "{species}" / "{drug}.tsv",
        reps           = _benchmark_reps_inputs,
        cluster        = lambda wc: ancient(cluster_csv(wc.species)),
        run_experiment = ancient(SCRIPTS_DIR / "benchmark" / "run_experiment.py"),
        sentinels_py   = ancient(WORKFLOW_DIR / "scripts" / "sentinels.py"),
    output:
        sentinel = str(sentinel_dir() / "{species}" / "{drug}.done"),
    log:
        str(WORKFLOW_DIR / "logs" / "benchmark" / "{species}" / "{drug}.log"),
    conda:
        CONDA_ENVS["amr_benchmark"]
    threads:
        lambda wc: species_resource(wc.species, "cpus")
    resources:
        mem_mb          = lambda wc: species_resource(wc.species, "mem_mb"),
        runtime         = lambda wc: species_resource(wc.species, "runtime"),
        slurm_partition = lambda wc: species_resource(wc.species, "slurm_partition"),
        cpu_type        = lambda wc: species_resource(wc.species, "pbs_cpu_type"),
    params:
        results_dir = str(RESULTS_DIR),
        master_log  = str(MASTER_LOG),
        preset_name = PRESET["name"],
        yaml        = lambda wc: str(CONFIGS_DIR / wc.species / f"{wc.species}_{wc.drug}.yaml"),
        reps_str    = lambda wc: " ".join(preset_representations_for_species(wc.species)),
        models_str  = lambda wc: " ".join(preset_models_for_species(wc.species)),
    shell:
        r"""
        mkdir -p {params.results_dir} $(dirname {log}) $(dirname {output.sentinel})

        # Session header — makes re-runs visually distinct in the log file
        # (we append, so multiple invocations accumulate). Search for "===
        # SESSION START" to jump to the latest run.
        printf '\n=== SESSION START %s | preset=%s | host=%s | jobid=%s ===\n' \
            "$(date -Iseconds)" "{params.preset_name}" "$(hostname -s)" \
            "${{SLURM_JOB_ID:-${{PBS_JOBID:-local}}}}" >> {log}

        # Dense float32 pre-cast budget for runner.py (code default is 200 GiB).
        # Raised so the large unitig training folds for MTB (~546 GiB) and
        # Salmonella (~463 GiB) attempt the DENSE path, which sidesteps the
        # int32-CSR non-zero limit (2**31) that blocks the sparse fallback.
        # Deliberately kept BELOW E. coli's ~730-820 GiB folds so those still
        # skip cleanly instead of OOM-killing the job on the ~920 GiB nodes.
        # Only raise toward 900 GiB if running on >1 TB fat-memory nodes.
        export AMR_BENCHMARK_MAX_PRECAST_BYTES=$((640 * 1024 * 1024 * 1024))

        python {input.run_experiment} \
            --config {params.yaml} \
            --results-dir {params.results_dir} \
            --resume \
            --log-level INFO \
            >> {log} 2>&1
        python {input.sentinels_py} \
            --config {params.yaml} \
            --results-dir {params.results_dir} \
            --sentinel {output.sentinel} \
            --preset-name {params.preset_name} \
            --species {wildcards.species} \
            --drug {wildcards.drug} \
            >> {log} 2>&1
        printf '=== SESSION END   %s ===\n' "$(date -Iseconds)" >> {log}
        """


# -----------------------------------------------------------------------------
# benchmark — fan out one sentinel per (species, drug) in the cohort index.
# -----------------------------------------------------------------------------
def _all_benchmark_targets(wildcards=None):
    checkpoints.cohorts.get()    # gate on the cohorts checkpoint
    return [
        str(benchmark_sentinel(sp, drug))
        for sp, drug in species_drug_pairs(active_species())
    ]


rule benchmark:
    input:
        _all_benchmark_targets,


# -----------------------------------------------------------------------------
# bm — convenience alias for "run one (species, drug) pair".
#
#   snakemake bm --profile profiles/slurm \
#       --config species=Neisseria_gonorrhoeae drug=azithromycin
#
# This is just sugar around targeting the sentinel path directly: it
# computes the right path from the active preset's results_dir and gates
# on the right `benchmark_one` instantiation. Use it when you don't want
# to type (or get wrong) the full sentinel path.
# -----------------------------------------------------------------------------
def _bm_target(wildcards=None):
    sp = config.get("species")
    drug = config.get("drug")
    if not sp or not drug:
        raise WorkflowError(
            "rule `bm` needs both --config species=... and --config drug=... "
            "(e.g. --config species=Neisseria_gonorrhoeae drug=azithromycin)."
        )
    return str(benchmark_sentinel(sp, drug))


rule bm:
    input:
        _bm_target,
