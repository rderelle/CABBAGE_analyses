# =============================================================================
# rules/cohorts.smk — stratify master phenotype TSV into (species, drug) cohorts
# =============================================================================
#
# Wraps `scripts/cohorts.py`. Re-cohorting is not free (touches every row in
# the master file and rewrites ~150 per-cohort TSVs), and downstream
# representations are tied to a particular cohort numbering, so we treat the
# master file as `ancient`: a fresh mtime alone is not enough to trigger a
# rerun. To intentionally rebuild cohorts, either delete `cohorts/index.tsv`
# or run `snakemake cohorts --forcerun cohorts`.
#
# This is a Snakemake `checkpoint`: the set of (species, drug) pairs is only
# known after it runs, so the DAG must be re-evaluated by downstream rules.
# -----------------------------------------------------------------------------


checkpoint cohorts:
    input:
        # Both inputs are `ancient`: re-cohorting is destructive (changes
        # cohort numbering for every downstream representation), so we never
        # want it to fire from a routine master-file or script mtime change.
        # Force a rerun explicitly with `snakemake cohorts --forcerun cohorts`.
        master = ancient(MASTER_FILE),
        script = ancient(SCRIPTS_DIR / "cohorts.py"),
    output:
        index = COHORTS_INDEX,
    params:
        outdir = str(COHORTS_DIR),
        flags  = config["cohorts"]["flags"],
    log:
        str(WORKFLOW_DIR / "logs" / "cohorts.log"),
    conda:
        CONDA_ENVS["amr_benchmark"]
    threads: 4
    resources:
        mem_mb          = 16000,                              # ~5 M phenotype rows into pandas
        runtime         = 120,                                # minutes; observed ~5-15 min
        slurm_partition = default_resource("slurm_partition"),
        cpu_type        = default_resource("pbs_cpu_type"),
    shell:
        r"""
        mkdir -p {params.outdir} $(dirname {log})
        python {input.script} \
            --master {input.master} \
            -o {params.outdir} \
            {params.flags} \
            > {log} 2>&1
        """


# -----------------------------------------------------------------------------
# Convenience target: build cohorts and stop. Useful before any representation
# or benchmark rule has been wired up.
# -----------------------------------------------------------------------------
rule cohorts_only:
    input:
        COHORTS_INDEX,
