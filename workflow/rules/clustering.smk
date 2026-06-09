# =============================================================================
# rules/clustering.smk — lineage-aware cluster CSVs for nested CV
# =============================================================================
#
# Two cluster sources are used by `generate_configs.py`:
#
#   PopPUNK        — produced *outside* this workflow. We treat its output as
#                    a static external input (helper: `poppunk_cluster_csv()`).
#                    Updating it is your responsibility.
#
#   fastlin        — wrapped by the `fastlin_clusters` rule below. Currently
#                    only M. tuberculosis (clonal, PopPUNK-incompatible).
#                    Add a species to `_FASTLIN_SPECIES` in common.smk to
#                    extend.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# fastlin → PopPUNK-style clusters
#   in:  fastlin_outputs/out_fastlin.txt
#   out: clustering/<species>/fastlin_clusters/fastlin_clusters_clusters.csv
# -----------------------------------------------------------------------------
rule fastlin_clusters:
    input:
        fastlin = ancient(FASTLIN_OUT_TXT),
        script  = ancient(SCRIPTS_DIR / "clustering" / "fastlin_to_clusters.py"),
    output:
        clusters = CLUSTERING_DIR / "{species}" / "fastlin_clusters" / "fastlin_clusters_clusters.csv",
    log:
        str(WORKFLOW_DIR / "logs" / "fastlin_clusters" / "{species}.log"),
    conda:
        CONDA_ENVS["amr_benchmark"]
    threads: 1
    resources:
        mem_mb          = 4000,
        runtime         = 30,
        slurm_partition = default_resource("slurm_partition"),
        cpu_type        = default_resource("pbs_cpu_type"),
    params:
        outdir = lambda wc, output: str(Path(output.clusters).parent),
    shell:
        r"""
        mkdir -p {params.outdir} $(dirname {log})
        python {input.script} \
            --fastlin {input.fastlin} \
            --out-dir {params.outdir} \
            > {log} 2>&1
        """


# -----------------------------------------------------------------------------
# Convenience target: ensure a cluster CSV exists for every active species.
# PopPUNK CSVs are treated as already-on-disk; fastlin CSVs trigger the rule
# above if missing.
# -----------------------------------------------------------------------------
def _all_cluster_targets():
    targets = []
    for sp in active_species():
        if uses_fastlin(sp):
            targets.append(str(fastlin_cluster_csv(sp)))
        else:
            # PopPUNK is external; we don't try to build it. Listing it here
            # would force Snakemake to demand the file at DAG time, which is
            # exactly what we want — a clear error if it's missing.
            targets.append(str(poppunk_cluster_csv(sp)))
    return targets


rule clusters:
    input:
        _all_cluster_targets()
