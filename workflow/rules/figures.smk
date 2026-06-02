# =============================================================================
# rules/figures.smk — turn benchmark master_log into the v3 figure tree
# =============================================================================
#
# Wraps `scripts/benchmark/visualisation/build_v3_figures.py`, which is the
# single entry point for the full plotting pipeline. Outputs land under
#   <results_dir>/figures/v3/
# with the same subtree the existing script produces (by_species/,
# by_antibiotic/, ast_strat/, data/).
#
# The rule's *output* is the master_log copy the script always drops into
# `<out-root>/data/`. Touching it is the cheapest way to mark "figures
# rebuilt" without enumerating every PNG/SVG below.
#
# Two modes:
#
#   default                 figures depend on EVERY (species, drug) sentinel
#                           for the active preset, so they only rebuild once
#                           the benchmark is fully complete. This is the
#                           strict "publication-ready" semantics used by the
#                           `all` target.
#
#   --config figures_partial=true
#                           drop the sentinel dependency. figures will render
#                           whatever rows are currently in master_log.tsv,
#                           without scheduling missing benchmark jobs.
#                           Useful for a mid-campaign snapshot.
# -----------------------------------------------------------------------------


FIGURES_ROOT = RESULTS_DIR / "figures" / "v3"


def _figures_sentinels(wildcards):
    """Return the sentinel list `figures` should wait for.

    When `--config figures_partial=true`, return an empty list so figures
    only depend on master_log.tsv and never trigger benchmark fan-out.
    """
    if config.get("figures_partial", False):
        return []
    return _all_benchmark_targets(wildcards)


rule figures:
    input:
        master_log = str(MASTER_LOG),
        sentinels  = _figures_sentinels,
        script     = ancient(SCRIPTS_DIR / "benchmark" / "visualisation" / "build_v3_figures.py"),
        master_file = ancient(MASTER_FILE),
    output:
        marker = str(FIGURES_ROOT / "data" / "master_log.tsv"),
    log:
        str(WORKFLOW_DIR / "logs" / "figures.log"),
    conda:
        CONDA_ENVS["amr_benchmark"]
    threads: 4
    resources:
        mem_mb          = 16000,
        runtime         = 60,
        slurm_partition = default_resource("slurm_partition"),
        cpu_type        = default_resource("pbs_cpu_type"),
    params:
        out_root        = str(FIGURES_ROOT),
        predictions_dir = str(RESULTS_DIR),
        metrics         = " ".join(config.get("figures", {}).get("metrics", ["f1_macro", "f1"])),
    shell:
        r"""
        mkdir -p {params.out_root} $(dirname {log})
        python {input.script} \
            --master-log {input.master_log} \
            --predictions-dir {params.predictions_dir} \
            --out-root {params.out_root} \
            --master-file {input.master_file} \
            --metrics {params.metrics} \
            > {log} 2>&1
        """
