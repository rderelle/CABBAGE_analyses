# =============================================================================
# rules/explain.smk — opt-in SHAP explanations for finished benchmark runs
# =============================================================================
#
# Wraps `scripts/benchmark/explainability/explain.py`. The script supports
# three mutually-exclusive selection modes; the rule exposes all of them via
# `--config` knobs so you never need to edit a snakefile to target a specific
# run / fold / model.
#
# Selection modes (highest precedence first):
#
#   1) Single run directory (most specific)
#        explain_run=/abs/path/to/run_<timestamp>
#
#   2) Species/Drug/Model shortcut → picks the newest matching run
#        explain_species=Neisseria_gonorrhoeae
#        explain_drug=penicillin
#        explain_model=xgboost
#        explain_representation=variants            # default
#        explain_cv_strategy=random                 # default
#
#   3) Master-log batch (default)
#        explain_where='f1>=0.85 AND model in ("xgboost","lightgbm")'
#        explain_top_n=10
#        explain_sort_by=f1
#
# Plus per-invocation knobs:
#
#       explain_folds=0,1            # default: all available folds
#       explain_max_samples=200      # subsample size from X_test
#       explain_top_features=1000    # project to top-K features by mean |SHAP|
#       explain_full_test=true       # use every test-fold row (overrides max_samples)
#       explain_no_feature_cap=true  # keep all features (overrides top_features)
#       explain_allow_large_shap=true
#       explain_force=true           # re-explain even if explanations/ exists
#       explain_extra=['--time-budget','3600']      # raw extras
#
# Re-running with different config:
#
#   The rule writes a marker file under <results_dir>/.snakemake/explain.done.
#   If master_log.tsv has not changed since the marker was last touched,
#   Snakemake will skip the rule (because we use `rerun-triggers: [mtime]`).
#   To force a re-run with new knobs, either delete the marker:
#
#       rm <results_dir>/.snakemake/explain.done
#       snakemake explain ...
#
#   or use `--forceall explain`:
#
#       snakemake explain --forceall ...
#
# Examples:
#
#   # Default top-5 across all completed runs
#   snakemake explain --profile profiles/slurm
#
#   # All folds of one (species, drug, model)
#   snakemake explain --profile profiles/slurm \
#       --config explain_species=Neisseria_gonorrhoeae \
#                explain_drug=penicillin \
#                explain_model=xgboost
#
#   # One fold of one run
#   snakemake explain --profile profiles/slurm --forceall explain \
#       --config explain_run=/abs/.../run_2025-01-01_00-00-00 \
#                explain_folds=0
# -----------------------------------------------------------------------------


EXPLAIN_MARKER = RESULTS_DIR / ".snakemake" / "explain.done"


def _explain_args() -> list[str]:
    """Translate the `explain_*` config knobs into CLI arguments for
    `explain.py`. Returns a flat list of tokens."""
    args: list[str] = []

    # --- Mode 1: single run dir overrides everything else
    run = config.get("explain_run", "")
    if run:
        args += ["--run", str(run)]
    else:
        # Mode 2: species/drug/model shortcut. Each is independent; explain.py
        # only triggers shortcut mode if at least one of these is set.
        for key, flag in [
            ("explain_species",        "--species"),
            ("explain_drug",           "--drug"),
            ("explain_representation", "--representation"),
            ("explain_model",          "--model"),
            ("explain_cv_strategy",    "--cv-strategy"),
        ]:
            val = config.get(key, "")
            if val:
                args += [flag, str(val)]

        # Mode 3: master-log batch (default)
        if any(config.get(k) for k in ("explain_where", "explain_top_n")):
            args += ["--master-log", str(MASTER_LOG)]
            where = config.get("explain_where", "")
            if where:
                args += ["--where", where]
            top_n = config.get("explain_top_n", "")
            if top_n != "":
                args += ["--top-n", str(top_n)]
            sort_by = config.get("explain_sort_by", "")
            if sort_by:
                args += ["--sort-by", str(sort_by)]
        elif not any(
            config.get(k) for k in (
                "explain_species", "explain_drug", "explain_model"
            )
        ):
            # No selector at all → default to top-5 across master_log.
            args += ["--master-log", str(MASTER_LOG), "--top-n", "5"]

    # --- Fold / sampling knobs
    folds = config.get("explain_folds", "")
    if folds != "":
        args += ["--folds", str(folds)]
    if "explain_max_samples" in config:
        args += ["--max-samples", str(config["explain_max_samples"])]
    if "explain_top_features" in config:
        args += ["--top-features", str(config["explain_top_features"])]
    if config.get("explain_full_test", False):
        args += ["--full-test"]
    if config.get("explain_no_feature_cap", False):
        args += ["--no-feature-cap"]
    if config.get("explain_allow_large_shap", False):
        args += ["--allow-large-shap"]
    if config.get("explain_force", False):
        args += ["--force"]

    # Raw passthrough for anything we haven't named explicitly.
    extra = config.get("explain_extra", []) or []
    if isinstance(extra, str):
        extra = extra.split()
    args += [str(x) for x in extra]
    return args


rule explain:
    input:
        master_log = str(MASTER_LOG),
        sentinels  = _all_benchmark_targets,
        script     = ancient(SCRIPTS_DIR / "benchmark" / "explainability" / "explain.py"),
    output:
        marker = str(EXPLAIN_MARKER),
    log:
        str(WORKFLOW_DIR / "logs" / "explain.log"),
    conda:
        CONDA_ENVS["amr_benchmark"]
    threads: 4
    resources:
        mem_mb          = 64000,
        runtime         = 720,
        slurm_partition = default_resource("slurm_partition"),
        cpu_type        = default_resource("pbs_cpu_type"),
    params:
        results_dir = str(RESULTS_DIR),
        explain_args = _explain_args(),
    shell:
        r"""
        mkdir -p $(dirname {log}) $(dirname {output.marker})
        python {input.script} \
            --results {params.results_dir} \
            {params.explain_args} \
            > {log} 2>&1
        touch {output.marker}
        """
