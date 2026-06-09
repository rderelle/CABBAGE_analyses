# =============================================================================
# rules/representations.smk — build feature matrices per species
# =============================================================================
#
# One rule per representation kind. Each rule:
#
#   * declares the canonical end-product file as its sole `output:` — Snakemake
#     therefore treats a representation as "done" iff that file exists,
#   * declares the wrapping pipeline script as `ancient()` — routine edits to
#     `scripts/...` do not force a rebuild,
#   * pulls per-species resources from `species_resources.yaml`.
#
# Inputs that are externally produced (reference genomes, pangenome outputs)
# come from `config.species_inputs` via `species_input()`. If an entry is
# blank, the helper returns a synthetic non-existent path so that:
#   - existing outputs continue to satisfy the rule, and
#   - explicit rebuilds fail with a clear missing-input error.
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# SNPs:  scripts/snps/pipeline.py
#   in:  cohorts/<species>/assemblies_input.tsv  +  per-species reference FASTA
#   out: representations/<species>/variants/matrix/snp_matrix.raw.tsv.gz
#
# `-o {outdir}` is the `variants/` parent; pipeline.py writes the matrix into
# `variants/matrix/`. The `.raw` matrix (uncollapsed) is what the benchmark
# data_loader reads, so it is the canonical output here.
# -----------------------------------------------------------------------------
rule snps_rep:
    input:
        # `ancient()` so an existing matrix is honored on presence alone — a
        # newer cohorts/assemblies mtime must not trigger a multi-hour rebuild
        # (matches the gene_pa/gene_cn rules). Force with `--forcerun snps_rep`.
        assemblies = lambda wc: ancient(COHORTS_DIR / wc.species / "assemblies_input.tsv"),
        reference  = lambda wc: ancient(species_input(wc.species, "reference")),
        script     = ancient(SCRIPTS_DIR / "snps" / "pipeline.py"),
    output:
        matrix = REPRESENTATIONS_DIR / "{species}" / "variants" / "matrix" / "snp_matrix.raw.tsv.gz",
    log:
        str(WORKFLOW_DIR / "logs" / "snps_rep" / "{species}.log"),
    conda:
        CONDA_ENVS["snippy"]
    threads:
        lambda wc: species_resource(wc.species, "cpus")
    resources:
        mem_mb          = lambda wc: species_resource(wc.species, "mem_mb"),
        runtime         = lambda wc: species_resource(wc.species, "runtime"),
        slurm_partition = lambda wc: species_resource(wc.species, "slurm_partition"),
        cpu_type        = lambda wc: species_resource(wc.species, "pbs_cpu_type"),
    params:
        outdir = lambda wc, output: str(Path(output.matrix).parent.parent),
    shell:
        r"""
        mkdir -p {params.outdir} $(dirname {log})
        python {input.script} \
            --infile {input.assemblies} \
            --ref {input.reference} \
            -o {params.outdir} \
            -t {threads} \
            --resume \
            > {log} 2>&1
        """


# -----------------------------------------------------------------------------
# Unitigs:  scripts/unitigs/pipeline.py
#   in:  cohorts/<species>/assemblies_input.tsv
#   out: representations/<species>/unitigs/patterns/patterns.samples.tsv.gz
#
# `patterns.samples.tsv.gz` (the gzipped sample×pattern table) is what the
# benchmark data_loader reads — not the much larger uncompressed
# `patterns.rtab` — so it is the canonical output Snakemake tracks.
# -----------------------------------------------------------------------------
rule unitigs_rep:
    input:
        # `ancient()` so an existing patterns table is honored on presence
        # alone — a newer cohorts/assemblies mtime must not trigger a rebuild
        # of the (very large) unitig data. Force with `--forcerun unitigs_rep`.
        assemblies = lambda wc: ancient(COHORTS_DIR / wc.species / "assemblies_input.tsv"),
        script     = ancient(SCRIPTS_DIR / "unitigs" / "pipeline.py"),
    output:
        patterns = REPRESENTATIONS_DIR / "{species}" / "unitigs" / "patterns" / "patterns.samples.tsv.gz",
    log:
        str(WORKFLOW_DIR / "logs" / "unitigs_rep" / "{species}.log"),
    conda:
        CONDA_ENVS["bcalm"]
    threads:
        lambda wc: species_resource(wc.species, "cpus")
    resources:
        mem_mb          = lambda wc: species_resource(wc.species, "mem_mb"),
        runtime         = lambda wc: species_resource(wc.species, "runtime"),
        slurm_partition = lambda wc: species_resource(wc.species, "slurm_partition"),
        cpu_type        = lambda wc: species_resource(wc.species, "pbs_cpu_type"),
    params:
        outdir = lambda wc, output: str(Path(output.patterns).parent.parent),
    shell:
        r"""
        mkdir -p {params.outdir} $(dirname {log})
        python {input.script} \
            --infile {input.assemblies} \
            -o {params.outdir} \
            -t {threads} \
            --resume \
            > {log} 2>&1
        """


# -----------------------------------------------------------------------------
# Gene presence/absence:  scripts/genes/gene_pa.py
#   in:  gene_presence_absence.Rtab (from panaroo/panta, external)
#   out: representations/<species>/gene_pa/gene_pa_matrix.tsv.gz
# -----------------------------------------------------------------------------
rule gene_pa_rep:
    input:
        rtab   = lambda wc: ancient(species_input(wc.species, "pangenome_rtab")),
        script = ancient(SCRIPTS_DIR / "genes" / "gene_pa.py"),
    output:
        matrix = REPRESENTATIONS_DIR / "{species}" / "gene_pa" / "gene_pa_matrix.tsv.gz",
    log:
        str(WORKFLOW_DIR / "logs" / "gene_pa_rep" / "{species}.log"),
    conda:
        CONDA_ENVS["amr_benchmark"]
    threads: 4
    resources:
        mem_mb          = 32000,
        runtime         = 60,
        slurm_partition = default_resource("slurm_partition"),
        cpu_type        = default_resource("pbs_cpu_type"),
    params:
        outdir = lambda wc, output: str(Path(output.matrix).parent),
    shell:
        r"""
        mkdir -p {params.outdir} $(dirname {log})
        python {input.script} \
            --input {input.rtab} \
            -o {params.outdir} \
            --gzip-outputs \
            > {log} 2>&1
        """


# -----------------------------------------------------------------------------
# Gene copy-number:  scripts/genes/gene_cn.py
#   in:  clusters.json (PanTA) + gene_presence_absence.Rtab (for sample list)
#   out: representations/<species>/gene_cn/gene_cn_matrix.tsv.gz
# -----------------------------------------------------------------------------
rule gene_cn_rep:
    input:
        clusters = lambda wc: ancient(species_input(wc.species, "pangenome_clusters")),
        rtab     = lambda wc: ancient(species_input(wc.species, "pangenome_rtab")),
        script   = ancient(SCRIPTS_DIR / "genes" / "gene_cn.py"),
    output:
        matrix = REPRESENTATIONS_DIR / "{species}" / "gene_cn" / "gene_cn_matrix.tsv.gz",
    log:
        str(WORKFLOW_DIR / "logs" / "gene_cn_rep" / "{species}.log"),
    conda:
        CONDA_ENVS["amr_benchmark"]
    threads: 4
    resources:
        mem_mb          = 32000,
        runtime         = 60,
        slurm_partition = default_resource("slurm_partition"),
        cpu_type        = default_resource("pbs_cpu_type"),
    params:
        outdir = lambda wc, output: str(Path(output.matrix).parent),
    shell:
        r"""
        mkdir -p {params.outdir} $(dirname {log})
        python {input.script} \
            --clusters {input.clusters} \
            --rtab {input.rtab} \
            -o {params.outdir} \
            --gzip-outputs \
            > {log} 2>&1
        """


# -----------------------------------------------------------------------------
# Convenience target: build (or honor existing) every representation the
# active preset asks for, across every active species.
#
# Filtering is done by `preset_representations_for_species()` in common.smk:
# `representations.yaml` declares what each species has, the preset declares
# what we want (via `include_representations` / `exclude_reps_per_species`),
# and the intersection is what this target builds.
# -----------------------------------------------------------------------------
def _all_representation_targets():
    targets = []
    for sp in active_species():
        for rep in preset_representations_for_species(sp):
            targets.append(str(representation_output(sp, rep)))
    return targets


rule representations:
    input:
        _all_representation_targets()
