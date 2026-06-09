# =============================================================================
# common.smk — shared helpers for the CABBAGE Snakemake workflow
# =============================================================================
#
# Functions and constants defined here are visible to every rule file that is
# `include:`-ed after this one in the main Snakefile. Keep this module
# side-effect free — it must be safe to import even before any pipeline output
# exists on disk.
# -----------------------------------------------------------------------------

import csv
from pathlib import Path

import yaml


# -----------------------------------------------------------------------------
# Path roots
# -----------------------------------------------------------------------------
# `workflow.basedir` is the directory containing the Snakefile (i.e. workflow/).
# `REPO_ROOT` is one level up, where the existing scripts/, master_file_v*.tsv.gz,
# and conda env definitions live.
WORKFLOW_DIR = Path(workflow.basedir).resolve()
REPO_ROOT = WORKFLOW_DIR.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"

# DATA_ROOT is intentionally NOT `.resolve()`-d so that file targets typed on
# the command line match the rule outputs verbatim even when `data_root` is
# a symlink. Snakemake matches target paths by string; if we resolved here,
# users would have to wrap every sentinel path in `realpath -m`. Path
# expansion (`~`) and `..` collapse are handled by `expanduser`/`normpath`,
# but the symlink itself is preserved.
import os

_raw_data_root = os.path.normpath(os.path.expanduser(config["data_root"]))
DATA_ROOT = Path(_raw_data_root)
MASTER_FILE = REPO_ROOT / config["master_file"]

COHORTS_DIR = DATA_ROOT / "cohorts"
COHORTS_INDEX = COHORTS_DIR / "index.tsv"
REPRESENTATIONS_DIR = DATA_ROOT / "representations"
EXTERNALS_DIR = DATA_ROOT / "externals"
AMRRULES_CACHE_DIR = DATA_ROOT / "amrrules_cache"
RESFINDER_CACHE_DIR = DATA_ROOT / "resfinder_cache"

# Convenience: map of conda env names from config.yaml.
CONDA_ENVS = dict(config.get("conda_envs", {}))


# -----------------------------------------------------------------------------
# Preset loading
# -----------------------------------------------------------------------------
_PRESETS_PATH = WORKFLOW_DIR / "config" / "presets.yaml"
_RESOURCES_PATH = WORKFLOW_DIR / "config" / "species_resources.yaml"
_REPRS_PATH = WORKFLOW_DIR / "config" / "representations.yaml"

# Representation aliases (master_log calls SNPs "variants").
_REPRESENTATION_ALIASES = {"snps": "variants", "variants": "snps"}
_VALID_REPS = {"snps", "variants", "unitigs", "gene_pa", "gene_cn"}

# Family-flag → list of canonical sklearn-tier model names.
_CORE_GROUPS = {"rf": ["random_forest"], "none": []}
_LR_GROUPS = {
    "fast":    ["sgd_log_loss"],
    "classic": ["logistic_regression"],
    "both":    ["sgd_log_loss", "logistic_regression"],
    "none":    [],
}
_GB_GROUPS = {
    "fast":         ["lightgbm"],
    "fast+xgboost": ["lightgbm", "xgboost"],
    "hist":         ["hist_gradient_boosting"],
    "all":          ["lightgbm", "xgboost", "hist_gradient_boosting"],
    "none":         [],
}
_VALID_EXTERNALS = {"kover", "resfinder", "amrrules"}

_REQUIRED_PRESET_KEYS = {
    "core", "lr", "gb", "externals",
    "include_representations", "exclude_models", "exclude_reps_per_species",
    "amrrules_species", "n_folds", "seed",
    "configs_dir", "results_dir",
}


def _load_yaml(path: Path) -> dict:
    with open(path) as handle:
        return yaml.safe_load(handle) or {}


def load_preset(name: str | None = None) -> dict:
    """Return the active preset as a validated dict.

    `name` defaults to `config["preset"]`. The returned dict is a copy with
    `configs_dir` and `results_dir` resolved to absolute paths under DATA_ROOT,
    plus a `name` key for convenience.
    """
    name = name or config["preset"]
    raw = _load_yaml(_PRESETS_PATH)
    presets = raw.get("presets", {})
    if name not in presets:
        known = ", ".join(sorted(presets)) or "(none)"
        raise WorkflowError(
            f"Preset '{name}' not found in {_PRESETS_PATH}. Known: {known}"
        )

    preset = dict(presets[name])
    missing = _REQUIRED_PRESET_KEYS - preset.keys()
    if missing:
        raise WorkflowError(
            f"Preset '{name}' is missing required keys: {sorted(missing)}"
        )

    if preset["core"] not in _CORE_GROUPS:
        raise WorkflowError(
            f"Preset '{name}' has unknown core '{preset['core']}'. "
            f"Allowed: {sorted(_CORE_GROUPS)}"
        )
    if preset["lr"] not in _LR_GROUPS:
        raise WorkflowError(
            f"Preset '{name}' has unknown lr '{preset['lr']}'. "
            f"Allowed: {sorted(_LR_GROUPS)}"
        )
    if preset["gb"] not in _GB_GROUPS:
        raise WorkflowError(
            f"Preset '{name}' has unknown gb '{preset['gb']}'. "
            f"Allowed: {sorted(_GB_GROUPS)}"
        )
    bad_ext = set(preset["externals"]) - _VALID_EXTERNALS
    if bad_ext:
        raise WorkflowError(
            f"Preset '{name}' has unknown externals: {sorted(bad_ext)}. "
            f"Allowed: {sorted(_VALID_EXTERNALS)}"
        )
    inc_reps = preset.get("include_representations")
    if inc_reps is not None:
        bad_inc = set(inc_reps) - _VALID_REPS
        if bad_inc:
            raise WorkflowError(
                f"Preset '{name}' has unknown include_representations: "
                f"{sorted(bad_inc)}. Allowed: {sorted(_VALID_REPS)}"
            )

    preset["name"] = name

    # Allow one-shot overrides via --config configs_dir_override=...
    # / results_dir_override=... so that smoke runs don't need a new preset.
    # Relative paths are resolved against DATA_ROOT to match preset semantics.
    # We deliberately do NOT call `.resolve()` here — see the comment on
    # DATA_ROOT above. Symlinks in `data_root` are preserved verbatim.
    cdir = config.get("configs_dir_override", preset["configs_dir"])
    rdir = config.get("results_dir_override", preset["results_dir"])
    preset["configs_dir"] = DATA_ROOT / cdir
    preset["results_dir"] = DATA_ROOT / rdir
    preset["exclude_species"] = list(preset.get("exclude_species", []))
    return preset


# -----------------------------------------------------------------------------
# Preset → model / representation expansion
# -----------------------------------------------------------------------------
# `generate_configs.py` restricts amrrules emission to specific species
# (default: Neisseria_gonorrhoeae only). We mirror that here so sentinel
# verification doesn't insist on amrrules for species that never received it.
_AMRRULES_DEFAULT_SPECIES = {"Neisseria_gonorrhoeae"}


def _amrrules_species_set(preset: dict) -> set[str] | None:
    """Return the set of species amrrules will run on, or None for "all".

    `null` in YAML → script default (Neisseria_gonorrhoeae).
    `"ALL"` / `["ALL"]` → unrestricted.
    list → that exact set.
    """
    val = preset.get("amrrules_species")
    if val is None:
        return set(_AMRRULES_DEFAULT_SPECIES)
    if isinstance(val, str):
        return None if val.upper() == "ALL" else {val}
    if isinstance(val, list):
        if any(str(v).upper() == "ALL" for v in val):
            return None
        return set(val)
    raise WorkflowError(
        f"Bad amrrules_species value {val!r}; expected null, 'ALL', or a list."
    )


def preset_model_names(preset: dict | None = None) -> list[str]:
    """Canonical model names the preset will train, irrespective of species."""
    p = preset or PRESET
    models: list[str] = []
    models += _CORE_GROUPS[p["core"]]
    models += _LR_GROUPS[p["lr"]]
    models += _GB_GROUPS[p["gb"]]
    models += list(p["externals"])
    drop = set(p.get("exclude_models") or [])
    return [m for m in models if m not in drop]


def preset_models_for_species(
    species: str, preset: dict | None = None
) -> list[str]:
    """Like `preset_model_names`, but drops `amrrules` for species outside
    the preset's `amrrules_species` allowlist. This is what
    `claim_existing_results.py` and the `benchmark_one` rule verify against.
    """
    p = preset or PRESET
    models = preset_model_names(p)
    if "amrrules" in models:
        allowed = _amrrules_species_set(p)
        if allowed is not None and species not in allowed:
            models = [m for m in models if m != "amrrules"]
    return models


def generate_configs_args(preset: dict | None = None) -> list[str]:
    """Translate the active preset into the CLI argument list for
    `scripts/benchmark/slurm/generate_configs.py`. Returns a flat list of
    tokens suitable for shell concatenation.
    """
    p = preset or PRESET
    args: list[str] = [
        "--n-folds", str(p["n_folds"]),
        "--seed", str(p["seed"]),
        "--core", p["core"],
        "--lr", p["lr"],
        "--gb", p["gb"],
    ]
    if p["externals"]:
        args += ["--include-externals", *p["externals"]]
    if p.get("include_representations"):
        args += ["--include-representations", *p["include_representations"]]
    if p.get("exclude_models"):
        args += ["--exclude-models", *p["exclude_models"]]
    if p.get("exclude_reps_per_species"):
        pairs: list[str] = []
        for sp, reps in p["exclude_reps_per_species"].items():
            for rep in reps:
                pairs.append(f"{sp}:{rep}")
        if pairs:
            args += ["--exclude-reps-per-species", *pairs]
    amrr = p.get("amrrules_species")
    if amrr is not None:
        if isinstance(amrr, str):
            args += ["--amrrules-species", amrr]
        else:
            args += ["--amrrules-species", *amrr]
    # Kover container path: explicit config value, else the payload convention
    # (<data_root>/sif-images/kover.sif). Always passed so the generated YAMLs
    # never fall back to generate_configs.py's ~/sif-images/kover.sif default.
    kover_sif = config.get("kover_sif") or str(DATA_ROOT / "sif-images" / "kover.sif")
    args += ["--kover-sif", kover_sif]
    return args


def preset_representations_for_species(
    species: str, preset: dict | None = None
) -> list[str]:
    """Representation keys (filesystem names) the preset asks for `species`,
    after `include_representations` whitelist, `exclude_reps_per_species`,
    and the `variants <-> snps` alias collapse.
    """
    p = preset or PRESET
    manifest = (_load_yaml(_REPRS_PATH).get("species") or {}).get(species, [])
    # canonicalise manifest entries (file-system uses "snps")
    available = {"snps" if r == "variants" else r for r in manifest}

    if p.get("include_representations"):
        # canonicalise inclusions to filesystem names
        wanted = {
            "snps" if r == "variants" else r
            for r in p["include_representations"]
        }
        keep = available & wanted
    else:
        keep = set(available)

    drop_map = p.get("exclude_reps_per_species") or {}
    drop = {
        "snps" if r == "variants" else r
        for r in drop_map.get(species, [])
    }
    return sorted(keep - drop)


PRESET = load_preset()


# -----------------------------------------------------------------------------
# Species and resources
# -----------------------------------------------------------------------------
def active_species() -> list[str]:
    """Species the workflow should consider — `config.species` minus the
    preset's `exclude_species`."""
    excluded = set(PRESET["exclude_species"])
    return [s for s in config["species"] if s not in excluded]


def _species_resources_table() -> dict:
    raw = _load_yaml(_RESOURCES_PATH)
    return raw


def species_resource(species: str, key: str):
    """Look up a resource value for `species`, falling back to `default`.

    Valid keys: cpus, mem_mb, runtime, slurm_partition, pbs_cpu_type, pbs_queue.
    """
    table = _species_resources_table()
    per = (table.get("species") or {}).get(species, {})
    default = table.get("default", {})
    if key in per:
        return per[key]
    if key in default:
        return default[key]
    raise WorkflowError(
        f"No resource '{key}' for species '{species}' and no default set "
        f"in {_RESOURCES_PATH}"
    )


def default_resource(key: str):
    """Look up a value from the `default:` block of `species_resources.yaml`.

    Used by "light" rules (cohorts, generate_configs, gene_pa/cn matrices,
    fastlin clustering, figures, explain) where the cohort size doesn't push
    memory or runtime up the way it does for unitigs/snippy/benchmark_one.
    """
    table = _species_resources_table()
    default = table.get("default", {})
    if key in default:
        return default[key]
    raise WorkflowError(
        f"No default resource '{key}' in {_RESOURCES_PATH}"
    )


# -----------------------------------------------------------------------------
# Cohort index (lazy — only valid once the cohorts rule has produced it)
# -----------------------------------------------------------------------------
def load_cohort_index() -> list[dict]:
    """Read `cohorts/index.tsv` and return one dict per (species, antibiotic).

    Raises if the file does not exist yet. Use this from `input:` functions
    that already depend on the cohorts checkpoint.
    """
    if not COHORTS_INDEX.exists():
        raise WorkflowError(
            f"Cohort index not found at {COHORTS_INDEX}. "
            f"Run the `cohorts` rule first."
        )
    rows: list[dict] = []
    with open(COHORTS_INDEX) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            rows.append(row)
    return rows


def species_drug_pairs(species_filter: list[str] | None = None) -> list[tuple[str, str]]:
    """Return [(species_dir, drug_stem), ...] from the cohort index.

    The `index.tsv` `species` column holds the human-readable form with spaces
    (e.g. ``Escherichia coli``), while every directory on disk uses the
    underscore form (``Escherichia_coli``). The `cohort_file` column gives the
    canonical underscore path (``Escherichia_coli/amikacin.tsv``), so we parse
    it to keep wildcards consistent with the filesystem.

    If `species_filter` is given, only rows whose underscored species name is
    in the filter set are kept.
    """
    keep = set(species_filter) if species_filter is not None else None
    pairs: list[tuple[str, str]] = []
    for row in load_cohort_index():
        cohort_file = row.get("cohort_file")
        if not cohort_file:
            continue
        parts = cohort_file.split("/", 1)
        if len(parts) != 2 or not parts[1].endswith(".tsv"):
            continue
        species_dir = parts[0]
        drug_stem = parts[1][:-len(".tsv")]
        if keep is not None and species_dir not in keep:
            continue
        pairs.append((species_dir, drug_stem))
    return pairs


# -----------------------------------------------------------------------------
# Sentinel paths (Stage 5 will create these; helpers live here so rules and
# the back-fill script use the same naming convention).
# -----------------------------------------------------------------------------
def sentinel_dir() -> Path:
    """`.snakemake/sentinels/` under the preset's results directory.

    Storing sentinels under the active `results_dir` (not under workflow/)
    keeps presets isolated: clearing a preset's results clears its sentinels.
    """
    return PRESET["results_dir"] / ".snakemake" / "sentinels"


def benchmark_sentinel(species: str, drug: str) -> Path:
    """Per-(species, drug) sentinel marking a completed benchmark run."""
    return sentinel_dir() / species / f"{drug}.done"


# -----------------------------------------------------------------------------
# Representations
# -----------------------------------------------------------------------------
# Canonical "this rep is done" file per representation kind. If this exact path
# exists on disk Snakemake considers the rep up to date (assuming nothing
# upstream is newer; see rules/representations.smk for the `ancient()` rules).
# IMPORTANT: these must be the exact files that `generate_configs.py`
# resolves and `data_loader.py` reads at benchmark time — otherwise the
# rule's presence check and the benchmark's actual input diverge (which
# makes Snakemake try to rebuild a representation that is already on disk
# under a different name). The SNP pipeline writes the variant matrix under
# `variants/matrix/snp_matrix.raw.tsv.gz` and the unitig pipeline writes the
# sample-pattern table as `unitigs/patterns/patterns.samples.tsv.gz`; those
# are the files the benchmark consumes, so they are the canonical outputs.
_REP_OUTPUTS = {
    "snps":           "variants/matrix/snp_matrix.raw.tsv.gz",
    "unitigs":        "unitigs/patterns/patterns.samples.tsv.gz",
    "gene_pa":        "gene_pa/gene_pa_matrix.tsv.gz",
    "gene_cn":        "gene_cn/gene_cn_matrix.tsv.gz",
}


def representation_output(species: str, rep: str) -> Path:
    """Absolute path of the canonical output file for `rep` of `species`."""
    if rep not in _REP_OUTPUTS:
        raise WorkflowError(
            f"Unknown representation '{rep}'. Allowed: {sorted(_REP_OUTPUTS)}"
        )
    return REPRESENTATIONS_DIR / species / _REP_OUTPUTS[rep]


def species_input(species: str, key: str) -> Path:
    """Path to a per-species upstream input declared in `config.species_inputs`.

    Empty/unset values resolve to a synthetic non-existent path so that:

    * existing canonical outputs satisfy the rule (Snakemake skips), and
    * intentional rebuilds fail loudly with a missing-input error that points
      at exactly which config key needs to be set.
    """
    table = config.get("species_inputs", {}) or {}
    raw = (table.get(species, {}) or {}).get(key, "")
    if raw:
        return Path(raw).resolve()
    return WORKFLOW_DIR / "_missing_inputs" / species / f"{key}.NOT_CONFIGURED"


# -----------------------------------------------------------------------------
# Clustering (PopPUNK + fastlin) — paths
# -----------------------------------------------------------------------------
# PopPUNK is run externally; we just treat its output as a static input.
# fastlin is wrapped by a rule in clustering.smk (M. tuberculosis only).
CLUSTERING_DIR = DATA_ROOT / "clustering"
FASTLIN_OUT_TXT = DATA_ROOT / "fastlin_outputs" / "out_fastlin.txt"

_FASTLIN_SPECIES = {"Mycobacterium_tuberculosis"}


def poppunk_cluster_csv(species: str) -> Path:
    """`clustering/<species>/poppunk_clusters/poppunk_clusters_clusters.csv`."""
    return CLUSTERING_DIR / species / "poppunk_clusters" / "poppunk_clusters_clusters.csv"


def fastlin_cluster_csv(species: str) -> Path:
    """`clustering/<species>/fastlin_clusters/fastlin_clusters_clusters.csv`."""
    return CLUSTERING_DIR / species / "fastlin_clusters" / "fastlin_clusters_clusters.csv"


def cluster_csv(species: str) -> Path:
    """The cluster CSV `generate_configs.py` will pick for `species`:
    PopPUNK if available on disk, else fastlin. Mirrors the precedence in
    `scripts/benchmark/slurm/generate_configs.py`.
    """
    pp = poppunk_cluster_csv(species)
    if pp.exists():
        return pp
    return fastlin_cluster_csv(species)


def uses_fastlin(species: str) -> bool:
    """True if this species's cluster CSV should come from fastlin."""
    return species in _FASTLIN_SPECIES


# -----------------------------------------------------------------------------
# External-tool caches (resfinder, amrrules) — static inputs
# -----------------------------------------------------------------------------
def amrrules_cache_tsv(species: str) -> Path:
    """`amrrules_cache/<species>/amrrules_predictions.tsv`."""
    return AMRRULES_CACHE_DIR / species / "amrrules_predictions.tsv"


def resfinder_cache_tsv(species: str) -> Path:
    """`resfinder_cache/<species>/resfinder_predictions.tsv`."""
    return RESFINDER_CACHE_DIR / species / "resfinder_predictions.tsv"
