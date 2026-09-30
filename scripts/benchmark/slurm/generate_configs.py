#!/usr/bin/env python3
"""
Generate experiment YAML configs for all species-drug-representation
combinations from the cohorts/index.tsv file.

Looks for the variant presence/absence matrix under
``{species}/variants/snp_matrix.raw.tsv.gz`` first, then falls back to the
legacy ``{species}/snps/`` layout.  The YAML ``name`` is ``variants`` or
``snps`` accordingly so logs and plots match the folder you use.

Basic usage::

    python generate_configs.py \
        --index cohorts/index.tsv \
        --representations-dir representations/ \
        --clustering-dir clustering/ \
        --out configs/

This produces one YAML per (species, antibiotic) combination, including
all available representations for that species.

Model selection knobs
---------------------
The script ships four independent levers that compose into the final
``models:`` list of each YAML:

* ``--core {rf,none}``   default ``rf`` — random_forest is always in
  unless you explicitly drop it.
* ``--lr {none,fast,classic,both}``   default ``fast`` — adds
  ``sgd_log_loss`` (``fast``), ``logistic_regression`` (``classic``),
  both, or neither.
* ``--gb {none,fast,fast+xgboost,hist,all}``   default ``fast`` — adds
  ``lightgbm`` only (``fast``, the new default), ``lightgbm``+``xgboost``
  (``fast+xgboost``, the legacy "fast" pairing), ``hist_gradient_boosting``
  (``hist``), all three, or none.  XGBoost was dropped from the default
  in 2026 because it tracked LightGBM's accuracy within model variance
  while costing substantially more peak RAM; opt in with
  ``--gb fast+xgboost`` or ``--gb all`` if you specifically want it.
* ``--exclude-models NAME [NAME ...]``   final escape hatch that drops
  any model by name regardless of how it got included.

Representation filtering
------------------------
By default every representation we can resolve on disk for a species
(variants/snps, unitigs, gene_pa, gene_cn) is added to its YAMLs.  Three
orthogonal knobs let you trim that set without touching the underlying
representation files:

* ``--include-representations REP [REP ...]``   whitelist applied first.
  If set, only these representations are considered.  ``variants`` and
  ``snps`` are treated as synonyms (same data, different folder name);
  whichever the species actually has on disk is kept.
* ``--exclude-representations REP [REP ...]``   global drop list applied
  to every species after the include filter.
* ``--exclude-reps-per-species SPECIES:REP [SPECIES:REP ...]``   per-
  species drop list using the directory name (e.g.
  ``Mycobacterium_tuberculosis:unitigs``).  Repeat the species token to
  drop multiple representations from the same species.

Typical workflows::

    # Skip unitigs for the big-cohort species this round; come back
    # later on a high-memory node:
    python generate_configs.py ... --exclude-reps-per-species \\
        Mycobacterium_tuberculosis:unitigs \\
        Escherichia_coli:unitigs \\
        Salmonella_enterica:unitigs

    # Future unitig-only pass on high-mem partition:
    python generate_configs.py ... --out configs/unitigs_only \\
        --include-representations unitigs

A species whose representations are all filtered out is skipped with a
one-line stderr notice (no YAML emitted).  The rebuild script walks the
on-disk results tree, so splitting one species into two passes (no-unitigs
+ unitigs-only later) reassembles cleanly into a single master log.

Resume-friendly "extras" workflow
---------------------------------
The two-step pattern for adding extra models without recomputing the
ones already done:

1. Generate + run the fast stack first::

       python generate_configs.py ... --out configs/fast
       # submits → results in /path/to/results

2. Later, generate a *separate* configs dir with only the slow extras
   and submit it with ``--resume`` against the same results dir::

       python generate_configs.py ... \\
           --out configs/extras \\
           --core none --lr classic --gb hist
       # YAMLs contain only logistic_regression + hist_gradient_boosting

   Pointing the slurm script at the extras YAML with
   ``--resume --results-dir /path/to/results`` will only execute the
   missing (model x rep x cv) combos and slot them in alongside the
   fast stack's outputs.

Output layout
-------------
``--layout by-species`` (default) writes ``out/<Species>/<species>_<drug>.yaml``
so the slurm launcher can submit a focused batch per species.  Use
``--layout flat`` to keep the legacy single-directory layout if you have
older scripts that depend on it.

Externals and their cache flags
-------------------------------
``--include-externals`` toggles non-sklearn models into the YAML.  Each
external also needs at least one path baked into its ``params`` block so
the wrapper can find its inputs:

* ``kover``       reads ``params.sif_path`` (singularity image).  Override
                  via ``--kover-sif PATH`` (default ``~/sif-images/kover.sif``).
* ``resfinder``   reads ``params.cache_dir`` (per-species pre-run TSV).
                  Override the root via ``--resfinder-cache-root DIR`` —
                  the species sub-dir is appended automatically.
* ``amrrules``    reads ``params.cache_dir`` (per-species predictions
                  TSV).  Override via ``--amrrules-cache-root DIR``.

When generating configs on a different host (e.g. after extracting the
transfer payload), pass each of the three flags so the YAMLs point at
the bundled caches instead of the source-cluster absolutes.

Some externals are only mature for a subset of species (currently just
AMRrules, which is N. gonorrhoeae-only).  Those externals are still
listed via ``--include-externals`` but are silently skipped for species
they don't support.  Override the AMRrules allowlist via
``--amrrules-species Species_one Species_two`` (or pass ``ALL`` to lift
the restriction entirely).

Backward compatibility
----------------------
The old ``--include-fast-lr`` / ``--include-fast-gb`` flags still work
but are deprecated.  They map onto ``--lr both`` and ``--gb all``
respectively (i.e. the historical "everything" behaviour) and emit a
one-line notice on stderr.  Mixing old and new flags is allowed; new
flags take precedence.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Dict, List, Optional

import yaml


# ---------------------------------------------------------------------------
# Per-species random seed overrides.  Edit values to lock a different
# seed per species without rewriting the rest of the YAML.  Anything
# not listed falls back to the global ``--seed`` CLI argument so old
# runs stay reproducible.  Keys must match the species directory names
# under ``representations/`` exactly.
# ---------------------------------------------------------------------------
SPECIES_SEEDS: dict[str, int] = {
    "Escherichia_coli":            87,
    "Klebsiella_pneumoniae":       1001,
    "Mycobacterium_tuberculosis":  33,
    "Neisseria_gonorrhoeae":       300,
    "Salmonella_enterica":         112,
    "Staphylococcus_aureus":       278,
    "Streptococcus_pneumoniae":    78,
}

# ---------------------------------------------------------------------------
# Model groups.  Kept granular so the CLI flags can compose them.
# ---------------------------------------------------------------------------

RF_MODELS = [
    {"name": "random_forest", "type": "sklearn",
     "params": {"n_estimators": 500, "max_features": "sqrt", "n_jobs": -1}},
]

# Classic LogisticRegression (sklearn liblinear/saga). Mathematically
# identical to sgd_log_loss in the limit, but slow on wide sparse data.
LR_CLASSIC_MODELS = [
    {"name": "logistic_regression", "type": "sklearn",
     "params": {"C": 1.0, "max_iter": 1000, "solver": "saga"}},
]

# SGD-optimised logistic regression: same objective as LogisticRegression,
# but scales much better to wide sparse matrices (e.g. unitigs).
LR_FAST_MODELS = [
    {"name": "sgd_log_loss", "type": "sklearn",
     "params": {
         "loss": "log_loss",
         "penalty": "l2",
         "alpha": 1e-4,
         "max_iter": 50,
         "tol": 1e-3,
         "early_stopping": True,
         "n_iter_no_change": 5,
         "average": True,
     }},
]

# Sparse-native, multi-threaded GB libraries.  Generally the best bet on
# wide AMR matrices: 5-10x faster than HistGradientBoostingClassifier
# because they handle scipy CSR without densifying.
#
# We keep XGBoost and LightGBM as separate building blocks so the default
# (LightGBM only) is small and reliable, while opt-in groups still expose
# XGBoost for anyone who wants to compare.  XGBoost was removed from the
# default after empirically tracking essentially identical accuracy to
# LightGBM on AMR benchmarks while costing substantially more peak RAM —
# LightGBM's Exclusive Feature Bundling packs binary unitig columns much
# more aggressively, which kept it inside the cgroup limits where
# XGBoost OOM-killed on the same data.

GB_LIGHTGBM_MODELS = [
    {"name": "lightgbm", "type": "sklearn",
     "params": {
         "n_estimators": 300,
         "learning_rate": 0.1,
         "num_leaves": 63,
         "n_jobs": -1,
         "verbose": -1,
     }},
]

GB_XGBOOST_MODELS = [
    {"name": "xgboost", "type": "sklearn",
     "params": {
         "n_estimators": 300,
         "max_depth": 6,
         "learning_rate": 0.1,
         "n_jobs": -1,
         "tree_method": "hist",
         "eval_metric": "logloss",
     }},
]

# Backward-compat alias: legacy code may import ``GB_FAST_MODELS``.  Now
# points to the LightGBM-only group to match the new default.
GB_FAST_MODELS = GB_LIGHTGBM_MODELS

# sklearn HistGradientBoostingClassifier.  Densifies the input internally
# (no native sparse support in sklearn 1.7), which makes it slower than
# lightgbm/xgboost and OOM-prone on very wide matrices.  Kept available
# as an opt-in via ``--gb hist`` / ``--gb all``.
GB_HIST_MODELS = [
    {"name": "hist_gradient_boosting", "type": "sklearn",
     "params": {
         "max_iter": 200,
         "learning_rate": 0.1,
         "early_stopping": True,
     }},
]

LR_GROUPS = {
    "none": [],
    "fast": LR_FAST_MODELS,
    "classic": LR_CLASSIC_MODELS,
    "both": LR_FAST_MODELS + LR_CLASSIC_MODELS,
}

GB_GROUPS = {
    "none": [],
    # Default: LightGBM only.  See GB_LIGHTGBM_MODELS comment for why
    # XGBoost was dropped from the default in 2026.
    "fast": GB_LIGHTGBM_MODELS,
    # Opt-in revival: LightGBM + XGBoost together (the historical "fast"
    # behaviour).  Use when you specifically want the cross-engine
    # comparison and have memory headroom.
    "fast+xgboost": GB_LIGHTGBM_MODELS + GB_XGBOOST_MODELS,
    "hist": GB_HIST_MODELS,
    # Everything we know about, in load order.
    "all": GB_LIGHTGBM_MODELS + GB_XGBOOST_MODELS + GB_HIST_MODELS,
}

CORE_GROUPS = {
    "rf": RF_MODELS,
    "none": [],
}

# Flat union of every model name we know about — used to validate
# ``--exclude-models`` entries so typos surface as warnings.
KNOWN_MODEL_NAMES = {
    m["name"]
    for group in (RF_MODELS, LR_CLASSIC_MODELS, LR_FAST_MODELS,
                  GB_LIGHTGBM_MODELS, GB_XGBOOST_MODELS, GB_HIST_MODELS)
    for m in group
}

# All representation names that ``generate()`` can emit.  Used to validate
# CLI filter inputs so typos surface as warnings instead of silently
# matching nothing.
KNOWN_REPRESENTATIONS = {"variants", "snps", "unitigs", "gene_pa", "gene_cn"}

# Synonym groups for representation filters.  Within the same YAML we only
# ever emit one of "variants" / "snps" (whichever folder layout the species
# happens to use), so users shouldn't have to remember which one was picked
# at generation time.  Filter inputs naming either synonym match both.
REPRESENTATION_SYNONYMS: Dict[str, set] = {
    "variants": {"variants", "snps"},
    "snps": {"variants", "snps"},
}


def _expand_rep_aliases(names) -> set:
    """Expand a set of representation names through ``REPRESENTATION_SYNONYMS``.

    ``{"variants"}`` becomes ``{"variants", "snps"}`` so a user-facing
    filter targeting one name applies to its on-disk alias too.
    """
    expanded: set = set()
    for n in names or ():
        expanded.add(n)
        expanded.update(REPRESENTATION_SYNONYMS.get(n, set()))
    return expanded


def _parse_per_species_reps(tokens) -> Dict[str, set]:
    """Parse ``Species_dir:rep_name`` tokens into ``{species: {reps}}``.

    Repeat the species token to attach multiple reps to one species.
    Raises ``ValueError`` for malformed tokens; warns (to stderr) on
    unknown representation names without raising.
    """
    out: Dict[str, set] = {}
    for tok in tokens or ():
        if ":" not in tok:
            raise ValueError(
                f"--exclude-reps-per-species token {tok!r} is malformed; "
                "expected Species_dir:rep_name (e.g. "
                "Mycobacterium_tuberculosis:unitigs)"
            )
        species, rep = tok.split(":", 1)
        species = species.strip()
        rep = rep.strip()
        if not species or not rep:
            raise ValueError(
                f"--exclude-reps-per-species token {tok!r} is empty on "
                "one side of the ':' separator."
            )
        if rep not in KNOWN_REPRESENTATIONS:
            print(
                f"WARNING: --exclude-reps-per-species token {tok!r} names "
                f"representation {rep!r} which is not in the known set "
                f"{sorted(KNOWN_REPRESENTATIONS)}.",
                file=sys.stderr,
            )
        out.setdefault(species, set()).add(rep)
    return out


def _resolve_allowed_reps(
    species_dir: str,
    include: Optional[List[str]],
    exclude_global: Optional[List[str]],
    exclude_per_species: Optional[Dict[str, set]],
) -> set:
    """Resolve the effective rep allowlist for one species.

    Composition order: include (whitelist) → global exclude → per-species
    exclude.  All inputs are alias-expanded so ``variants`` and ``snps``
    behave as a single representation.
    """
    if include:
        allowed = _expand_rep_aliases(set(include))
    else:
        allowed = set(KNOWN_REPRESENTATIONS)
    allowed -= _expand_rep_aliases(set(exclude_global or ()))
    if exclude_per_species:
        per = exclude_per_species.get(species_dir)
        if per:
            allowed -= _expand_rep_aliases(per)
    return allowed


def assemble_models(
    core: str = "rf",
    lr_mode: str = "fast",
    gb_mode: str = "fast",
    exclude: Optional[List[str]] = None,
) -> List[dict]:
    """Compose the final model list from the four orthogonal knobs.

    Order is stable and matches how runs typically read in logs:
    core → LR group → GB group, then exclusions.
    """
    if core not in CORE_GROUPS:
        raise ValueError(f"Unknown --core value: {core!r}")
    if lr_mode not in LR_GROUPS:
        raise ValueError(f"Unknown --lr value: {lr_mode!r}")
    if gb_mode not in GB_GROUPS:
        raise ValueError(f"Unknown --gb value: {gb_mode!r}")

    models: List[dict] = []
    models.extend(CORE_GROUPS[core])
    models.extend(LR_GROUPS[lr_mode])
    models.extend(GB_GROUPS[gb_mode])

    if exclude:
        unknown = [n for n in exclude if n not in KNOWN_MODEL_NAMES]
        if unknown:
            print(
                f"WARNING: --exclude-models received unknown name(s): "
                f"{unknown}.  Known sklearn-tier names: "
                f"{sorted(KNOWN_MODEL_NAMES)}",
                file=sys.stderr,
            )
        excluded_now = {m["name"] for m in models if m["name"] in exclude}
        models = [m for m in models if m["name"] not in exclude]
        if excluded_now:
            print(
                f"  (dropped from sklearn tier: {sorted(excluded_now)})",
                file=sys.stderr,
            )

    return models


EXTERNAL_MODELS = {
    "kover": {"name": "kover", "type": "external",
              "params": {
                  "container_runtime": "singularity",
                  "sif_path": "~/sif-images/kover.sif",
                  "model_type": "scm",
                  "max_rules": 10,
                  "p": "0.1 1.0 10.0",
                  "hp_choice": "bound",
                  "scm_model_type": "conjunction disjunction",
                  "n_cpu": 8,
              }},
    # Kover SCM with nested-CV model selection (see models/kover_cv_wrapper.py).
    # Same p grid / max_rules / model types as "kover" so the only difference
    # is how the model size is chosen (inner CV vs the bound).
    "kover_cv": {"name": "kover_cv", "type": "external",
                 "params": {
                     "container_runtime": "singularity",
                     "sif_path": "~/sif-images/kover.sif",
                     "model_type": "scm",
                     "max_rules": 10,
                     "p": "0.1 1.0 10.0",
                     "hp_choice": "nested_cv",
                     "inner_folds": 3,
                     "selection_metric": "risk",
                     "scm_model_type": "conjunction disjunction",
                     "n_cpu": 1,
                 }},
    "resfinder": {"name": "resfinder", "type": "external",
                  "params": {
                      "cache_dir": "",
                      "antibiotic": "",
                  }},
    "amrrules": {"name": "amrrules", "type": "external",
                 "params": {
                     "cache_dir": "",
                     "antibiotic": "",
                     "drug_class": "",
                     "prediction_mode": "clinical_category",
                 }},
}

# Externals that are only mature for a subset of species.  When the
# external is in this allowlist, it is only emitted in YAMLs whose
# species is in the corresponding set; for other species the external
# is silently skipped (with a one-line stderr notice the first time it
# is filtered out).  Externals not in this dict are unrestricted.
#
# AMRrules only has reliable rules for Neisseria gonorrhoeae at the
# moment; scoring it on other species produces all-susceptible
# placeholders (see the F1=0.000 rows in the *S. aureus* benchmarks)
# which clutter the master log and slow down analysis.  Override at
# the CLI via ``--amrrules-species`` when AMRrules adds new pathogens.
EXTERNAL_SPECIES_ALLOWLIST: dict = {
    "amrrules": {"Neisseria_gonorrhoeae"},
}


def generate(
    index_path: pathlib.Path,
    rep_dir: pathlib.Path,
    cluster_dir: pathlib.Path,
    out_dir: pathlib.Path,
    models: List[dict] | None = None,
    n_folds: int = 5,
    seed: int = 700,
    seed_offset: int = 0,
    include_externals: List[str] | None = None,
    resfinder_cache_root: str = "",
    amrrules_cache_root: str = "",
    kover_sif: str = "~/sif-images/kover.sif",
    core: str = "rf",
    lr_mode: str = "fast",
    gb_mode: str = "fast",
    exclude_models: Optional[List[str]] = None,
    layout: str = "by-species",
    external_species_overrides: Optional[Dict[str, set]] = None,
    include_representations: Optional[List[str]] = None,
    exclude_representations: Optional[List[str]] = None,
    exclude_reps_per_species: Optional[Dict[str, set]] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if layout not in {"flat", "by-species"}:
        raise ValueError(f"Unknown --layout value: {layout!r}")

    if models is None:
        models = assemble_models(
            core=core,
            lr_mode=lr_mode,
            gb_mode=gb_mode,
            exclude=exclude_models,
        )

    # Effective species allowlists for restricted externals.  CLI
    # overrides take precedence over the hard-coded defaults.
    species_allowlist = dict(EXTERNAL_SPECIES_ALLOWLIST)
    if external_species_overrides:
        species_allowlist.update(external_species_overrides)

    # Validate representation filter inputs.  Bad rep names get a stderr
    # warning here so the user spots typos before staring at empty YAMLs.
    for name in (include_representations or ()):
        if name not in KNOWN_REPRESENTATIONS:
            print(
                f"WARNING: --include-representations contains unknown name "
                f"{name!r}; known names: {sorted(KNOWN_REPRESENTATIONS)}",
                file=sys.stderr,
            )
    for name in (exclude_representations or ()):
        if name not in KNOWN_REPRESENTATIONS:
            print(
                f"WARNING: --exclude-representations contains unknown name "
                f"{name!r}; known names: {sorted(KNOWN_REPRESENTATIONS)}",
                file=sys.stderr,
            )

    sklearn_summary = ", ".join(m["name"] for m in models) or "(none)"
    ext_summary = ", ".join(include_externals or []) or "(none)"
    restricted_summary = (
        ", ".join(
            f"{ext}->{sorted(species_allowlist[ext])}"
            for ext in (include_externals or [])
            if ext in species_allowlist
        ) or "(none)"
    )
    rep_filter_summary_parts = []
    if include_representations:
        rep_filter_summary_parts.append(
            f"include={sorted(include_representations)}"
        )
    if exclude_representations:
        rep_filter_summary_parts.append(
            f"exclude={sorted(exclude_representations)}"
        )
    if exclude_reps_per_species:
        rep_filter_summary_parts.append(
            "per-species-exclude={"
            + ", ".join(
                f"{sp}:{sorted(reps)}"
                for sp, reps in sorted(exclude_reps_per_species.items())
            )
            + "}"
        )
    rep_filter_summary = (
        "; ".join(rep_filter_summary_parts) or "(none; all reps allowed)"
    )
    print(
        f"Models per generated YAML:\n"
        f"  sklearn-tier : {sklearn_summary}\n"
        f"  externals    : {ext_summary}\n"
        f"  ext. restricted to: {restricted_summary}\n"
        f"  rep filters  : {rep_filter_summary}\n"
        f"  layout       : {layout}",
        file=sys.stderr,
    )

    # Track filtered externals so we only emit one notice per (ext, species).
    _filtered_seen: set = set()
    # Track species that were skipped entirely because every rep was
    # filtered out, so we can emit one summary line per species.
    _skipped_species_no_reps: set = set()

    with open(index_path) as fh:
        header = fh.readline().strip().split("\t")
        sp_idx = header.index("species")
        ab_idx = header.index("antibiotic")
        cf_idx = header.index("cohort_file")

        for line in fh:
            parts = line.strip().split("\t")
            species_display = parts[sp_idx]
            antibiotic = parts[ab_idx]
            cohort_file = parts[cf_idx]

            species_dir = species_display.replace(" ", "_")
            drug_safe = antibiotic.replace("/", "_").replace(" ", "_").lower()

            # Helper: probe for a representation file at any of the
            # given relative bases.  Each base is tried with both
            # ``.tsv.gz`` and ``.tsv`` suffixes so we transparently
            # handle the recent switch from gzipped to plain TSV
            # outputs in the unitig/variant pipelines.  The first
            # match wins; preference is given to the gzipped variant
            # when both exist (smaller, faster I/O).
            def _resolve(bases: List[str]) -> Optional[pathlib.Path]:
                for base in bases:
                    for suffix in (".tsv.gz", ".tsv"):
                        candidate = rep_dir / f"{base}{suffix}"
                        if candidate.exists():
                            return candidate
                return None

            reps = []
            # Variant matrix (SNPs + indels): check matrix/ subdir first,
            # then flat layout, for both variants/ and legacy snps/.
            variant_groups = [
                ("variants", [
                    f"{species_dir}/variants/matrix/snp_matrix.raw",
                    f"{species_dir}/variants/snp_matrix.raw",
                ]),
                ("snps", [
                    f"{species_dir}/snps/matrix/snp_matrix.raw",
                    f"{species_dir}/snps/snp_matrix.raw",
                ]),
            ]
            for rep_name, bases in variant_groups:
                resolved = _resolve(bases)
                if resolved is not None:
                    reps.append({"name": rep_name, "path": str(resolved)})
                    break
            # Unitigs: check patterns/ subdir first, then flat layout.
            unitig_resolved = _resolve([
                f"{species_dir}/unitigs/patterns/patterns.samples",
                f"{species_dir}/unitigs/patterns.samples",
            ])
            if unitig_resolved is not None:
                reps.append({"name": "unitigs", "path": str(unitig_resolved)})
            for rep_name, base in [
                ("gene_pa", f"{species_dir}/gene_pa/gene_pa_matrix"),
                ("gene_cn", f"{species_dir}/gene_cn/gene_cn_matrix"),
            ]:
                resolved = _resolve([base])
                if resolved is not None:
                    reps.append({"name": rep_name, "path": str(resolved)})

            if not reps:
                continue

            # Apply representation filters (include / exclude / per-species
            # exclude) AFTER on-disk resolution so the filter names always
            # refer to representations that could actually have been emitted
            # for this species.  ``variants`` and ``snps`` are aliased so a
            # filter naming one applies to the other automatically.
            allowed_reps = _resolve_allowed_reps(
                species_dir,
                include=include_representations,
                exclude_global=exclude_representations,
                exclude_per_species=exclude_reps_per_species,
            )
            before = {r["name"] for r in reps}
            reps = [r for r in reps if r["name"] in allowed_reps]
            after = {r["name"] for r in reps}
            dropped = before - after
            if dropped:
                print(
                    f"  filtered reps for {species_dir} ({antibiotic}): "
                    f"dropped {sorted(dropped)}, kept {sorted(after)}",
                    file=sys.stderr,
                )
            if not reps:
                if species_dir not in _skipped_species_no_reps:
                    print(
                        f"  SKIP: {species_dir} has no representations left "
                        f"after filtering (had {sorted(before)}).  No YAMLs "
                        "will be emitted for this species.",
                        file=sys.stderr,
                    )
                    _skipped_species_no_reps.add(species_dir)
                continue

            # Prefer PopPUNK clusters; fall back to fastlin-derived clusters
            # for species where PopPUNK is not available (e.g. M. tuberculosis).
            cluster_candidates = [
                cluster_dir / species_dir
                / "poppunk_clusters" / "poppunk_clusters_clusters.csv",
                cluster_dir / species_dir
                / "fastlin_clusters" / "fastlin_clusters_clusters.csv",
            ]
            cluster_path = next(
                (p for p in cluster_candidates if p.exists()), None,
            )
            clusters_cfg = None
            if cluster_path is not None:
                clusters_cfg = {"path": str(cluster_path)}

            phenotype_path = str(
                index_path.parent / cohort_file
            )

            cv_strategies = ["random"]
            if clusters_cfg:
                cv_strategies.append("lineage_aware")

            run_models = list(models)
            if include_externals:
                for ext_name in include_externals:
                    if ext_name not in EXTERNAL_MODELS:
                        continue
                    # Skip externals that are restricted to a different
                    # species (e.g. AMRrules → only N. gonorrhoeae by
                    # default).  Emit a single notice per (ext, species)
                    # pair so the user can see what was filtered.
                    allowed = species_allowlist.get(ext_name)
                    if allowed is not None and species_dir not in allowed:
                        key = (ext_name, species_dir)
                        if key not in _filtered_seen:
                            print(
                                f"  filtered: {ext_name} not allowed for "
                                f"{species_dir} (allowlist: "
                                f"{sorted(allowed)})",
                                file=sys.stderr,
                            )
                            _filtered_seen.add(key)
                        continue
                    ext = dict(EXTERNAL_MODELS[ext_name])
                    ext["params"] = dict(ext["params"])
                    if ext_name == "resfinder":
                        ext["params"]["antibiotic"] = drug_safe
                        if resfinder_cache_root:
                            ext["params"]["cache_dir"] = str(
                                pathlib.Path(resfinder_cache_root) / species_dir
                            )
                    elif ext_name in ("kover", "kover_cv"):
                        ext["params"]["sif_path"] = kover_sif
                    elif ext_name == "amrrules":
                        ext["params"]["antibiotic"] = drug_safe
                        if amrrules_cache_root:
                            ext["params"]["cache_dir"] = str(
                                pathlib.Path(amrrules_cache_root) / species_dir
                            )
                    run_models.append(ext)

            config = {
                "experiment": {
                    "name": f"{species_dir}_{drug_safe}",
                    "species": species_dir,
                    "antibiotic": drug_safe,
                    "random_seed": SPECIES_SEEDS.get(species_dir, seed) + seed_offset,
                },
                "data": {
                    "representations": reps,
                    "phenotype": {
                        "path": phenotype_path,
                        "label_column": "phenotype",
                        "positive_class": "resistant",
                    },
                },
                "cv": {
                    "n_folds": n_folds,
                    "strategies": cv_strategies,
                },
                "models": run_models,
                "evaluation": {
                    "metrics": [
                        "accuracy", "precision", "recall", "f1", "f1_macro",
                        "auroc", "auprc", "mcc", "specificity",
                    ],
                    "resampling": None,
                },
            }
            if clusters_cfg:
                config["data"]["clusters"] = clusters_cfg

            if layout == "by-species":
                target_dir = out_dir / species_dir
                target_dir.mkdir(parents=True, exist_ok=True)
            else:
                target_dir = out_dir
            out_file = target_dir / f"{species_dir}_{drug_safe}.yaml"
            with open(out_file, "w") as fh:
                yaml.dump(config, fh, default_flow_style=False, sort_keys=False)

    generated = sorted(out_dir.rglob("*.yaml"))
    by_species: Dict[str, int] = {}
    for p in generated:
        sp = p.parent.name if layout == "by-species" else "(flat)"
        by_species[sp] = by_species.get(sp, 0) + 1
    print(f"Generated {len(generated)} config files in {out_dir}")
    if layout == "by-species":
        for sp in sorted(by_species):
            print(f"  {sp:35s}  {by_species[sp]:>3d} configs")


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark config YAMLs")
    parser.add_argument("--index", required=True, help="Path to cohorts/index.tsv")
    parser.add_argument("--representations-dir", required=True)
    parser.add_argument("--clustering-dir", required=True)
    parser.add_argument("--out", default="configs")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument(
        "--seed-offset", type=int, default=0,
        help="Added to every per-config random_seed (incl. SPECIES_SEEDS). Use a "
        "non-zero value to make a derived run (e.g. a subsampled preset) use "
        "different CV/model seeds than the full run.",
    )
    parser.add_argument(
        "--include-externals", nargs="*", default=None,
        help="External models to include (choices: kover, kover_cv, resfinder, amrrules). "
             "E.g. --include-externals kover resfinder amrrules",
    )
    parser.add_argument(
        "--resfinder-cache-root", default="/projects/b35bt/public/mnsubuga/resfinder_cache",
        help="Root dir for ResFinder pre-run caches. "
             "Per-species sub-dirs are appended automatically.",
    )
    parser.add_argument(
        "--amrrules-cache-root", default="/projects/b35bt/public/mnsubuga/amrrules_cache",
        help="Root dir for AMRrules pre-run caches. "
             "Per-species sub-dirs are appended automatically.",
    )
    parser.add_argument(
        "--kover-sif", default="~/sif-images/kover.sif",
        help="Path to Kover Singularity image (default: ~/sif-images/kover.sif)",
    )
    parser.add_argument(
        "--core", choices=sorted(CORE_GROUPS.keys()), default="rf",
        help="Which 'core' models to include.  'rf' adds random_forest "
             "(default); 'none' drops it (useful when generating an "
             "extras-only config to be merged in later via --resume).",
    )
    parser.add_argument(
        "--lr", choices=sorted(LR_GROUPS.keys()), default="fast",
        help="Logistic-regression group: 'fast' = sgd_log_loss only "
             "(default), 'classic' = logistic_regression only, 'both' = "
             "sgd_log_loss + logistic_regression, 'none' = neither.",
    )
    parser.add_argument(
        "--gb", choices=sorted(GB_GROUPS.keys()), default="fast",
        help="Gradient-boosting group: 'fast' = lightgbm only "
             "(default; sparse-native, multi-threaded), 'fast+xgboost' = "
             "lightgbm + xgboost (legacy pairing), 'hist' = "
             "hist_gradient_boosting only (densifies, slower on wide "
             "sparse data), 'all' = lightgbm + xgboost + hist_gradient_"
             "boosting, 'none' = no GB.",
    )
    parser.add_argument(
        "--exclude-models", nargs="*", default=None,
        help="Drop specific model names from the assembled sklearn-tier "
             "list regardless of how they were included.  Useful for "
             "one-off ablations without writing a new flag.",
    )
    parser.add_argument(
        "--include-representations", nargs="*", default=None,
        help="Whitelist of representations to include (variants/snps, "
             "unitigs, gene_pa, gene_cn).  If set, only these are kept; "
             "'variants' and 'snps' are aliases (whichever the species "
             "has on disk wins).  Example for a future unitig-only pass: "
             "--include-representations unitigs",
    )
    parser.add_argument(
        "--exclude-representations", nargs="*", default=None,
        help="Global drop list of representation names applied to every "
             "species after --include-representations.  Same alias rules "
             "as --include-representations.",
    )
    parser.add_argument(
        "--exclude-reps-per-species", nargs="*", default=None,
        metavar="SPECIES:REP",
        help="Per-species representation drops, e.g. "
             "--exclude-reps-per-species "
             "Mycobacterium_tuberculosis:unitigs "
             "Escherichia_coli:unitigs Salmonella_enterica:unitigs. "
             "Use the species directory name (with underscores).  Repeat "
             "the species token to drop multiple reps from one species.",
    )
    parser.add_argument(
        "--layout", choices=("by-species", "flat"), default="by-species",
        help="Output layout for generated YAMLs.  'by-species' (default) "
             "writes <out>/<Species>/<species>_<drug>.yaml so launch_all.sh "
             "can submit per-species batches.  'flat' keeps the legacy "
             "single-directory layout for compatibility with older scripts.",
    )
    parser.add_argument(
        "--amrrules-species", nargs="*", default=None,
        help="Override the default AMRrules species allowlist "
             "(default: Neisseria_gonorrhoeae).  Pass one or more species "
             "names (with underscores) to restrict where amrrules is "
             "emitted, or pass 'ALL' to lift the restriction.",
    )
    # ─── deprecated shims (kept for backward compat) ───────────────────
    parser.add_argument(
        "--include-fast-lr", action="store_true",
        help="DEPRECATED: equivalent to '--lr both'.  Use --lr instead.",
    )
    parser.add_argument(
        "--include-fast-gb", action="store_true",
        help="DEPRECATED: equivalent to '--gb all'.  Use --gb instead.",
    )
    args = parser.parse_args()

    # Resolve deprecated flags.  New flags always win when both are set.
    lr_mode = args.lr
    gb_mode = args.gb
    if args.include_fast_lr:
        if args.lr == "fast":  # user didn't override the new default
            lr_mode = "both"
        print(
            "NOTICE: --include-fast-lr is deprecated; use '--lr both' "
            "(or another --lr value) instead.",
            file=sys.stderr,
        )
    if args.include_fast_gb:
        if args.gb == "fast":
            gb_mode = "all"
        print(
            "NOTICE: --include-fast-gb is deprecated; use '--gb all' "
            "(or another --gb value) instead.",
            file=sys.stderr,
        )

    # Resolve --amrrules-species: 'ALL' disables the restriction by
    # mapping amrrules → empty allowlist that we treat specially below.
    external_species_overrides: Optional[Dict[str, set]] = None
    if args.amrrules_species is not None:
        if any(s.upper() == "ALL" for s in args.amrrules_species):
            # Drop amrrules from the restriction map entirely.
            external_species_overrides = {"amrrules": set()}  # sentinel
        else:
            external_species_overrides = {
                "amrrules": set(args.amrrules_species),
            }

    # The sentinel empty-set means "no restriction".  Convert it here
    # so generate() can treat it uniformly: missing key = unrestricted.
    if (external_species_overrides
            and external_species_overrides.get("amrrules") == set()):
        external_species_overrides = None
        # Also remove the default restriction by mutating the module
        # constant just for this run.
        EXTERNAL_SPECIES_ALLOWLIST.pop("amrrules", None)

    generate(
        index_path=pathlib.Path(args.index),
        rep_dir=pathlib.Path(args.representations_dir),
        cluster_dir=pathlib.Path(args.clustering_dir),
        out_dir=pathlib.Path(args.out),
        n_folds=args.n_folds,
        seed=args.seed,
        seed_offset=args.seed_offset,
        include_externals=args.include_externals,
        resfinder_cache_root=args.resfinder_cache_root,
        amrrules_cache_root=args.amrrules_cache_root,
        kover_sif=args.kover_sif,
        core=args.core,
        lr_mode=lr_mode,
        gb_mode=gb_mode,
        exclude_models=args.exclude_models,
        layout=args.layout,
        external_species_overrides=external_species_overrides,
        include_representations=args.include_representations,
        exclude_representations=args.exclude_representations,
        exclude_reps_per_species=_parse_per_species_reps(
            args.exclude_reps_per_species
        ),
    )


if __name__ == "__main__":
    main()
