#!/usr/bin/env python3
"""
Generate experiment YAML configs for all species-drug-representation
combinations from the cohorts/index.tsv file.

Looks for the variant presence/absence matrix under
``{species}/variants/snp_matrix.raw.tsv.gz`` first, then falls back to the
legacy ``{species}/snps/`` layout.  The YAML ``name`` is ``variants`` or
``snps`` accordingly so logs and plots match the folder you use.

Usage:
    python generate_configs.py \
        --index cohorts/index.tsv \
        --representations-dir representations/ \
        --clustering-dir clustering/ \
        --out configs/

This produces one YAML per (species, antibiotic) combination, including
all available representations for that species.
"""

from __future__ import annotations

import argparse
import pathlib
from typing import List

import yaml


SKLEARN_MODELS = [
    {"name": "random_forest", "type": "sklearn",
     "params": {"n_estimators": 500, "max_features": "sqrt", "n_jobs": -1}},
    {"name": "logistic_regression", "type": "sklearn",
     "params": {"C": 1.0, "max_iter": 1000, "solver": "saga"}},
]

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


def generate(
    index_path: pathlib.Path,
    rep_dir: pathlib.Path,
    cluster_dir: pathlib.Path,
    out_dir: pathlib.Path,
    models: List[dict] | None = None,
    n_folds: int = 5,
    seed: int = 700,
    include_externals: List[str] | None = None,
    resfinder_cache_root: str = "",
    amrrules_cache_root: str = "",
    kover_sif: str = "~/sif-images/kover.sif",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    if models is None:
        models = list(SKLEARN_MODELS)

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

            reps = []
            # Variant matrix (SNPs + indels): check matrix/ subdir first,
            # then flat layout, for both variants/ and legacy snps/.
            variant_subpaths = [
                ("variants", f"{species_dir}/variants/matrix/snp_matrix.raw.tsv.gz"),
                ("variants", f"{species_dir}/variants/snp_matrix.raw.tsv.gz"),
                ("snps", f"{species_dir}/snps/matrix/snp_matrix.raw.tsv.gz"),
                ("snps", f"{species_dir}/snps/snp_matrix.raw.tsv.gz"),
            ]
            for rep_name, sub_path in variant_subpaths:
                full = rep_dir / sub_path
                if full.exists():
                    reps.append({"name": rep_name, "path": str(full)})
                    break
            # Unitigs: check patterns/ subdir first, then flat layout.
            unitig_subpaths = [
                f"{species_dir}/unitigs/patterns/patterns.samples.tsv.gz",
                f"{species_dir}/unitigs/patterns.samples.tsv.gz",
            ]
            for sub_path in unitig_subpaths:
                full = rep_dir / sub_path
                if full.exists():
                    reps.append({"name": "unitigs", "path": str(full)})
                    break
            for rep_name, sub_path in [
                ("gene_pa", f"{species_dir}/gene_pa/gene_pa_matrix.tsv.gz"),
                ("gene_cn", f"{species_dir}/gene_cn/gene_cn_matrix.tsv.gz"),
            ]:
                full = rep_dir / sub_path
                if full.exists():
                    reps.append({"name": rep_name, "path": str(full)})

            if not reps:
                continue

            cluster_path = (
                cluster_dir / species_dir
                / "poppunk_clusters" / "poppunk_clusters_clusters.csv"
            )
            clusters_cfg = None
            if cluster_path.exists():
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
                    ext = dict(EXTERNAL_MODELS[ext_name])
                    ext["params"] = dict(ext["params"])
                    if ext_name == "resfinder":
                        ext["params"]["antibiotic"] = drug_safe
                        if resfinder_cache_root:
                            ext["params"]["cache_dir"] = str(
                                pathlib.Path(resfinder_cache_root) / species_dir
                            )
                    elif ext_name == "kover":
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
                    "random_seed": seed,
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

            out_file = out_dir / f"{species_dir}_{drug_safe}.yaml"
            with open(out_file, "w") as fh:
                yaml.dump(config, fh, default_flow_style=False, sort_keys=False)

    generated = list(out_dir.glob("*.yaml"))
    print(f"Generated {len(generated)} config files in {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark config YAMLs")
    parser.add_argument("--index", required=True, help="Path to cohorts/index.tsv")
    parser.add_argument("--representations-dir", required=True)
    parser.add_argument("--clustering-dir", required=True)
    parser.add_argument("--out", default="configs")
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-externals", nargs="*", default=None,
        help="External models to include (choices: kover, resfinder, amrrules). "
             "E.g. --include-externals kover resfinder amrrules",
    )
    parser.add_argument(
        "--resfinder-cache-root", default="",
        help="Root dir for ResFinder pre-run caches. "
             "Per-species sub-dirs are appended automatically.",
    )
    parser.add_argument(
        "--amrrules-cache-root", default="",
        help="Root dir for AMRrules pre-run caches. "
             "Per-species sub-dirs are appended automatically.",
    )
    parser.add_argument(
        "--kover-sif", default="~/sif-images/kover.sif",
        help="Path to Kover Singularity image (default: ~/sif-images/kover.sif)",
    )
    args = parser.parse_args()

    generate(
        index_path=pathlib.Path(args.index),
        rep_dir=pathlib.Path(args.representations_dir),
        cluster_dir=pathlib.Path(args.clustering_dir),
        out_dir=pathlib.Path(args.out),
        n_folds=args.n_folds,
        seed=args.seed,
        include_externals=args.include_externals,
        resfinder_cache_root=args.resfinder_cache_root,
        amrrules_cache_root=args.amrrules_cache_root,
        kover_sif=args.kover_sif,
    )


if __name__ == "__main__":
    main()
