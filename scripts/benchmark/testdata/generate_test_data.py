#!/usr/bin/env python3
"""
Generate small synthetic datasets for end-to-end testing of the benchmark
pipeline on a laptop.  Produces:

  testdata/
    synthetic/
      representations/
        TestSpecies/
          variants/snp_matrix.raw.tsv.gz
          unitigs/patterns.samples.tsv.gz
          gene_pa/gene_pa_matrix.tsv.gz
      cohorts/
        TestSpecies/
          drug_a.tsv
          samples.tsv
          assemblies_input.tsv
      clustering/
        TestSpecies/poppunk_clusters.csv
      test_config.yaml
"""

from __future__ import annotations

import argparse
import gzip
import pathlib
import random
import textwrap

import numpy as np

SEED = 42
N_SAMPLES = 100
N_FEATURES_SNP = 500
N_FEATURES_UNITIG = 800
N_FEATURES_GPA = 300
N_CLUSTERS = 5
N_RESISTANT = 50


def _write_tsv_gz(path: pathlib.Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        fh.write(header + "\n")
        for row in rows:
            fh.write(row + "\n")


def _write_tsv(path: pathlib.Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(header + "\n")
        for row in rows:
            fh.write(row + "\n")


def generate(out_dir: pathlib.Path) -> None:
    rng = np.random.RandomState(SEED)
    random.seed(SEED)

    samples = [f"SAMN{10000000 + i}" for i in range(N_SAMPLES)]

    # --- phenotypes ---
    labels = ["resistant"] * N_RESISTANT + ["susceptible"] * (N_SAMPLES - N_RESISTANT)
    random.shuffle(labels)
    countries = rng.choice(["USA", "UK", "Germany", "India", "Brazil"], N_SAMPLES)
    years = rng.choice(range(2010, 2024), N_SAMPLES)

    # --- feature matrices ---
    for rep_name, n_feat, prefix, sub in [
        ("variants", N_FEATURES_SNP, "CP000001.1:", "variants/snp_matrix.raw.tsv.gz"),
        ("unitigs", N_FEATURES_UNITIG, "P", "unitigs/patterns.samples.tsv.gz"),
        ("gene_pa", N_FEATURES_GPA, "gene_", "gene_pa/gene_pa_matrix.tsv.gz"),
    ]:
        if rep_name == "variants":
            feat_names = [f"{prefix}{1000 + i}:A>T" for i in range(n_feat)]
        elif rep_name == "unitigs":
            feat_names = [f"{prefix}{i:07d}" for i in range(1, n_feat + 1)]
        else:
            feat_names = [f"{prefix}{i:04d}" for i in range(1, n_feat + 1)]

        header = "isolate\t" + "\t".join(feat_names)
        mat = rng.randint(0, 2, size=(N_SAMPLES, n_feat))
        rows = []
        for idx, sid in enumerate(samples):
            rows.append(sid + "\t" + "\t".join(mat[idx].astype(str)))

        _write_tsv_gz(out_dir / "representations" / "TestSpecies" / sub, header, rows)

    # --- cohort file ---
    cohort_header = "biosample\tphenotype\tcountry\tyear\tassembly_path"
    cohort_rows = []
    for i, sid in enumerate(samples):
        asm = f"/fake/assemblies/{sid}.fa.gz"
        cohort_rows.append(
            f"{sid}\t{labels[i]}\t{countries[i]}\t{years[i]}\t{asm}"
        )
    _write_tsv(
        out_dir / "cohorts" / "TestSpecies" / "drug_a.tsv",
        cohort_header,
        cohort_rows,
    )

    # --- samples.tsv ---
    _write_tsv(
        out_dir / "cohorts" / "TestSpecies" / "samples.tsv",
        "biosample",
        samples,
    )

    # --- assemblies_input.tsv ---
    asm_rows = [f"{s}\t/fake/assemblies/{s}.fa.gz" for s in samples]
    _write_tsv(
        out_dir / "cohorts" / "TestSpecies" / "assemblies_input.tsv",
        "",  # no header in assemblies_input
        asm_rows,
    )

    # --- PopPUNK clusters ---
    cluster_ids = rng.choice(range(1, N_CLUSTERS + 1), N_SAMPLES)
    cluster_rows = [f"{samples[i]},{cluster_ids[i]}" for i in range(N_SAMPLES)]
    cluster_path = out_dir / "clustering" / "TestSpecies" / "poppunk_clusters.csv"
    cluster_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cluster_path, "w") as fh:
        fh.write("Taxon,Cluster\n")
        for r in cluster_rows:
            fh.write(r + "\n")

    # --- drug_b phenotype (different R/S distribution) ---
    labels_b = ["resistant"] * 30 + ["susceptible"] * (N_SAMPLES - 30)
    random.shuffle(labels_b)
    cohort_rows_b = []
    for i, sid in enumerate(samples):
        asm = f"/fake/assemblies/{sid}.fa.gz"
        cohort_rows_b.append(
            f"{sid}\t{labels_b[i]}\t{countries[i]}\t{years[i]}\t{asm}"
        )
    _write_tsv(
        out_dir / "cohorts" / "TestSpecies" / "drug_b.tsv",
        cohort_header,
        cohort_rows_b,
    )

    # --- Second species: TestSpecies2 (smaller, different balance) ---
    n2 = 80
    samples2 = [f"SAMN{20000000 + i}" for i in range(n2)]
    labels2 = ["resistant"] * 40 + ["susceptible"] * (n2 - 40)
    random.shuffle(labels2)
    countries2 = rng.choice(["USA", "UK", "Germany", "India", "Brazil"], n2)
    years2 = rng.choice(range(2010, 2024), n2)

    for rep_name, n_feat, prefix, sub in [
        ("variants", 400, "CP000002.1:", "variants/snp_matrix.raw.tsv.gz"),
        ("unitigs", 600, "P", "unitigs/patterns.samples.tsv.gz"),
        ("gene_pa", 200, "gene_", "gene_pa/gene_pa_matrix.tsv.gz"),
    ]:
        if rep_name == "variants":
            feat_names = [f"{prefix}{1000 + i}:A>T" for i in range(n_feat)]
        elif rep_name == "unitigs":
            feat_names = [f"{prefix}{i:07d}" for i in range(1, n_feat + 1)]
        else:
            feat_names = [f"{prefix}{i:04d}" for i in range(1, n_feat + 1)]

        header = "isolate\t" + "\t".join(feat_names)
        mat = rng.randint(0, 2, size=(n2, n_feat))
        rows = []
        for idx, sid in enumerate(samples2):
            rows.append(sid + "\t" + "\t".join(mat[idx].astype(str)))
        _write_tsv_gz(out_dir / "representations" / "TestSpecies2" / sub, header, rows)

    cohort2_rows = []
    for i, sid in enumerate(samples2):
        asm = f"/fake/assemblies/{sid}.fa.gz"
        cohort2_rows.append(
            f"{sid}\t{labels2[i]}\t{countries2[i]}\t{years2[i]}\t{asm}"
        )
    _write_tsv(
        out_dir / "cohorts" / "TestSpecies2" / "drug_a.tsv",
        cohort_header,
        cohort2_rows,
    )

    cluster2_ids = rng.choice(range(1, 4), n2)
    cluster2_rows = [f"{samples2[i]},{cluster2_ids[i]}" for i in range(n2)]
    c2_path = out_dir / "clustering" / "TestSpecies2" / "poppunk_clusters.csv"
    c2_path.parent.mkdir(parents=True, exist_ok=True)
    with open(c2_path, "w") as fh:
        fh.write("Taxon,Cluster\n")
        for r in cluster2_rows:
            fh.write(r + "\n")

    # --- config YAMLs ---
    _MODEL_BLOCK = textwrap.dedent("""\
    models:
      - name: random_forest
        type: sklearn
        params:
          n_estimators: 100
          max_features: "sqrt"
          n_jobs: -1
      - name: logistic_regression
        type: sklearn
        params:
          C: 1.0
          max_iter: 500
          solver: "saga"

    evaluation:
      metrics:
        - accuracy
        - precision
        - recall
        - f1
        - auroc
        - auprc
        - mcc
        - specificity
      resampling: null
    """)

    configs = {
        "test_config.yaml": {
            "name": "test_species_drug_a",
            "species": "TestSpecies",
            "antibiotic": "drug_a",
            "pheno_file": "drug_a.tsv",
        },
        "test_config_drug_b.yaml": {
            "name": "test_species_drug_b",
            "species": "TestSpecies",
            "antibiotic": "drug_b",
            "pheno_file": "drug_b.tsv",
        },
        "test_config_species2.yaml": {
            "name": "test_species2_drug_a",
            "species": "TestSpecies2",
            "antibiotic": "drug_a",
            "pheno_file": "drug_a.tsv",
        },
    }

    for fname, meta in configs.items():
        sp = meta["species"]
        cfg = textwrap.dedent(f"""\
        experiment:
          name: "{meta['name']}"
          species: "{sp}"
          antibiotic: "{meta['antibiotic']}"
          random_seed: 42

        data:
          representations:
            - name: variants
              path: "{out_dir}/representations/{sp}/variants/snp_matrix.raw.tsv.gz"
            - name: unitigs
              path: "{out_dir}/representations/{sp}/unitigs/patterns.samples.tsv.gz"
            - name: gene_pa
              path: "{out_dir}/representations/{sp}/gene_pa/gene_pa_matrix.tsv.gz"
          phenotype:
            path: "{out_dir}/cohorts/{sp}/{meta['pheno_file']}"
            label_column: "phenotype"
            positive_class: "resistant"
          clusters:
            path: "{out_dir}/clustering/{sp}/poppunk_clusters.csv"

        cv:
          n_folds: 5
          strategies:
            - random
            - lineage_aware

        """) + _MODEL_BLOCK
        (out_dir / fname).write_text(cfg)

    print(f"Synthetic test data written to {out_dir}")
    print(f"Config files: {', '.join(configs.keys())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic benchmark test data")
    parser.add_argument(
        "-o", "--output",
        default=str(pathlib.Path(__file__).resolve().parent / "synthetic"),
        help="Output directory (default: testdata/synthetic/)",
    )
    args = parser.parse_args()
    generate(pathlib.Path(args.output))
