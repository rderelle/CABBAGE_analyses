#!/usr/bin/env python3
"""
Build kover_cv experiment YAMLs from the config snapshots of an existing results
release, so the rerun uses EXACTLY the same cohorts, cluster files, feature
matrices, random seeds and CV settings as the original benchmark (and hence the
same outer folds). Only the ``models`` list is replaced (by a single kover_cv
entry) and the representations are restricted to those requested.

For each (species, antibiotic) the snapshot is taken from the MANIFEST run of
the first requested representation's ``kover`` / ``random`` cell.

Usage (on the server):
    python make_kover_cv_configs.py \
        --release /path/to/amr_benchmark_results_v2 \
        --out configs_kover_cv_gene \
        --representations gene_pa gene_cn \
        [--inner-folds 3] [--max-rules 10] [--p "0.1 1.0 10.0"] [--n-cpu 1] [--inner-workers 1] [--sif PATH]

Then run each YAML with the usual per-(species, drug) job script, pointing the
results directory at a NEW location (do not write into the release).
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import yaml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--representations", nargs="+", default=["gene_pa", "gene_cn"])
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--max-rules", type=int, default=10)
    ap.add_argument("--p", default="0.1 1.0 10.0")
    ap.add_argument("--selection-metric", default="risk", choices=["risk", "balanced_risk"])
    ap.add_argument("--n-cpu", type=int, default=1)
    ap.add_argument("--inner-workers", type=int, default=1,
                    help="Inner Kover fits run concurrently (results identical; trades memory for wall time)")
    ap.add_argument("--sif", default=None, help="Override the Singularity image (default: the one in the snapshot)")
    ap.add_argument("--species", nargs="*", default=None, help="Restrict to these species (directory names)")
    args = ap.parse_args()

    man = {}
    with open(args.release / "MANIFEST_completeness.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            r = {k: "".join(v.split()) for k, v in r.items()}  # v1 manifest had a stray-whitespace row
            if r["model"] == "kover" and r["cv_strategy"] == "random" and r["status"] == "OK":
                man[(r["species"], r["antibiotic"], r["representation"])] = r["run_id"]

    args.out.mkdir(parents=True, exist_ok=True)
    first_rep = args.representations[0]
    pairs = sorted({(s, a) for (s, a, rep) in man if rep == first_rep})
    if args.species:
        pairs = [p for p in pairs if p[0] in set(args.species)]
    n = 0
    for sp, ab in pairs:
        run = man[(sp, ab, first_rep)]
        snap = args.release / "results" / sp / ab / first_rep / "kover" / "random" / run / "config_snapshot.yaml"
        cfg = yaml.safe_load(open(snap))
        reps = [r for r in cfg["data"]["representations"] if r["name"] in args.representations]
        missing = set(args.representations) - {r["name"] for r in reps}
        if missing:
            print(f"SKIP {sp}/{ab}: snapshot lacks {sorted(missing)}", file=sys.stderr)
            continue
        old = [m for m in cfg["models"] if m["name"] == "kover"]
        if not old:
            print(f"SKIP {sp}/{ab}: no kover entry in snapshot", file=sys.stderr)
            continue
        kp = dict(old[0]["params"])
        params = {
            "container_runtime": kp.get("container_runtime", "singularity"),
            "sif_path": args.sif or kp.get("sif_path", "~/sif-images/kover.sif"),
            "model_type": "scm",
            "max_rules": args.max_rules,
            "p": args.p,
            "hp_choice": "nested_cv",
            "inner_folds": args.inner_folds,
            "selection_metric": args.selection_metric,
            "scm_model_type": kp.get("scm_model_type", "conjunction disjunction"),
            "n_cpu": args.n_cpu,
            "inner_workers": args.inner_workers,
        }
        for k in ("timeout_create", "timeout_split", "timeout_learn", "docker_image"):
            if k in kp:
                params[k] = kp[k]
        cfg["data"]["representations"] = reps
        cfg["models"] = [{"name": "kover_cv", "type": "external", "params": params}]
        out = args.out / sp / f"{ab}.yaml"
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)
        n += 1
    print(f"wrote {n} configs to {args.out}  (representations: {args.representations})")


if __name__ == "__main__":
    main()
