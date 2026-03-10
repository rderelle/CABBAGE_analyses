#!/usr/bin/env python3
"""
Cohort stratification: split the master phenotype file into
species-stratified, antibiotic-stratified sample lists.

Input:
  --master    master_file_v1.tsv (one row per biosample)

Output structure:
  OUTDIR/
  ├── index.tsv                            # cohort summary
  ├── Salmonella_enterica/
  │   ├── samples.tsv                      # all samples for species
  │   ├── assemblies_input.tsv             # 2-col TSV for pipelines
  │   ├── tetracycline.tsv
  │   ├── trimethoprim_sulfamethoxazole.tsv
  │   └── ...
  ├── Klebsiella_pneumoniae/
  │   └── ...
  └── ...

Each cohort file is a TSV: biosample <TAB> phenotype <TAB> country <TAB> year
[<TAB> assembly_path].  The assemblies_input.tsv is a headerless 2-column TSV
(isolate <TAB> path) directly consumable by the SNP, gene P/A, and unitig
pipelines.  It is only written when --assemblies-root is provided.

Usage:
  python scripts/cohorts.py --master master_file_v1.tsv -o cohorts/
  python scripts/cohorts.py --master master_file_v1.tsv -o cohorts/ \
      --assemblies-root /path/to/ATB_assemblies
  python scripts/cohorts.py --master master_file_v1.tsv -o cohorts/ \
      --species "Klebsiella pneumoniae" --antibiotic tetracycline
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__version__ = "0.1.0"

VALID_PHENOTYPES = {"susceptible", "resistant", "intermediate", "non-susceptible"}


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


def sanitise_filename(name: str) -> str:
    """Turn a species/antibiotic name into a filesystem-safe string."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def resolve_assembly_path(
    biosample: str, assemblies_root: Path,
) -> Optional[Path]:
    """Locate an assembly under the ATB directory convention.

    Assemblies are stored in subdirectories named by the last digit
    of the biosample ID:  <root>/<last_digit>/<biosample>.fa.gz
    """
    last_digit = biosample[-1]
    for ext in (".fa.gz", ".fasta.gz", ".fna.gz", ".fa", ".fasta", ".fna"):
        candidate = assemblies_root / last_digit / f"{biosample}{ext}"
        if candidate.exists():
            return candidate
    return None


def read_master(
    master_path: Path,
    species_filter: Optional[str] = None,
    antibiotic_filter: Optional[str] = None,
    min_samples: int = 0,
    min_per_class: int = 0,
) -> Tuple[
    Dict[Tuple[str, str], List[dict]],
    Dict[Tuple[str, str], Counter],
]:
    """Parse master TSV and group rows by (species, antibiotic).

    Returns:
      cohorts   – dict mapping (species, antibiotic) → list of row dicts
      class_counts – dict mapping (species, antibiotic) → Counter of phenotypes
    """
    if not master_path.is_file():
        die(f"Master file not found: {master_path}")

    cohorts: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    class_counts: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    skipped_pheno = 0

    with open(master_path, "rt", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            biosample = row.get("#biosample", "").strip()
            species = row.get(" taxo", row.get("taxo", "")).strip()
            antibiotic = row.get("antibiotic", "").strip()
            phenotype = row.get("phenotype", "").strip()

            if not biosample or not species or not antibiotic:
                continue
            if phenotype not in VALID_PHENOTYPES:
                skipped_pheno += 1
                continue

            if species_filter and species.lower() != species_filter.lower():
                continue
            if antibiotic_filter and antibiotic.lower() != antibiotic_filter.lower():
                continue

            key = (species, antibiotic)
            cohorts[key].append({
                "biosample": biosample,
                "species": species,
                "antibiotic": antibiotic,
                "phenotype": phenotype,
                "country": row.get("country", "").strip(),
                "year": row.get("year", "").strip(),
            })
            class_counts[key][phenotype] += 1

    if skipped_pheno:
        print(f"[WARN] Skipped {skipped_pheno} rows with unrecognised phenotype")

    if min_samples > 0:
        before = len(cohorts)
        cohorts = {
            k: v for k, v in cohorts.items() if len(v) >= min_samples
        }
        class_counts = {
            k: v for k, v in class_counts.items() if k in cohorts
        }
        dropped = before - len(cohorts)
        if dropped:
            print(f"[INFO] Dropped {dropped} cohorts with < {min_samples} samples")

    if min_per_class > 0:
        before = len(cohorts)

        def _passes(cnts: Counter) -> bool:
            qualifying = sum(1 for c in cnts.values() if c >= min_per_class)
            return qualifying >= 2

        cohorts = {k: v for k, v in cohorts.items() if _passes(class_counts[k])}
        class_counts = {k: v for k, v in class_counts.items() if k in cohorts}
        dropped = before - len(cohorts)
        if dropped:
            print(
                f"[INFO] Dropped {dropped} cohorts without at least 2 "
                f"phenotype classes having >= {min_per_class} samples"
            )

    return cohorts, class_counts


def write_cohort_file(
    rows: List[dict],
    outpath: Path,
    assemblies_root: Optional[Path] = None,
) -> int:
    """Write a single cohort TSV.  Returns number of rows with resolved paths."""
    outpath.parent.mkdir(parents=True, exist_ok=True)
    resolved = 0

    with open(outpath, "w", newline="") as fh:
        has_paths = assemblies_root is not None
        header = "biosample\tphenotype\tcountry\tyear"
        if has_paths:
            header += "\tassembly_path"
        fh.write(header + "\n")

        for row in sorted(rows, key=lambda r: r["biosample"]):
            line = (
                f"{row['biosample']}\t{row['phenotype']}"
                f"\t{row.get('country', '')}\t{row.get('year', '')}"
            )
            if has_paths:
                asm = resolve_assembly_path(row["biosample"], assemblies_root)
                line += f"\t{asm if asm else ''}"
                if asm:
                    resolved += 1
            fh.write(line + "\n")

    return resolved


def write_species_files(
    cohorts: Dict[Tuple[str, str], List[dict]],
    outdir: Path,
    assemblies_root: Optional[Path] = None,
) -> None:
    """Write per-species samples.tsv and (optionally) assemblies_input.tsv.

    samples.tsv           — all unique biosamples for the species with metadata.
    assemblies_input.tsv  — headerless 2-col TSV (isolate <TAB> path), only
                            written when assemblies_root is provided and at least
                            one path resolves.
    """
    species_rows: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for (sp, _abx), rows in cohorts.items():
        for row in rows:
            species_rows[sp][row["biosample"]] = row

    for sp, bio_map in sorted(species_rows.items()):
        sp_dir = sanitise_filename(sp)
        sp_path = outdir / sp_dir

        samples_path = sp_path / "samples.tsv"
        sp_path.mkdir(parents=True, exist_ok=True)
        with open(samples_path, "w", newline="") as fh:
            fh.write("biosample\tspecies\tantibiotic\tphenotype\tcountry\tyear\n")
            for bio in sorted(bio_map):
                r = bio_map[bio]
                fh.write(
                    f"{r['biosample']}\t{r['species']}\t{r['antibiotic']}"
                    f"\t{r['phenotype']}\t{r.get('country', '')}"
                    f"\t{r.get('year', '')}\n"
                )

        n = len(bio_map)
        print(f"  {sp_dir}/samples.tsv: {n:,} unique samples")

        if assemblies_root is not None:
            asm_path = sp_path / "assemblies_input.tsv"
            written = 0
            with open(asm_path, "w", newline="") as fh:
                for bio in sorted(bio_map):
                    resolved = resolve_assembly_path(bio, assemblies_root)
                    if resolved:
                        fh.write(f"{bio}\t{resolved}\n")
                        written += 1
            if written:
                print(
                    f"  {sp_dir}/assemblies_input.tsv: "
                    f"{written:,}/{n:,} assemblies resolved"
                )
            else:
                asm_path.unlink(missing_ok=True)


def write_index(
    class_counts: Dict[Tuple[str, str], Counter],
    cohort_paths: Dict[Tuple[str, str], Path],
    outdir: Path,
) -> Path:
    """Write the master cohort index TSV."""
    index_path = outdir / "index.tsv"
    with open(index_path, "w", newline="") as fh:
        fh.write(
            "species\tantibiotic\tn_total\tn_susceptible\tn_resistant"
            "\tn_intermediate\tn_non_susceptible\tcohort_file\n"
        )
        for (sp, abx) in sorted(class_counts.keys()):
            cnts = class_counts[(sp, abx)]
            total = sum(cnts.values())
            rel = cohort_paths[(sp, abx)].relative_to(outdir)
            fh.write(
                f"{sp}\t{abx}\t{total}"
                f"\t{cnts.get('susceptible', 0)}"
                f"\t{cnts.get('resistant', 0)}"
                f"\t{cnts.get('intermediate', 0)}"
                f"\t{cnts.get('non-susceptible', 0)}"
                f"\t{rel}\n"
            )
    return index_path


def run(
    *,
    master: Path,
    outdir: Path,
    assemblies_root: Optional[Path] = None,
    species: Optional[str] = None,
    antibiotic: Optional[str] = None,
    min_samples: int = 0,
    min_per_class: int = 0,
) -> Path:
    """Stratify master file into cohort TSVs.  Returns path to index.tsv."""

    print(f"[INFO] Reading master file: {master}")

    cohorts, class_counts = read_master(
        master, species_filter=species, antibiotic_filter=antibiotic,
        min_samples=min_samples, min_per_class=min_per_class,
    )

    if not cohorts:
        die("No cohorts found after filtering")

    n_species = len({sp for sp, _ in cohorts})
    n_abx = len({abx for _, abx in cohorts})
    n_samples = sum(len(v) for v in cohorts.values())
    print(
        f"[INFO] {len(cohorts)} cohorts across {n_species} species, "
        f"{n_abx} antibiotics, {n_samples:,} total sample entries"
    )

    outdir.mkdir(parents=True, exist_ok=True)

    # ── Per-species files (samples.tsv + assemblies_input.tsv) ──────
    print("\n── Species-level sample lists ──")
    write_species_files(cohorts, outdir, assemblies_root)

    # ── Per-antibiotic cohort files ─────────────────────────────────
    print("\n── Antibiotic cohorts ──")
    cohort_paths: Dict[Tuple[str, str], Path] = {}
    total_resolved = 0

    for (sp, abx), rows in sorted(cohorts.items()):
        sp_dir = sanitise_filename(sp)
        abx_file = sanitise_filename(abx) + ".tsv"
        outpath = outdir / sp_dir / abx_file
        resolved = write_cohort_file(rows, outpath, assemblies_root)
        total_resolved += resolved
        cohort_paths[(sp, abx)] = outpath
        cnts = class_counts[(sp, abx)]
        print(
            f"  {sp_dir}/{abx_file}: "
            f"{len(rows)} samples "
            f"(S={cnts.get('susceptible', 0)} "
            f"R={cnts.get('resistant', 0)} "
            f"I={cnts.get('intermediate', 0)})"
        )

    index_path = write_index(class_counts, cohort_paths, outdir)

    print(f"\n[DONE] Cohort index: {index_path}")
    print(f"[DONE] {len(cohorts)} cohort files written to {outdir}/")
    if assemblies_root:
        print(
            f"[INFO] Assembly paths resolved for "
            f"{total_resolved:,}/{n_samples:,} samples"
        )

    return index_path


# ── CLI ─────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Stratify the master phenotype file into species- and "
            "antibiotic-stratified cohort sample lists."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {__version__}",
    )
    ap.add_argument(
        "--master", required=True, type=Path,
        help="Master phenotype TSV (one row per biosample).",
    )
    ap.add_argument(
        "-o", "--outdir", required=True, type=Path,
        help="Output directory for cohort files.",
    )
    ap.add_argument(
        "--assemblies-root", type=Path, default=None,
        help="Root directory of ATB assemblies (optional).\n"
             "Assemblies are expected at <root>/<last_digit>/<biosample>.fa.gz.",
    )
    ap.add_argument(
        "--species", type=str, default=None,
        help="Generate cohorts for this species only.",
    )
    ap.add_argument(
        "--antibiotic", type=str, default=None,
        help="Generate cohorts for this antibiotic only.",
    )
    ap.add_argument(
        "--min-samples", type=int, default=0,
        help="Drop cohorts with fewer than N total samples (default: 0).",
    )
    ap.add_argument(
        "--min-per-class", type=int, default=0,
        help="Drop cohorts where any phenotype class has fewer than N\n"
             "samples (default: 0).  E.g. --min-per-class 100 ensures\n"
             "at least 100 S and 100 R samples per cohort.",
    )

    args = ap.parse_args(argv)

    run(
        master=args.master,
        outdir=args.outdir,
        assemblies_root=args.assemblies_root,
        species=args.species,
        antibiotic=args.antibiotic,
        min_samples=args.min_samples,
        min_per_class=args.min_per_class,
    )


if __name__ == "__main__":
    main()
