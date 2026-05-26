#!/usr/bin/env python3
"""
Cohort stratification: species + antibiotic sample lists for ML benchmarking.

Reads a CABBAGE master file (v1 or v4, plain or gzipped) and produces:

  OUTDIR/
  ├── index.tsv                            # retained cohort summary
  ├── all_combinations.tsv                 # every combo with counts + filter fate
  ├── filtering_report.txt                 # step-by-step filtering narrative
  ├── Salmonella_enterica/
  │   ├── samples.tsv                      # all unique biosamples for species
  │   ├── assemblies_input.tsv             # 2-col TSV for pipelines
  │   ├── tetracycline.tsv
  │   └── ...
  └── ...

Usage:
  # PATRIC-baseline, binary R vs S, at least 100 per class
  python scripts/cohorts.py \\
      --master master_file_v2.tsv -o cohorts/ \\
      --binary --patric-min 500 --min-per-class 100

  # Include CABBAGE-enriched combos for illustration
  python scripts/cohorts.py \\
      --master master_file_v2.tsv -o cohorts/ \\
      --binary --patric-min 500 --include-cabbage-enriched \\
      --min-per-class 100
"""

from __future__ import annotations

import argparse
import csv
import gzip
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__version__ = "0.3.0"

BINARY_PHENOTYPES = {"susceptible", "resistant"}
ALL_PHENOTYPES = {
    "susceptible", "resistant", "intermediate", "non-susceptible",
    "decreased susceptibility", "susceptible dose dependent",
    "high level resistance",
}

# Default AST-method priority used to deduplicate (BioSample, antibiotic) keys
# that have multiple measurements.  Lower index = higher priority.  Methods
# absent from this list are ranked last (worse than every listed method).
DEFAULT_AST_PRIORITY: Tuple[str, ...] = (
    "broth dilution",
    "agar dilution",
    "gradient strip",
    "disk diffusion",
)

Key = Tuple[str, str]
BioKey = Tuple[str, str, str]  # (species, antibiotic, biosample)


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


def sanitise_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _open_master(path: Path):
    """Open a master file, handling .gz transparently."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def resolve_assembly_path(
    biosample: str, assemblies_root: Path,
) -> Optional[Path]:
    last_digit = biosample[-1]
    for ext in (".fa.gz", ".fasta.gz", ".fna.gz", ".fa", ".fasta", ".fna"):
        candidate = assemblies_root / last_digit / f"{biosample}{ext}"
        if candidate.exists():
            return candidate
    return None


# ── Data structures ─────────────────────────────────────────────────

class ComboStats:
    """Accumulates counts for one (species, antibiotic) combination."""

    __slots__ = ("rows", "pheno_counts", "patric_pheno_counts")

    def __init__(self) -> None:
        self.rows: List[dict] = []
        self.pheno_counts: Counter = Counter()
        self.patric_pheno_counts: Counter = Counter()


class FilterLog:
    """Tracks the filtering pipeline for the summary report."""

    def __init__(self) -> None:
        self.steps: List[dict] = []
        self.params: dict = {}

    def record(self, name: str, before: int, after: int, detail: str = "") -> None:
        self.steps.append({
            "step": name, "before": before, "after": after,
            "dropped": before - after, "detail": detail,
        })


@dataclass
class DedupStats:
    """Per-(species, antibiotic) deduplication outcome."""

    raw_rows: int = 0            # rows in master before dedup (post-phenotype filter)
    bio_keys: int = 0            # distinct biosamples seen in this combo
    dup_keys: int = 0            # biosamples with >1 row
    concord_keys: int = 0        # >1 row, all rows agree on phenotype
    discord_keys: int = 0        # >1 row, conflicting phenotypes
    discord_resolved: int = 0    # discord keys resolved by AST priority
    discord_kept_lastwins: int = 0  # discord keys kept via --keep-ambiguous
    discord_discarded: int = 0   # discord keys dropped (no priority winner)
    label_flips: int = 0         # chosen phenotype != last-row-in-file phenotype
    extra_rows_concord: int = 0
    extra_rows_discord: int = 0


# ── AST priority helpers ───────────────────────────────────────────


def parse_ast_priority(spec: str) -> Dict[str, int]:
    """Parse a comma-separated AST-priority spec into {method_lc: rank}."""
    methods = [m.strip().lower() for m in spec.split(",") if m.strip()]
    if not methods:
        return {}
    return {m: i for i, m in enumerate(methods)}


def _ast_rank(ast: str, priority: Dict[str, int]) -> int:
    """Return rank for an AST method. Unknown / empty -> ranked last."""
    return priority.get((ast or "").strip().lower(), len(priority) + 1)


def _resolve_group(
    rows: List[dict],
    priority: Dict[str, int],
    keep_ambiguous: bool,
) -> Tuple[Optional[dict], str]:
    """Pick a single representative row from a duplicate group.

    Returns (chosen_row_or_None, outcome_tag).
    outcome_tag is one of:
        'singleton'              - group has exactly 1 row
        'concord'                - >1 row, all agree on phenotype
        'discord_resolved'       - >1 row, AST priority winners agree
        'discord_kept_lastwins'  - conflict; --keep-ambiguous => keep last row
        'discord_discarded'      - conflict; no priority winner => drop bio
    """
    if len(rows) == 1:
        return rows[0], "singleton"

    all_phenos = {r["phenotype"] for r in rows}
    if len(all_phenos) == 1:
        # Concordant: pick the row with best AST rank as canonical.
        best_rank = min(_ast_rank(r["ast_method"], priority) for r in rows)
        for r in rows:
            if _ast_rank(r["ast_method"], priority) == best_rank:
                return r, "concord"

    # Discordant: see if AST priority breaks the tie.
    best_rank = min(_ast_rank(r["ast_method"], priority) for r in rows)
    tied = [r for r in rows if _ast_rank(r["ast_method"], priority) == best_rank]
    tied_phenos = {r["phenotype"] for r in tied}
    if len(tied_phenos) == 1:
        return tied[0], "discord_resolved"

    if keep_ambiguous:
        # Mirror legacy loader behaviour (last line in master order wins).
        return rows[-1], "discord_kept_lastwins"
    return None, "discord_discarded"


# ── Parsing ─────────────────────────────────────────────────────────

def read_master(
    master_path: Path, *, binary: bool = True,
    species_filter: Optional[str] = None,
    antibiotic_filter: Optional[str] = None,
    ast_priority: Optional[Dict[str, int]] = None,
    keep_ambiguous: bool = False,
) -> Tuple[Dict[Key, ComboStats], dict]:
    """Parse master TSV into per-combo stats.

    When ``ast_priority`` is provided, rows that share a (species,
    antibiotic, biosample) key are collapsed to a single representative
    row using the AST-method priority order (lower rank = preferred).

    Returns (combos, meta).  ``meta['dedup_stats']`` is a dict mapping
    each (species, antibiotic) key to a :class:`DedupStats` instance.
    """
    if not master_path.is_file():
        die(f"Master file not found: {master_path}")

    allowed = BINARY_PHENOTYPES if binary else ALL_PHENOTYPES
    total_rows = 0
    kept_rows_raw = 0
    skipped_pheno: Counter = Counter()

    raw_groups: Dict[BioKey, List[dict]] = defaultdict(list)

    with _open_master(master_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            total_rows += 1
            biosample = row.get("#biosample", "").strip()
            species = row.get(" taxo", row.get("taxo", "")).strip()
            antibiotic = row.get("antibiotic", "").strip()
            phenotype = row.get("phenotype", "").strip()
            database = row.get("database", "").strip()
            ast_method = row.get("AST_method", "").strip()

            if not biosample or not species or not antibiotic:
                continue
            if phenotype not in allowed:
                skipped_pheno[phenotype] += 1
                continue

            if species_filter and species.lower() != species_filter.lower():
                continue
            if antibiotic_filter and antibiotic.lower() != antibiotic_filter.lower():
                continue

            kept_rows_raw += 1
            raw_groups[(species, antibiotic, biosample)].append({
                "biosample": biosample,
                "species": species,
                "antibiotic": antibiotic,
                "phenotype": phenotype,
                "country": row.get("country", "").strip(),
                "year": row.get("year", "").strip(),
                "database": database,
                "ast_method": ast_method,
            })

    combos: Dict[Key, ComboStats] = defaultdict(ComboStats)
    dedup_stats: Dict[Key, DedupStats] = defaultdict(DedupStats)
    discarded_rows = 0

    for (species, antibiotic, _bio), rows in raw_groups.items():
        key = (species, antibiotic)
        ds = dedup_stats[key]
        ds.bio_keys += 1
        ds.raw_rows += len(rows)

        if ast_priority is None:
            # Legacy behaviour: keep every row.
            chosen_rows = rows
            outcome = "no_dedup"
        else:
            chosen, outcome = _resolve_group(rows, ast_priority, keep_ambiguous)
            chosen_rows = [chosen] if chosen is not None else []

        if len(rows) > 1 and ast_priority is not None:
            ds.dup_keys += 1
            if outcome == "concord":
                ds.concord_keys += 1
                ds.extra_rows_concord += len(rows) - 1
            elif outcome.startswith("discord"):
                ds.discord_keys += 1
                ds.extra_rows_discord += len(rows) - 1
                if outcome == "discord_resolved":
                    ds.discord_resolved += 1
                elif outcome == "discord_kept_lastwins":
                    ds.discord_kept_lastwins += 1
                elif outcome == "discord_discarded":
                    ds.discord_discarded += 1
                # Compare priority pick vs legacy "last in file" loader behaviour.
                if chosen_rows:
                    last_phen = rows[-1]["phenotype"]
                    if chosen_rows[0]["phenotype"] != last_phen:
                        ds.label_flips += 1

        if not chosen_rows:
            discarded_rows += len(rows)
            continue

        cs = combos[key]
        for r in chosen_rows:
            cs.rows.append({
                "biosample": r["biosample"],
                "species": r["species"],
                "antibiotic": r["antibiotic"],
                "phenotype": r["phenotype"],
                "country": r["country"],
                "year": r["year"],
            })
            cs.pheno_counts[r["phenotype"]] += 1
            if "PATRIC" in r["database"]:
                cs.patric_pheno_counts[r["phenotype"]] += 1

    kept_rows = sum(len(cs.rows) for cs in combos.values())

    meta = {
        "total_rows": total_rows,
        "kept_rows_raw": kept_rows_raw,
        "kept_rows": kept_rows,
        "discarded_rows": discarded_rows,
        "skipped_pheno": skipped_pheno,
        "binary": binary,
        "dedup_enabled": ast_priority is not None,
        "ast_priority": dict(ast_priority) if ast_priority else {},
        "keep_ambiguous": keep_ambiguous,
        "dedup_stats": dict(dedup_stats),
    }
    return dict(combos), meta


# ── Filtering pipeline ──────────────────────────────────────────────

def apply_filters(
    combos: Dict[Key, ComboStats],
    *,
    patric_min: int = 0,
    include_cabbage_enriched: bool = False,
    cabbage_enriched_min: int = 500,
    min_samples: int = 0,
    min_per_class: int = 0,
    flog: FilterLog,
) -> Tuple[Dict[Key, ComboStats], Dict[Key, str]]:
    """Apply filters in sequence, recording each step.

    Returns (filtered_combos, combo_tiers) where combo_tiers maps
    retained keys to 'patric_baseline' or 'cabbage_enriched'.
    """
    combo_tiers: Dict[Key, str] = {}

    # Step 1: PATRIC baseline selection
    if patric_min > 0:
        before = len(combos)
        patric_pass: Dict[Key, ComboStats] = {}
        cabbage_extra: Dict[Key, ComboStats] = {}

        for k, cs in combos.items():
            patric_rs = sum(cs.patric_pheno_counts.values())
            total_rs = sum(cs.pheno_counts.values())
            if patric_rs >= patric_min:
                patric_pass[k] = cs
                combo_tiers[k] = "patric_baseline"
            elif include_cabbage_enriched and total_rs >= cabbage_enriched_min:
                cabbage_extra[k] = cs
                combo_tiers[k] = "cabbage_enriched"

        combos = {**patric_pass, **cabbage_extra}
        detail = (
            f"PATRIC >= {patric_min}: {len(patric_pass)} combos retained"
        )
        if include_cabbage_enriched:
            detail += (
                f"; CABBAGE-enriched (total >= {cabbage_enriched_min}): "
                f"{len(cabbage_extra)} additional combos"
            )
        flog.record("PATRIC baseline selection", before, len(combos), detail)
    else:
        for k in combos:
            combo_tiers[k] = "unfiltered"

    # Step 2: min total samples
    if min_samples > 0:
        before = len(combos)
        combos = {
            k: cs for k, cs in combos.items()
            if len(cs.rows) >= min_samples
        }
        combo_tiers = {k: v for k, v in combo_tiers.items() if k in combos}
        flog.record(
            f"Minimum {min_samples} total samples",
            before, len(combos),
        )

    # Step 3: min per class
    if min_per_class > 0:
        before = len(combos)

        def _passes(cs: ComboStats) -> bool:
            return sum(1 for c in cs.pheno_counts.values() if c >= min_per_class) >= 2

        combos = {k: cs for k, cs in combos.items() if _passes(cs)}
        combo_tiers = {k: v for k, v in combo_tiers.items() if k in combos}
        flog.record(
            f"Minimum {min_per_class} per class (>= 2 classes)",
            before, len(combos),
        )

    return combos, combo_tiers


# ── Writers ─────────────────────────────────────────────────────────

def write_cohort_file(
    rows: List[dict], outpath: Path,
    assemblies_root: Optional[Path] = None,
) -> int:
    outpath.parent.mkdir(parents=True, exist_ok=True)
    resolved = 0
    has_paths = assemblies_root is not None
    with open(outpath, "w", newline="") as fh:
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
    combos: Dict[Key, ComboStats], outdir: Path,
    assemblies_root: Optional[Path] = None,
) -> None:
    species_bios: Dict[str, set] = defaultdict(set)
    for (sp, _), cs in combos.items():
        for row in cs.rows:
            species_bios[sp].add(row["biosample"])

    for sp in sorted(species_bios):
        bios = sorted(species_bios[sp])
        sp_dir = sanitise_filename(sp)
        sp_path = outdir / sp_dir
        sp_path.mkdir(parents=True, exist_ok=True)

        with open(sp_path / "samples.tsv", "w", newline="") as fh:
            fh.write("biosample\n")
            for bio in bios:
                fh.write(f"{bio}\n")
        print(f"  {sp_dir}/samples.tsv: {len(bios):,} unique samples")

        if assemblies_root is not None:
            asm_path = sp_path / "assemblies_input.tsv"
            written = 0
            with open(asm_path, "w", newline="") as fh:
                for bio in bios:
                    p = resolve_assembly_path(bio, assemblies_root)
                    if p:
                        fh.write(f"{bio}\t{p}\n")
                        written += 1
            if written:
                print(
                    f"  {sp_dir}/assemblies_input.tsv: "
                    f"{written:,}/{len(bios):,} assemblies resolved"
                )
            else:
                asm_path.unlink(missing_ok=True)


def write_index(
    combos: Dict[Key, ComboStats],
    combo_tiers: Dict[Key, str],
    cohort_paths: Dict[Key, Path],
    dedup_stats: Dict[Key, DedupStats],
    outdir: Path,
) -> Path:
    index_path = outdir / "index.tsv"
    has_dedup = bool(dedup_stats)
    with open(index_path, "w", newline="") as fh:
        header = (
            "species\tantibiotic\ttier\tn_total\tn_susceptible\tn_resistant"
            "\tn_patric_S\tn_patric_R\tunique_samples"
        )
        if has_dedup:
            header += (
                "\traw_rows\tdup_biosamples\tconcord_keys\tdiscord_keys"
                "\tdiscord_discarded\tlabel_flips_vs_lastline"
            )
        header += "\tcohort_file\n"
        fh.write(header)
        for k in sorted(combos):
            sp, abx = k
            cs = combos[k]
            total = sum(cs.pheno_counts.values())
            n_s = cs.pheno_counts.get("susceptible", 0)
            n_r = cs.pheno_counts.get("resistant", 0)
            p_s = cs.patric_pheno_counts.get("susceptible", 0)
            p_r = cs.patric_pheno_counts.get("resistant", 0)
            n_samples = len({r["biosample"] for r in cs.rows})
            rel = cohort_paths[k].relative_to(outdir)
            tier = combo_tiers.get(k, "")
            line = (
                f"{sp}\t{abx}\t{tier}\t{total}\t{n_s}\t{n_r}"
                f"\t{p_s}\t{p_r}\t{n_samples}"
            )
            if has_dedup:
                ds = dedup_stats.get(k, DedupStats())
                line += (
                    f"\t{ds.raw_rows}\t{ds.dup_keys}\t{ds.concord_keys}"
                    f"\t{ds.discord_keys}\t{ds.discord_discarded}"
                    f"\t{ds.label_flips}"
                )
            line += f"\t{rel}\n"
            fh.write(line)
    return index_path


def write_dedup_audit(
    dedup_stats: Dict[Key, DedupStats],
    retained: set,
    outdir: Path,
) -> Optional[Path]:
    """Write a per-combo dedup audit TSV (covers retained + filtered combos)."""
    if not dedup_stats:
        return None
    path = outdir / "dedup_audit.tsv"
    with open(path, "w", newline="") as fh:
        fh.write(
            "species\tantibiotic\tin_retained_index\traw_rows\tbio_keys"
            "\tdup_biosamples\tconcord_keys\tdiscord_keys"
            "\tdiscord_resolved\tdiscord_kept_lastwins\tdiscord_discarded"
            "\textra_rows_concord\textra_rows_discord"
            "\tlabel_flips_vs_lastline\n"
        )
        for k in sorted(dedup_stats):
            sp, abx = k
            ds = dedup_stats[k]
            fh.write(
                f"{sp}\t{abx}\t{int(k in retained)}"
                f"\t{ds.raw_rows}\t{ds.bio_keys}\t{ds.dup_keys}"
                f"\t{ds.concord_keys}\t{ds.discord_keys}"
                f"\t{ds.discord_resolved}\t{ds.discord_kept_lastwins}"
                f"\t{ds.discord_discarded}"
                f"\t{ds.extra_rows_concord}\t{ds.extra_rows_discord}"
                f"\t{ds.label_flips}\n"
            )
    return path


def write_all_combinations(
    all_combos: Dict[Key, ComboStats],
    retained: set,
    combo_tiers: Dict[Key, str],
    flog: FilterLog,
    outdir: Path,
) -> Path:
    """Write every species-drug combo with counts and its filter fate."""
    path = outdir / "all_combinations.tsv"
    with open(path, "w", newline="") as fh:
        fh.write(
            "species\tantibiotic\tstatus\ttier"
            "\tn_total\tn_susceptible\tn_resistant"
            "\tn_patric_S\tn_patric_R\tunique_samples\n"
        )
        for k in sorted(all_combos):
            sp, abx = k
            cs = all_combos[k]
            total = sum(cs.pheno_counts.values())
            n_s = cs.pheno_counts.get("susceptible", 0)
            n_r = cs.pheno_counts.get("resistant", 0)
            p_s = cs.patric_pheno_counts.get("susceptible", 0)
            p_r = cs.patric_pheno_counts.get("resistant", 0)
            n_samples = len({r["biosample"] for r in cs.rows})
            status = "retained" if k in retained else "filtered_out"
            tier = combo_tiers.get(k, "")
            fh.write(
                f"{sp}\t{abx}\t{status}\t{tier}"
                f"\t{total}\t{n_s}\t{n_r}"
                f"\t{p_s}\t{p_r}\t{n_samples}\n"
            )
    return path


def write_filtering_report(
    meta: dict,
    all_combos: Dict[Key, ComboStats],
    retained_combos: Dict[Key, ComboStats],
    combo_tiers: Dict[Key, str],
    flog: FilterLog,
    outdir: Path,
) -> Path:
    path = outdir / "filtering_report.txt"

    n_species_all = len({sp for sp, _ in all_combos})
    n_species_ret = len({sp for sp, _ in retained_combos})
    n_patric_baseline = sum(1 for v in combo_tiers.values() if v == "patric_baseline")
    n_cabbage_enriched = sum(1 for v in combo_tiers.values() if v == "cabbage_enriched")

    total_samples_ret = sum(len(cs.rows) for cs in retained_combos.values())
    unique_bio_ret = len({
        r["biosample"]
        for cs in retained_combos.values()
        for r in cs.rows
    })

    dedup_stats: Dict[Key, DedupStats] = meta.get("dedup_stats", {}) or {}
    dedup_enabled = bool(meta.get("dedup_enabled"))

    with open(path, "w") as fh:
        fh.write("=" * 72 + "\n")
        fh.write("CABBAGE COHORT STRATIFICATION — FILTERING REPORT\n")
        fh.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.write("=" * 72 + "\n\n")

        fh.write("── INPUT ──\n")
        fh.write(f"  Master file rows:         {meta['total_rows']:>12,}\n")
        fh.write(f"  Phenotype filter:         {'R vs S only (binary)' if meta['binary'] else 'all phenotypes'}\n")
        if meta["skipped_pheno"]:
            fh.write(f"  Rows excluded by phenotype:\n")
            for ph, cnt in meta["skipped_pheno"].most_common():
                fh.write(f"    {ph:<30s} {cnt:>10,}\n")
        fh.write(f"  Rows after phenotype filter: {meta.get('kept_rows_raw', meta['kept_rows']):>9,}\n")
        if dedup_enabled:
            fh.write(
                f"  Rows after AST-priority dedup: "
                f"{meta['kept_rows']:>7,}\n"
            )
            fh.write(
                f"  Rows discarded as ambiguous:   "
                f"{meta.get('discarded_rows', 0):>7,}\n"
            )
        fh.write(f"  Species-drug combinations:   {len(all_combos):>9,}\n\n")

        if dedup_enabled:
            order = sorted(meta["ast_priority"], key=meta["ast_priority"].get)
            mode = "keep last-in-file" if meta.get("keep_ambiguous") else "discard biosample"
            fh.write("── DEDUPLICATION ──\n")
            fh.write(
                "  AST-method priority (best to worst):\n"
                f"    {' > '.join(order) if order else '(none)'}\n"
            )
            fh.write(f"  Unresolved-conflict policy: {mode}\n\n")

        fh.write("── FILTERING STEPS ──\n")
        for i, step in enumerate(flog.steps, 1):
            fh.write(f"\n  Step {i}: {step['step']}\n")
            fh.write(f"    Before: {step['before']:,} combos\n")
            fh.write(f"    After:  {step['after']:,} combos\n")
            fh.write(f"    Dropped: {step['dropped']:,}\n")
            if step["detail"]:
                fh.write(f"    Detail: {step['detail']}\n")

        fh.write("\n── FINAL OUTPUT ──\n")
        fh.write(f"  Retained combinations:  {len(retained_combos):,}\n")
        fh.write(f"    PATRIC baseline:      {n_patric_baseline:,}\n")
        fh.write(f"    CABBAGE enriched:     {n_cabbage_enriched:,}\n")
        fh.write(f"  Species represented:    {n_species_ret}\n")
        fh.write(f"  Total R+S entries:      {total_samples_ret:,}\n")
        fh.write(f"  Unique biosamples:      {unique_bio_ret:,}\n\n")

        fh.write("── PER-SPECIES SUMMARY ──\n\n")
        species_combos: Dict[str, list] = defaultdict(list)
        for k in sorted(retained_combos):
            species_combos[k[0]].append(k)

        for sp in sorted(species_combos):
            keys = species_combos[sp]
            sp_bio = {r["biosample"] for k in keys for r in retained_combos[k].rows}
            sp_rows = sum(len(retained_combos[k].rows) for k in keys)
            fh.write(
                f"  {sp}: {len(keys)} antibiotics, "
                f"{len(sp_bio):,} unique samples, {sp_rows:,} R+S entries\n"
            )
            for k in keys:
                cs = retained_combos[k]
                n_s = cs.pheno_counts.get("susceptible", 0)
                n_r = cs.pheno_counts.get("resistant", 0)
                tier = combo_tiers.get(k, "")
                fh.write(
                    f"    {k[1]:<40s} S={n_s:>6,}  R={n_r:>6,}  "
                    f"[{tier}]\n"
                )
            fh.write("\n")

        if dedup_enabled and dedup_stats:
            retained_keys = set(retained_combos.keys())
            ret_stats = [ds for k, ds in dedup_stats.items() if k in retained_keys]

            tot_dup = sum(ds.dup_keys for ds in ret_stats)
            tot_conc = sum(ds.concord_keys for ds in ret_stats)
            tot_disc = sum(ds.discord_keys for ds in ret_stats)
            tot_disc_res = sum(ds.discord_resolved for ds in ret_stats)
            tot_disc_kept = sum(ds.discord_kept_lastwins for ds in ret_stats)
            tot_disc_drop = sum(ds.discord_discarded for ds in ret_stats)
            tot_extra_c = sum(ds.extra_rows_concord for ds in ret_stats)
            tot_extra_d = sum(ds.extra_rows_discord for ds in ret_stats)
            tot_flips = sum(ds.label_flips for ds in ret_stats)
            n_combos_with_dup = sum(1 for ds in ret_stats if ds.dup_keys)
            n_combos_with_disc = sum(1 for ds in ret_stats if ds.discord_keys)

            fh.write("── DEDUPLICATION DIAGNOSTICS (retained cohorts) ──\n")
            fh.write(
                f"  Cohorts retained:                       "
                f"{len(retained_keys):>8,}\n"
            )
            fh.write(
                f"  Cohorts with any duplicate biosamples:  "
                f"{n_combos_with_dup:>8,}\n"
            )
            fh.write(
                f"  Cohorts with discordant biosamples:     "
                f"{n_combos_with_disc:>8,}\n\n"
            )
            fh.write(
                f"  Duplicate biosamples (>=2 rows):        "
                f"{tot_dup:>8,}\n"
            )
            fh.write(
                f"    concordant (same R/S)                 "
                f"{tot_conc:>8,}\n"
            )
            fh.write(
                f"    discordant (R vs S)                   "
                f"{tot_disc:>8,}\n"
            )
            fh.write(
                f"      resolved by AST priority            "
                f"{tot_disc_res:>8,}\n"
            )
            if tot_disc_kept:
                fh.write(
                    f"      kept (last-line-wins)              "
                    f" {tot_disc_kept:>7,}\n"
                )
            fh.write(
                f"      discarded (no priority winner)      "
                f"{tot_disc_drop:>8,}\n\n"
            )
            fh.write(
                f"  Extra rows collapsed (same R/S):        "
                f"{tot_extra_c:>8,}\n"
            )
            fh.write(
                f"  Extra rows collapsed (R vs S):          "
                f"{tot_extra_d:>8,}\n"
            )
            fh.write(
                f"  Label flips vs legacy 'last-line wins': "
                f"{tot_flips:>8,}\n\n"
            )

            top = sorted(
                ((k, dedup_stats[k]) for k in retained_keys if dedup_stats[k].dup_keys),
                key=lambda kv: (-kv[1].discord_keys, -kv[1].label_flips, -kv[1].dup_keys),
            )[:20]
            if top:
                fh.write(
                    "  Top 20 retained combos by discord_keys "
                    "(then label_flips):\n"
                )
                fh.write(
                    f"    {'discord':>7} {'flips':>6} {'concord':>7} "
                    f"{'dup_bio':>7}  species | drug\n"
                )
                for (sp, abx), ds in top:
                    fh.write(
                        f"    {ds.discord_keys:>7,} {ds.label_flips:>6,} "
                        f"{ds.concord_keys:>7,} {ds.dup_keys:>7,}  "
                        f"{sp} | {abx}\n"
                    )
                fh.write("\n")

        # Paper-ready paragraph
        filtered_out = len(all_combos) - len(retained_combos)
        kept_post_pheno = meta.get("kept_rows_raw", meta["kept_rows"])
        fh.write("── PAPER-READY PARAGRAPH ──\n\n")
        fh.write(
            f"From the CABBAGE database (v2), we extracted {meta['total_rows']:,} "
            f"genome–phenotype entries across {n_species_all} species. "
            f"Restricting to binary resistance classifications "
            f"(susceptible vs resistant) yielded {kept_post_pheno:,} entries "
            f"spanning {len(all_combos)} species–antibiotic combinations. "
        )
        if dedup_enabled:
            order = sorted(meta["ast_priority"], key=meta["ast_priority"].get)
            fh.write(
                f"Within each (species, antibiotic, biosample) group with "
                f"multiple measurements, we kept a single representative row "
                f"using the AST-method priority "
                f"{' > '.join(order)}; biosamples whose conflict could not be "
                f"resolved by this rule were discarded "
                f"({meta.get('discarded_rows', 0):,} rows from "
                f"{sum(ds.discord_discarded for ds in dedup_stats.values()):,} "
                f"biosamples), leaving {meta['kept_rows']:,} unique-isolate "
                f"observations. "
            )
        if n_patric_baseline:
            fh.write(
                f"We selected combinations with at least "
                f"{flog.params.get('patric_min', 500)} resistant-or-susceptible "
                f"entries in PATRIC, yielding {n_patric_baseline} PATRIC-baseline "
                f"combinations. "
            )
        if n_cabbage_enriched:
            fh.write(
                f"An additional {n_cabbage_enriched} combinations not meeting "
                f"the PATRIC threshold but having at least "
                f"{flog.params.get('cabbage_enriched_min', 500)} total entries "
                f"in CABBAGE were included to demonstrate the added value of "
                f"the CABBAGE database for under-represented drug–pathogen pairs. "
            )
        mpc = flog.params.get("min_per_class", 0)
        if mpc > 0:
            fh.write(
                f"We further required a minimum of {mpc} samples in each "
                f"phenotype class (susceptible and resistant), excluding "
                f"{filtered_out} combinations with insufficient class balance. "
            )
        fh.write(
            f"The final benchmark dataset comprises {len(retained_combos)} "
            f"species–antibiotic cohorts across {n_species_ret} species, "
            f"totalling {total_samples_ret:,} R/S entries from "
            f"{unique_bio_ret:,} unique isolates.\n"
        )

    return path


# ── Main orchestrator ───────────────────────────────────────────────

def run(
    *,
    master: Path,
    outdir: Path,
    assemblies_root: Optional[Path] = None,
    species: Optional[str] = None,
    antibiotic: Optional[str] = None,
    binary: bool = True,
    patric_min: int = 0,
    include_cabbage_enriched: bool = False,
    cabbage_enriched_min: int = 500,
    min_samples: int = 0,
    min_per_class: int = 0,
    ast_priority: Optional[Dict[str, int]] = None,
    keep_ambiguous: bool = False,
) -> Path:
    """Stratify master file into cohort TSVs.  Returns path to index.tsv."""

    print(f"[INFO] Reading master file: {master}")
    print(f"[INFO] Phenotype mode: {'binary (R vs S)' if binary else 'all phenotypes'}")
    if ast_priority:
        order = sorted(ast_priority, key=ast_priority.get)
        policy = "keep last-in-file" if keep_ambiguous else "discard biosample"
        print(f"[INFO] Dedup ON. AST priority: {' > '.join(order)}")
        print(f"[INFO] Unresolved-conflict policy: {policy}")
    else:
        print("[INFO] Dedup OFF (legacy: every master row kept)")

    all_combos, meta = read_master(
        master, binary=binary,
        species_filter=species, antibiotic_filter=antibiotic,
        ast_priority=ast_priority, keep_ambiguous=keep_ambiguous,
    )

    if meta.get("dedup_enabled"):
        print(
            f"[INFO] {meta['kept_rows_raw']:,} rows kept after phenotype filter; "
            f"{meta['kept_rows']:,} rows after AST-priority dedup "
            f"({meta.get('discarded_rows', 0):,} discarded as ambiguous)"
        )
    else:
        print(
            f"[INFO] {meta['kept_rows']:,} rows kept from "
            f"{meta['total_rows']:,} total"
        )
    if meta["skipped_pheno"]:
        for ph, cnt in meta["skipped_pheno"].most_common():
            print(f"  excluded phenotype '{ph}': {cnt:,} rows")
    print(f"[INFO] {len(all_combos)} species-drug combinations found")

    flog = FilterLog()
    flog.params = {
        "binary": binary, "patric_min": patric_min,
        "include_cabbage_enriched": include_cabbage_enriched,
        "cabbage_enriched_min": cabbage_enriched_min,
        "min_samples": min_samples, "min_per_class": min_per_class,
    }

    combos, combo_tiers = apply_filters(
        all_combos,
        patric_min=patric_min,
        include_cabbage_enriched=include_cabbage_enriched,
        cabbage_enriched_min=cabbage_enriched_min,
        min_samples=min_samples,
        min_per_class=min_per_class,
        flog=flog,
    )

    if not combos:
        die("No cohorts remain after filtering")

    n_species = len({sp for sp, _ in combos})
    n_entries = sum(len(cs.rows) for cs in combos.values())
    print(
        f"[INFO] {len(combos)} cohorts retained across {n_species} species, "
        f"{n_entries:,} R/S entries"
    )

    outdir.mkdir(parents=True, exist_ok=True)

    # Species-level files
    print("\n── Species-level sample lists ──")
    write_species_files(combos, outdir, assemblies_root)

    # Antibiotic cohort files
    print("\n── Antibiotic cohorts ──")
    cohort_paths: Dict[Key, Path] = {}
    total_resolved = 0
    for k in sorted(combos):
        sp, abx = k
        cs = combos[k]
        sp_dir = sanitise_filename(sp)
        abx_file = sanitise_filename(abx) + ".tsv"
        outpath = outdir / sp_dir / abx_file
        resolved = write_cohort_file(cs.rows, outpath, assemblies_root)
        total_resolved += resolved
        cohort_paths[k] = outpath
        n_s = cs.pheno_counts.get("susceptible", 0)
        n_r = cs.pheno_counts.get("resistant", 0)
        tier = combo_tiers.get(k, "")
        print(
            f"  {sp_dir}/{abx_file}: {len(cs.rows)} entries "
            f"(S={n_s} R={n_r}) [{tier}]"
        )

    dedup_stats = meta.get("dedup_stats", {}) or {}

    # Index of retained cohorts
    index_path = write_index(
        combos, combo_tiers, cohort_paths, dedup_stats, outdir,
    )

    # All combinations (retained + filtered out) for reference
    all_comb_path = write_all_combinations(
        all_combos, set(combos.keys()), combo_tiers, flog, outdir,
    )

    # Per-combo dedup audit
    audit_path = write_dedup_audit(
        dedup_stats, set(combos.keys()), outdir,
    )

    # Filtering report
    report_path = write_filtering_report(
        meta, all_combos, combos, combo_tiers, flog, outdir,
    )

    print(f"\n[DONE] Cohort index:        {index_path}")
    print(f"[DONE] All combinations:    {all_comb_path}")
    if audit_path:
        print(f"[DONE] Dedup audit:         {audit_path}")
    print(f"[DONE] Filtering report:    {report_path}")
    print(f"[DONE] {len(combos)} cohort files written to {outdir}/")
    if assemblies_root:
        print(
            f"[INFO] Assembly paths resolved for "
            f"{total_resolved:,}/{n_entries:,} entries"
        )

    return index_path


# ── CLI ─────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Stratify the CABBAGE master phenotype file into species- and "
            "antibiotic-stratified cohort sample lists for ML benchmarking."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {__version__}",
    )
    ap.add_argument(
        "--master", required=True, type=Path,
        help="Master phenotype TSV or TSV.GZ (v1 or v2 format).",
    )
    ap.add_argument(
        "-o", "--outdir", required=True, type=Path,
        help="Output directory for cohort files.",
    )
    ap.add_argument(
        "--assemblies-root", type=Path, default=None,
        help="Root directory of ATB assemblies (optional).\n"
             "Assemblies expected at <root>/<last_digit>/<biosample>.fa.gz.",
    )

    grp_pheno = ap.add_argument_group("phenotype filtering")
    grp_pheno.add_argument(
        "--binary", action="store_true", default=True,
        help="Keep only susceptible + resistant (default: on).",
    )
    grp_pheno.add_argument(
        "--no-binary", dest="binary", action="store_false",
        help="Keep all phenotype classes.",
    )

    grp_sel = ap.add_argument_group("combination selection")
    grp_sel.add_argument(
        "--species", type=str, default=None,
        help="Restrict to a single species.",
    )
    grp_sel.add_argument(
        "--antibiotic", type=str, default=None,
        help="Restrict to a single antibiotic.",
    )
    grp_sel.add_argument(
        "--patric-min", type=int, default=0,
        help="Keep combos with >= N R+S rows sourced from PATRIC.\n"
             "Set to 500 for PATRIC-baseline selection.",
    )
    grp_sel.add_argument(
        "--include-cabbage-enriched", action="store_true", default=False,
        help="Also include combos that fail --patric-min but have\n"
             ">= --cabbage-enriched-min total R+S entries in CABBAGE.",
    )
    grp_sel.add_argument(
        "--cabbage-enriched-min", type=int, default=500,
        help="Minimum total R+S entries for CABBAGE-enriched combos\n"
             "(default: 500).  Only used with --include-cabbage-enriched.",
    )

    grp_qc = ap.add_argument_group("cohort size filters")
    grp_qc.add_argument(
        "--min-samples", type=int, default=0,
        help="Drop cohorts with fewer than N total entries.",
    )
    grp_qc.add_argument(
        "--min-per-class", type=int, default=0,
        help="Drop cohorts without >= 2 classes each having >= N entries.\n"
             "E.g. --min-per-class 100 mirrors McHardy et al. threshold.",
    )

    grp_dd = ap.add_argument_group("AST deduplication")
    grp_dd.add_argument(
        "--ast-priority", type=str,
        default=",".join(DEFAULT_AST_PRIORITY),
        help="Comma-separated AST-method priority (best to worst) used to\n"
             "collapse multiple rows that share the same (species,\n"
             "antibiotic, biosample). Methods absent from this list rank\n"
             "below every listed method.\n"
             f"Default: '{','.join(DEFAULT_AST_PRIORITY)}'.",
    )
    grp_dd.add_argument(
        "--no-dedup", action="store_true", default=False,
        help="Disable AST-priority dedup entirely (legacy behaviour:\n"
             "every master row is written into the cohort TSVs).",
    )
    grp_dd.add_argument(
        "--keep-ambiguous", action="store_true", default=False,
        help="When AST priority cannot resolve a R vs S conflict (e.g. two\n"
             "disk-diffusion rows disagreeing), keep the last row in master\n"
             "order instead of discarding the biosample.\n"
             "Default: discard the biosample for that combo.",
    )

    args = ap.parse_args(argv)

    if args.no_dedup:
        ast_priority: Optional[Dict[str, int]] = None
    else:
        ast_priority = parse_ast_priority(args.ast_priority)
        if not ast_priority:
            die("--ast-priority parsed empty; pass --no-dedup to disable.")

    run(
        master=args.master,
        outdir=args.outdir,
        assemblies_root=args.assemblies_root,
        binary=args.binary,
        species=args.species,
        antibiotic=args.antibiotic,
        patric_min=args.patric_min,
        include_cabbage_enriched=args.include_cabbage_enriched,
        cabbage_enriched_min=args.cabbage_enriched_min,
        min_samples=args.min_samples,
        min_per_class=args.min_per_class,
        ast_priority=ast_priority,
        keep_ambiguous=args.keep_ambiguous,
    )


if __name__ == "__main__":
    main()
