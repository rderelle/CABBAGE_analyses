"""
Threshold sweep across all representations / species.

For each ``<species>/<representation>`` under a representations root, this
script reads the already-computed per-feature ``*stats.tsv`` (one line per
collapsed pattern / gene cluster) and counts how many features would
remain at different ``--min-present`` / ``--min-absent`` cut-offs.  The
goal is to give you a quick answer to *"what do we lose if we re-process
at 5/5 or 10/10?"* **without** re-running the patterns pipeline on the
giant rtab/tsv inputs.

What it reuses
--------------
* ``<rep>/patterns/patterns.pattern_stats.tsv`` (unitigs)
* ``<rep>/matrix/snp_matrix.pattern_stats.tsv`` (variants)
* ``<rep>/gene_pa_matrix.pattern_stats.tsv``    (gene_pa)
* ``<rep>/gene_cn_matrix.cluster_stats.tsv``    (gene_cn)

Each row already carries a ``prevalence`` integer (R+S count of "1"s in
the sample column).  The sample count comes from the sibling
``summary.txt``.  A feature passes ``(min_present, min_absent)`` iff:

    prevalence >= min_present  AND  (n_samples - prevalence) >= min_absent

Important caveat
----------------
The on-disk stats files are produced **after** the original pipeline's
``--min-present 2 --min-absent 2`` filter and the pattern-collapse step.
So this sweep can only **tighten** thresholds (≥ 2), and the "kept
underlying units" column counts unitigs/SNPs/genes **after** collapsing.
Lower thresholds (1/1 or 0/0) would require re-running the pipeline from
the raw rtab.

Output
------
``threshold_sweep.tsv`` (one row per species × rep × threshold pair) plus
a printed markdown table per representation, grouped by species.
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

log = logging.getLogger("threshold_sweep")

# ── per-representation file layout ──────────────────────────────────────

@dataclass(frozen=True)
class RepLayout:
    """Where to find the stats + summary file for one representation."""
    name: str
    stats_relpath: str         # relative to <species>/<rep>
    summary_relpath: str
    feature_label: str          # "patterns", "patterns", "patterns", "clusters"
    unit_label: str             # "unitigs", "SNPs", "genes", "genes"
    n_units_column: str         # column name in stats.tsv
    # Fallback: read sample count from the first line of this rtab when the
    # summary.txt is an older format that omits the "Samples (columns):" line.
    rtab_relpath: Optional[str] = None


REP_LAYOUTS: List[RepLayout] = [
    RepLayout(
        name="unitigs",
        stats_relpath="patterns/patterns.pattern_stats.tsv",
        summary_relpath="patterns/patterns.summary.txt",
        feature_label="patterns",
        unit_label="unitigs",
        n_units_column="n_unitigs_in_pattern",
        rtab_relpath="patterns/patterns.rtab",
    ),
    RepLayout(
        name="variants",
        stats_relpath="matrix/snp_matrix.pattern_stats.tsv",
        summary_relpath="matrix/snp_matrix.summary.txt",
        feature_label="patterns",
        unit_label="SNPs",
        n_units_column="n_snps_in_pattern",
        rtab_relpath=None,  # variants summary always has the line
    ),
    RepLayout(
        name="gene_pa",
        stats_relpath="gene_pa_matrix.pattern_stats.tsv",
        summary_relpath="gene_pa_matrix.summary.txt",
        feature_label="patterns",
        unit_label="genes",
        n_units_column="n_genes_in_pattern",
        rtab_relpath="gene_pa_matrix.rtab",
    ),
    RepLayout(
        name="gene_cn",
        stats_relpath="gene_cn_matrix.cluster_stats.tsv",
        summary_relpath="gene_cn_matrix.summary.txt",
        feature_label="clusters",
        unit_label="genes",
        n_units_column="n_genes",
        rtab_relpath=None,  # gene_cn has no rtab; summary has Samples line
    ),
]

# Matches "Samples (columns):  15555" / "Samples (isolates):    15555" etc.
_SAMPLES_RE = re.compile(
    r"^\s*Samples\s*\([^)]+\)\s*:\s*([0-9][0-9,]*)\s*$",
    re.MULTILINE,
)


# ── core ────────────────────────────────────────────────────────────────

@dataclass
class SweepInputs:
    species: str
    representation: str
    n_samples: int
    prevalences: List[int]
    units_per_feature: List[int]
    feature_label: str
    unit_label: str

    @property
    def baseline_features(self) -> int:
        return len(self.prevalences)

    @property
    def baseline_units(self) -> int:
        return int(sum(self.units_per_feature))


def _parse_n_samples(summary_path: Path) -> Optional[int]:
    try:
        text = summary_path.read_text()
    except OSError:
        return None
    m = _SAMPLES_RE.search(text)
    if not m:
        return None
    return int(m.group(1).replace(",", ""))


def _parse_n_samples_from_rtab_header(rtab_path: Path) -> Optional[int]:
    """Count sample IDs in the first line of an rtab (patterns × samples).

    The header is ``pattern_id<TAB>SAMPLE1<TAB>SAMPLE2 …`` so the sample
    count is ``NF - 1``.  We read **only** the first line — these files
    can be tens of GB but the header is one line, so this is essentially
    free.  Used as a fallback when the rep's older ``summary.txt``
    doesn't have a ``Samples (columns):`` line.
    """
    try:
        with open(rtab_path) as fh:
            header = fh.readline()
    except OSError:
        return None
    if not header:
        return None
    nf = header.count("\t") + 1
    if nf <= 1:
        return None
    return nf - 1


def _read_stats_tsv(stats_path: Path, n_units_column: str) -> Tuple[List[int], List[int]]:
    """Stream the stats TSV, returning (prevalence, n_units_per_feature) lists."""
    prevs: List[int] = []
    units: List[int] = []
    with open(stats_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if "prevalence" not in reader.fieldnames or n_units_column not in reader.fieldnames:
            raise ValueError(
                f"{stats_path}: missing expected columns "
                f"(have {reader.fieldnames}, need 'prevalence' + {n_units_column!r})"
            )
        for row in reader:
            prevs.append(int(row["prevalence"]))
            units.append(int(row[n_units_column]))
    return prevs, units


def _load_inputs(
    species_dir: Path,
    layout: RepLayout,
) -> Optional[SweepInputs]:
    rep_dir = species_dir / layout.name
    stats = rep_dir / layout.stats_relpath
    summary = rep_dir / layout.summary_relpath
    if not stats.exists():
        log.info("  skip %s/%s — no stats at %s", species_dir.name, layout.name, stats)
        return None
    n_samples = _parse_n_samples(summary)
    if n_samples is None and layout.rtab_relpath:
        rtab_path = rep_dir / layout.rtab_relpath
        if rtab_path.exists():
            n_samples = _parse_n_samples_from_rtab_header(rtab_path)
            if n_samples is not None:
                log.info(
                    "  %s/%s — sample count via rtab header (%d) "
                    "(older summary format)",
                    species_dir.name, layout.name, n_samples,
                )
    if n_samples is None:
        log.warning(
            "  %s/%s — could not determine sample count "
            "(checked summary %s and rtab fallback)",
            species_dir.name, layout.name, summary,
        )
        return None
    log.info("  reading %s/%s (%s)", species_dir.name, layout.name, stats.name)
    prevs, units = _read_stats_tsv(stats, layout.n_units_column)
    return SweepInputs(
        species=species_dir.name,
        representation=layout.name,
        n_samples=n_samples,
        prevalences=prevs,
        units_per_feature=units,
        feature_label=layout.feature_label,
        unit_label=layout.unit_label,
    )


def _evaluate(
    s: SweepInputs,
    min_present: int,
    min_absent: int,
) -> dict:
    n_kept_feat = 0
    n_kept_units = 0
    n = s.n_samples
    # Single pass — keeps memory tight even for unitig stats with >1M rows.
    for p, u in zip(s.prevalences, s.units_per_feature):
        if p >= min_present and (n - p) >= min_absent:
            n_kept_feat += 1
            n_kept_units += u
    baseline_feat = s.baseline_features
    baseline_units = s.baseline_units
    return {
        "species": s.species,
        "representation": s.representation,
        "n_samples": s.n_samples,
        "min_present": min_present,
        "min_absent": min_absent,
        "feature_label": s.feature_label,
        "unit_label": s.unit_label,
        "baseline_features": baseline_feat,
        "kept_features": n_kept_feat,
        "dropped_features": baseline_feat - n_kept_feat,
        "kept_features_pct": (100.0 * n_kept_feat / baseline_feat) if baseline_feat else 0.0,
        "baseline_units": baseline_units,
        "kept_units": n_kept_units,
        "dropped_units": baseline_units - n_kept_units,
        "kept_units_pct": (100.0 * n_kept_units / baseline_units) if baseline_units else 0.0,
    }


# ── pair parsing ────────────────────────────────────────────────────────

def _parse_pairs(raw: str) -> List[Tuple[int, int]]:
    """Accept ``"2,5,10"`` (mp==ma pairs) or ``"2:2,3:3,5:10"`` (explicit)."""
    pairs: List[Tuple[int, int]] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" in token:
            mp_s, ma_s = token.split(":", 1)
            pairs.append((int(mp_s), int(ma_s)))
        else:
            t = int(token)
            pairs.append((t, t))
    return pairs


# ── writers ─────────────────────────────────────────────────────────────

TSV_FIELDS = [
    "species", "representation", "n_samples",
    "min_present", "min_absent",
    "feature_label", "unit_label",
    "baseline_features", "kept_features", "dropped_features", "kept_features_pct",
    "baseline_units", "kept_units", "dropped_units", "kept_units_pct",
]


def _write_tsv(rows: Iterable[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TSV_FIELDS, delimiter="\t")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in TSV_FIELDS})


def _print_markdown(rows: List[dict], pairs: List[Tuple[int, int]]) -> None:
    """Pretty per-rep table grouped by species, showing one row per (mp, ma)."""
    by_rep: dict[str, List[dict]] = {}
    for r in rows:
        by_rep.setdefault(r["representation"], []).append(r)

    for rep_name in sorted(by_rep):
        rep_rows = by_rep[rep_name]
        # group rows by species, preserving threshold order
        by_sp: dict[str, dict[Tuple[int, int], dict]] = {}
        for r in rep_rows:
            by_sp.setdefault(r["species"], {})[(r["min_present"], r["min_absent"])] = r

        print(f"\n## {rep_name}\n")
        header = (
            "| species | n_samples | baseline | "
            + " | ".join(f"{mp}/{ma}" for mp, ma in pairs)
            + " |"
        )
        sep = "|" + "---|" * (3 + len(pairs))
        print(header)
        print(sep)
        for species in sorted(by_sp):
            sp_rows = by_sp[species]
            any_row = next(iter(sp_rows.values()))
            cells = [
                species,
                f"{any_row['n_samples']:,}",
                f"{any_row['baseline_features']:,} {any_row['feature_label']}",
            ]
            for mp, ma in pairs:
                if (mp, ma) in sp_rows:
                    r = sp_rows[(mp, ma)]
                    cells.append(
                        f"{r['kept_features']:,} ({r['kept_features_pct']:.1f}%)"
                    )
                else:
                    cells.append("—")
            print("| " + " | ".join(cells) + " |")


# ── CLI ─────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="threshold_sweep",
        description=(
            "Sweep --min-present / --min-absent thresholds across already-"
            "computed pattern stats files.  Fast: reads one TSV per "
            "(species, representation), single integer scan per pair."
        ),
    )
    p.add_argument(
        "--representations-dir",
        type=Path,
        default=Path("/projects/b35bt/public/mnsubuga/representations"),
        help="Root directory containing <species>/<representation>/ subdirs.",
    )
    p.add_argument(
        "--out", type=Path, default=Path("threshold_sweep.tsv"),
        help="Path to the output TSV (default: ./threshold_sweep.tsv).",
    )
    p.add_argument(
        "--thresholds", default="2,3,5,10,20",
        help="Threshold pairs.  Either symmetric ints (e.g. '2,5,10' means "
        "(2,2),(5,5),(10,10)) or explicit ':' pairs (e.g. '2:2,5:5,5:10').",
    )
    p.add_argument(
        "--species", default=None,
        help="Optional comma-separated species filter (default: all found).",
    )
    p.add_argument(
        "--reps", default=None,
        help=f"Optional comma-separated rep filter; choices: "
        f"{','.join(l.name for l in REP_LAYOUTS)}.",
    )
    p.add_argument(
        "--no-markdown", action="store_true",
        help="Suppress the printed markdown summary.",
    )
    p.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    pairs = _parse_pairs(args.thresholds)
    if not pairs:
        raise SystemExit("No threshold pairs parsed — see --thresholds help.")
    log.info("Threshold pairs: %s", pairs)

    root = args.representations_dir
    if not root.is_dir():
        raise SystemExit(f"No such directory: {root}")

    species_filter = set(s.strip() for s in args.species.split(",")) if args.species else None
    rep_filter = set(s.strip() for s in args.reps.split(",")) if args.reps else None

    species_dirs = sorted(
        d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")
    )
    if species_filter:
        species_dirs = [d for d in species_dirs if d.name in species_filter]

    layouts = [l for l in REP_LAYOUTS if (rep_filter is None or l.name in rep_filter)]

    log.info(
        "Sweeping %d species × %d representations",
        len(species_dirs), len(layouts),
    )

    all_rows: List[dict] = []
    skipped: List[str] = []
    for sp in species_dirs:
        log.info("=== %s ===", sp.name)
        for layout in layouts:
            inputs = _load_inputs(sp, layout)
            if inputs is None:
                skipped.append(f"{sp.name}/{layout.name}")
                continue
            for mp, ma in pairs:
                all_rows.append(_evaluate(inputs, mp, ma))
            # release per-rep memory before the next one (unitigs can be 1M+ rows)
            del inputs

    if not all_rows:
        log.error("No rows produced — nothing matched the filters.")
        return 1

    _write_tsv(all_rows, args.out)
    log.info("Wrote %s (%d rows)", args.out, len(all_rows))
    if skipped:
        log.info("Skipped (missing stats): %s", ", ".join(skipped))

    if not args.no_markdown:
        _print_markdown(all_rows, pairs)

    return 0


if __name__ == "__main__":
    sys.exit(main())
