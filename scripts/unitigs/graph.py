#!/usr/bin/env python3
"""
Step 2: Build a coloured de Bruijn graph from per-sample unitig FASTAs
and call unitig presence/absence per sample.

Uses unitig-caller >= 1.3 (Bifrost wrapper).

Input (one of):
  --indir   directory containing <isolate>/<isolate>.unitigs.fa  (subfolder layout)
            OR  <isolate>.unitigs.fa  (flat layout)
  --infile  TSV (no header): isolate<TAB>path_to_unitig_fasta

Output:
  OUTDIR/<calls_prefix>.rtab    unitig presence/absence matrix (unitigs x samples)

Optional:
  --write-graph                 also save the Bifrost graph to OUTDIR/
  --query <unitigs.fa>          query an external unitig set against the graph
"""

from __future__ import annotations

import argparse
import gzip
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

__version__ = "0.2.0"


def die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(code)


def find_unitig_fastas(indir: Path) -> List[Path]:
    """
    Locate unitig FASTAs under *indir*.

    Supports two layouts:
      flat:      indir/<isolate>.unitigs.fa
      subfolder: indir/<isolate>/<isolate>.unitigs.fa   (default from create.py)
    """
    if not indir.is_dir():
        die(f"Input directory not found: {indir}")
    files = sorted(indir.glob("*.unitigs.fa"))
    if not files:
        files = sorted(indir.glob("*/*.unitigs.fa"))
    if not files:
        files = sorted(indir.glob("*.unitigs.fa.gz"))
    if not files:
        files = sorted(indir.glob("*/*.unitigs.fa.gz"))
    if not files:
        die(f"No unitig FASTA files (*.unitigs.fa[.gz]) found in {indir}")
    return files


def isolate_name_from_unitig_path(p: Path) -> str:
    name = p.name
    for suf in (".unitigs.fa.gz", ".unitigs.fasta.gz", ".unitigs.fa", ".unitigs.fasta"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return p.stem


def read_isolate_path_tsv(tsv_path: Path) -> List[Tuple[str, Path]]:
    if not tsv_path.is_file():
        die(f"Input TSV not found: {tsv_path}")
    pairs: List[Tuple[str, Path]] = []
    with open(tsv_path, "rt", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                die(f"Invalid TSV (need 2 columns) at {tsv_path}:{i}")
            pairs.append((parts[0].strip(), Path(parts[1].strip())))
    if not pairs:
        die(f"No entries in {tsv_path}")
    return pairs


def _decompress_gz(gz_path: Path, dest_dir: Path) -> Path:
    name = gz_path.name[:-3] if gz_path.name.endswith(".gz") else gz_path.name
    out = dest_dir / name
    with gzip.open(gz_path, "rb") as fin, open(out, "wb") as fout:
        shutil.copyfileobj(fin, fout)
    return out


def _find_colours_file(prefix: Path) -> Path | None:
    """Bifrost may write .bfg_colors, .bfg_colours, or .color.bfg depending on version."""
    for suffix in (".bfg_colors", ".bfg_colours", ".color.bfg"):
        p = Path(f"{prefix}{suffix}")
        if p.exists():
            return p
    return None


def _rename_graph_files(old_prefix: Path, new_prefix: Path) -> None:
    """
    Bifrost names graph files after the refs input, not --out.
    Rename from old_prefix.* to new_prefix.* for predictable output.
    """
    for suffix in (".gfa", ".bfg_colors", ".bfg_colours", ".color.bfg"):
        src = Path(f"{old_prefix}{suffix}")
        if src.exists():
            dst = Path(f"{new_prefix}{suffix}")
            src.rename(dst)


def _extract_unitig_fasta_from_rtab(rtab_path: Path, out_fasta: Path) -> int:
    """
    Extract unitig sequences from the first column of an .rtab file and
    write them as a FASTA.  Returns the number of sequences written.

    This FASTA preserves the exact feature set used in the training matrix
    and can be supplied to ``unitig-caller --simple`` or ``--query`` to
    score new isolates against the same features.
    """
    count = 0
    with open(rtab_path, "rt") as fin, open(out_fasta, "wt") as fout:
        for line in fin:
            if count == 0:
                count += 1
                continue
            seq = line.split("\t", 1)[0]
            if seq:
                fout.write(f">unitig_{count}\n{seq}\n")
                count += 1
    print(f"[INFO] Extracted {count - 1} unitig sequences -> {out_fasta.name}")
    return count - 1


# ── Public API ──────────────────────────────────────────────────────

def run(
    *,
    indir: Path | None = None,
    infile: Path | None = None,
    outdir: Path,
    kmer_size: int = 31,
    threads: int = 1,
    query: Path | None = None,
    resume: bool = False,
    write_graph: bool = False,
    calls_prefix: str = "calls",
) -> Path:
    """
    Build coloured dBG + call unitig presence/absence.

    With unitig-caller >= 1.3 the default ``--call`` mode does build +
    query in a single step.  When *query* is supplied, a two-step
    workflow is used: ``--call --write-graph`` then ``--query``.

    Returns the path to the .rtab presence/absence matrix.
    """
    if (indir is None) == (infile is None):
        die("Provide exactly one of --indir or --infile")

    outdir.mkdir(parents=True, exist_ok=True)

    # ── collect unitig FASTA paths ──────────────────────────────────
    pairs: List[Tuple[str, Path]] = []
    if indir is not None:
        for p in find_unitig_fastas(indir):
            pairs.append((isolate_name_from_unitig_path(p), p))
        print(f"[INFO] Found {len(pairs)} unitig FASTAs in {indir}")
    else:
        pairs = read_isolate_path_tsv(infile)
        for iso, p in pairs:
            if not p.is_file():
                die(f"Unitig FASTA not found for '{iso}': {p}")
        print(f"[INFO] Found {len(pairs)} unitig FASTAs in {infile}")

    rtab_path = outdir / f"{calls_prefix}.rtab"

    if resume and rtab_path.exists() and rtab_path.stat().st_size > 0:
        print(f"[SKIP] Counts matrix already exists: {rtab_path.name}")
        # Even when resuming, ensure the feature FASTA exists so that
        # downstream validation/ML code can rely on it being present.
        unitig_fasta = outdir / f"{calls_prefix}.unitigs.fa"
        if not unitig_fasta.exists() or unitig_fasta.stat().st_size == 0:
            _extract_unitig_fasta_from_rtab(rtab_path, unitig_fasta)
        if write_graph:
            gfa = outdir / f"{calls_prefix}.gfa"
            colours = _find_colours_file(outdir / calls_prefix)
            if not (gfa.exists() and colours is not None and colours.exists()):
                print(
                    "[WARN] --resume + --write-graph requested but graph files "
                    "are missing; they will not be regenerated in resume mode."
                )
        return rtab_path

    # ── decompress gzipped unitigs if needed ────────────────────────
    tmp_decomp: Path | None = None
    resolved_paths: List[Path] = []
    for _iso, p in pairs:
        if p.name.endswith(".gz"):
            if tmp_decomp is None:
                tmp_decomp = Path(
                    tempfile.mkdtemp(dir=outdir, prefix="_decomp_")
                )
            resolved_paths.append(_decompress_gz(p, tmp_decomp))
        else:
            resolved_paths.append(p.resolve())

    refs_file = outdir / "_refs.txt"
    with open(refs_file, "wt") as fh:
        for rp in resolved_paths:
            fh.write(f"{rp}\n")

    # Bifrost names graph files after the refs input file, not --out.
    # We track this prefix so we can rename them afterwards.
    refs_graph_prefix = refs_file.with_suffix("")  # outdir/_refs

    try:
        if query is None:
            # ── Single-step: --call builds the graph and queries ────
            print(
                f"[INFO] Building graph + calling unitigs from "
                f"{len(pairs)} samples (k={kmer_size})"
            )
            cmd = [
                "unitig-caller", "--call",
                "--refs", str(refs_file),
                "--out", str(outdir / calls_prefix),
                "--kmer", str(kmer_size),
                "--threads", str(threads),
                "--rtab",
            ]
            if write_graph:
                cmd.append("--write-graph")

            try:
                subprocess.run(cmd, check=True)
            except FileNotFoundError:
                die(
                    "unitig-caller not found in PATH. "
                    "Install: conda install -c bioconda unitig-caller"
                )
            except subprocess.CalledProcessError as e:
                die(f"unitig-caller --call failed (exit {e.returncode})")

            if write_graph:
                _rename_graph_files(refs_graph_prefix, outdir / calls_prefix)

        else:
            # ── Two-step: build graph, then query external unitigs ──
            graph_prefix = outdir / "graph"

            print(
                f"[INFO] Step 2a: Building graph from "
                f"{len(pairs)} samples (k={kmer_size})"
            )
            build_cmd = [
                "unitig-caller", "--call",
                "--refs", str(refs_file),
                "--out", str(graph_prefix),
                "--kmer", str(kmer_size),
                "--threads", str(threads),
                "--write-graph",
                "--rtab",
            ]
            try:
                subprocess.run(build_cmd, check=True)
            except FileNotFoundError:
                die(
                    "unitig-caller not found in PATH. "
                    "Install: conda install -c bioconda unitig-caller"
                )
            except subprocess.CalledProcessError as e:
                die(f"unitig-caller --call (graph build) failed (exit {e.returncode})")

            # Rename graph files from _refs.* to graph.*
            _rename_graph_files(refs_graph_prefix, graph_prefix)

            colours_file = _find_colours_file(graph_prefix)
            if colours_file is None:
                die(
                    f"Graph build succeeded but colours file not found "
                    f"({graph_prefix}.<bfg_colors|color.bfg>)"
                )

            if not query.is_file():
                die(f"External query unitig FASTA not found: {query}")

            print(f"[INFO] Step 2b: Querying external unitigs: {query.name}")
            query_cmd = [
                "unitig-caller", "--query",
                "--graph", str(graph_prefix) + ".gfa",
                "--colours", str(colours_file),
                "--unitigs", str(query),
                "--out", str(outdir / calls_prefix),
                "--kmer", str(kmer_size),
                "--threads", str(threads),
                "--rtab",
            ]
            try:
                subprocess.run(query_cmd, check=True)
            except subprocess.CalledProcessError as e:
                die(f"unitig-caller --query failed (exit {e.returncode})")

    finally:
        # ── cleanup temp files ──────────────────────────────────────
        refs_file.unlink(missing_ok=True)
        if tmp_decomp is not None:
            shutil.rmtree(tmp_decomp, ignore_errors=True)

    if not rtab_path.exists():
        die(f"unitig-caller completed but {rtab_path.name} not found")

    # ── extract unitig sequences as FASTA for future querying ────
    unitig_fasta = outdir / f"{calls_prefix}.unitigs.fa"
    _extract_unitig_fasta_from_rtab(rtab_path, unitig_fasta)

    print(f"[DONE] Presence/absence matrix -> {rtab_path}")
    if write_graph:
        gfa = outdir / f"{calls_prefix}.gfa"
        colours = _find_colours_file(outdir / calls_prefix)
        saved = [p.name for p in [gfa, colours] if p is not None and p.exists()]
        if saved:
            print(f"[DONE] Graph files saved: {', '.join(saved)}")
        else:
            print("[WARN] --write-graph was set but no graph files found")
    print(f"[DONE] Unitig sequences (for future querying) -> {unitig_fasta}")

    return rtab_path


# ── CLI ─────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Step 2: Build coloured de Bruijn graph and call "
            "unitig presence/absence per sample (unitig-caller >= 1.3)."
        ),
    )
    ap.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {__version__}",
    )

    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument(
        "--indir", type=Path,
        help="Directory of *.unitigs.fa files (output of step 1).",
    )
    grp.add_argument(
        "--infile", type=Path,
        help="TSV (no header): isolate<TAB>path_to_unitig_fasta.",
    )

    ap.add_argument(
        "-o", "--outdir", required=True, type=Path,
        help="Output directory for graph files and counts matrix.",
    )
    ap.add_argument(
        "-k", "--kmer-size", type=int, default=31,
        help="k-mer size (must match step 1, default: 31).",
    )
    ap.add_argument(
        "-t", "--threads", type=int, default=1,
        help="CPU threads for unitig-caller / Bifrost.",
    )
    ap.add_argument(
        "--query", type=Path, default=None,
        help="External unitig FASTA to query against the graph "
             "(default: use the graph's own unitigs via --call).",
    )
    ap.add_argument(
        "--write-graph", action="store_true",
        help="Save the Bifrost graph (GFA + colours) to the output directory.",
    )
    ap.add_argument(
        "--resume", action="store_true",
        help="Skip if output .rtab already exists.",
    )
    ap.add_argument(
        "--calls-prefix", default="calls",
        help="Filename prefix for P/A matrix output (default: calls).",
    )

    args = ap.parse_args(argv)

    if args.threads < 1:
        die("--threads must be >= 1")

    run(
        indir=args.indir,
        infile=args.infile,
        outdir=args.outdir,
        kmer_size=args.kmer_size,
        threads=args.threads,
        query=args.query,
        resume=args.resume,
        write_graph=args.write_graph,
        calls_prefix=args.calls_prefix,
    )


if __name__ == "__main__":
    main()
