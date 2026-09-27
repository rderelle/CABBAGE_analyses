"""
ResFinder wrapper for the AMR benchmark pipeline.

ResFinder is a database-based tool (no training).  For each isolate in
the test set it:
  1. Runs ResFinder on the assembly to detect resistance genes + point mutations
  2. Parses the pheno_table.txt or JSON for per-antibiotic R/S calls
  3. Returns predictions for evaluation

Invocation (per the official docs, https://pypi.org/project/resfinder/):
  python -m resfinder -o outdir -s "Escherichia coli" -l 0.6 -t 0.8 \
      --acquired --point -ifa assembly.fa

ResFinder only accepts uncompressed FASTA; gzipped files must be
decompressed before passing them in.

There are two modes of operation:
  A) **Pre-cached** (recommended): Run resfinder_prerun.py once per species
     on the HPC.  The wrapper reads cached per-antibiotic predictions at
     benchmark time — no ResFinder install needed.
  B) **Live**: If no cache is provided, the wrapper decompresses + calls
     ResFinder per assembly at predict time (slow, needs install + DBs).

Config params (in the YAML models section):
  cache_dir      : path to pre-run cache (from resfinder_prerun.py)
  species        : full scientific name (e.g. "escherichia coli")
  antibiotic     : antibiotic to evaluate (must match ResFinder naming)
  min_cov        : minimum breadth-of-coverage, 0-1 (default 0.6)
  threshold      : minimum identity, 0-1 (default 0.8)
  point          : also run PointFinder for chromosomal mutations (default true)
  db_res_path    : path to resfinder_db (or set CGE_RESFINDER_RESGENE_DB env)
  db_point_path  : path to pointfinder_db (or set CGE_RESFINDER_RESPOINT_DB env)
  conda_env      : optional conda env name to activate before running
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .base import BaseModel
from .registry import register

log = logging.getLogger(__name__)


def _normalize_ab(name: str) -> str:
    """Collapse an antibiotic name to a separator-insensitive lookup key.

    The benchmark cohort files name antibiotics with underscores
    (``amoxicillin_clavulanic_acid``, ``nalidixic_acid``), whereas the
    ResFinder pre-run cache uses ResFinder's own spelling with ``+`` and
    spaces (``amoxicillin+clavulanic acid``, ``nalidixic acid``).  A plain
    string compare therefore misses every combination / multi-word drug and
    silently returns an all-susceptible placeholder.  Stripping every
    non-alphanumeric character and lower-casing makes the two spellings
    match without a hand-maintained alias table.
    """
    return re.sub(r"[^a-z0-9]", "", name.lower())


# Cohort drugs ResFinder never emits as phenotype column names, but for which
# it reports the same biology under another antimicrobial (confirmed for
# S. aureus: methicillin/oxacillin absent; MRSA via cefoxitin + mecA).
# Keys/values are normalized via _normalize_ab.
_RESFINDER_DRUG_ALIASES: dict[str, str] = {
    "methicillin": "cefoxitin",
    "oxacillin": "cefoxitin",
}


def _resolve_ab(name: str) -> str:
    """Normalized antibiotic key, with MRSA surrogate aliases applied."""
    key = _normalize_ab(name)
    return _RESFINDER_DRUG_ALIASES.get(key, key)


def _decompress_if_gzipped(assembly: str, tmpdir: str) -> str:
    """If the assembly is .gz, decompress to tmpdir and return new path."""
    if assembly.endswith(".gz"):
        out = Path(tmpdir) / Path(assembly).stem
        with gzip.open(assembly, "rb") as fin, open(out, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        return str(out)
    return assembly


def _parse_json_phenotypes(json_path: Path) -> Dict[str, bool]:
    """
    Parse the ResFinder JSON output.
    Returns {antibiotic_name_lower: True/False} for amr_resistant.
    """
    with open(json_path) as fh:
        data = json.load(fh)

    result: Dict[str, bool] = {}
    for atb_name, entry in data.get("phenotypes", {}).items():
        result[atb_name.lower()] = bool(entry.get("amr_resistant", False))
    return result


def _parse_pheno_table(pheno_path: Path) -> Dict[str, str]:
    """
    Parse pheno_table.txt.
    Returns {antibiotic_lower: "Resistant" or "No resistance"}.
    Lines starting with '#' are comments/header.
    Format: Antimicrobial<TAB>Class<TAB>WGS-predicted phenotype<TAB>Match<TAB>Genetic background
    """
    result: Dict[str, str] = {}
    with open(pheno_path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                atb = parts[0].strip().lower()
                phenotype = parts[2].strip()
                result[atb] = phenotype
    return result


@register("resfinder")
class ResFinderModel(BaseModel):
    """
    Wrapper that runs ResFinder on assemblies and returns R/S predictions.

    Since ResFinder is deterministic (no training), fit() is a no-op and
    predict() uses cached or live results.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)
        self._cache_dir = self.params.get("cache_dir", "")
        self._species = self.params.get("species", "")
        self._min_cov = self.params.get("min_cov", 0.6)
        self._threshold = self.params.get("threshold", 0.8)
        self._point = self.params.get("point", True)
        self._db_res_path = self.params.get("db_res_path", "")
        self._db_point_path = self.params.get("db_point_path", "")
        self._conda_env = self.params.get("conda_env", None)
        self._antibiotic = self.params.get("antibiotic", "")
        self._assembly_paths: Dict[str, str] = {}
        self._cached_predictions: Dict[str, int] = {}

    def model_name(self) -> str:
        return "resfinder"

    def set_assembly_paths(self, paths: Dict[str, str]) -> None:
        self._assembly_paths = paths

    def _load_cache(self) -> None:
        """Load pre-run predictions from resfinder_predictions.tsv.

        The prerun TSV has one row per (sample, antibiotic) with columns:
          sample_id, antibiotic, class, phenotype, match, genetic_background, status
        We filter to the target antibiotic and map phenotype -> 0/1.
        """
        if not self._cache_dir:
            return
        summary = Path(self._cache_dir) / "resfinder_predictions.tsv"
        if not summary.exists():
            log.warning("Cache dir set but %s not found", summary)
            return

        target = _resolve_ab(self._antibiotic)
        count = 0
        with open(summary) as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                atb = _normalize_ab(row.get("antibiotic", ""))
                if target and atb != target:
                    continue
                phenotype = row.get("phenotype", "").strip()
                self._cached_predictions[row["sample_id"]] = (
                    1 if phenotype == "Resistant" else 0
                )
                count += 1

        log.info("Loaded %d cached ResFinder predictions for antibiotic='%s'",
                 count, self._antibiotic)

    def fit(self, X, y, **kwargs) -> None:
        """No-op: ResFinder is database-based, no training required."""
        self._assembly_paths = kwargs.get("assembly_paths", self._assembly_paths)
        if not self._cached_predictions:
            self._load_cache()

    def predict(self, X, **kwargs) -> np.ndarray:
        """
        Return R/S predictions for the test set.

        If a cache directory was provided and populated, predictions are read
        from there.  Otherwise falls back to live invocation (or zeros if
        ResFinder is not available).
        """
        sample_ids: Optional[List[str]] = kwargs.get("sample_ids")
        n = X.shape[0]

        if self._cached_predictions and sample_ids:
            preds = np.zeros(n, dtype=int)
            hits = 0
            for i, sid in enumerate(sample_ids):
                if sid in self._cached_predictions:
                    preds[i] = self._cached_predictions[sid]
                    hits += 1
            if hits > 0:
                log.info("ResFinder: %d/%d predictions from cache", hits, n)
                return preds
            log.warning("Cache loaded but no sample_ids matched")

        if self._assembly_paths and sample_ids:
            return self._predict_live(sample_ids)

        log.warning(
            "ResFinder: no cache match and no assembly_paths. "
            "Returning all-susceptible (0) placeholder."
        )
        return np.zeros(n, dtype=int)

    def _predict_live(self, sample_ids: List[str]) -> np.ndarray:
        """Run ResFinder on assemblies at predict time (slow path)."""
        preds = np.zeros(len(sample_ids), dtype=int)
        for i, sid in enumerate(sample_ids):
            asm = self._assembly_paths.get(sid)
            if not asm or not Path(asm).exists():
                continue
            with tempfile.TemporaryDirectory() as tmpdir:
                resistant = self._run_resfinder_on_assembly(asm, tmpdir)
                preds[i] = int(resistant)
        return preds

    def _build_cmd(self, fasta_path: str, out_dir: str) -> List[str]:
        """Build the ResFinder command list."""
        cmd = [
            "python", "-m", "resfinder",
            "-ifa", fasta_path,
            "-o", out_dir,
            "-s", self._species,
            "-l", str(self._min_cov),
            "-t", str(self._threshold),
            "--acquired",
        ]
        if self._point:
            cmd.append("--point")
        if self._db_res_path:
            cmd.extend(["-db_res", self._db_res_path])
        if self._db_point_path:
            cmd.extend(["-db_point", self._db_point_path])
        if self._conda_env:
            cmd = ["conda", "run", "-n", self._conda_env, "--no-banner"] + cmd
        return cmd

    def _run_resfinder_on_assembly(self, assembly: str, tmp_dir: str) -> bool:
        """Run ResFinder on a single assembly. Returns True if resistant."""
        fasta = _decompress_if_gzipped(assembly, tmp_dir)
        cmd = self._build_cmd(fasta, tmp_dir)

        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True,
                           timeout=600)
        except (subprocess.CalledProcessError, FileNotFoundError,
                subprocess.TimeoutExpired) as e:
            log.debug("ResFinder failed for %s: %s", assembly, e)
            return False

        return self._check_resistance(Path(tmp_dir))

    def _check_resistance(self, out_dir: Path) -> bool:
        """Check ResFinder output for resistance to target antibiotic."""
        target = _resolve_ab(self._antibiotic) if self._antibiotic else ""

        json_files = list(out_dir.glob("*.json"))
        if json_files:
            phenotypes = _parse_json_phenotypes(json_files[0])
            if target:
                for name, val in phenotypes.items():
                    if _normalize_ab(name) == target:
                        return bool(val)
                return False
            return any(phenotypes.values())

        pheno_file = out_dir / "pheno_table.txt"
        if pheno_file.exists():
            phenotypes = _parse_pheno_table(pheno_file)
            if target:
                for name, val in phenotypes.items():
                    if _normalize_ab(name) == target:
                        return val == "Resistant"
                return False
            return any(v == "Resistant" for v in phenotypes.values())

        return False

    def predict_proba(self, X) -> np.ndarray:
        raise NotImplementedError("ResFinder does not provide probability scores")
