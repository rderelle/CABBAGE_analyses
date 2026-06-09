"""
AMRrules wrapper for the AMR benchmark pipeline.

AMRrules is a rules-based tool (no training) that interprets AMRFinderPlus
genotype output using organism-specific curated rules.  Unlike database-only
tools like ResFinder which equate gene presence with resistance, AMRrules
applies expert-curated logic to translate genotype into phenotype predictions
(clinical category S/I/R and wildtype/nonwildtype).

For each isolate in the test set it looks up the pre-computed AMRrules
genome summary and returns a binary resistant/susceptible prediction.

The wrapper supports two prediction strategies (set via ``prediction_mode``):

  - ``clinical_category`` (default): Uses S/I/R calls.
        R or I  →  resistant (1)
        S or -  →  susceptible (0)

  - ``phenotype``: Uses wildtype/nonwildtype calls.
        nonwildtype  →  resistant (1)
        wildtype or - →  susceptible (0)

Drug matching: The wrapper first looks for exact drug name matches, then
falls back to drug class matching.  Entries with drug ``(all)`` are treated
as class-level predictions and matched via the drug class column.

Config params (in the YAML models section):
    cache_dir   : path to amrrules_predictions.tsv (from build_amrrules_cache.py)
    antibiotic  : target antibiotic name
    drug_class  : optional drug class name for fallback matching
    prediction_mode : "clinical_category" (default) or "phenotype"
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .base import BaseModel
from .registry import register

log = logging.getLogger(__name__)


DRUG_TO_CLASS = {
    "ciprofloxacin": "fluoroquinolone antibiotic",
    "levofloxacin": "fluoroquinolone antibiotic",
    "moxifloxacin": "fluoroquinolone antibiotic",
    "norfloxacin": "fluoroquinolone antibiotic",
    "ofloxacin": "fluoroquinolone antibiotic",
    "ampicillin": "penicillin beta-lactam",
    "amoxicillin": "penicillin beta-lactam",
    "methicillin": "penicillin beta-lactam",
    "gentamicin": "aminoglycoside antibiotic",
    "tobramycin": "aminoglycoside antibiotic",
    "amikacin": "aminoglycoside antibiotic",
    "erythromycin": "macrolide antibiotic",
    "azithromycin": "macrolide antibiotic",
    "tetracycline": "tetracycline antibiotic",
    "trimethoprim": "diaminopyrimidine antibiotic",
    "chloramphenicol": "phenicol antibiotic",
    "rifampin": "rifamycin antibiotic",
    "isoniazid": "isoniazid",
}


@register("amrrules")
class AMRrulesModel(BaseModel):
    """
    Wrapper that reads AMRrules genome summary predictions.

    Since AMRrules is deterministic (pre-computed), fit() is a no-op and
    predict() reads from the cache.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        super().__init__(params)
        self._cache_dir = self.params.get("cache_dir", "")
        self._antibiotic = self.params.get("antibiotic", "").lower().strip()
        self._drug_class = self.params.get("drug_class", "").lower().strip()
        self._prediction_mode = self.params.get("prediction_mode", "clinical_category")
        self._cached_predictions: Dict[str, int] = {}

        if not self._drug_class and self._antibiotic in DRUG_TO_CLASS:
            self._drug_class = DRUG_TO_CLASS[self._antibiotic]

    def model_name(self) -> str:
        return "amrrules"

    def _load_cache(self) -> None:
        if not self._cache_dir:
            return
        summary = Path(self._cache_dir) / "amrrules_predictions.tsv"
        if not summary.exists():
            log.warning("Cache dir set but %s not found", summary)
            return

        target_drug = self._antibiotic
        target_class = self._drug_class

        drug_hits: Dict[str, int] = {}
        class_hits: Dict[str, int] = {}

        with open(summary) as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                sid = row["sample_id"]
                drug = row.get("drug", "").lower().strip()
                drug_class = row.get("drug_class", "").lower().strip()

                if self._prediction_mode == "phenotype":
                    pheno = row.get("phenotype", "-").strip().lower()
                    pred = 1 if pheno == "nonwildtype" else 0
                else:
                    cat = row.get("clinical_category", "-").strip().upper()
                    pred = 1 if cat in ("R", "I") else 0

                if target_drug and drug == target_drug:
                    drug_hits[sid] = max(drug_hits.get(sid, 0), pred)
                elif drug == "(all)" and target_class and drug_class == target_class:
                    class_hits[sid] = max(class_hits.get(sid, 0), pred)
                elif target_class and drug_class == target_class:
                    class_hits[sid] = max(class_hits.get(sid, 0), pred)

        for sid, pred in class_hits.items():
            if sid not in drug_hits:
                drug_hits[sid] = pred

        self._cached_predictions = drug_hits

        n_resistant = sum(1 for v in drug_hits.values() if v == 1)
        log.info(
            "Loaded %d AMRrules predictions for '%s' (class='%s'): "
            "%d resistant, %d susceptible",
            len(drug_hits), self._antibiotic, self._drug_class,
            n_resistant, len(drug_hits) - n_resistant,
        )

    def fit(self, X, y, **kwargs) -> None:
        """No-op: AMRrules is rules-based, no training required."""
        if not self._cached_predictions:
            self._load_cache()

    def predict(self, X, **kwargs) -> np.ndarray:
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
                log.info("AMRrules: %d/%d predictions from cache", hits, n)
                return preds
            log.warning("Cache loaded but no sample_ids matched")

        log.warning(
            "AMRrules: no cache match. "
            "Returning all-susceptible (0) placeholder."
        )
        return np.zeros(n, dtype=int)

    def predict_proba(self, X) -> np.ndarray:
        raise NotImplementedError("AMRrules does not provide probability scores")
