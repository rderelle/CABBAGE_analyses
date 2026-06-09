"""
YAML-driven experiment configuration for the AMR benchmark pipeline.

Loads, validates, and provides typed access to experiment settings including
species, antibiotic, data representations, models, CV strategies, and metrics.
"""

from __future__ import annotations

import copy
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

REQUIRED_TOP_KEYS = {"experiment", "data", "cv", "models", "evaluation"}

VALID_CV_STRATEGIES = {"random", "lineage_aware", "phylogeny_aware"}
VALID_METRICS = {
    "accuracy", "precision", "recall", "f1", "f1_macro",
    "auroc", "auprc", "mcc", "specificity",
}
VALID_RESAMPLING = {None, "smote", "undersample"}


@dataclass
class RepresentationConfig:
    """
    One genomic feature matrix for benchmarking.

    ``name`` is arbitrary but is written to ``master_log.tsv`` and plots as the
    ``representation`` column — use it consistently (e.g. ``variants`` for the
    SNP/indel matrix from the variants output folder, ``unitigs``, ``gene_pa``).
    Legacy configs may still use ``name: snps`` with a path under ``snps/``;
    the loader treats all matrices the same (sample × feature TSV).
    """
    name: str
    path: str

    def resolved_path(self, base: pathlib.Path) -> pathlib.Path:
        p = pathlib.Path(self.path)
        return p if p.is_absolute() else base / p


@dataclass
class PhenotypeConfig:
    path: str
    label_column: str = "phenotype"
    positive_class: str = "resistant"

    def resolved_path(self, base: pathlib.Path) -> pathlib.Path:
        p = pathlib.Path(self.path)
        return p if p.is_absolute() else base / p


@dataclass
class ClusterConfig:
    path: str
    id_column: str = "Taxon"
    cluster_column: str = "Cluster"

    def resolved_path(self, base: pathlib.Path) -> pathlib.Path:
        p = pathlib.Path(self.path)
        return p if p.is_absolute() else base / p


@dataclass
class ModelConfig:
    name: str
    type: str  # "sklearn" or "external"
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentConfig:
    """Full experiment configuration parsed from YAML."""

    name: str
    species: str
    antibiotic: str
    random_seed: int

    representations: List[RepresentationConfig]
    phenotype: PhenotypeConfig
    clusters: Optional[ClusterConfig]

    n_folds: int
    cv_strategies: List[str]

    models: List[ModelConfig]

    metrics: List[str]
    resampling: Optional[str]

    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def base_dir(self) -> pathlib.Path:
        """Return directory containing the YAML file, or cwd if loaded from dict."""
        return self.raw.get("_base_dir", pathlib.Path.cwd())


def _validate(raw: Dict[str, Any]) -> None:
    missing = REQUIRED_TOP_KEYS - set(raw.keys())
    if missing:
        raise ValueError(f"Config missing required sections: {missing}")

    for strat in raw["cv"].get("strategies", []):
        if strat not in VALID_CV_STRATEGIES:
            raise ValueError(
                f"Unknown CV strategy '{strat}'. Choose from {VALID_CV_STRATEGIES}"
            )

    for m in raw["evaluation"].get("metrics", []):
        if m not in VALID_METRICS:
            raise ValueError(
                f"Unknown metric '{m}'. Choose from {VALID_METRICS}"
            )

    resamp = raw["evaluation"].get("resampling")
    if resamp not in VALID_RESAMPLING:
        raise ValueError(
            f"Unknown resampling '{resamp}'. Choose from {VALID_RESAMPLING}"
        )


def load_config(path: str | pathlib.Path) -> ExperimentConfig:
    """Load and validate a YAML experiment config file."""
    path = pathlib.Path(path)
    with open(path) as fh:
        raw = yaml.safe_load(fh)

    raw["_base_dir"] = path.resolve().parent
    return parse_config(raw)


def parse_config(raw: Dict[str, Any]) -> ExperimentConfig:
    """Parse a raw dict (already loaded from YAML) into ExperimentConfig."""
    _validate(raw)

    exp = raw["experiment"]
    data = raw["data"]
    cv = raw["cv"]
    models_raw = raw["models"]
    evaluation = raw["evaluation"]

    representations = [
        RepresentationConfig(name=r["name"], path=r["path"])
        for r in data["representations"]
    ]

    phenotype = PhenotypeConfig(
        path=data["phenotype"]["path"],
        label_column=data["phenotype"].get("label_column", "phenotype"),
        positive_class=data["phenotype"].get("positive_class", "resistant"),
    )

    clusters = None
    if "clusters" in data and data["clusters"]:
        c = data["clusters"]
        clusters = ClusterConfig(
            path=c["path"],
            id_column=c.get("id_column", "Taxon"),
            cluster_column=c.get("cluster_column", "Cluster"),
        )

    models = [
        ModelConfig(
            name=m["name"],
            type=m.get("type", "sklearn"),
            params=m.get("params", {}),
        )
        for m in models_raw
    ]

    return ExperimentConfig(
        name=exp["name"],
        species=exp["species"],
        antibiotic=exp["antibiotic"],
        random_seed=exp.get("random_seed", 42),
        representations=representations,
        phenotype=phenotype,
        clusters=clusters,
        n_folds=cv.get("n_folds", 10),
        cv_strategies=cv.get("strategies", ["random"]),
        models=models,
        metrics=evaluation.get("metrics", list(VALID_METRICS)),
        resampling=evaluation.get("resampling"),
        raw=copy.deepcopy(raw),
    )
