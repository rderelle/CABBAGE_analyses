"""
Map a benchmark model name to the right SHAP engine.

The router is intentionally tiny — model identity → engine identifier —
so the orchestration loop in :mod:`explain` can stay declarative.
"""

from __future__ import annotations

from typing import Dict, FrozenSet

# Engine identifiers used everywhere else (manifest, npz meta, CLI override):
ENGINE_TREE = "tree"
ENGINE_LINEAR = "linear"
ENGINE_KERNEL = "kernel"
ENGINE_KOVER_RULES = "kover_rules"
ENGINE_LIME = "lime"  # opt-in, deferred to v2

KNOWN_ENGINES: FrozenSet[str] = frozenset({
    ENGINE_TREE, ENGINE_LINEAR, ENGINE_KERNEL, ENGINE_KOVER_RULES, ENGINE_LIME,
})

#: Canonical mapping.  Models not listed raise from :func:`route_model`.
_MODEL_TO_ENGINE: Dict[str, str] = {
    # Tree-based — exact polynomial-time TreeExplainer.
    "random_forest": ENGINE_TREE,
    "xgboost": ENGINE_TREE,
    "lightgbm": ENGINE_TREE,
    "gradient_boosting": ENGINE_TREE,

    # Linear — exact matrix-multiply LinearExplainer.
    "logistic_regression": ENGINE_LINEAR,
    "sgd_log_loss": ENGINE_LINEAR,

    # No native SHAP support — sampled KernelExplainer fallback.
    "hist_gradient_boosting": ENGINE_KERNEL,
    "mlp": ENGINE_KERNEL,
    "svm": ENGINE_KERNEL,

    # Kover SCM is inherently interpretable; we read the rules JSON.
    "kover": ENGINE_KOVER_RULES,
}

#: Models we explicitly know we cannot explain (rule catalogs etc.).
_UNSUPPORTED: FrozenSet[str] = frozenset({"resfinder", "amrrules"})


def route_model(model_name: str, override: str | None = None) -> str:
    """Return the engine to use for ``model_name``.

    ``override`` (if provided) wins as long as it's a known engine.  This
    lets users pin ``--engine kernel`` to sanity-check a tree model
    against the sampled engine, or force ``--engine lime`` for a single
    combo.
    """
    if override:
        if override not in KNOWN_ENGINES:
            raise ValueError(
                f"Unknown engine '{override}'. Choose from {sorted(KNOWN_ENGINES)}"
            )
        return override
    if model_name in _UNSUPPORTED:
        raise ValueError(
            f"Model '{model_name}' is a rule-based external tool — "
            "no SHAP explanations apply.  Skip it."
        )
    if model_name not in _MODEL_TO_ENGINE:
        raise ValueError(
            f"Model '{model_name}' has no registered explainability engine. "
            f"Known: {sorted(_MODEL_TO_ENGINE)}.  Use --engine to override."
        )
    return _MODEL_TO_ENGINE[model_name]


def supported_models() -> Dict[str, str]:
    """Return a copy of the canonical model → engine table."""
    return dict(_MODEL_TO_ENGINE)
