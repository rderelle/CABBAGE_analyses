"""
Kover rule summariser — converts SCM rules to a SHAP-compatible artefact.

Kover models are inherently interpretable: each fold writes
``kover_rules_fold{N}.json`` with a small set of (feature, condition,
importance) tuples that fully describe the model.  This module reads that
file and emits the same :class:`SHAPResult` schema the other engines
produce, so the downstream ``summary.py`` / ``plots.py`` code can treat
Kover uniformly.

Translation rules
-----------------
For each rule:

* ``condition == "presence"`` → positive attribution: the rule pushes
  prediction toward "resistant".
* ``condition == "absence"``  → negative attribution: the rule pushes
  prediction toward "susceptible".
* ``importance`` is used as the magnitude (Kover writes it in [0, 1]).

The output ``shap_values`` matrix has shape ``(n_test_samples, n_rules)``
where each row's contribution is ``±importance`` if the corresponding
feature is present (vs the rule's expected condition), 0 otherwise.
This mirrors the additive SHAP semantics closely enough for paper-style
top-feature reporting.

No model re-fit is needed — we still call :func:`replay_fold` upstream
so we get a validated ``X_test`` slice + sample IDs, but we ignore the
re-trained Kover model object (Kover predictions are deterministic
given the rules anyway).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import sparse

from ..result import SHAPResult

log = logging.getLogger(__name__)


def _find_kover_rules(run_dir: Path, fold_idx: int) -> Path | None:
    """Locate ``kover_rules_fold{N}.json`` for a fold (or return None)."""
    p = Path(run_dir) / f"kover_rules_fold{fold_idx}.json"
    return p if p.exists() else None


def _attribution_for_sample(rule, x_value: float) -> float:
    """Signed importance for one rule given one sample's value at that feature."""
    importance = float(rule.get("importance", 1.0))
    cond = str(rule.get("condition", "presence")).lower()
    if cond.startswith("presence"):
        # +importance when the feature IS present (value > 0)
        return importance if x_value > 0 else -importance
    if cond.startswith("absence"):
        return importance if x_value <= 0 else -importance
    return 0.0


def explain_kover_rules(
    *,
    replay,
    run_dir: Path,
    top_features: int,
) -> SHAPResult:
    """Build a SHAP-compatible result from ``kover_rules_fold{N}.json``."""
    rules_path = _find_kover_rules(run_dir, replay.fold_idx)
    if rules_path is None:
        raise FileNotFoundError(
            f"No kover_rules_fold{replay.fold_idx}.json under {run_dir}.  "
            "Did the Kover run complete successfully?"
        )
    rules_doc = json.loads(rules_path.read_text())
    rules = rules_doc.get("rules") or []
    if not rules:
        raise RuntimeError(
            f"{rules_path} has no rules — Kover learned an empty model "
            "(usually a degenerate fold).  Skip this fold."
        )

    feature_names = [str(r.get("feature")) for r in rules]
    importances = np.array(
        [float(r.get("importance", 1.0)) for r in rules], dtype=np.float32
    )
    # Map rule features back to column indices in the full feature space.
    name_to_idx = {name: i for i, name in enumerate(replay.feature_names)}
    feature_indices = np.array(
        [name_to_idx.get(n, -1) for n in feature_names], dtype=np.int32,
    )
    if (feature_indices < 0).any():
        missing = [n for n, i in zip(feature_names, feature_indices) if i < 0]
        log.warning(
            "  %d Kover rule feature(s) not in current representation matrix "
            "(skipped): %s",
            len(missing), missing[:5],
        )
        keep = feature_indices >= 0
        feature_indices = feature_indices[keep]
        feature_names = [n for n, k in zip(feature_names, keep) if k]
        importances = importances[keep]
        rules = [r for r, k in zip(rules, keep) if k]
        if not rules:
            raise RuntimeError(
                "All Kover rule features were missing from the replayed "
                f"representation '{replay.representation}'.  Refusing to "
                "emit empty explanations."
            )

    # Extract the relevant columns from X_test for the explained subset.
    # No row subsampling — kover only has a handful of rules so this is
    # already trivially small.
    X_test = replay.X_test
    if sparse.issparse(X_test):
        X_cols = np.asarray(X_test[:, feature_indices].todense(), dtype=np.float32)
    else:
        X_cols = np.ascontiguousarray(
            np.asarray(X_test)[:, feature_indices], dtype=np.float32,
        )

    # Per-sample × per-rule signed importance.
    shap_vals = np.zeros_like(X_cols, dtype=np.float32)
    for j, rule in enumerate(rules):
        for i in range(X_cols.shape[0]):
            shap_vals[i, j] = _attribution_for_sample(rule, float(X_cols[i, j]))

    # Project to top-K (almost always all rules — Kover rules count
    # rarely exceeds 10).
    keep_k = min(int(top_features), shap_vals.shape[1])
    mean_abs = np.abs(shap_vals).mean(axis=0)
    order = np.argsort(-mean_abs)[:keep_k]
    shap_top = shap_vals[:, order]
    X_top = X_cols[:, order]
    feature_indices_top = feature_indices[order]
    feature_names_top = [feature_names[int(i)] for i in order]

    log.info(
        "  Kover rule summariser: %d rule(s), model_type=%s",
        len(rules), rules_doc.get("model_type", "?"),
    )

    return SHAPResult(
        shap_values=shap_top,
        feature_indices=feature_indices_top,
        feature_names=feature_names_top,
        X_subset=X_top,
        sample_ids=replay.samples_test,
        y_subset=np.asarray(replay.y_test, dtype=np.int8),
        # Kover SCM has no "expected value" in the SHAP sense; use 0.
        expected_value=0.0,
        engine="kover_rules",
        model_name=replay.model_name,
        fold_idx=replay.fold_idx,
        representation=replay.representation,
        species=replay.species,
        drug=replay.drug,
        cv_strategy=replay.cv_strategy,
        n_features_full=replay.n_features_full,
        runtime_seconds=0.0,
        extra={
            "kover_model_type": str(rules_doc.get("model_type", "")),
            "n_rules": len(rules),
        },
    )
