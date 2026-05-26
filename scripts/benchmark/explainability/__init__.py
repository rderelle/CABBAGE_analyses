"""
Explainability layer for the AMR benchmark pipeline.

This sub-package is fully decoupled from the training loop: it consumes
finished runs from ``benchmark_results/<species>/<drug>/<rep>/<model>/
<cv>/<run_id>/`` (config_snapshot.yaml + fold_indices.json + predictions.csv)
and writes an additive ``explanations/`` sibling directory containing SHAP
values, top-feature TSVs, plots, and a manifest.

The training pipeline is *not* imported here at top level; we lazy-import
the heavy bits (``shap``, ``matplotlib``) inside the engines so importing
the package itself stays cheap.

Public CLI entry point: ``python -m benchmark.explainability.explain``.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "0.1.0"
