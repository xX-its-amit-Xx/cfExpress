# SPDX-License-Identifier: MIT
# Copyright (c) 2024 Amit Shenoy
"""
cfExpress models sub-package.

This package exposes classifiers and evaluation utilities for predicting
ACTIVE / SILENT gene-expression status from cfDNA fragmentomic features.

Two model families are provided:

GBM (``gbm`` module)
    :class:`CFExpressGBM` — LightGBM gradient-boosted tree model.  The primary
    production model: fast to train, interpretable via SHAP, no GPU required.
    Recommended for standard cfDNA WGS cohorts.

CNN (``cnn`` module)
    :class:`CFExpressCNN` — 1-D convolutional neural network that operates on
    nucleotide-resolution TSS signal profiles (coverage, WPS, LWPS) rather than
    pre-summarised scalar features.  Requires the ``cfexpress[deep]`` optional
    dependency (PyTorch).

Evaluation utilities (``evaluate`` module)
    Functions for computing metrics, chromosome-stratified splitting, and
    generating publication-ready ROC/PR curve figures.

Typical usage
-------------
>>> from cfexpress.models import CFExpressGBM, compute_metrics
>>> model = CFExpressGBM()
>>> model.fit(X_train, y_train, chrom_map=chrom_map)
>>> metrics = compute_metrics(y_test, model.predict_proba(X_test))

For the CNN (requires cfexpress[deep]):

>>> from cfexpress.models import CFExpressCNN, TSSProfileDataset, TSSCONV1D
>>> cnn = CFExpressCNN(in_channels=3, window_size=1000)
>>> cnn.fit(train_profiles, train_labels)

Re-exported names
-----------------
All public symbols are re-exported below so callers can use the flat import
``from cfexpress.models import <Name>`` without knowing which sub-module each
lives in.
"""

from __future__ import annotations

# ---- GBM model ----
from cfexpress.models.gbm import CFExpressGBM

# ---- CNN model and dataset (torch may be absent — imported unconditionally
#      because cnn.py handles the ImportError internally on instantiation) ----
from cfexpress.models.cnn import CFExpressCNN, HAS_TORCH

# Conditionally re-export torch-dependent names so that importing this package
# does not fail when torch is absent.
if HAS_TORCH:
    from cfexpress.models.cnn import TSSCONV1D, TSSProfileDataset
else:
    # Provide stub names so that `from cfexpress.models import TSSCONV1D` gives
    # a clear AttributeError rather than an ImportError at the package level.
    TSSCONV1D = None  # type: ignore[assignment,misc]
    TSSProfileDataset = None  # type: ignore[assignment,misc]

# ---- Evaluation utilities ----
from cfexpress.models.evaluate import (
    chromosome_stratified_split,
    compute_metrics,
    evaluation_report,
    plot_pr_curve,
    plot_roc_curve,
)

__all__: list[str] = [
    # GBM
    "CFExpressGBM",
    # CNN
    "CFExpressCNN",
    "TSSCONV1D",
    "TSSProfileDataset",
    "HAS_TORCH",
    # Evaluation
    "compute_metrics",
    "chromosome_stratified_split",
    "plot_roc_curve",
    "plot_pr_curve",
    "evaluation_report",
]
