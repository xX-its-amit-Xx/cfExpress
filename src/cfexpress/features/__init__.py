# SPDX-License-Identifier: GPL-3.0-or-later
"""
cfExpress features sub-package.

This package provides fragmentomic feature extraction from cfDNA WGS BAM files.
All feature modules follow the conventions established by Snyder et al. (2016)
and subsequent fragmentation-based expression-inference studies.

Public API
----------
The most commonly used symbols are re-exported here for convenience::

    from cfexpress.features import (
        compute_wps,
        compute_lwps,
        wps_features,
        compute_ndr_score,
        ndr_features,
        compute_fragment_length_features,
        compute_fragment_length_distribution,
        compute_fem_features,
        fem_feature_names,
        extract_tss_features,
        FeatureMatrix,
    )

Module overview
---------------
wps
    Windowed Protection Score (WPS) from Snyder et al. 2016.
ndr
    Nucleosome-Depleted Region (NDR) score and coverage-based features.
fragment
    Fragment-length distribution features (mean, IQR, entropy, …).
fem
    Fragment-End Motif (FEM) k-mer composition features.
extractor
    Main orchestrator: parallelised TSS-level feature extraction.
"""

from __future__ import annotations

from cfexpress.features.extractor import FeatureMatrix, extract_tss_features
from cfexpress.features.fem import compute_fem_features, fem_feature_names
from cfexpress.features.fragment import (
    compute_fragment_length_distribution,
    compute_fragment_length_features,
)
from cfexpress.features.ndr import compute_ndr_score, ndr_features
from cfexpress.features.wps import compute_lwps, compute_wps, wps_features

__all__: list[str] = [
    # wps
    "compute_wps",
    "compute_lwps",
    "wps_features",
    # ndr
    "compute_ndr_score",
    "ndr_features",
    # fragment
    "compute_fragment_length_features",
    "compute_fragment_length_distribution",
    # fem
    "compute_fem_features",
    "fem_feature_names",
    # extractor
    "extract_tss_features",
    "FeatureMatrix",
]
