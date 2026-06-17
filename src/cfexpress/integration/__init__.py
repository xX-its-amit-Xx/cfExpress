# SPDX-License-Identifier: GPL-3.0-or-later
"""
cfExpress integration sub-package.

Provides adapters for ingesting output from third-party cfDNA fragmentomics
tools and converting them into the cfExpress FeatureMatrix format, enabling
side-by-side benchmarking and feature fusion.

Supported integrations
----------------------
finaletoolkit
    Adapter for FinaleToolkit (https://github.com/epifluidlab/finaletoolkit).
    Converts FinaleToolkit coverage BED files, end-motif TSVs, and
    fragment-length histograms into cfExpress-compatible DataFrames.

griffin
    Benchmarking utilities for comparing cfExpress TSS coverage features
    against Griffin nucleosome profiling output
    (https://github.com/GriffinLab/griffin).

Public API
----------
::

    from cfexpress.integration.finaletoolkit import (
        load_finaletoolkit_coverage,
        load_finaletoolkit_endmotifs,
        load_finaletoolkit_fragment_lengths,
        merge_with_cfexpress,
    )
    from cfexpress.integration.griffin import (
        parse_griffin_output,
        compute_feature_correlation,
        benchmark_report,
    )
"""

from __future__ import annotations

from cfexpress.integration.finaletoolkit import (
    load_finaletoolkit_coverage,
    load_finaletoolkit_endmotifs,
    load_finaletoolkit_fragment_lengths,
    merge_with_cfexpress,
)
from cfexpress.integration.griffin import (
    benchmark_report,
    compute_feature_correlation,
    parse_griffin_output,
)

__all__: list[str] = [
    # finaletoolkit
    "load_finaletoolkit_coverage",
    "load_finaletoolkit_endmotifs",
    "load_finaletoolkit_fragment_lengths",
    "merge_with_cfexpress",
    # griffin
    "parse_griffin_output",
    "compute_feature_correlation",
    "benchmark_report",
]
