# SPDX-License-Identifier: GPL-3.0-or-later
"""
cfExpress utility sub-package.

Modules
-------
bam
    BAM/CRAM reading helpers: fragment iteration, coverage arrays,
    fragment-length distributions, BAM validation.
cache
    Disk-backed numpy array cache keyed on BAM path + genomic coordinates.

Re-exported names
-----------------
All frequently-used helpers are re-exported here so consumers can write::

    from cfexpress.utils import iter_fragments, get_coverage, CoverageCache
"""

from __future__ import annotations

from cfexpress.utils.bam import (
    get_coverage,
    get_fragment_lengths,
    iter_fragments,
    open_bam,
    validate_bam,
)
from cfexpress.utils.cache import CoverageCache

__all__: list[str] = [
    # bam helpers
    "iter_fragments",
    "get_coverage",
    "get_fragment_lengths",
    "validate_bam",
    "open_bam",
    # cache
    "CoverageCache",
]
