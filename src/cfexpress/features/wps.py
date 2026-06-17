# SPDX-License-Identifier: GPL-3.0-or-later
"""
Windowed Protection Score (WPS) implementation.

Reference
---------
Snyder, M. W. et al. (2016). Cell-free DNA comprises an in vivo nucleosome
footprint that informs its tissues-of-origin. *Cell*, **164**(1-2), 57–68.
https://doi.org/10.1016/j.cell.2015.11.050

The WPS at position *p* is defined as::

    WPS(p) = S(p) - E(p)

where:

* **S(p)** – count of fragments (within the target length range) whose
  start-to-end interval *fully spans* the protection window
  ``[p - w/2, p + w/2]``.
* **E(p)** – count of fragments whose 5' OR 3' end falls *within* that
  same protection window.

A positive WPS indicates protection (nucleosome occupancy), a negative WPS
indicates an end-enriched region (nucleosome-depleted linker).
"""

from __future__ import annotations

import logging

import numpy as np
import pysam

from cfexpress._types import ExtractionConfig
from cfexpress.utils.bam import iter_fragments

logger = logging.getLogger(__name__)

__all__: list[str] = [
    "compute_wps",
    "compute_lwps",
    "wps_features",
]


# ---------------------------------------------------------------------------
# Core WPS computation
# ---------------------------------------------------------------------------


def compute_wps(
    bam: pysam.AlignmentFile,
    chrom: str,
    tss_pos: int,
    window_size: int = 1000,
    protection_window: int = 60,
    frag_min: int = 120,
    frag_max: int = 180,
    mapq_min: int = 20,
) -> np.ndarray:
    """
    Compute the Windowed Protection Score (WPS) across a TSS-centred window.

    The score is computed at every position in the interval
    ``[tss_pos - window_size, tss_pos + window_size)`` (length = 2 * window_size).

    Algorithm (vectorised)
    ----------------------
    1. Allocate two integer arrays of length ``2 * window_size``:

       * ``span_arr[i]`` – number of fragments that fully span the
         protection window centred at position ``i``.
       * ``end_arr[i]`` – number of fragments whose 5' or 3' end falls
         within the protection window centred at position ``i``.

    2. For each qualifying fragment ``(frag_start, frag_end)``:

       * Compute which positions it would *span*: all ``i`` such that
         ``frag_start <= i - hw`` AND ``frag_end >= i + hw``, i.e.
         ``i`` in ``[frag_start + hw, frag_end - hw]``.
         Increment ``span_arr`` over that slice.

       * Compute which positions see an *end*: all ``i`` such that
         ``frag_start`` or ``frag_end`` lies in ``[i - hw, i + hw]``,
         i.e. positions ``[frag_start - hw, frag_start + hw]`` and
         ``[frag_end - hw, frag_end + hw]``.
         Increment ``end_arr`` over those two slices.

    3. ``WPS = span_arr - end_arr``.

    Parameters
    ----------
    bam :
        Open ``pysam.AlignmentFile`` (must be indexed).
    chrom :
        Chromosome name as it appears in the BAM header.
    tss_pos :
        TSS position (0-based).
    window_size :
        Half-width of the extraction window in base pairs.  The returned
        array has length ``2 * window_size``.
    protection_window :
        Full width of the WPS protection window (bp).  Snyder et al. used
        60 bp (so ``hw = 30``).
    frag_min :
        Minimum fragment length (inclusive) to include.
    frag_max :
        Maximum fragment length (inclusive) to include.
    mapq_min :
        Minimum mapping quality; reads below this are skipped by
        ``iter_fragments``.

    Returns
    -------
    np.ndarray
        1-D int32 array of length ``2 * window_size`` containing the WPS
        at each position, with index 0 corresponding to ``tss_pos - window_size``.

    Notes
    -----
    * Coordinates are 0-based throughout (pysam / BED convention).
    * Fragments that partially overlap the query region are included if their
      length passes the filter; only their contributions to positions within
      the array bounds are counted.
    * If no qualifying fragments are found, a zero array is returned.
    """
    n = 2 * window_size
    win_start = tss_pos - window_size  # genomic coordinate of array index 0
    win_end = tss_pos + window_size    # exclusive

    # hw = half protection window
    hw: int = protection_window // 2

    span_arr = np.zeros(n, dtype=np.int32)
    end_arr = np.zeros(n, dtype=np.int32)

    fetch_start = max(0, win_start - hw)
    fetch_end = win_end + hw

    for frag_start, frag_end, frag_length, _seq in iter_fragments(
        bam,
        chrom,
        fetch_start,
        fetch_end,
        mapq_min=mapq_min,
        min_length=frag_min,
        max_length=frag_max,
    ):
        if not (frag_min <= frag_length <= frag_max):
            continue

        # ----- spanning contribution -----
        # Position i (0-based in array) spans iff frag_start <= (win_start + i) - hw
        # and frag_end >= (win_start + i) + hw
        # => i in [frag_start - win_start + hw, frag_end - win_start - hw]
        span_lo = frag_start - win_start + hw
        span_hi = frag_end - win_start - hw  # inclusive

        arr_span_lo = max(0, span_lo)
        arr_span_hi = min(n, span_hi + 1)  # exclusive for slice
        if arr_span_lo < arr_span_hi:
            span_arr[arr_span_lo:arr_span_hi] += 1

        # ----- end contribution -----
        # The 5'-end of the fragment is at frag_start.
        # Positions i that "see" this end: (win_start + i - hw) <= frag_start <= (win_start + i + hw)
        # => i in [frag_start - win_start - hw, frag_start - win_start + hw]
        for end_pos in (frag_start, frag_end):
            end_lo = end_pos - win_start - hw
            end_hi = end_pos - win_start + hw  # inclusive
            arr_end_lo = max(0, end_lo)
            arr_end_hi = min(n, end_hi + 1)  # exclusive
            if arr_end_lo < arr_end_hi:
                end_arr[arr_end_lo:arr_end_hi] += 1

    return span_arr - end_arr


# ---------------------------------------------------------------------------
# Long-WPS variant
# ---------------------------------------------------------------------------


def compute_lwps(
    bam: pysam.AlignmentFile,
    chrom: str,
    tss_pos: int,
    config: ExtractionConfig,
) -> np.ndarray:
    """
    Compute L-WPS (long-fragment WPS) using config fragment-length bounds.

    This is identical to :func:`compute_wps` but uses the *short* fragment
    range from ``config`` (``short_frag_min`` / ``short_frag_max``) so that
    the caller can supply a unified config object rather than bare integers.

    Parameters
    ----------
    bam :
        Open ``pysam.AlignmentFile``.
    chrom :
        Chromosome name.
    tss_pos :
        TSS position (0-based).
    config :
        :class:`~cfexpress._types.ExtractionConfig` instance.  The fields
        ``short_frag_min``, ``short_frag_max``, ``wps_window``,
        ``window_size``, and ``mapq_min`` are used.

    Returns
    -------
    np.ndarray
        WPS array of length ``2 * config.window_size``.
    """
    return compute_wps(
        bam=bam,
        chrom=chrom,
        tss_pos=tss_pos,
        window_size=config.window_size,
        protection_window=config.wps_window,
        frag_min=config.short_frag_min,
        frag_max=config.short_frag_max,
        mapq_min=config.mapq_min,
    )


# ---------------------------------------------------------------------------
# WPS summary features
# ---------------------------------------------------------------------------


def wps_features(wps_array: np.ndarray, tss_offset: int = 0) -> dict[str, float]:
    """
    Summarise a WPS profile into a flat dictionary of scalar features.

    Parameters
    ----------
    wps_array :
        1-D float or int array of WPS values.  Index 0 corresponds to the
        genomic position ``tss_pos - window_size``; the TSS is therefore
        at index ``window_size + tss_offset`` (default: midpoint).
    tss_offset :
        Additional offset (in array indices) to the TSS position within the
        array.  Use 0 when the array is centred on the TSS.  Positive values
        shift the TSS to the right.

    Returns
    -------
    dict[str, float]
        Feature dictionary with the following keys:

        ``wps_mean``
            Mean WPS across the full window.
        ``wps_std``
            Standard deviation of WPS.
        ``wps_min``
            Minimum WPS value.
        ``wps_max``
            Maximum WPS value.
        ``wps_tss_value``
            WPS at the TSS position.
        ``wps_tss_dip``
            Minimum WPS in the region ``[TSS - 150, TSS + 150]``.
        ``wps_flank_mean``
            Mean WPS in upstream ``[-500, -200]`` and downstream ``[+200, +500]``
            flanks (relative to TSS).
        ``wps_amplitude``
            ``wps_flank_mean - wps_tss_dip``.  Larger values indicate a
            stronger open-chromatin signature.

    Notes
    -----
    All coordinate arithmetic uses *array indices*, not genomic coordinates.
    If a sub-window falls outside the array boundaries it is silently clipped.
    An empty sub-window yields ``np.nan`` for that feature.
    """
    arr = np.asarray(wps_array, dtype=np.float64)
    n = len(arr)

    # TSS is at the midpoint of the array plus any caller-supplied offset.
    tss_idx = n // 2 + tss_offset

    def _safe_slice(lo: int, hi: int) -> np.ndarray:
        """Return arr[lo:hi] clamped to valid indices."""
        lo_c = max(0, lo)
        hi_c = min(n, hi)
        if lo_c >= hi_c:
            return np.array([], dtype=np.float64)
        return arr[lo_c:hi_c]

    # TSS dip: minimum WPS in [-150, +150] relative to TSS
    dip_window = _safe_slice(tss_idx - 150, tss_idx + 151)
    wps_tss_dip = float(np.min(dip_window)) if dip_window.size > 0 else np.nan

    # Flank regions: [-500, -200] union [+200, +500] relative to TSS
    upstream_flank = _safe_slice(tss_idx - 500, tss_idx - 199)
    downstream_flank = _safe_slice(tss_idx + 200, tss_idx + 501)
    flank_combined = np.concatenate([upstream_flank, downstream_flank])
    wps_flank_mean = float(np.mean(flank_combined)) if flank_combined.size > 0 else np.nan

    tss_value = float(arr[tss_idx]) if 0 <= tss_idx < n else np.nan
    wps_amplitude = (
        wps_flank_mean - wps_tss_dip
        if not (np.isnan(wps_flank_mean) or np.isnan(wps_tss_dip))
        else np.nan
    )

    return {
        "wps_mean": float(np.mean(arr)),
        "wps_std": float(np.std(arr)),
        "wps_min": float(np.min(arr)),
        "wps_max": float(np.max(arr)),
        "wps_tss_value": tss_value,
        "wps_tss_dip": wps_tss_dip,
        "wps_flank_mean": wps_flank_mean,
        "wps_amplitude": wps_amplitude,
    }
