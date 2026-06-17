# SPDX-License-Identifier: GPL-3.0-or-later
"""
Nucleosome-Depleted Region (NDR) score and related coverage features.

The NDR score quantifies how much lower coverage is around the TSS compared
to flanking nucleosome-occupied regions.  Actively transcribed genes have a
pronounced NDR (high score), while silent genes show flatter or inverted
profiles.

The NDR metric implemented here follows the convention used in:

* Ulz et al. (2016). Nat Genet 48:1273-1278.
* Cristiano et al. (2019). Nature 570:385-389.

Definition::

    NDR_score = (mean_flank_coverage - mean_ndr_coverage)
                / (mean_flank_coverage + ε)

where ``ε = 1e-9`` prevents division by zero.
"""

from __future__ import annotations

import logging

import numpy as np
import pysam

from cfexpress._types import ExtractionConfig
from cfexpress.utils.bam import get_coverage

logger = logging.getLogger(__name__)

__all__: list[str] = [
    "CoverageCache",
    "compute_ndr_score",
    "ndr_features",
]

# ---------------------------------------------------------------------------
# Simple in-memory coverage cache
# ---------------------------------------------------------------------------

# Cache key: (bam_path, chrom, start, end, mapq_min, min_length, max_length)
_CacheKey = tuple[str, str, int, int, int, int, int]


class CoverageCache:
    """
    Thread-local, in-memory cache for coverage arrays.

    Keyed on ``(bam_path, chrom, start, end, mapq_min, min_length, max_length)``
    where each value is a ``numpy.ndarray`` of shape ``(end - start,)``.

    This avoids re-fetching the same region when multiple feature functions
    are called for the same TSS.  It is intentionally simple (bounded FIFO
    dict); use one instance per worker process and let it be GC'd.

    Parameters
    ----------
    max_entries :
        Maximum number of cached arrays.  When the limit is reached, the
        oldest entry is evicted (FIFO).

    Examples
    --------
    >>> cache = CoverageCache()
    >>> cov = cache.get_or_compute(bam, "chr1", 1000, 3000, config)
    """

    def __init__(self, max_entries: int = 512) -> None:
        self._store: dict[_CacheKey, np.ndarray] = {}
        self._insertion_order: list[_CacheKey] = []
        self._max_entries = max_entries

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_or_compute(
        self,
        bam: pysam.AlignmentFile,
        chrom: str,
        start: int,
        end: int,
        config: ExtractionConfig,
    ) -> np.ndarray:
        """
        Return a coverage array, computing and caching it on first access.

        Parameters
        ----------
        bam :
            Open ``pysam.AlignmentFile``.
        chrom :
            Chromosome name.
        start, end :
            0-based half-open interval.
        config :
            Extraction config; ``mapq_min``, ``min_fragment_length``, and
            ``max_fragment_length`` are used as part of the cache key and
            forwarded to :func:`~cfexpress.utils.bam.get_coverage`.

        Returns
        -------
        np.ndarray
            Coverage array of shape ``(end - start,)``.
        """
        raw_filename = bam.filename
        bam_path_str: str = (
            raw_filename.decode() if isinstance(raw_filename, bytes) else str(raw_filename)
        )

        key: _CacheKey = (
            bam_path_str,
            chrom,
            start,
            end,
            config.mapq_min,
            config.min_fragment_length,
            config.max_fragment_length,
        )
        if key in self._store:
            return self._store[key]

        cov = get_coverage(
            bam,
            chrom,
            start,
            end,
            mapq_min=config.mapq_min,
            min_length=config.min_fragment_length,
            max_length=config.max_fragment_length,
        )
        self._evict_if_full()
        self._store[key] = cov
        self._insertion_order.append(key)
        return cov

    def clear(self) -> None:
        """Remove all cached entries."""
        self._store.clear()
        self._insertion_order.clear()

    def __len__(self) -> int:
        return len(self._store)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _evict_if_full(self) -> None:
        while len(self._store) >= self._max_entries and self._insertion_order:
            oldest = self._insertion_order.pop(0)
            self._store.pop(oldest, None)


# ---------------------------------------------------------------------------
# NDR score
# ---------------------------------------------------------------------------


def compute_ndr_score(
    coverage: np.ndarray,
    tss_offset: int,
    ndr_half_width: int = 150,
    flank_start: int = 200,
    flank_end: int = 500,
) -> float:
    """
    Compute the Nucleosome-Depleted Region (NDR) score from a coverage array.

    The score measures how depleted coverage is in the NDR relative to
    flanking nucleosome-occupied regions::

        NDR_score = (mean_flank - mean_ndr) / (mean_flank + 1e-9)

    A score close to 1.0 indicates strong depletion (active TSS); a score
    near 0 or negative indicates flat or reversed coverage (silent gene).

    Parameters
    ----------
    coverage :
        1-D array of per-base coverage values.  Index 0 corresponds to the
        genomic coordinate ``region_start``; the TSS is at index
        ``tss_offset``.
    tss_offset :
        Index within *coverage* that corresponds to the TSS position.
    ndr_half_width :
        Half-width (bp) of the NDR window centred on the TSS.
        Default 150 bp gives a ±150 bp window (300 bp total).
    flank_start :
        Inner boundary (bp) of each flanking region, measured from the TSS.
    flank_end :
        Outer boundary (bp) of each flanking region, measured from the TSS.

    Returns
    -------
    float
        NDR score in ``(-∞, 1]``.  Returns ``nan`` if any required
        sub-window is empty.
    """
    cov = np.asarray(coverage, dtype=np.float64)
    n = len(cov)

    def _mean_slice(lo: int, hi: int) -> float:
        lo_c, hi_c = max(0, lo), min(n, hi)
        if lo_c >= hi_c:
            return float("nan")
        return float(np.mean(cov[lo_c:hi_c]))

    mean_ndr = _mean_slice(tss_offset - ndr_half_width, tss_offset + ndr_half_width + 1)
    mean_up = _mean_slice(tss_offset - flank_end, tss_offset - flank_start + 1)
    mean_down = _mean_slice(tss_offset + flank_start, tss_offset + flank_end + 1)

    if np.isnan(mean_up) and np.isnan(mean_down):
        return float("nan")
    if np.isnan(mean_up):
        mean_flank = mean_down
    elif np.isnan(mean_down):
        mean_flank = mean_up
    else:
        mean_flank = 0.5 * (mean_up + mean_down)

    if np.isnan(mean_ndr):
        return float("nan")

    return (mean_flank - mean_ndr) / (mean_flank + 1e-9)


# ---------------------------------------------------------------------------
# NDR feature dictionary
# ---------------------------------------------------------------------------


def ndr_features(
    bam: pysam.AlignmentFile,
    chrom: str,
    tss_pos: int,
    config: ExtractionConfig,
    cache: CoverageCache | None = None,
) -> dict[str, float]:
    """
    Compute all NDR-related scalar features for a single TSS.

    Parameters
    ----------
    bam :
        Open ``pysam.AlignmentFile`` (must be indexed).
    chrom :
        Chromosome name as it appears in the BAM header.
    tss_pos :
        TSS position (0-based genomic coordinate).
    config :
        Extraction configuration.  ``window_size``, ``mapq_min``,
        ``min_fragment_length``, and ``max_fragment_length`` are used.
    cache :
        Optional :class:`CoverageCache`.  When provided, coverage arrays are
        served from the cache to avoid redundant BAM fetches.

    Returns
    -------
    dict[str, float]
        Feature dictionary with the following keys:

        ``ndr_score``
            Main NDR score (see :func:`compute_ndr_score`).
        ``ndr_coverage_mean``
            Mean coverage within the NDR window ``[TSS ± 150 bp]``.
        ``flank_coverage_mean``
            Mean coverage in the combined flank regions
            ``[TSS ± 200 bp] to [TSS ± 500 bp]``.
        ``coverage_asymmetry``
            Normalised difference between upstream and downstream flank
            coverage::

                (upstream_mean - downstream_mean)
                / (upstream_mean + downstream_mean + 1e-9)

            Positive → more coverage upstream; negative → downstream.
        ``coverage_peak_pos``
            Relative position of the global coverage maximum within the
            extraction window, in bp relative to TSS.  Negative = upstream,
            positive = downstream.

    Notes
    -----
    Coverage is computed using :func:`~cfexpress.utils.bam.get_coverage`
    with the absolute fragment-length filter from the config applied.
    """
    win = config.window_size
    region_start = max(0, tss_pos - win)
    region_end = tss_pos + win
    tss_offset = tss_pos - region_start  # index of TSS within coverage array

    # Fetch (or cache) coverage
    if cache is not None:
        cov = cache.get_or_compute(bam, chrom, region_start, region_end, config)
    else:
        cov = get_coverage(
            bam,
            chrom,
            region_start,
            region_end,
            mapq_min=config.mapq_min,
            min_length=config.min_fragment_length,
            max_length=config.max_fragment_length,
        )

    n = len(cov)

    # ------------------------------------------------------------------
    # Helper: safe mean of a slice
    # ------------------------------------------------------------------
    def _mean(lo: int, hi: int) -> float:
        lo_c, hi_c = max(0, lo), min(n, hi)
        if lo_c >= hi_c:
            return float("nan")
        return float(np.mean(cov[lo_c:hi_c]))

    # NDR window ±150 bp
    ndr_half = 150
    ndr_mean = _mean(tss_offset - ndr_half, tss_offset + ndr_half + 1)

    # Flank regions ±200 to ±500 bp
    flank_start, flank_end_bp = 200, 500
    upstream_mean = _mean(tss_offset - flank_end_bp, tss_offset - flank_start + 1)
    downstream_mean = _mean(tss_offset + flank_start, tss_offset + flank_end_bp + 1)

    # Combined flank mean
    if np.isnan(upstream_mean) and np.isnan(downstream_mean):
        flank_mean: float = float("nan")
    elif np.isnan(upstream_mean):
        flank_mean = downstream_mean
    elif np.isnan(downstream_mean):
        flank_mean = upstream_mean
    else:
        flank_mean = 0.5 * (upstream_mean + downstream_mean)

    # NDR score
    ndr_score = compute_ndr_score(
        cov,
        tss_offset=tss_offset,
        ndr_half_width=ndr_half,
        flank_start=flank_start,
        flank_end=flank_end_bp,
    )

    # Coverage asymmetry
    up = upstream_mean if not np.isnan(upstream_mean) else 0.0
    down = downstream_mean if not np.isnan(downstream_mean) else 0.0
    cov_asymmetry = (up - down) / (up + down + 1e-9)

    # Peak position (relative to TSS, in bp)
    if n > 0:
        peak_idx = int(np.argmax(cov))
        peak_rel_pos = float(peak_idx - tss_offset)
    else:
        peak_rel_pos = float("nan")

    return {
        "ndr_score": ndr_score,
        "ndr_coverage_mean": ndr_mean,
        "flank_coverage_mean": flank_mean,
        "coverage_asymmetry": cov_asymmetry,
        "coverage_peak_pos": peak_rel_pos,
    }
