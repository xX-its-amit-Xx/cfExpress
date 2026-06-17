# SPDX-License-Identifier: GPL-3.0-or-later
"""
Fragment-length distribution features.

cfDNA fragments carry a nucleosome-positioning imprint: active gene promoters
are enriched in short (~150 bp) mononucleosome-free fragments, while silent
promoters show the typical ~200 bp mononucleosome peak and ~400 bp
dinucleosome peak.

This module extracts scalar summary statistics from a fragment-length array
and provides a function to retrieve fragment lengths from a BAM file for a
given genomic interval.

References
----------
* Snyder et al. (2016). Cell 164:57-68.
* Ulz et al. (2016). Nat Genet 48:1273-1278.
* Cristiano et al. (2019). Nature 570:385-389.
"""

from __future__ import annotations

import logging

import numpy as np
import pysam
from scipy.stats import entropy as scipy_entropy

from cfexpress._types import ExtractionConfig
from cfexpress.utils.bam import get_fragment_lengths

logger = logging.getLogger(__name__)

__all__: list[str] = [
    "compute_fragment_length_features",
    "compute_fragment_length_distribution",
]

# ---------------------------------------------------------------------------
# Constants – biologically-motivated length ranges
# ---------------------------------------------------------------------------

_MONO_MIN: int = 120   # short mono-nucleosomal
_MONO_MAX: int = 180
_SHORT_MAX: int = 120  # sub-nucleosomal / linker
_DI_MIN: int = 300     # di-nucleosomal
_DI_MAX: int = 400

_N_BINS: int = 20      # bins for entropy calculation
_BIN_RANGE: tuple[int, int] = (50, 500)


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------


def compute_fragment_length_features(
    fragment_lengths: np.ndarray,
) -> dict[str, float]:
    """
    Compute scalar summary features from an array of fragment lengths.

    Parameters
    ----------
    fragment_lengths :
        1-D integer (or float-convertible) array of fragment lengths in base
        pairs.  May contain any positive values; callers are responsible for
        applying upstream filters (e.g. ``mapq_min``).

    Returns
    -------
    dict[str, float]
        Feature dictionary with the following keys:

        ``frag_mean``
            Arithmetic mean of fragment lengths.
        ``frag_median``
            Median fragment length.
        ``frag_std``
            Standard deviation of fragment lengths.
        ``frag_iqr``
            Inter-quartile range (Q75 - Q25).
        ``mono_fraction``
            Fraction of fragments with length in ``[120, 180]`` bp.
        ``short_fraction``
            Fraction of fragments with length ``< 120`` bp.
        ``di_fraction``
            Fraction of fragments with length in ``[300, 400]`` bp.
        ``short_long_ratio``
            ``short_fraction / (mono_fraction + 1e-9)``.  High values
            indicate a shift toward sub-nucleosomal fragments.
        ``frag_entropy``
            Shannon entropy (nats) of a 20-bin length histogram over
            ``[50, 500]`` bp.  Higher entropy → more uniform distribution.
        ``frag_mode``
            Most common fragment length bin-centre (midpoint of the most
            occupied histogram bin).

    Notes
    -----
    * Returns ``nan`` for all features when *fragment_lengths* is empty.
    * ``frag_entropy`` uses natural logarithm (nats); multiply by
      ``1 / np.log(2)`` to convert to bits.
    """
    lengths = np.asarray(fragment_lengths, dtype=np.float64)

    if lengths.size == 0:
        logger.warning("compute_fragment_length_features received empty array")
        nan = float("nan")
        return {
            "frag_mean": nan,
            "frag_median": nan,
            "frag_std": nan,
            "frag_iqr": nan,
            "mono_fraction": nan,
            "short_fraction": nan,
            "di_fraction": nan,
            "short_long_ratio": nan,
            "frag_entropy": nan,
            "frag_mode": nan,
        }

    n = float(lengths.size)

    # Basic statistics
    frag_mean = float(np.mean(lengths))
    frag_median = float(np.median(lengths))
    frag_std = float(np.std(lengths, ddof=0))
    q25, q75 = float(np.percentile(lengths, 25)), float(np.percentile(lengths, 75))
    frag_iqr = q75 - q25

    # Fraction features
    mono_mask = (lengths >= _MONO_MIN) & (lengths <= _MONO_MAX)
    short_mask = lengths < _SHORT_MAX
    di_mask = (lengths >= _DI_MIN) & (lengths <= _DI_MAX)

    mono_fraction = float(np.sum(mono_mask) / n)
    short_fraction = float(np.sum(short_mask) / n)
    di_fraction = float(np.sum(di_mask) / n)
    short_long_ratio = short_fraction / (mono_fraction + 1e-9)

    # Entropy & mode via histogram
    bin_edges = np.linspace(_BIN_RANGE[0], _BIN_RANGE[1], _N_BINS + 1)
    counts, _ = np.histogram(lengths, bins=bin_edges)
    # Normalise to probability distribution
    prob = counts.astype(np.float64)
    prob_sum = prob.sum()
    if prob_sum > 0:
        prob /= prob_sum
    # scipy entropy handles zero bins safely (0 * log 0 = 0)
    frag_entropy = float(scipy_entropy(prob))

    # Mode: centre of the most occupied bin
    peak_bin_idx = int(np.argmax(counts))
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    frag_mode = float(bin_centres[peak_bin_idx])

    return {
        "frag_mean": frag_mean,
        "frag_median": frag_median,
        "frag_std": frag_std,
        "frag_iqr": frag_iqr,
        "mono_fraction": mono_fraction,
        "short_fraction": short_fraction,
        "di_fraction": di_fraction,
        "short_long_ratio": short_long_ratio,
        "frag_entropy": frag_entropy,
        "frag_mode": frag_mode,
    }


# ---------------------------------------------------------------------------
# BAM-backed distribution
# ---------------------------------------------------------------------------


def compute_fragment_length_distribution(
    bam: pysam.AlignmentFile,
    chrom: str,
    start: int,
    end: int,
    config: ExtractionConfig,
) -> np.ndarray:
    """
    Retrieve fragment lengths for all qualifying read pairs in a genomic region.

    Parameters
    ----------
    bam :
        Open ``pysam.AlignmentFile`` (must be indexed).
    chrom :
        Chromosome name as it appears in the BAM header.
    start :
        Region start, 0-based inclusive.
    end :
        Region end, 0-based exclusive.
    config :
        Extraction configuration.  The fields ``min_fragment_length``,
        ``max_fragment_length``, and ``mapq_min`` determine which fragments
        are included.  No length-range sub-filter is applied beyond the
        absolute bounds so that the returned distribution captures all
        fragment sizes.

    Returns
    -------
    np.ndarray
        1-D int32 array of fragment lengths.  May be empty if no qualifying
        fragments exist in the region.

    Notes
    -----
    The function delegates fetching to
    :func:`~cfexpress.utils.bam.get_fragment_lengths`, which applies the
    MAPQ filter and absolute length bounds from *config*.
    """
    lengths = get_fragment_lengths(
        bam,
        chrom,
        start,
        end,
        mapq_min=config.mapq_min,
        min_length=config.min_fragment_length,
        max_length=config.max_fragment_length,
    )
    return np.asarray(lengths, dtype=np.int32)
