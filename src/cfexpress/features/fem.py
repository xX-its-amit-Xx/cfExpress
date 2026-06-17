# SPDX-License-Identifier: GPL-3.0-or-later
"""
Fragment-End Motif (FEM) features.

The nucleotide composition of cfDNA fragment ends (5' termini) is non-random
and reflects both the nuclease specificity of apoptotic DNA fragmentation and
the local chromatin context.  Motif frequencies at 5' ends differ between
tissue types and between active and silent regulatory elements.

This module computes k-mer frequencies at the 5' ends of read 1 (the
forward-strand start of each fragment).

References
----------
* Cristiano et al. (2019). Genome-wide cell-free DNA fragmentation in patients
  with cancer. *Nature*, **570**, 385-389.
  https://doi.org/10.1038/s41586-019-1272-6
* Jiang et al. (2020). Preferred end coordinates and somatic variants as
  signatures of circulating tumor DNA associated with hepatocellular carcinoma.
  *PNAS*, **117**(32), 19141-19152.
"""

from __future__ import annotations

import itertools
import logging
import warnings
from collections import Counter

import numpy as np
import pysam

from cfexpress._types import ExtractionConfig
from cfexpress.utils.bam import iter_fragments

logger = logging.getLogger(__name__)

__all__: list[str] = [
    "compute_fem_features",
    "fem_feature_names",
]

# ---------------------------------------------------------------------------
# k-mer utilities
# ---------------------------------------------------------------------------

_BASES: tuple[str, ...] = ("A", "C", "G", "T")


def fem_feature_names(k: int = 4) -> list[str]:
    """
    Return all k-mer feature names in canonical (lexicographic) order.

    Parameters
    ----------
    k :
        k-mer length.  Default 4 produces 256 features (``fem_AAAA`` …
        ``fem_TTTT``).

    Returns
    -------
    list[str]
        Feature names of the form ``"fem_<kmer>"``, e.g. ``["fem_AAAA",
        "fem_AAAC", ..., "fem_TTTT"]``.
    """
    return [f"fem_{''.join(kmer)}" for kmer in itertools.product(_BASES, repeat=k)]


def _all_kmers(k: int) -> list[str]:
    """Return all k-mers over {A, C, G, T} in canonical order."""
    return ["".join(kmer) for kmer in itertools.product(_BASES, repeat=k)]


# ---------------------------------------------------------------------------
# Main feature computation
# ---------------------------------------------------------------------------


def compute_fem_features(
    bam: pysam.AlignmentFile,
    chrom: str,
    start: int,
    end: int,
    config: ExtractionConfig,
    reference_fasta: str | None = None,  # noqa: ARG001 – reserved for future use
) -> dict[str, float]:
    """
    Compute k-mer frequencies at fragment 5' ends within a genomic region.

    For each qualifying read pair in ``[start, end)``, the k-mer at the 5'
    end of read 1 (the first ``k`` bases of the read sequence) is extracted
    and tallied.  The resulting counts are normalised to sum to 1.0.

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
        Extraction configuration.  ``kmer_size``, ``mapq_min``,
        ``min_fragment_length``, ``max_fragment_length``,
        ``short_frag_min``, and ``short_frag_max`` are used.
    reference_fasta :
        Reserved for future use (sequence lookup from FASTA when read
        sequences are absent from the BAM).  Currently unused.

    Returns
    -------
    dict[str, float]
        Feature dictionary with ``4**k`` entries of the form
        ``"fem_AAAA": 0.012, ...``.  Values are normalised so that they
        sum to 1.0.  Returns an *empty* dict with a warning when:

        * No qualifying fragments are found in the region.
        * All read sequences are absent from the BAM (e.g. ``*`` CIGAR).

    Notes
    -----
    * Only fragments within ``[config.min_fragment_length,
      config.max_fragment_length]`` and with MAPQ ≥ ``config.mapq_min``
      are included.
    * k-mers containing non-{A,C,G,T} bases (e.g. ``N``) are discarded.
    * If *no* reads have sequence information but fragments exist, the
      function logs a warning and returns an empty dict rather than a
      uniform distribution, so that callers can detect the condition.
    """
    k = config.kmer_size
    canonical_kmers = _all_kmers(k)
    kmer_set = set(canonical_kmers)

    counts: Counter[str] = Counter()
    n_reads_with_seq = 0
    n_reads_total = 0

    for _frag_start, _frag_end, _frag_length, read1_seq in iter_fragments(
        bam,
        chrom,
        start,
        end,
        mapq_min=config.mapq_min,
        min_length=config.min_fragment_length,
        max_length=config.max_fragment_length,
    ):
        n_reads_total += 1
        if not read1_seq or len(read1_seq) < k:
            continue

        motif = read1_seq[:k].upper()
        if motif in kmer_set:
            counts[motif] += 1
            n_reads_with_seq += 1

    if n_reads_total == 0:
        logger.debug(
            "No qualifying fragments found in %s:%d-%d for FEM computation.",
            chrom,
            start,
            end,
        )
        return {}

    if n_reads_with_seq == 0:
        warnings.warn(
            f"No read sequences available in {chrom}:{start}-{end} for FEM features. "
            "The BAM may have been stripped of sequence data. Returning empty dict.",
            stacklevel=2,
        )
        return {}

    # Normalise counts to frequencies
    total = float(n_reads_with_seq)
    result: dict[str, float] = {}
    for kmer in canonical_kmers:
        result[f"fem_{kmer}"] = counts.get(kmer, 0) / total

    return result
