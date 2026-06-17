# SPDX-License-Identifier: GPL-3.0-or-later
"""
Shared data types and type aliases for cfExpress.

Design notes
------------
All configuration lives in ``ExtractionConfig`` so that it can be serialised
(JSON / pickle) and passed unchanged to joblib-parallel workers.  ``TSSRecord``
is intentionally a plain dataclass (not a NamedTuple) so that fields can be
extended without breaking callers that use keyword arguments.

Fragment-length thresholds follow the conventions of Snyder et al. 2016:
  - "short" fragments (120–180 bp) → nucleosome-free / linker regions
  - "long"  fragments (120–220 bp) → broader window used by some WPS implementations
The two ranges deliberately overlap; consumers choose the appropriate subset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Core biological record
# ---------------------------------------------------------------------------


@dataclass
class TSSRecord:
    """
    A single transcription-start site annotation.

    Coordinates are 0-based, matching pysam / BED convention.  The ``pos``
    field always refers to the TSS nucleotide regardless of strand.

    Attributes
    ----------
    chrom :
        Chromosome name as it appears in the reference FASTA / BAM header
        (e.g. ``"chr1"`` or ``"1"``).
    pos :
        TSS position, 0-based.
    strand :
        Transcription direction, ``'+'`` or ``'-'``.
    gene_id :
        Ensembl stable gene identifier (``ENSG…``).
    gene_name :
        HGNC gene symbol (e.g. ``"TP53"``).
    """

    chrom: str
    pos: int
    strand: str
    gene_id: str
    gene_name: str

    def __post_init__(self) -> None:
        if self.strand not in ("+", "-"):
            raise ValueError(
                f"strand must be '+' or '-', got {self.strand!r} for gene {self.gene_id}"
            )
        if self.pos < 0:
            raise ValueError(
                f"pos must be >= 0, got {self.pos} for gene {self.gene_id}"
            )

    def window(self, half_width: int) -> tuple[int, int]:
        """
        Return a symmetric window ``(start, end)`` around the TSS.

        Parameters
        ----------
        half_width :
            Number of base pairs to extend in each direction.

        Returns
        -------
        tuple[int, int]
            ``(start, end)`` in 0-based half-open coordinates.  ``start`` is
            clamped to 0 to avoid negative coordinates.
        """
        start = max(0, self.pos - half_width)
        end = self.pos + half_width
        return start, end


# ---------------------------------------------------------------------------
# Pipeline configuration
# ---------------------------------------------------------------------------


@dataclass
class ExtractionConfig:
    """
    All tunable parameters for fragmentomic feature extraction.

    Biological context
    ------------------
    Fragment-length thresholds encode the nucleosome biology:

    * ``short_frag_min`` / ``short_frag_max`` (default 120–180 bp) capture
      fragments that span a nucleosome-free linker or a single mononucleosome
      footprint.  Their enrichment around active TSS is the primary cfDNA
      expression signal (Snyder 2016, Ulz 2016).

    * ``wps_window`` is the "protection window" half-width used to compute the
      Windowed Protection Score.  A read whose mate pair straddles a position
      protects that position; the WPS at position *p* is (number of fragments
      with start < p − w AND end > p + w) − (number of fragments with an
      endpoint within [p − w, p + w]).

    * ``kmer_size`` controls the k-mer composition features derived from read
      sequences aligned near the TSS.  4-mers (256 features) provide a good
      balance between information content and overfitting risk.

    Attributes
    ----------
    window_size :
        Half-width (bp) of the genomic window extracted around each TSS.
        The full window spans ``[TSS − window_size, TSS + window_size)``.
    short_frag_min, short_frag_max :
        Fragment-length range (inclusive) considered "short" for WPS and
        coverage ratio features.
    long_frag_min, long_frag_max :
        Fragment-length range (inclusive) for the "long" fragment channel.
    wps_window :
        Half-width of the WPS protection window (bp).  Snyder et al. used 60 bp.
    mapq_min :
        Minimum mapping quality.  Reads below this threshold are skipped.
    min_fragment_length, max_fragment_length :
        Hard absolute filter applied before any feature-specific range check.
    kmer_size :
        k for k-mer composition features extracted from read 1 sequences.
    cache_dir :
        If not ``None``, coverage arrays are cached to disk in this directory
        so that repeated runs over the same BAM / region skip re-computation.
    n_jobs :
        Number of parallel workers for TSS-level feature extraction.
    expression_tpm_threshold :
        TPM value used to binarise a reference expression table into
        ``ACTIVE`` (TPM ≥ threshold) vs ``SILENT`` labels for training.
    normalize_coverage :
        If ``True``, coverage arrays are normalised by the genome-wide mean
        coverage before feature computation to make samples comparable.
    """

    window_size: int = 1000
    short_frag_min: int = 120
    short_frag_max: int = 180
    long_frag_min: int = 120
    long_frag_max: int = 220
    wps_window: int = 60
    mapq_min: int = 20
    min_fragment_length: int = 50
    max_fragment_length: int = 500
    kmer_size: int = 4
    cache_dir: Optional[Path] = None
    n_jobs: int = 4
    expression_tpm_threshold: float = 1.0
    normalize_coverage: bool = True

    def __post_init__(self) -> None:
        # Sanity-check ranges
        if self.short_frag_min >= self.short_frag_max:
            raise ValueError(
                f"short_frag_min ({self.short_frag_min}) must be < "
                f"short_frag_max ({self.short_frag_max})"
            )
        if self.long_frag_min >= self.long_frag_max:
            raise ValueError(
                f"long_frag_min ({self.long_frag_min}) must be < "
                f"long_frag_max ({self.long_frag_max})"
            )
        if self.min_fragment_length >= self.max_fragment_length:
            raise ValueError(
                f"min_fragment_length ({self.min_fragment_length}) must be < "
                f"max_fragment_length ({self.max_fragment_length})"
            )
        if self.wps_window <= 0:
            raise ValueError(f"wps_window must be > 0, got {self.wps_window}")
        if self.window_size <= 0:
            raise ValueError(f"window_size must be > 0, got {self.window_size}")
        if self.n_jobs < 1:
            raise ValueError(f"n_jobs must be >= 1, got {self.n_jobs}")
        if self.expression_tpm_threshold < 0:
            raise ValueError(
                f"expression_tpm_threshold must be >= 0, got {self.expression_tpm_threshold}"
            )
        if self.cache_dir is not None:
            self.cache_dir = Path(self.cache_dir)


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# A flat mapping from feature name to scalar value, produced per TSS.
# Keys follow the convention: "<feature_group>_<statistic>", e.g.
# "wps_mean", "short_frag_ratio", "kmer_ATAT".
FeatureDict = dict[str, float]

# A genomic interval in 0-based half-open coordinates (BED / pysam style).
# chrom is the raw chromosome string from the BAM / annotation file.
GenomeInterval = tuple[str, int, int]

__all__: list[str] = [
    "TSSRecord",
    "ExtractionConfig",
    "FeatureDict",
    "GenomeInterval",
]
