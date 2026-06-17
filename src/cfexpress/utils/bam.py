# SPDX-License-Identifier: GPL-3.0-or-later
"""
BAM / CRAM reading utilities for cfExpress.

All functions work with 0-based, half-open coordinates — the same convention
used by pysam, BED files, and the cfExpress ``GenomeInterval`` type alias.

Biological context
------------------
Cell-free DNA fragments are sequenced as paired-end reads.  The *fragment*
itself (the molecule that was end-repaired and ligated into a sequencing
library) is characterised by:

* **Insert size** — the distance between the outer edges of the two reads,
  reflecting the original DNA molecule length.
* **Fragment-length distribution** — actively transcribed loci have an
  enrichment of short fragments (120–180 bp) due to nucleosome-free regions
  around promoters.
* **Coverage depth** — used to normalise WPS and other positional signals.

Only read 1 (``is_read1``) is emitted per fragment to avoid double-counting
when both mates map.  The fragment coordinates are derived from ``reference_start``
and ``reference_start + template_length``, which pysam populates from the SAM
TLEN / PNEXT fields for properly-paired reads.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pysam

# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def validate_bam(bam_path: str | Path) -> None:
    """
    Verify that *bam_path* exists and has an accompanying index file.

    Raises
    ------
    FileNotFoundError
        If the BAM/CRAM file does not exist.
    FileNotFoundError
        If neither ``<bam>.bai`` nor ``<bam>.csi`` (for BAM) or
        ``<cram>.crai`` (for CRAM) index files can be found.

    Notes
    -----
    pysam will raise a cryptic ``ValueError`` when trying to fetch from an
    unindexed BAM; this function surfaces a clear, actionable message instead.
    Run ``samtools index <bam>`` to create the missing index.
    """
    bam_path = Path(bam_path)
    if not bam_path.exists():
        raise FileNotFoundError(f"BAM/CRAM file not found: {bam_path}")

    suffix = bam_path.suffix.lower()
    if suffix in (".bam",):
        candidate_indices = [
            bam_path.with_suffix(".bam.bai"),
            bam_path.parent / (bam_path.name + ".bai"),
            bam_path.with_suffix(".bam.csi"),
            bam_path.parent / (bam_path.name + ".csi"),
        ]
    elif suffix in (".cram",):
        candidate_indices = [
            bam_path.with_suffix(".cram.crai"),
            bam_path.parent / (bam_path.name + ".crai"),
        ]
    else:
        # Unknown extension — still check both common patterns
        candidate_indices = [
            Path(str(bam_path) + ".bai"),
            Path(str(bam_path) + ".csi"),
            Path(str(bam_path) + ".crai"),
        ]

    if not any(idx.exists() for idx in candidate_indices):
        checked = ", ".join(str(p) for p in candidate_indices)
        raise FileNotFoundError(
            f"No BAM/CRAM index found for {bam_path}.\n"
            f"Looked for: {checked}\n"
            f"Run: samtools index {bam_path}"
        )


def open_bam(bam_path: str | Path) -> pysam.AlignmentFile:
    """
    Open a BAM or CRAM file for reading, automatically selecting the correct
    pysam mode.

    Parameters
    ----------
    bam_path :
        Path to the ``.bam`` or ``.cram`` file.

    Returns
    -------
    pysam.AlignmentFile
        An open alignment file handle.  The caller is responsible for closing
        it (or using it as a context manager).

    Raises
    ------
    FileNotFoundError
        Via :func:`validate_bam` if the file or its index is missing.
    """
    bam_path = Path(bam_path)
    validate_bam(bam_path)

    suffix = bam_path.suffix.lower()
    mode = "rc" if suffix == ".cram" else "rb"
    return pysam.AlignmentFile(str(bam_path), mode)


# ---------------------------------------------------------------------------
# Fragment-level iteration
# ---------------------------------------------------------------------------


def iter_fragments(
    bam: pysam.AlignmentFile,
    chrom: str,
    start: int,
    end: int,
    mapq_min: int = 20,
    min_length: int = 50,
    max_length: int = 500,
) -> Iterator[tuple[int, int, int, str]]:
    """
    Iterate over cfDNA fragments overlapping ``[start, end)`` on *chrom*.

    Only one record per fragment is emitted: the read-1 mate of a properly
    paired pair.  The fragment boundaries are computed from the SAM TLEN field
    (``template_length``), which encodes the signed insert size.  A positive
    ``template_length`` on read 1 means the fragment spans from
    ``read.reference_start`` to ``read.reference_start + read.template_length``.

    Parameters
    ----------
    bam :
        Open :class:`pysam.AlignmentFile`.
    chrom :
        Chromosome / contig name as it appears in the BAM header.
    start :
        Fetch region start (0-based, inclusive).
    end :
        Fetch region end (0-based, exclusive).
    mapq_min :
        Minimum mapping quality.  Reads with MAPQ < ``mapq_min`` are skipped.
    min_length :
        Minimum fragment length (bp, inclusive).
    max_length :
        Maximum fragment length (bp, inclusive).

    Yields
    ------
    tuple[int, int, int, str]
        ``(frag_start, frag_end, frag_length, read1_seq)`` where:

        * ``frag_start`` — leftmost 0-based chromosome coordinate of the fragment.
        * ``frag_end``   — rightmost 0-based chromosome coordinate (exclusive).
        * ``frag_length`` — ``frag_end - frag_start``.
        * ``read1_seq``  — sequence of read 1 as a Python string (may contain
          ``N`` characters for low-quality bases).

    Notes
    -----
    The ``fetch`` call from pysam uses a half-open interval and returns *all*
    reads whose alignment overlaps the region, not just those whose fragment
    start falls within it.  Downstream consumers should apply an additional
    positional filter if they need strict containment.
    """
    for read in bam.fetch(chrom, start, end):
        # Skip unmapped, supplementary, secondary, duplicate reads
        if (
            read.is_unmapped
            or read.mate_is_unmapped
            or not read.is_proper_pair
            or read.is_supplementary
            or read.is_secondary
            or read.is_duplicate
        ):
            continue

        # Only emit read 1 to avoid double-counting
        if not read.is_read1:
            continue

        # Mapping quality filter
        if read.mapping_quality < mapq_min:
            continue

        # Derive fragment coordinates from template_length (TLEN field).
        # TLEN is positive when read 1 is to the left of read 2.
        tlen = read.template_length
        if tlen == 0:
            continue  # unpaired / single-end library edge case

        frag_start: int
        frag_end: int
        if tlen > 0:
            frag_start = read.reference_start
            frag_end = read.reference_start + tlen
        else:
            # Read 1 is downstream of read 2 (rearrangement or inversion edge
            # case); use absolute value to get the correct fragment length.
            frag_start = read.reference_start + tlen  # tlen is negative
            frag_end = read.reference_start

        frag_length = frag_end - frag_start

        # Fragment-length filter
        if frag_length < min_length or frag_length > max_length:
            continue

        seq: str = read.query_sequence or ""
        yield frag_start, frag_end, frag_length, seq


# ---------------------------------------------------------------------------
# Coverage arrays
# ---------------------------------------------------------------------------


def get_coverage(
    bam: pysam.AlignmentFile,
    chrom: str,
    start: int,
    end: int,
    mapq_min: int = 20,
    min_length: int = 50,
    max_length: int = 500,
) -> np.ndarray:
    """
    Compute per-position read depth across ``[start, end)`` on *chrom*.

    Uses pysam's ``count_coverage`` which is significantly faster than a
    pure-Python pile-up loop.  The four base-specific arrays (A, C, G, T) are
    summed to yield total depth.  Reads are pre-filtered by MAPQ; the
    ``min_length`` / ``max_length`` filters are enforced via the read-level
    filter callback.

    Parameters
    ----------
    bam :
        Open :class:`pysam.AlignmentFile`.
    chrom :
        Chromosome / contig name.
    start :
        Window start (0-based, inclusive).
    end :
        Window end (0-based, exclusive).
    mapq_min :
        Minimum mapping quality.
    min_length :
        Minimum read length to include (not fragment length; for fragment-length
        filtering use :func:`iter_fragments`).
    max_length :
        Maximum read length to include.

    Returns
    -------
    np.ndarray
        1-D integer array of length ``end - start`` with per-position depth.
    """
    # count_coverage returns four arrays (A, C, G, T) as lists of ints.
    # quality_threshold maps to base quality, not MAPQ; we use read_callback
    # for MAPQ filtering.
    def _read_callback(read: pysam.AlignedSegment) -> bool:
        if (
            read.is_unmapped
            or read.is_secondary
            or read.is_supplementary
            or read.is_duplicate
        ):
            return False
        if read.mapping_quality < mapq_min:
            return False
        rlen = read.query_length or 0
        return min_length <= rlen <= max_length

    a, c, g, t = bam.count_coverage(
        chrom,
        start,
        end,
        quality_threshold=0,  # disable base-quality filter; we handle at read level
        read_callback=_read_callback,
    )
    return np.array(a, dtype=np.int32) + np.array(c, dtype=np.int32) + \
           np.array(g, dtype=np.int32) + np.array(t, dtype=np.int32)


# ---------------------------------------------------------------------------
# Fragment-length distributions
# ---------------------------------------------------------------------------


def get_fragment_lengths(
    bam: pysam.AlignmentFile,
    chrom: str,
    start: int,
    end: int,
    mapq_min: int = 20,
    min_length: int = 50,
    max_length: int = 500,
) -> np.ndarray:
    """
    Return an array of fragment lengths for all qualifying fragments in a region.

    This is a thin convenience wrapper around :func:`iter_fragments` that
    collects only the length field.  The resulting distribution can be used to
    compute the short/long fragment ratio, modal fragment length, and other
    summary statistics that are strong cfDNA expression biomarkers.

    Parameters
    ----------
    bam :
        Open :class:`pysam.AlignmentFile`.
    chrom :
        Chromosome / contig name.
    start :
        Window start (0-based, inclusive).
    end :
        Window end (0-based, exclusive).
    mapq_min :
        Minimum mapping quality.
    min_length :
        Minimum fragment length (bp, inclusive).
    max_length :
        Maximum fragment length (bp, inclusive).

    Returns
    -------
    np.ndarray
        1-D array of fragment lengths (dtype ``int32``).  May be empty if no
        qualifying fragments are found in the region.

    Examples
    --------
    >>> lengths = get_fragment_lengths(bam, "chr1", 100000, 102000)
    >>> short_ratio = np.mean((lengths >= 120) & (lengths <= 180))
    """
    lengths = [
        frag_length
        for _, _, frag_length, _ in iter_fragments(
            bam, chrom, start, end,
            mapq_min=mapq_min,
            min_length=min_length,
            max_length=max_length,
        )
    ]
    return np.array(lengths, dtype=np.int32)


__all__: list[str] = [
    "validate_bam",
    "open_bam",
    "iter_fragments",
    "get_coverage",
    "get_fragment_lengths",
]
