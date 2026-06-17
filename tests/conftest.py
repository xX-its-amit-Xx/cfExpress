# SPDX-License-Identifier: GPL-3.0-or-later
"""
Shared pytest fixtures for cfExpress tests.

Run with: pytest tests/ -v --tb=short
Requires: pysam (and thus a Unix/Linux environment; use WSL or Docker on Windows)

This module provides:
- make_synthetic_bam()  — helper that writes a tiny paired-end BAM from a list of
  fragment descriptors and returns the path to the sorted+indexed file.
- A set of reusable pytest fixtures that exercise specific coverage geometries.
"""

from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam
import pytest

# ---------------------------------------------------------------------------
# BAM-building helper
# ---------------------------------------------------------------------------

_DEFAULT_SEQ = "ACGTACGTACGTACGT" * 4  # 64 bp; we truncate as needed
_READ_LEN = 50  # fixed read length for synthetic reads


def make_synthetic_bam(
    reads: list[dict[str, Any]],
    chrom_lengths: dict[str, int] | None = None,
    tmp_path: Path | None = None,
) -> str:
    """
    Create a tiny paired-end BAM file from a list of fragment descriptors.

    Each item in *reads* describes one *fragment* (insert).  Both mates are
    synthesised automatically:

    * **Read 1** starts at ``read['start']``, length ``_READ_LEN`` (50 bp).
      Its ``template_length`` is set to ``+length``.
    * **Read 2** (mate) starts at ``read['start'] + length - _READ_LEN``,
      length ``_READ_LEN``.  Its ``template_length`` is set to ``-length``.

    The function writes, sorts and indexes the BAM using pysam, then returns
    the path to the final ``.bam`` file.

    Parameters
    ----------
    reads :
        List of dicts; required keys: ``chrom``, ``start``, ``length``.
        Optional keys: ``mapq`` (default 60), ``seq`` (default: first 50 bp
        of ``_DEFAULT_SEQ``).
    chrom_lengths :
        Mapping of chromosome name → length.  Inferred from the reads when
        ``None`` (uses ``start + length + 1000`` as a generous upper bound).
    tmp_path :
        Directory in which to create the BAM.  A ``tempfile.mkdtemp()`` is
        used when ``None``.

    Returns
    -------
    str
        Absolute path to the sorted, indexed ``.bam`` file.
    """
    if tmp_path is None:
        tmp_dir = tempfile.mkdtemp()
        tmp_path = Path(tmp_dir)

    # Infer chromosome lengths from reads if not supplied
    if chrom_lengths is None:
        chrom_lengths = {}
        for r in reads:
            chrom = r["chrom"]
            needed = r["start"] + r["length"] + 1000
            chrom_lengths[chrom] = max(chrom_lengths.get(chrom, 0), needed)
    # Ensure minimum size
    for chrom in chrom_lengths:
        chrom_lengths[chrom] = max(chrom_lengths[chrom], 1)

    # Build SAM header
    header_dict: dict[str, Any] = {
        "HD": {"VN": "1.6", "SO": "unsorted"},
        "SQ": [{"SN": name, "LN": length} for name, length in chrom_lengths.items()],
    }

    unsorted_bam = str(tmp_path / "unsorted.bam")
    sorted_bam = str(tmp_path / "sorted.bam")

    header = pysam.AlignmentHeader.from_dict(header_dict)

    with pysam.AlignmentFile(unsorted_bam, "wb", header=header) as bam_out:
        read_idx = 0
        for frag in reads:
            chrom: str = frag["chrom"]
            frag_start: int = int(frag["start"])
            frag_length: int = int(frag["length"])
            mapq: int = int(frag.get("mapq", 60))
            seq_template: str = frag.get("seq", _DEFAULT_SEQ)

            # Ensure sequence is long enough
            while len(seq_template) < _READ_LEN:
                seq_template = seq_template * 2
            seq_r1 = seq_template[:_READ_LEN]
            seq_r2 = seq_template[:_READ_LEN]

            # Mate start: place read2 so the fragment ends at frag_start + frag_length
            mate_start: int = frag_start + frag_length - _READ_LEN
            # Guard against negative coordinates
            mate_start = max(0, mate_start)

            tid: int = header.get_tid(chrom)

            # ---- Read 1 ----
            r1 = pysam.AlignedSegment(header)
            r1.query_name = f"read_{read_idx}"
            r1.query_sequence = seq_r1
            r1.flag = 0x1 | 0x2 | 0x40  # paired, proper-pair, read1
            r1.reference_id = tid
            r1.reference_start = frag_start
            r1.mapping_quality = mapq
            r1.cigar = [(0, _READ_LEN)]  # 50M
            r1.next_reference_id = tid
            r1.next_reference_start = mate_start
            r1.template_length = frag_length
            r1.query_qualities = pysam.qualitystring_to_array("I" * _READ_LEN)

            # ---- Read 2 (mate) ----
            r2 = pysam.AlignedSegment(header)
            r2.query_name = f"read_{read_idx}"
            r2.query_sequence = seq_r2
            r2.flag = 0x1 | 0x2 | 0x80  # paired, proper-pair, read2
            r2.reference_id = tid
            r2.reference_start = mate_start
            r2.mapping_quality = mapq
            r2.cigar = [(0, _READ_LEN)]
            r2.next_reference_id = tid
            r2.next_reference_start = frag_start
            r2.template_length = -frag_length
            r2.query_qualities = pysam.qualitystring_to_array("I" * _READ_LEN)

            bam_out.write(r1)
            bam_out.write(r2)
            read_idx += 1

    # Sort and index
    pysam.sort("-o", sorted_bam, unsorted_bam)
    pysam.index(sorted_bam)

    return sorted_bam


# ---------------------------------------------------------------------------
# Reusable fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tmp_bam_single_frag(tmp_path: Path) -> str:
    """
    A BAM with exactly ONE fragment: chr1:1000-1150 (length 150 bp).

    Expected geometry
    -----------------
    * frag_start = 1000
    * frag_end   = 1150
    * frag_length = 150
    """
    return make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 1000, "length": 150}],
        tmp_path=tmp_path,
    )


@pytest.fixture
def tmp_bam_ndr_pattern(tmp_path: Path) -> str:
    """
    BAM designed to produce a near-perfect NDR score (~1.0).

    Layout (TSS at position 5000)
    ------------------------------
    * 10 fragments in left flank:  starts at 4200..4290, length 200 bp
      → fragment centres ~4300, well inside [TSS-500, TSS-200]
    * 10 fragments in right flank: starts at 5750..5840, length 200 bp
      → fragment centres ~5850, well inside [TSS+200, TSS+500]
    * Zero fragments inside the NDR window [TSS-150, TSS+150] = [4850, 5150]
    """
    reads: list[dict[str, Any]] = []
    # Left flank: 10 fragments, each 200 bp, centred around 4350
    for i in range(10):
        reads.append({"chrom": "chr1", "start": 4200 + i * 10, "length": 200})
    # Right flank: 10 fragments, each 200 bp, centred around 5850
    for i in range(10):
        reads.append({"chrom": "chr1", "start": 5750 + i * 10, "length": 200})
    return make_synthetic_bam(reads, tmp_path=tmp_path)


@pytest.fixture
def tmp_bam_mixed(tmp_path: Path) -> str:
    """
    BAM with 20 fragments: 10 short (100 bp) and 10 long (350 bp).

    Positions are spread around TSS=2000 so they are captured by the default
    window_size=1000.

    * Short fragments (100 bp): starts at 1600..1690
    * Long  fragments (350 bp): starts at 1700..1790
    """
    reads: list[dict[str, Any]] = []
    for i in range(10):
        reads.append({"chrom": "chr1", "start": 1600 + i * 10, "length": 100})
    for i in range(10):
        reads.append({"chrom": "chr1", "start": 1700 + i * 10, "length": 350})
    return make_synthetic_bam(reads, tmp_path=tmp_path)


@pytest.fixture
def sample_tss_df(tmp_bam_single_frag: str) -> pd.DataFrame:
    """
    A minimal TSS DataFrame pointing to the single-fragment BAM's locus.

    Provides five rows so that extractor tests get a non-trivial output.
    """
    return pd.DataFrame(
        {
            "gene_id": ["GENE1", "GENE2", "GENE3"],
            "gene_name": ["GeneOne", "GeneTwo", "GeneThree"],
            "chrom": ["chr1", "chr1", "chr1"],
            "pos": [1075, 1080, 1085],   # all inside / near the synthetic fragment
            "strand": ["+", "-", "+"],
        }
    )
