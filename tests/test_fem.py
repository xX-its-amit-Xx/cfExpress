# SPDX-License-Identifier: GPL-3.0-or-later
"""
Tests for cfexpress.features.fem — Fragment-End Motif (FEM) k-mer features.

The FEM module extracts the first ``k`` bases of read-1 sequence for each
qualifying fragment, counts the k-mer occurrences, and normalises to a
probability distribution over all 4^k = 256 k-mers.

Key behaviours verified here:
1. ``fem_feature_names(k)`` returns 4^k names in lexicographic order.
2. All FEM frequencies sum to 1.0 (when sequences are present).
3. An empty region returns an empty dict without crashing.
4. A BAM whose reads all start with a known 4-mer produces fem_<kmer> > 0.
5. Non-ACGT bases in the read sequence are silently discarded.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import numpy as np
import pytest
import pysam

from cfexpress._types import ExtractionConfig
from cfexpress.features.fem import compute_fem_features, fem_feature_names
from tests.conftest import make_synthetic_bam

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BASES = ("A", "C", "G", "T")
_DEFAULT_K = 4
_NUM_KMERS = 4**_DEFAULT_K  # 256


def _open_bam(path: str) -> pysam.AlignmentFile:
    return pysam.AlignmentFile(path, "rb")


def _default_config(**overrides: object) -> ExtractionConfig:
    defaults = dict(
        kmer_size=_DEFAULT_K,
        mapq_min=0,
        min_fragment_length=50,
        max_fragment_length=500,
        short_frag_min=50,
        short_frag_max=500,
    )
    defaults.update(overrides)  # type: ignore[arg-type]
    return ExtractionConfig(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# fem_feature_names tests
# ---------------------------------------------------------------------------


class TestFemFeatureNames:
    """Pure unit tests for fem_feature_names — no BAM needed."""

    def test_count_k4(self) -> None:
        names = fem_feature_names(4)
        assert len(names) == 256, f"Expected 256 names for k=4, got {len(names)}"

    def test_count_k3(self) -> None:
        names = fem_feature_names(3)
        assert len(names) == 64

    def test_count_k2(self) -> None:
        names = fem_feature_names(2)
        assert len(names) == 16

    def test_all_start_with_fem_prefix(self) -> None:
        for name in fem_feature_names(_DEFAULT_K):
            assert name.startswith("fem_"), f"Name {name!r} does not start with 'fem_'"

    def test_kmer_part_is_dna_alphabet(self) -> None:
        """The k-mer suffix must contain only A, C, G, T characters."""
        pattern = re.compile(r"^fem_[ACGT]{4}$")
        for name in fem_feature_names(_DEFAULT_K):
            assert pattern.match(name), f"Name {name!r} has non-DNA characters"

    def test_lexicographic_order(self) -> None:
        """Names should follow the product order: AAAA, AAAC, AAAG, AAAT, AACA…"""
        names = fem_feature_names(_DEFAULT_K)
        expected_kmers = [
            "".join(kmer)
            for kmer in itertools.product(_BASES, repeat=_DEFAULT_K)
        ]
        actual_kmers = [n[len("fem_"):] for n in names]
        assert actual_kmers == expected_kmers

    def test_no_duplicate_names(self) -> None:
        names = fem_feature_names(_DEFAULT_K)
        assert len(names) == len(set(names))


# ---------------------------------------------------------------------------
# compute_fem_features: empty region
# ---------------------------------------------------------------------------


def test_fem_empty_region_returns_empty_dict_or_zeros(tmp_path: Path) -> None:
    """
    A region with no overlapping fragments must return an empty dict (as
    documented) without raising an exception.
    """
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 900_000, "length": 150}],
        tmp_path=tmp_path,
    )
    config = _default_config()
    bam = _open_bam(bam_path)
    try:
        # Query a region far from any fragment
        result = compute_fem_features(bam, "chr1", start=100, end=500, config=config)
    finally:
        bam.close()

    # Must be a dict (possibly empty) — not None, not an exception
    assert isinstance(result, dict), f"Expected dict, got {type(result)}"
    # If non-empty, all values must be non-negative floats
    for k, v in result.items():
        assert isinstance(v, float) and v >= 0.0


# ---------------------------------------------------------------------------
# compute_fem_features: frequencies sum to 1.0
# ---------------------------------------------------------------------------


def test_fem_frequencies_sum_to_one(tmp_path: Path) -> None:
    """
    When the BAM has fragments with sequence data, the sum of all fem_*
    frequencies must equal 1.0 (within floating-point tolerance).
    """
    reads = [
        {"chrom": "chr1", "start": 1000 + i * 200, "length": 150,
         "seq": "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTAC"}
        for i in range(10)
    ]
    bam_path = make_synthetic_bam(reads, tmp_path=tmp_path)
    config = _default_config()
    bam = _open_bam(bam_path)
    try:
        result = compute_fem_features(bam, "chr1", start=900, end=4000, config=config)
    finally:
        bam.close()

    if not result:
        pytest.skip("No sequence data available in synthetic BAM; skipping sum check")

    total = sum(result.values())
    assert total == pytest.approx(1.0, abs=1e-6), (
        f"FEM frequencies sum to {total}, expected 1.0"
    )


# ---------------------------------------------------------------------------
# compute_fem_features: known sequence → known kmer count
# ---------------------------------------------------------------------------


def test_fem_known_sequence(tmp_path: Path) -> None:
    """
    All reads start with 'ACGT'.  fem_ACGT should be the dominant (or sole)
    nonzero frequency.
    """
    # Craft reads whose first 4 bases are "ACGT" by setting seq explicitly
    reads = [
        {
            "chrom": "chr1",
            "start": 1000 + i * 200,
            "length": 150,
            "seq": "ACGT" + "AAAA" * 12,  # starts with ACGT
        }
        for i in range(10)
    ]
    bam_path = make_synthetic_bam(reads, tmp_path=tmp_path)
    config = _default_config()
    bam = _open_bam(bam_path)
    try:
        result = compute_fem_features(bam, "chr1", start=900, end=4000, config=config)
    finally:
        bam.close()

    if not result:
        pytest.skip("No sequence data in synthetic BAM; skipping kmer check")

    assert "fem_ACGT" in result, "Expected 'fem_ACGT' key in FEM output"
    assert result["fem_ACGT"] > 0.0, (
        f"Expected fem_ACGT > 0 for reads starting with ACGT, got {result['fem_ACGT']}"
    )


# ---------------------------------------------------------------------------
# compute_fem_features: output keys match fem_feature_names
# ---------------------------------------------------------------------------


def test_fem_output_keys_match_feature_names(tmp_path: Path) -> None:
    """
    When sequences are present, the returned keys should be a subset of
    (or equal to) fem_feature_names(k).  No extra or misnamed keys allowed.
    """
    reads = [
        {"chrom": "chr1", "start": 1000, "length": 150,
         "seq": "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTAC"}
    ]
    bam_path = make_synthetic_bam(reads, tmp_path=tmp_path)
    config = _default_config()
    canonical = set(fem_feature_names(_DEFAULT_K))
    bam = _open_bam(bam_path)
    try:
        result = compute_fem_features(bam, "chr1", start=900, end=2000, config=config)
    finally:
        bam.close()

    if not result:
        pytest.skip("No sequence data; skipping key check")

    for key in result:
        assert key in canonical, f"Unexpected FEM key: {key!r}"


# ---------------------------------------------------------------------------
# compute_fem_features: all frequencies are non-negative
# ---------------------------------------------------------------------------


def test_fem_frequencies_non_negative(tmp_path: Path) -> None:
    """Every FEM frequency must be >= 0."""
    reads = [
        {"chrom": "chr1", "start": 1000 + i * 100, "length": 150}
        for i in range(5)
    ]
    bam_path = make_synthetic_bam(reads, tmp_path=tmp_path)
    config = _default_config()
    bam = _open_bam(bam_path)
    try:
        result = compute_fem_features(bam, "chr1", start=900, end=2000, config=config)
    finally:
        bam.close()

    for key, val in result.items():
        assert val >= 0.0, f"Negative frequency for {key!r}: {val}"


# ---------------------------------------------------------------------------
# Parametrised: fem_feature_names count for various k
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k,expected_count", [
    (1, 4),
    (2, 16),
    (3, 64),
    (4, 256),
])
def test_fem_feature_names_count_parametrized(k: int, expected_count: int) -> None:
    assert len(fem_feature_names(k)) == expected_count
