# SPDX-License-Identifier: GPL-3.0-or-later
"""
Tests for cfexpress.features.ndr — NDR score and coverage features.

Hand-computed reference
-----------------------
``compute_ndr_score`` accepts a raw coverage array plus the index of the TSS
within that array.  We build toy arrays directly (no BAM needed for the pure
scoring function).

NDR parameters used throughout (matching the function defaults):
    ndr_half_width = 150  → NDR window = [tss - 150, tss + 150]
    flank_start    = 200
    flank_end      = 500  → flank windows = [tss - 500, tss - 200]
                                            and [tss + 200, tss + 500]

Perfect-depletion example
--------------------------
coverage array of length 2001, TSS at index 1000.

    coverage[700:800]  = 10  (upstream flank region)
    coverage[1200:1300] = 10 (downstream flank region)
    everything else    = 0

With these numbers:
    mean_ndr   = mean(coverage[850:1151])  = 0.0
    mean_up    = mean(coverage[500:801])   = 10 * 100 / 301 ≈ 3.32
    mean_down  = mean(coverage[1200:1501]) = 10 * 100 / 301 ≈ 3.32
    mean_flank = 3.32
    NDR_score  = (3.32 - 0) / (3.32 + 1e-9) ≈ 1.0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pysam

from cfexpress._types import ExtractionConfig
from cfexpress.features.ndr import CoverageCache, compute_ndr_score, ndr_features
from tests.conftest import make_synthetic_bam

# ---------------------------------------------------------------------------
# Constants matching function defaults
# ---------------------------------------------------------------------------

TSS_OFFSET = 1000          # TSS sits at array index 1000
ARRAY_LEN = 2001
NDR_HW = 150
FLANK_START = 200
FLANK_END = 500


# ---------------------------------------------------------------------------
# Pure compute_ndr_score tests (no BAM required)
# ---------------------------------------------------------------------------


def _perfect_depletion_coverage() -> np.ndarray:
    """Coverage = 10 in both flanks, 0 in NDR and everywhere else."""
    cov = np.zeros(ARRAY_LEN, dtype=np.float64)
    cov[700:800] = 10.0    # upstream flank (partially inside [TSS-500, TSS-200])
    cov[1200:1300] = 10.0  # downstream flank (partially inside [TSS+200, TSS+500])
    return cov


class TestComputeNdrScore:
    """Unit tests for the pure ``compute_ndr_score`` function."""

    # ------------------------------------------------------------------
    # Perfect depletion → score ~ 1.0
    # ------------------------------------------------------------------

    def test_ndr_score_perfect_depletion(self) -> None:
        """
        Coverage = 0 in NDR, > 0 in flanks → NDR score close to 1.0.

        The exact value depends on how much of the flank windows have non-zero
        coverage.  The NDR window [850, 1150] is all zero so mean_ndr = 0.
        Any positive mean_flank yields score = (f - 0) / (f + ε) → 1.0.
        """
        cov = _perfect_depletion_coverage()
        score = compute_ndr_score(
            cov,
            tss_offset=TSS_OFFSET,
            ndr_half_width=NDR_HW,
            flank_start=FLANK_START,
            flank_end=FLANK_END,
        )
        assert not np.isnan(score), "Score should not be NaN for non-empty windows"
        assert score == pytest.approx(1.0, abs=0.01), (
            f"Expected NDR score ≈ 1.0, got {score:.4f}"
        )

    # ------------------------------------------------------------------
    # Uniform coverage → score ~ 0.0
    # ------------------------------------------------------------------

    def test_ndr_score_uniform_coverage(self) -> None:
        """Flat coverage everywhere → NDR score ≈ 0.0."""
        cov = np.ones(ARRAY_LEN, dtype=np.float64) * 5.0
        score = compute_ndr_score(
            cov,
            tss_offset=TSS_OFFSET,
            ndr_half_width=NDR_HW,
            flank_start=FLANK_START,
            flank_end=FLANK_END,
        )
        assert score == pytest.approx(0.0, abs=1e-6), (
            f"Uniform coverage should give NDR score ≈ 0, got {score}"
        )

    # ------------------------------------------------------------------
    # Enrichment at TSS → negative score
    # ------------------------------------------------------------------

    def test_ndr_score_enrichment(self) -> None:
        """
        Coverage is HIGHER at TSS than flanks → NDR score < 0.

        Enriched promoter (active gene modelled by open-chromatin but with
        high read pileup at the TSS itself, e.g. from CAGE data).
        """
        cov = np.zeros(ARRAY_LEN, dtype=np.float64)
        # NDR window enriched
        cov[TSS_OFFSET - NDR_HW: TSS_OFFSET + NDR_HW + 1] = 20.0
        # Flanks have lower coverage
        cov[TSS_OFFSET - FLANK_END: TSS_OFFSET - FLANK_START + 1] = 2.0
        cov[TSS_OFFSET + FLANK_START: TSS_OFFSET + FLANK_END + 1] = 2.0

        score = compute_ndr_score(
            cov,
            tss_offset=TSS_OFFSET,
            ndr_half_width=NDR_HW,
            flank_start=FLANK_START,
            flank_end=FLANK_END,
        )
        assert score < 0.0, (
            f"Coverage enriched at TSS should yield negative NDR score, got {score}"
        )

    # ------------------------------------------------------------------
    # Score range [-1, 1] under random coverage
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("seed", [0, 1, 42, 99, 123])
    def test_ndr_score_range(self, seed: int) -> None:
        """NDR score should always be ≤ 1.0 for non-negative coverage arrays."""
        rng = np.random.default_rng(seed)
        cov = rng.uniform(0, 20, size=ARRAY_LEN)
        score = compute_ndr_score(
            cov,
            tss_offset=TSS_OFFSET,
            ndr_half_width=NDR_HW,
            flank_start=FLANK_START,
            flank_end=FLANK_END,
        )
        if not np.isnan(score):
            assert score <= 1.0 + 1e-9, f"NDR score {score} exceeds 1.0"

    # ------------------------------------------------------------------
    # NaN when windows are out of bounds
    # ------------------------------------------------------------------

    def test_ndr_score_nan_when_windows_empty(self) -> None:
        """
        If the coverage array is so small that both flank windows are empty,
        the function must return NaN rather than crashing.
        """
        tiny_cov = np.array([5.0, 5.0, 5.0])
        score = compute_ndr_score(tiny_cov, tss_offset=1, ndr_half_width=150)
        # Both flank windows start at tss - 500 = -499 which clamps to empty → NaN
        assert np.isnan(score), (
            "Expected NaN when flank windows are outside array bounds"
        )

    # ------------------------------------------------------------------
    # Zero-coverage array → score is 0 (0 / (0 + ε) == 0)
    # ------------------------------------------------------------------

    def test_ndr_score_all_zeros(self) -> None:
        """All-zero coverage → (0 - 0) / (0 + 1e-9) = 0."""
        cov = np.zeros(ARRAY_LEN, dtype=np.float64)
        score = compute_ndr_score(
            cov,
            tss_offset=TSS_OFFSET,
            ndr_half_width=NDR_HW,
            flank_start=FLANK_START,
            flank_end=FLANK_END,
        )
        assert score == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# ndr_features (BAM-backed) tests
# ---------------------------------------------------------------------------


def _open_bam(path: str) -> pysam.AlignmentFile:
    return pysam.AlignmentFile(path, "rb")


_EXPECTED_NDR_KEYS = {
    "ndr_score",
    "ndr_coverage_mean",
    "flank_coverage_mean",
    "coverage_asymmetry",
    "coverage_peak_pos",
}


def test_ndr_features_returns_expected_keys(tmp_path: Path) -> None:
    """ndr_features() must return a dict containing exactly the 5 documented keys."""
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 5000, "length": 150}],
        tmp_path=tmp_path,
    )
    config = ExtractionConfig(
        window_size=1000,
        min_fragment_length=50,
        max_fragment_length=500,
        mapq_min=0,
    )
    bam = _open_bam(bam_path)
    try:
        feats = ndr_features(bam, "chr1", tss_pos=5075, config=config)
    finally:
        bam.close()

    assert set(feats.keys()) == _EXPECTED_NDR_KEYS, (
        f"Unexpected keys: {set(feats.keys()) ^ _EXPECTED_NDR_KEYS}"
    )


def test_ndr_features_no_fragments(tmp_path: Path) -> None:
    """
    ndr_features() on a region with no fragments should not crash and
    should return finite (or NaN) float values — not raise an exception.
    """
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 900_000, "length": 150}],
        tmp_path=tmp_path,
    )
    config = ExtractionConfig(
        window_size=500,
        min_fragment_length=50,
        max_fragment_length=500,
        mapq_min=0,
    )
    bam = _open_bam(bam_path)
    try:
        feats = ndr_features(bam, "chr1", tss_pos=100, config=config)
    finally:
        bam.close()

    # All values must be float (possibly NaN), not strings or None
    for k, v in feats.items():
        assert isinstance(v, float), f"Key {k!r} is not a float: {type(v)}"


def test_ndr_features_types_are_float(tmp_path: Path) -> None:
    """Every value returned by ndr_features() must be a Python float."""
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 1000, "length": 200}],
        tmp_path=tmp_path,
    )
    config = ExtractionConfig(window_size=500, mapq_min=0, min_fragment_length=50,
                              max_fragment_length=500)
    bam = _open_bam(bam_path)
    try:
        feats = ndr_features(bam, "chr1", tss_pos=1100, config=config)
    finally:
        bam.close()
    for k, v in feats.items():
        assert isinstance(v, float), f"Feature {k!r} has non-float value: {type(v)}"


def test_ndr_coverage_cache_consistent(tmp_path: Path) -> None:
    """
    Calling ndr_features() with and without a CoverageCache should produce
    identical results (the cache is transparent).
    """
    reads = [{"chrom": "chr1", "start": 3000 + i * 50, "length": 150}
             for i in range(5)]
    bam_path = make_synthetic_bam(reads, tmp_path=tmp_path)
    config = ExtractionConfig(window_size=500, mapq_min=0, min_fragment_length=50,
                              max_fragment_length=500)

    bam_no_cache = _open_bam(bam_path)
    bam_with_cache = _open_bam(bam_path)
    cache = CoverageCache()
    try:
        feats_nc = ndr_features(bam_no_cache, "chr1", tss_pos=3200, config=config,
                                cache=None)
        feats_wc = ndr_features(bam_with_cache, "chr1", tss_pos=3200, config=config,
                                cache=cache)
    finally:
        bam_no_cache.close()
        bam_with_cache.close()

    for key in _EXPECTED_NDR_KEYS:
        v_nc = feats_nc[key]
        v_wc = feats_wc[key]
        if np.isnan(v_nc) and np.isnan(v_wc):
            continue
        assert v_nc == pytest.approx(v_wc, abs=1e-9), (
            f"Cache mismatch for {key!r}: {v_nc} vs {v_wc}"
        )


def test_ndr_coverage_asymmetry_range(tmp_path: Path) -> None:
    """coverage_asymmetry should always be in [-1, 1]."""
    reads = [{"chrom": "chr1", "start": 2000 + i * 100, "length": 200}
             for i in range(10)]
    bam_path = make_synthetic_bam(reads, tmp_path=tmp_path)
    config = ExtractionConfig(window_size=1000, mapq_min=0, min_fragment_length=50,
                              max_fragment_length=500)
    bam = _open_bam(bam_path)
    try:
        feats = ndr_features(bam, "chr1", tss_pos=2500, config=config)
    finally:
        bam.close()

    asym = feats["coverage_asymmetry"]
    if not np.isnan(asym):
        assert -1.0 - 1e-9 <= asym <= 1.0 + 1e-9, (
            f"coverage_asymmetry {asym} is outside [-1, 1]"
        )
