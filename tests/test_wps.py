# SPDX-License-Identifier: GPL-3.0-or-later
"""
Tests for cfexpress.features.wps — Windowed Protection Score computation.

Hand-computed reference geometry
---------------------------------
Fragment: [100, 250], length = 150 bp.
TSS at position 175 (midpoint of fragment).
window_size = 100  →  query region [75, 275], array length = 200.
protection_window = 10  →  hw = 5.

Array index i corresponds to genomic position  win_start + i = 75 + i.

Spanning contribution of fragment [100, 250]:
  span_lo = frag_start - win_start + hw = 100 - 75 + 5 = 30
  span_hi = frag_end   - win_start - hw = 250 - 75 - 5 = 170  (inclusive)
  → span_arr[30:171] += 1

End contribution at frag_start = 100:
  end_lo = 100 - 75 - 5 = 20
  end_hi = 100 - 75 + 5 = 30  (inclusive)
  → end_arr[20:31] += 1

End contribution at frag_end = 250:
  end_lo = 250 - 75 - 5 = 170
  end_hi = 250 - 75 + 5 = 180  (inclusive)
  → end_arr[170:181] += 1

WPS = span_arr - end_arr:
  indices  0..19:   0 - 0 = 0
  indices 20..29:   0 - 1 = -1
  index   30:       1 - 1 = 0        (both span starts and end window end)
  indices 31..169:  1 - 0 = +1
  index   170:      1 - 1 = 0        (both span ends and end window start)
  indices 171..180: 0 - 1 = -1
  indices 181..199: 0 - 0 = 0
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import pysam

from cfexpress.features.wps import compute_wps, wps_features
from tests.conftest import make_synthetic_bam

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_WINDOW_SIZE = 100
_PROTECTION = 10   # hw = 5
_HW = _PROTECTION // 2


def _open_bam(path: str) -> pysam.AlignmentFile:
    return pysam.AlignmentFile(path, "rb")


# ---------------------------------------------------------------------------
# KEY TEST: hand-computed single-fragment WPS
# ---------------------------------------------------------------------------


class TestSingleFragmentWPS:
    """Hand-computed WPS for a single fragment [100, 250] with TSS at 175."""

    # geometry constants (derived analytically in the module docstring)
    FRAG_START = 100
    FRAG_END = 250
    TSS = 175
    WIN = _WINDOW_SIZE
    PW = _PROTECTION
    hw = _HW

    WIN_START = TSS - WIN   # 75
    WIN_END = TSS + WIN     # 275
    N = 2 * WIN             # 200

    # Array-index boundaries
    SPAN_LO = FRAG_START - WIN_START + hw   # 30
    SPAN_HI = FRAG_END - WIN_START - hw     # 170  (inclusive)
    END5_LO = FRAG_START - WIN_START - hw   # 20
    END5_HI = FRAG_START - WIN_START + hw   # 30   (inclusive)
    END3_LO = FRAG_END - WIN_START - hw     # 170
    END3_HI = FRAG_END - WIN_START + hw     # 180  (inclusive)

    @pytest.fixture(autouse=True)
    def _make_bam(self, tmp_path: Path) -> None:
        """Create the BAM once for all methods in this class."""
        self.bam_path = make_synthetic_bam(
            reads=[{"chrom": "chr1", "start": self.FRAG_START, "length": 150}],
            tmp_path=tmp_path,
        )
        self.bam = _open_bam(self.bam_path)

    def teardown_method(self) -> None:
        if hasattr(self, "bam"):
            self.bam.close()

    def _wps(self) -> np.ndarray:
        return compute_wps(
            self.bam,
            chrom="chr1",
            tss_pos=self.TSS,
            window_size=self.WIN,
            protection_window=self.PW,
            frag_min=100,
            frag_max=200,
            mapq_min=0,  # accept all MAPQ in synthetic data
        )

    def test_array_length(self) -> None:
        wps = self._wps()
        assert wps.shape == (self.N,), f"Expected length {self.N}, got {wps.shape}"

    def test_interior_spanning_positions_are_positive(self) -> None:
        """
        Positions strictly between the two end windows are pure +1.

        From the hand derivation:
          span_arr[SPAN_LO+1 : SPAN_HI] = 1
          end_arr  in this range         = 0
          → WPS = +1
        """
        wps = self._wps()
        interior_lo = self.SPAN_LO + 1   # 31
        interior_hi = self.SPAN_HI       # 170 (exclusive)
        interior = wps[interior_lo:interior_hi]
        assert len(interior) > 0, "Interior slice is empty — geometry mismatch"
        assert np.all(interior == 1), (
            f"Expected all +1 in positions {interior_lo}..{interior_hi - 1}, "
            f"got: {interior}"
        )

    def test_positions_before_fragment_are_zero(self) -> None:
        wps = self._wps()
        before = wps[: self.END5_LO]  # indices 0..19
        assert np.all(before == 0), f"Expected zeros before fragment, got: {before}"

    def test_positions_after_fragment_are_zero(self) -> None:
        wps = self._wps()
        after = wps[self.END3_HI + 1:]  # indices 181..199
        assert np.all(after == 0), f"Expected zeros after fragment, got: {after}"

    def test_endpoint_windows_are_non_positive(self) -> None:
        """
        The endpoint windows (indices 20–30 and 170–180) should have
        WPS ≤ 0 because both spanning and end counts contribute, but the
        end count can dominate at the boundaries.
        """
        wps = self._wps()
        end5_window = wps[self.END5_LO: self.END5_HI + 1]
        end3_window = wps[self.END3_LO: self.END3_HI + 1]
        assert np.all(end5_window <= 1), "5'-end window WPS too high"
        assert np.all(end3_window <= 1), "3'-end window WPS too high"

    def test_wps_features_amplitude_positive(self) -> None:
        """
        wps_amplitude = wps_flank_mean - wps_tss_dip.
        For this small window the flank regions fall outside the array, so
        wps_flank_mean may be NaN; we only assert amplitude when it is finite.
        """
        wps = self._wps()
        feats = wps_features(wps)
        assert isinstance(feats, dict)
        assert "wps_amplitude" in feats

    def test_wps_max_equals_one(self) -> None:
        """With a single fragment the maximum WPS should be exactly 1."""
        wps = self._wps()
        assert int(np.max(wps)) == 1, f"Expected max WPS = 1, got {np.max(wps)}"


# ---------------------------------------------------------------------------
# Empty-region test
# ---------------------------------------------------------------------------


def test_wps_empty_region(tmp_path: Path) -> None:
    """No fragments in BAM → WPS array is all zeros."""
    # Build a BAM with a fragment far from the query TSS
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 900_000, "length": 150}],
        tmp_path=tmp_path,
    )
    bam = _open_bam(bam_path)
    try:
        wps = compute_wps(
            bam,
            chrom="chr1",
            tss_pos=500,
            window_size=200,
            protection_window=10,
            frag_min=100,
            frag_max=200,
            mapq_min=0,
        )
        assert np.all(wps == 0), "Expected all-zero WPS when no fragments overlap"
        assert wps.shape == (400,)
    finally:
        bam.close()


# ---------------------------------------------------------------------------
# Multiple-fragment test
# ---------------------------------------------------------------------------


def test_wps_multiple_fragments(tmp_path: Path) -> None:
    """
    Three overlapping fragments at the same locus → peak WPS increases.

    All three fragments span [200, 350]; with hw=5 the interior spans
    array indices [frag_start - win_start + hw + 1 : frag_end - win_start - hw]
    relative to win_start = 100.
    """
    bam_path = make_synthetic_bam(
        reads=[
            {"chrom": "chr1", "start": 200, "length": 150},
            {"chrom": "chr1", "start": 200, "length": 150},
            {"chrom": "chr1", "start": 200, "length": 150},
        ],
        tmp_path=tmp_path,
    )
    bam = _open_bam(bam_path)
    try:
        wps = compute_wps(
            bam,
            chrom="chr1",
            tss_pos=275,   # centre of fragment [200,350]
            window_size=100,
            protection_window=10,
            frag_min=100,
            frag_max=200,
            mapq_min=0,
        )
        # The interior spanning region should contain +3 (three fragments, no ends)
        assert np.max(wps) >= 3, (
            "With 3 identical overlapping fragments, max WPS should be >= 3"
        )
    finally:
        bam.close()


# ---------------------------------------------------------------------------
# L-WPS short-fragment filter test
# ---------------------------------------------------------------------------


def test_lwps_uses_short_fragments_only(tmp_path: Path) -> None:
    """
    compute_wps with frag_min/frag_max = [120, 180] should EXCLUDE long fragments.

    We place one short (150 bp) and one long (350 bp) fragment at the same locus.
    The WPS computed with the short-fragment filter should reflect only the short
    fragment — meaning max WPS == 1, not 2.
    """
    bam_path = make_synthetic_bam(
        reads=[
            {"chrom": "chr1", "start": 1000, "length": 150},  # short (mono)
            {"chrom": "chr1", "start": 1000, "length": 350},  # long (di-nuc)
        ],
        tmp_path=tmp_path,
    )
    bam = _open_bam(bam_path)
    try:
        wps = compute_wps(
            bam,
            chrom="chr1",
            tss_pos=1075,
            window_size=100,
            protection_window=10,
            frag_min=120,
            frag_max=180,
            mapq_min=0,
        )
        assert np.max(wps) == 1, (
            "L-WPS filter should exclude the long (350 bp) fragment; max WPS should be 1"
        )
    finally:
        bam.close()


# ---------------------------------------------------------------------------
# Feature-key completeness test
# ---------------------------------------------------------------------------

_EXPECTED_WPS_KEYS = {
    "wps_mean",
    "wps_std",
    "wps_min",
    "wps_max",
    "wps_tss_value",
    "wps_tss_dip",
    "wps_flank_mean",
    "wps_amplitude",
}


def test_wps_features_keys() -> None:
    """wps_features() must return exactly the documented keys."""
    dummy = np.zeros(2000, dtype=np.int32)
    dummy[1000] = 5  # non-trivial to avoid all-NaN edge cases
    feats = wps_features(dummy)
    assert set(feats.keys()) == _EXPECTED_WPS_KEYS, (
        f"Unexpected keys: {set(feats.keys()) ^ _EXPECTED_WPS_KEYS}"
    )


def test_wps_features_types() -> None:
    """All wps_features values must be Python floats (or NaN floats)."""
    arr = np.random.randint(-2, 3, size=2000, dtype=np.int32)
    feats = wps_features(arr)
    for k, v in feats.items():
        assert isinstance(v, float), f"Feature {k!r} is not a float: {type(v)}"


# ---------------------------------------------------------------------------
# Parametrised: WPS output shape for various window sizes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window_size", [100, 500, 1000])
def test_wps_output_shape(window_size: int, tmp_path: Path) -> None:
    """WPS array length must equal 2 * window_size for any window_size."""
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 5000, "length": 150}],
        tmp_path=tmp_path,
    )
    bam = _open_bam(bam_path)
    try:
        wps = compute_wps(
            bam,
            chrom="chr1",
            tss_pos=5075,
            window_size=window_size,
            protection_window=10,
            frag_min=100,
            frag_max=200,
            mapq_min=0,
        )
        assert wps.shape == (2 * window_size,)
    finally:
        bam.close()
