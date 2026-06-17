# SPDX-License-Identifier: GPL-3.0-or-later
"""
Tests for cfexpress.features.fragment — fragment-length distribution features.

Hand-computed reference
-----------------------
Input array: 10 × 150 bp (mononucleosomal) + 10 × 100 bp (short / sub-nuc)

    frags = np.array([150]*10 + [100]*10)   # n = 20

Boundary constants from the source (fragment.py):
    _MONO_MIN  = 120,  _MONO_MAX  = 180  →  mono_fraction = 10/20 = 0.5
    _SHORT_MAX = 120                      →  short_fraction = 10/20 = 0.5
                                             (< 120 means the 100-bp group)
    _DI_MIN    = 300,  _DI_MAX    = 400  →  di_fraction = 0/20 = 0.0

Statistics:
    frag_mean   = (10*150 + 10*100) / 20 = 125.0
    frag_median = 125.0 (sorted: 100×10 then 150×10; median midpoint 125)
    frag_std    = std([150]*10 + [100]*10, ddof=0) = 25.0
    frag_iqr    = Q75 - Q25 = 150 - 100 = 50.0

    short_long_ratio = 0.5 / (0.5 + 1e-9) ≈ 1.0

Notes
-----
* The median of [100]*10 + [150]*10 is the average of the 10th and 11th
  values (0-indexed: index 9 = 100, index 10 = 150) → (100+150)/2 = 125.0.
* frag_entropy and frag_mode are bin-based; we test bounds rather than exact
  values, since histogram bin edges shift with _BIN_RANGE and _N_BINS.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import entropy as scipy_entropy

from cfexpress.features.fragment import compute_fragment_length_features

# ---------------------------------------------------------------------------
# Constants mirroring fragment.py internals
# ---------------------------------------------------------------------------

_MONO_MIN = 120
_MONO_MAX = 180
_SHORT_MAX = 120
_DI_MIN = 300
_DI_MAX = 400
_N_BINS = 20
_BIN_RANGE = (50, 500)

# ---------------------------------------------------------------------------
# KEY TEST: hand-computed values for a known input
# ---------------------------------------------------------------------------


class TestFragmentFeaturesKnownValues:
    """
    Exact numeric assertions for the 10×150 + 10×100 mixture described in the
    module docstring.
    """

    @pytest.fixture(autouse=True)
    def _setup(self) -> None:
        self.frags = np.array([150] * 10 + [100] * 10, dtype=np.float64)
        self.feats = compute_fragment_length_features(self.frags)

    def test_mono_fraction(self) -> None:
        assert self.feats["mono_fraction"] == pytest.approx(0.5, abs=1e-9)

    def test_short_fraction(self) -> None:
        assert self.feats["short_fraction"] == pytest.approx(0.5, abs=1e-9)

    def test_di_fraction(self) -> None:
        assert self.feats["di_fraction"] == pytest.approx(0.0, abs=1e-9)

    def test_frag_mean(self) -> None:
        assert self.feats["frag_mean"] == pytest.approx(125.0, abs=1e-6)

    def test_frag_median(self) -> None:
        assert self.feats["frag_median"] == pytest.approx(125.0, abs=1e-6)

    def test_frag_std(self) -> None:
        assert self.feats["frag_std"] == pytest.approx(25.0, abs=1e-6)

    def test_frag_iqr(self) -> None:
        # Q25 of [100]*10 + [150]*10 = 100, Q75 = 150 → IQR = 50
        assert self.feats["frag_iqr"] == pytest.approx(50.0, abs=1e-6)

    def test_short_long_ratio(self) -> None:
        # short_fraction / (mono_fraction + 1e-9) = 0.5 / 0.5 ≈ 1.0
        expected = 0.5 / (0.5 + 1e-9)
        assert self.feats["short_long_ratio"] == pytest.approx(expected, rel=1e-6)

    def test_entropy_positive(self) -> None:
        """Entropy of a two-bin distribution must be positive."""
        assert self.feats["frag_entropy"] > 0.0


# ---------------------------------------------------------------------------
# Edge case: empty array
# ---------------------------------------------------------------------------


class TestFragmentFeaturesEmpty:
    """All features must be NaN (not raise) when the input is empty."""

    @pytest.fixture(autouse=True)
    def _setup(self) -> None:
        self.feats = compute_fragment_length_features(np.array([], dtype=np.float64))

    _EXPECTED_KEYS = {
        "frag_mean", "frag_median", "frag_std", "frag_iqr",
        "mono_fraction", "short_fraction", "di_fraction",
        "short_long_ratio", "frag_entropy", "frag_mode",
    }

    def test_all_keys_present(self) -> None:
        assert set(self.feats.keys()) == self._EXPECTED_KEYS

    def test_all_nan(self) -> None:
        for key, val in self.feats.items():
            assert math.isnan(val), f"Expected NaN for {key!r}, got {val}"


# ---------------------------------------------------------------------------
# All-mono case
# ---------------------------------------------------------------------------


def test_fragment_features_all_mono() -> None:
    """100% mononucleosomal fragments → mono_fraction == 1.0, di_fraction == 0."""
    frags = np.array([150] * 50, dtype=np.float64)  # all in [120, 180]
    feats = compute_fragment_length_features(frags)
    assert feats["mono_fraction"] == pytest.approx(1.0, abs=1e-9)
    assert feats["short_fraction"] == pytest.approx(0.0, abs=1e-9)
    assert feats["di_fraction"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# All-short case
# ---------------------------------------------------------------------------


def test_fragment_features_all_short() -> None:
    """All fragments shorter than _SHORT_MAX → short_fraction == 1.0."""
    frags = np.array([80] * 20, dtype=np.float64)  # all < 120
    feats = compute_fragment_length_features(frags)
    assert feats["short_fraction"] == pytest.approx(1.0, abs=1e-9)
    assert feats["mono_fraction"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# All-di case
# ---------------------------------------------------------------------------


def test_fragment_features_all_di() -> None:
    """All di-nucleosomal fragments → di_fraction == 1.0."""
    frags = np.array([350] * 30, dtype=np.float64)
    feats = compute_fragment_length_features(frags)
    assert feats["di_fraction"] == pytest.approx(1.0, abs=1e-9)
    assert feats["mono_fraction"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# short_long_ratio
# ---------------------------------------------------------------------------


def test_short_long_ratio() -> None:
    """short_long_ratio = short_fraction / (mono_fraction + 1e-9)."""
    # 5 short (80 bp) + 15 mono (150 bp)
    frags = np.array([80] * 5 + [150] * 15, dtype=np.float64)
    feats = compute_fragment_length_features(frags)
    expected = feats["short_fraction"] / (feats["mono_fraction"] + 1e-9)
    assert feats["short_long_ratio"] == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# Entropy edge cases
# ---------------------------------------------------------------------------


def test_frag_entropy_single_length() -> None:
    """
    All fragments the same length → all probability mass in one bin →
    entropy = 0 (the all-in-one-bin distribution has H=0).
    """
    # Use 150 bp, which falls in the _BIN_RANGE [50, 500]
    frags = np.array([150] * 100, dtype=np.float64)
    feats = compute_fragment_length_features(frags)
    assert feats["frag_entropy"] == pytest.approx(0.0, abs=1e-9)


def test_frag_entropy_uniform() -> None:
    """
    A maximally uniform distribution across all 20 bins should yield entropy
    close to ln(20) nats — the theoretical maximum for 20 equiprobable bins.
    """
    # Put exactly one fragment in the centre of each of the 20 bins
    bin_edges = np.linspace(_BIN_RANGE[0], _BIN_RANGE[1], _N_BINS + 1)
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    frags = bin_centres.astype(np.float64)  # one fragment per bin

    feats = compute_fragment_length_features(frags)
    max_entropy = float(scipy_entropy(np.ones(_N_BINS) / _N_BINS))
    assert feats["frag_entropy"] == pytest.approx(max_entropy, rel=1e-6)


# ---------------------------------------------------------------------------
# frag_mode: most common bin centre
# ---------------------------------------------------------------------------


def test_frag_mode_matches_most_common_bin() -> None:
    """
    Place many fragments in the ~150 bp region and a few elsewhere.
    frag_mode should point to the heavily-occupied bin.
    """
    # 100 fragments at 150 bp (bin containing 150 is the most occupied)
    frags = np.array([150.0] * 100 + [300.0] * 5 + [80.0] * 3)
    feats = compute_fragment_length_features(frags)
    # The mode should be in the neighbourhood of 150 (within one bin width = 22.5 bp)
    bin_width = (_BIN_RANGE[1] - _BIN_RANGE[0]) / _N_BINS  # 22.5
    assert abs(feats["frag_mode"] - 150.0) <= bin_width + 1e-6, (
        f"Expected frag_mode near 150, got {feats['frag_mode']}"
    )


# ---------------------------------------------------------------------------
# Parametrised: output keys are always the same set
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "frags",
    [
        np.array([150.0]),
        np.array([150.0] * 5 + [100.0] * 3 + [350.0] * 2),
        np.linspace(50, 500, 50),
    ],
    ids=["single", "mixed", "linspace"],
)
def test_feature_keys_invariant(frags: np.ndarray) -> None:
    """The returned key set must always be the same 10 keys."""
    expected = {
        "frag_mean", "frag_median", "frag_std", "frag_iqr",
        "mono_fraction", "short_fraction", "di_fraction",
        "short_long_ratio", "frag_entropy", "frag_mode",
    }
    feats = compute_fragment_length_features(frags)
    assert set(feats.keys()) == expected
