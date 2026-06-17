# SPDX-License-Identifier: GPL-3.0-or-later
"""
Tests for cfexpress.features.extractor — high-level TSS feature extraction.

These tests exercise extract_tss_features() end-to-end (real BAM + DataFrame
round-trip) and the FeatureMatrix helper class.

All BAM I/O is done through the make_synthetic_bam() fixture from conftest.py.
Tests use n_jobs=1 to avoid joblib / loky subprocess overhead in CI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cfexpress._types import ExtractionConfig
from cfexpress.features.extractor import FeatureMatrix, extract_tss_features
from tests.conftest import make_synthetic_bam

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_REQUIRED_TSS_COLS = ("chrom", "pos", "strand", "gene_id", "gene_name")

# Expected feature-column prefixes in the output (not metadata)
_EXPECTED_PREFIXES = {"wps_", "ndr_", "frag_"}

# Metadata columns that must always be present in the output DataFrame
_META_COLS = {"gene_name", "chrom", "pos", "strand"}


def _minimal_config(**overrides: object) -> ExtractionConfig:
    """Return a config with small windows suitable for tiny synthetic BAMs."""
    defaults = dict(
        window_size=200,
        mapq_min=0,
        min_fragment_length=50,
        max_fragment_length=500,
        short_frag_min=50,
        short_frag_max=500,
        wps_window=10,
        n_jobs=1,
    )
    defaults.update(overrides)  # type: ignore[arg-type]
    return ExtractionConfig(**defaults)  # type: ignore[arg-type]


def _make_tss_df(
    gene_ids: list[str],
    positions: list[int],
    chrom: str = "chr1",
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gene_id": gene_ids,
            "gene_name": [f"Gene_{g}" for g in gene_ids],
            "chrom": chrom,
            "pos": positions,
            "strand": "+",
        }
    )


# ---------------------------------------------------------------------------
# Smoke test: extract_tss_features returns a DataFrame
# ---------------------------------------------------------------------------


def test_extract_returns_dataframe(tmp_path: Path) -> None:
    """Given a synthetic BAM and TSS df, extract_tss_features returns a DataFrame."""
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 1000, "length": 150}],
        tmp_path=tmp_path,
    )
    tss_df = _make_tss_df(["GENE1"], [1075])
    config = _minimal_config()

    result = extract_tss_features(
        bam_path, tss_df, config=config, n_jobs=1, show_progress=False
    )

    assert isinstance(result, pd.DataFrame), (
        f"Expected pd.DataFrame, got {type(result)}"
    )
    assert len(result) == 1, f"Expected 1 row, got {len(result)}"


# ---------------------------------------------------------------------------
# Output index is gene_id
# ---------------------------------------------------------------------------


def test_extract_gene_id_index(tmp_path: Path) -> None:
    """Output DataFrame must be indexed by gene_id."""
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 1000, "length": 150}],
        tmp_path=tmp_path,
    )
    tss_df = _make_tss_df(["ENSG001", "ENSG002"], [1050, 1100])
    config = _minimal_config()

    result = extract_tss_features(
        bam_path, tss_df, config=config, n_jobs=1, show_progress=False
    )

    assert result.index.name == "gene_id", (
        f"Expected index name 'gene_id', got {result.index.name!r}"
    )
    assert set(result.index) == {"ENSG001", "ENSG002"}, (
        f"Index values mismatch: {set(result.index)}"
    )


# ---------------------------------------------------------------------------
# Expected feature prefixes are present
# ---------------------------------------------------------------------------


def test_extract_feature_columns_present(tmp_path: Path) -> None:
    """
    All expected feature prefixes (wps_, ndr_, frag_) must appear in at least
    one column of the output.
    """
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 1000, "length": 150}],
        tmp_path=tmp_path,
    )
    tss_df = _make_tss_df(["GENE1"], [1075])
    config = _minimal_config()

    result = extract_tss_features(
        bam_path, tss_df, config=config, n_jobs=1, show_progress=False
    )

    cols = set(result.columns)
    for prefix in _EXPECTED_PREFIXES:
        matches = [c for c in cols if c.startswith(prefix)]
        assert len(matches) > 0, (
            f"No columns with prefix {prefix!r} found in output. Columns: {sorted(cols)}"
        )


# ---------------------------------------------------------------------------
# Single TSS → single row
# ---------------------------------------------------------------------------


def test_extract_single_tss(tmp_path: Path) -> None:
    """Exactly one TSS in input → exactly one row in output."""
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 2000, "length": 200}],
        tmp_path=tmp_path,
    )
    tss_df = _make_tss_df(["ONLY_GENE"], [2100])
    config = _minimal_config()

    result = extract_tss_features(
        bam_path, tss_df, config=config, n_jobs=1, show_progress=False
    )

    assert len(result) == 1
    assert result.index[0] == "ONLY_GENE"


# ---------------------------------------------------------------------------
# Metadata columns preserved
# ---------------------------------------------------------------------------


def test_extract_metadata_columns(tmp_path: Path) -> None:
    """gene_name, chrom, pos, strand must appear as columns in the output."""
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 500, "length": 150}],
        tmp_path=tmp_path,
    )
    tss_df = _make_tss_df(["G1"], [575])
    config = _minimal_config()

    result = extract_tss_features(
        bam_path, tss_df, config=config, n_jobs=1, show_progress=False
    )

    for meta in _META_COLS:
        assert meta in result.columns, f"Metadata column {meta!r} missing"


# ---------------------------------------------------------------------------
# FileNotFoundError when BAM is missing
# ---------------------------------------------------------------------------


def test_extract_raises_file_not_found(tmp_path: Path) -> None:
    """extract_tss_features must raise FileNotFoundError for a non-existent BAM."""
    tss_df = _make_tss_df(["G1"], [1000])
    with pytest.raises(FileNotFoundError):
        extract_tss_features(
            str(tmp_path / "nonexistent.bam"),
            tss_df,
            n_jobs=1,
            show_progress=False,
        )


# ---------------------------------------------------------------------------
# ValueError for missing required columns
# ---------------------------------------------------------------------------


def test_extract_raises_value_error_missing_cols(tmp_path: Path) -> None:
    """extract_tss_features must raise ValueError when tss_df lacks required columns."""
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 1000, "length": 150}],
        tmp_path=tmp_path,
    )
    bad_df = pd.DataFrame({"gene_id": ["G1"], "chrom": ["chr1"]})  # missing pos etc.
    with pytest.raises(ValueError, match="missing required columns"):
        extract_tss_features(bam_path, bad_df, n_jobs=1, show_progress=False)


# ---------------------------------------------------------------------------
# FeatureMatrix round-trip via CSV
# ---------------------------------------------------------------------------


def test_feature_matrix_roundtrip(tmp_path: Path) -> None:
    """
    Save a FeatureMatrix to CSV and reload it via from_csv().
    Numeric feature values must be preserved within float tolerance.
    """
    bam_path = make_synthetic_bam(
        reads=[
            {"chrom": "chr1", "start": 1000, "length": 150},
            {"chrom": "chr1", "start": 1200, "length": 150},
        ],
        tmp_path=tmp_path,
    )
    tss_df = _make_tss_df(["G1", "G2"], [1075, 1275])
    config = _minimal_config()

    result_df = extract_tss_features(
        bam_path, tss_df, config=config, n_jobs=1, show_progress=False
    )

    fm = FeatureMatrix(result_df)
    csv_path = tmp_path / "features.csv"
    fm.to_csv(csv_path)
    assert csv_path.exists(), "CSV file was not created"

    fm2 = FeatureMatrix.from_csv(csv_path)
    assert fm2.n_genes == fm.n_genes, "Row count mismatch after round-trip"

    # Numeric columns should be equal (ignoring NaN positions)
    for col in fm.feature_names:
        if col not in fm2.df.columns:
            continue
        original = fm.df[col].values
        reloaded = fm2.df[col].values
        # NaN positions should match
        orig_nan = np.isnan(original.astype(float))
        reload_nan = np.isnan(reloaded.astype(float))
        assert np.array_equal(orig_nan, reload_nan), (
            f"NaN pattern differs for column {col!r}"
        )
        # Non-NaN positions should match within float tolerance
        valid = ~orig_nan
        if np.any(valid):
            np.testing.assert_allclose(
                original[valid].astype(float),
                reloaded[valid].astype(float),
                rtol=1e-5,
                err_msg=f"Values differ for column {col!r} after CSV round-trip",
            )


# ---------------------------------------------------------------------------
# FeatureMatrix: feature_names excludes metadata
# ---------------------------------------------------------------------------


def test_feature_matrix_feature_names_exclude_meta(tmp_path: Path) -> None:
    """FeatureMatrix.feature_names must not include metadata columns."""
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 1000, "length": 150}],
        tmp_path=tmp_path,
    )
    tss_df = _make_tss_df(["G1"], [1075])
    config = _minimal_config()

    result_df = extract_tss_features(
        bam_path, tss_df, config=config, n_jobs=1, show_progress=False
    )
    fm = FeatureMatrix(result_df)

    meta_in_features = set(fm.feature_names) & {
        "gene_name", "chrom", "pos", "strand", "extraction_failed"
    }
    assert len(meta_in_features) == 0, (
        f"Metadata columns appeared in feature_names: {meta_in_features}"
    )


# ---------------------------------------------------------------------------
# FeatureMatrix: align_with_labels
# ---------------------------------------------------------------------------


def test_feature_matrix_align_with_labels(tmp_path: Path) -> None:
    """
    align_with_labels() should inner-join on gene_id, returning (X, y) where:
    - X contains only model-ready feature columns
    - y is a Series with the label values
    - gene_ids not in labels_df are dropped
    """
    bam_path = make_synthetic_bam(
        reads=[
            {"chrom": "chr1", "start": 1000, "length": 150},
            {"chrom": "chr1", "start": 1200, "length": 150},
            {"chrom": "chr1", "start": 1400, "length": 150},
        ],
        tmp_path=tmp_path,
    )
    tss_df = _make_tss_df(["G1", "G2", "G3"], [1075, 1275, 1475])
    config = _minimal_config()

    result_df = extract_tss_features(
        bam_path, tss_df, config=config, n_jobs=1, show_progress=False
    )
    fm = FeatureMatrix(result_df)

    # Only label G1 and G2; G3 will be dropped by the inner join
    labels_df = pd.DataFrame(
        {"gene_id": ["G1", "G2"], "label": [1, 0]}
    )
    X, y = fm.align_with_labels(labels_df, label_col="label", gene_id_col="gene_id")

    assert isinstance(X, pd.DataFrame), f"X should be a DataFrame, got {type(X)}"
    assert isinstance(y, pd.Series), f"y should be a Series, got {type(y)}"
    assert len(X) == 2, f"Expected 2 rows after inner join, got {len(X)}"
    assert len(y) == 2

    # Metadata must not appear in X
    for meta in ("gene_name", "chrom", "pos", "strand", "extraction_failed"):
        assert meta not in X.columns, f"Metadata column {meta!r} leaked into X"

    # Labels must match
    assert set(y.values.tolist()) == {0, 1}


def test_feature_matrix_align_empty_join_raises(tmp_path: Path) -> None:
    """
    align_with_labels() must raise ValueError when the inner join is empty
    (no gene_id overlap between feature matrix and labels_df).
    """
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 1000, "length": 150}],
        tmp_path=tmp_path,
    )
    tss_df = _make_tss_df(["G1"], [1075])
    config = _minimal_config()

    result_df = extract_tss_features(
        bam_path, tss_df, config=config, n_jobs=1, show_progress=False
    )
    fm = FeatureMatrix(result_df)

    labels_df = pd.DataFrame({"gene_id": ["UNRELATED"], "label": [1]})
    with pytest.raises(ValueError, match="[Ee]mpty"):
        fm.align_with_labels(labels_df)


# ---------------------------------------------------------------------------
# FeatureMatrix: n_genes and n_features properties
# ---------------------------------------------------------------------------


def test_feature_matrix_properties(tmp_path: Path) -> None:
    """n_genes and n_features must match the underlying DataFrame dimensions."""
    bam_path = make_synthetic_bam(
        reads=[{"chrom": "chr1", "start": 1000 + i * 200, "length": 150}
               for i in range(3)],
        tmp_path=tmp_path,
    )
    tss_df = _make_tss_df(["G1", "G2", "G3"], [1075, 1275, 1475])
    config = _minimal_config()

    result_df = extract_tss_features(
        bam_path, tss_df, config=config, n_jobs=1, show_progress=False
    )
    fm = FeatureMatrix(result_df)

    assert fm.n_genes == 3
    assert fm.n_features == len(fm.feature_names)
    assert fm.n_features > 0, "Expected at least one feature column"
