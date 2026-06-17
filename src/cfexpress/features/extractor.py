# SPDX-License-Identifier: GPL-3.0-or-later
"""
Main feature extraction orchestrator for cfExpress.

This module ties together all individual feature modules (WPS, NDR, fragment
length, FEM) and provides a single high-level entry point,
:func:`extract_tss_features`, that computes a full feature matrix for a list
of TSS annotations in parallel.

Parallelism is achieved via :func:`joblib.Parallel` with ``backend="loky"``
(process-based, safe for pysam).  Each worker opens its own ``pysam`` handle
and processes a single TSS record.

The resulting :class:`FeatureMatrix` wraps a ``pandas.DataFrame`` and provides
helpers for serialisation and label alignment.
"""

from __future__ import annotations

import logging
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pysam
from joblib import Parallel, delayed
from tqdm import tqdm

from cfexpress._types import ExtractionConfig, FeatureDict
from cfexpress.features.fem import compute_fem_features
from cfexpress.features.fragment import (
    compute_fragment_length_distribution,
    compute_fragment_length_features,
)
from cfexpress.features.ndr import CoverageCache, ndr_features
from cfexpress.features.wps import compute_lwps, wps_features

logger = logging.getLogger(__name__)

__all__: list[str] = [
    "extract_tss_features",
    "FeatureMatrix",
]

# ---------------------------------------------------------------------------
# Single-TSS worker
# ---------------------------------------------------------------------------

_REQUIRED_TSS_COLS: tuple[str, ...] = ("chrom", "pos", "strand", "gene_id", "gene_name")


def _extract_single_tss(
    bam_path: str,
    record: dict[str, Any],
    config: ExtractionConfig,
    include_fem: bool,
) -> tuple[str, FeatureDict]:
    """
    Extract all fragmentomic features for a single TSS record.

    This function is designed to run in a separate process (via joblib).
    It opens its own ``pysam.AlignmentFile`` handle so that no file
    descriptor is shared across workers.

    Parameters
    ----------
    bam_path :
        Absolute path to the indexed BAM or CRAM file.
    record :
        Dict representation of one row from the TSS DataFrame.  Must contain
        keys: ``chrom``, ``pos``, ``strand``, ``gene_id``, ``gene_name``.
    config :
        :class:`~cfexpress._types.ExtractionConfig` instance.
    include_fem :
        Whether to compute Fragment-End Motif features.

    Returns
    -------
    tuple[str, FeatureDict]
        ``(gene_id, feature_dict)`` where *feature_dict* maps feature names
        to float values.  On failure, the feature dict contains a single
        ``"extraction_failed"`` key set to 1.0.
    """
    gene_id: str = record.get("gene_id", "unknown")
    chrom: str = record["chrom"]
    tss_pos: int = int(record["pos"])
    strand: str = record.get("strand", "+")

    try:
        bam = pysam.AlignmentFile(bam_path, "rb")
    except Exception as exc:
        logger.error("Failed to open BAM %s: %s", bam_path, exc)
        return gene_id, {"extraction_failed": 1.0}

    try:
        features: FeatureDict = {}

        # Strand-aware TSS offset is 0 when the array is centred on the TSS.
        # For minus-strand genes the WPS/NDR arrays are identical in this
        # coordinate system; strand-specific flipping can be done post-hoc.
        tss_offset = 0

        # ------------------------------------------------------------------
        # WPS features (short / mononucleosomal fragments)
        # ------------------------------------------------------------------
        try:
            wps_arr = compute_lwps(bam, chrom, tss_pos, config)
            features.update(wps_features(wps_arr, tss_offset=tss_offset))
        except Exception:
            logger.debug(
                "WPS computation failed for %s at %s:%d\n%s",
                gene_id,
                chrom,
                tss_pos,
                traceback.format_exc(),
            )
            for k in ("wps_mean", "wps_std", "wps_min", "wps_max",
                      "wps_tss_value", "wps_tss_dip", "wps_flank_mean",
                      "wps_amplitude"):
                features[k] = np.nan

        # ------------------------------------------------------------------
        # NDR features
        # ------------------------------------------------------------------
        cache = CoverageCache()
        try:
            features.update(
                ndr_features(bam, chrom, tss_pos, config, cache=cache)
            )
        except Exception:
            logger.debug(
                "NDR computation failed for %s at %s:%d\n%s",
                gene_id,
                chrom,
                tss_pos,
                traceback.format_exc(),
            )
            for k in ("ndr_score", "ndr_coverage_mean", "flank_coverage_mean",
                      "coverage_asymmetry", "coverage_peak_pos"):
                features[k] = np.nan

        # ------------------------------------------------------------------
        # Fragment-length features
        # ------------------------------------------------------------------
        win_start = max(0, tss_pos - config.window_size)
        win_end = tss_pos + config.window_size
        try:
            frag_lengths = compute_fragment_length_distribution(
                bam, chrom, win_start, win_end, config
            )
            features.update(compute_fragment_length_features(frag_lengths))
        except Exception:
            logger.debug(
                "Fragment-length computation failed for %s at %s:%d\n%s",
                gene_id,
                chrom,
                tss_pos,
                traceback.format_exc(),
            )
            for k in ("frag_mean", "frag_median", "frag_std", "frag_iqr",
                      "mono_fraction", "short_fraction", "di_fraction",
                      "short_long_ratio", "frag_entropy", "frag_mode"):
                features[k] = np.nan

        # ------------------------------------------------------------------
        # Fragment-End Motif features (optional)
        # ------------------------------------------------------------------
        if include_fem:
            try:
                fem = compute_fem_features(
                    bam, chrom, win_start, win_end, config
                )
                features.update(fem)
            except Exception:
                logger.debug(
                    "FEM computation failed for %s at %s:%d\n%s",
                    gene_id,
                    chrom,
                    tss_pos,
                    traceback.format_exc(),
                )
                # Don't populate NaN for FEM; missing = empty dict.

        # ------------------------------------------------------------------
        # Metadata carried through
        # ------------------------------------------------------------------
        features["strand"] = 1.0 if strand == "+" else -1.0

        return gene_id, features

    except Exception:
        logger.error(
            "Unexpected error for %s at %s:%d\n%s",
            gene_id,
            chrom,
            tss_pos,
            traceback.format_exc(),
        )
        return gene_id, {"extraction_failed": 1.0}

    finally:
        bam.close()


# ---------------------------------------------------------------------------
# Public extraction entry point
# ---------------------------------------------------------------------------


def extract_tss_features(
    bam_path: str | Path,
    tss_df: pd.DataFrame,
    config: ExtractionConfig | None = None,
    include_fem: bool = False,
    n_jobs: int = 4,
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    Extract fragmentomic features for every TSS in *tss_df*.

    Parameters
    ----------
    bam_path :
        Path to the indexed BAM (or CRAM) file.
    tss_df :
        DataFrame with at minimum the columns ``chrom``, ``pos``,
        ``strand``, ``gene_id``, ``gene_name``.  One row = one TSS.
    config :
        Extraction configuration.  A default :class:`ExtractionConfig`
        is created when ``None``.
    include_fem :
        If ``True``, include Fragment-End Motif (k-mer) features.
        This roughly doubles extraction time and adds ``4 ** kmer_size``
        features (default 256).
    n_jobs :
        Number of parallel worker processes.  Overrides
        ``config.n_jobs`` when provided.
    show_progress :
        Show a ``tqdm`` progress bar.

    Returns
    -------
    pd.DataFrame
        Feature matrix indexed by ``gene_id`` (rows = genes, columns =
        features).  Includes ``gene_name``, ``chrom``, ``pos``, ``strand``
        as the first columns, followed by all fragmentomic features.

    Raises
    ------
    ValueError
        If *tss_df* is missing required columns.
    FileNotFoundError
        If *bam_path* does not exist.

    Notes
    -----
    * Workers use ``backend="loky"`` (separate processes) so that pysam
      file handles are never shared across threads.
    * Each worker opens its own BAM handle and closes it before returning.
    * Failed TSS records (e.g. missing chromosome, pysam error) have
      ``extraction_failed = 1.0``; all other features will be ``NaN``.
    """
    bam_path = Path(bam_path)
    if not bam_path.exists():
        raise FileNotFoundError(f"BAM file not found: {bam_path}")

    # Validate columns
    missing = [c for c in _REQUIRED_TSS_COLS if c not in tss_df.columns]
    if missing:
        raise ValueError(
            f"tss_df is missing required columns: {missing}. "
            f"Available columns: {list(tss_df.columns)}"
        )

    if config is None:
        config = ExtractionConfig()

    # n_jobs argument overrides config
    effective_n_jobs = n_jobs

    bam_str = str(bam_path)
    records = tss_df[list(_REQUIRED_TSS_COLS)].to_dict(orient="records")

    if show_progress:
        records_iter = tqdm(records, total=len(records), desc="Extracting TSS features", unit="TSS")
    else:
        records_iter = records

    # Run in parallel
    if effective_n_jobs == 1:
        # Sequential path — easier to debug, no joblib overhead
        results: list[tuple[str, FeatureDict]] = []
        for rec in records_iter:
            results.append(
                _extract_single_tss(bam_str, rec, config, include_fem)
            )
    else:
        if show_progress:
            # tqdm wraps the generator; consume before joblib so the bar updates
            records_list = list(records_iter)
        else:
            records_list = records  # type: ignore[assignment]

        results = Parallel(n_jobs=effective_n_jobs, backend="loky", verbose=0)(
            delayed(_extract_single_tss)(bam_str, rec, config, include_fem)
            for rec in records_list
        )

    # Assemble result DataFrame
    gene_ids = [r[0] for r in results]
    feat_dicts = [r[1] for r in results]

    feat_df = pd.DataFrame(feat_dicts, index=gene_ids)
    feat_df.index.name = "gene_id"

    # Prepend metadata columns from tss_df for convenience
    meta_cols = ["gene_name", "chrom", "pos", "strand"]
    meta_df = tss_df.set_index("gene_id")[meta_cols]
    # Align on gene_id (use the order from results)
    meta_df = meta_df.reindex(gene_ids)

    result_df = pd.concat([meta_df, feat_df], axis=1)
    result_df.index.name = "gene_id"

    n_failed = int(result_df.get("extraction_failed", pd.Series(dtype=float)).sum())
    if n_failed > 0:
        warnings.warn(
            f"{n_failed}/{len(result_df)} TSS records failed feature extraction. "
            "Check logs for details.",
            stacklevel=2,
        )

    return result_df


# ---------------------------------------------------------------------------
# FeatureMatrix helper class
# ---------------------------------------------------------------------------


class FeatureMatrix:
    """
    Thin wrapper around a :class:`pandas.DataFrame` feature matrix.

    Provides convenience methods for serialisation and label alignment.

    Parameters
    ----------
    df :
        Feature DataFrame indexed by ``gene_id``.  Rows = genes,
        columns = features (plus metadata columns if present).

    Examples
    --------
    >>> fm = FeatureMatrix(df)
    >>> fm.to_csv("/tmp/features.csv")
    >>> fm2 = FeatureMatrix.from_csv("/tmp/features.csv")
    >>> X, y = fm.align_with_labels(labels_df)
    """

    # Columns that are metadata, not model features
    _META_COLS: frozenset[str] = frozenset(
        ["gene_name", "chrom", "pos", "strand", "extraction_failed"]
    )

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df.copy()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def df(self) -> pd.DataFrame:
        """Return the underlying DataFrame (read-only view; do not mutate)."""
        return self._df

    @property
    def feature_names(self) -> list[str]:
        """
        Return column names that are model-ready features (excluding metadata).

        Returns
        -------
        list[str]
            Sorted list of feature column names.
        """
        return sorted(
            c for c in self._df.columns if c not in self._META_COLS
        )

    @property
    def n_genes(self) -> int:
        """Number of genes (rows) in the matrix."""
        return len(self._df)

    @property
    def n_features(self) -> int:
        """Number of model-ready feature columns."""
        return len(self.feature_names)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_csv(self, path: str | Path, **kwargs: Any) -> None:
        """
        Write the feature matrix to a CSV file.

        Parameters
        ----------
        path :
            Output file path.
        **kwargs :
            Additional keyword arguments forwarded to
            :meth:`pandas.DataFrame.to_csv`.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._df.to_csv(path, index=True, **kwargs)
        logger.info("FeatureMatrix written to %s (%d genes, %d features)",
                    path, self.n_genes, self.n_features)

    @classmethod
    def from_csv(cls, path: str | Path, **kwargs: Any) -> "FeatureMatrix":
        """
        Load a feature matrix from a CSV file written by :meth:`to_csv`.

        Parameters
        ----------
        path :
            Path to a CSV file.
        **kwargs :
            Additional keyword arguments forwarded to
            :func:`pandas.read_csv`.

        Returns
        -------
        FeatureMatrix
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Feature matrix CSV not found: {path}")
        df = pd.read_csv(path, index_col="gene_id", **kwargs)
        return cls(df)

    # ------------------------------------------------------------------
    # Label alignment
    # ------------------------------------------------------------------

    def align_with_labels(
        self,
        labels_df: pd.DataFrame,
        label_col: str = "label",
        gene_id_col: str = "gene_id",
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Inner-join the feature matrix with a label table on ``gene_id``.

        Parameters
        ----------
        labels_df :
            DataFrame containing at least *gene_id_col* and *label_col*
            columns.
        label_col :
            Name of the column in *labels_df* that contains the target labels.
        gene_id_col :
            Name of the column in *labels_df* that contains gene identifiers.
            If this column is the index of *labels_df*, pass
            ``gene_id_col=labels_df.index.name``.

        Returns
        -------
        tuple[pd.DataFrame, pd.Series]
            ``(X, y)`` where *X* contains only model-ready feature columns
            (no metadata) and *y* is the aligned label series.

        Raises
        ------
        KeyError
            If *label_col* is not found in *labels_df*.
        ValueError
            If the inner join produces an empty result (no shared gene IDs).

        Notes
        -----
        * Genes present in the feature matrix but absent from *labels_df*
          (or vice versa) are silently dropped from the output.
        * The feature matrix's metadata columns are excluded from *X*.
        """
        # Normalise labels_df so gene_id is a column
        ldf = labels_df.reset_index() if gene_id_col not in labels_df.columns else labels_df.copy()

        if label_col not in ldf.columns:
            raise KeyError(
                f"Label column {label_col!r} not found in labels_df. "
                f"Available columns: {list(ldf.columns)}"
            )

        ldf = ldf[[gene_id_col, label_col]].set_index(gene_id_col)

        # Inner join on gene_id
        joined = self._df.join(ldf, how="inner")

        if joined.empty:
            raise ValueError(
                "Inner join between feature matrix and labels_df is empty. "
                "Check that gene_id values match."
            )

        y: pd.Series = joined[label_col]
        feat_cols = [c for c in self.feature_names if c in joined.columns]
        X: pd.DataFrame = joined[feat_cols]

        logger.info(
            "align_with_labels: %d genes after inner join, %d features",
            len(joined),
            len(feat_cols),
        )
        return X, y

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"FeatureMatrix(n_genes={self.n_genes}, n_features={self.n_features})"
        )

    def __len__(self) -> int:
        return self.n_genes
