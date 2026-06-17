# SPDX-License-Identifier: GPL-3.0-or-later
"""
Adapter for FinaleToolkit (https://github.com/epifluidlab/finaletoolkit).

FinaleToolkit is an alternative cfDNA fragmentomics toolkit developed by the
Epifluid Lab. This adapter lets cfExpress ingest FinaleToolkit output files
and converts them to cfExpress FeatureMatrix format for downstream modelling
or side-by-side comparison.

Supported FinaleToolkit output types
--------------------------------------
coverage BED
    Output of ``finaletoolkit frag-cov`` or ``finaletoolkit coverage``.
    Columns: chrom, start, end, score (per-position coverage depth).
    Per-TSS features matching the cfExpress NDR feature set are computed.

end-motif TSV
    Output of ``finaletoolkit end-motifs``.
    Columns: motif (k-mer string), frequency (float).
    Columns are renamed to ``fem_<motif>`` to match cfExpress conventions.

fragment-length histogram TSV
    Output of ``finaletoolkit frag-length`` or similar.
    Columns: length (int), count (int).
    Summary statistics matching cfExpress fragment-length features are derived.

Usage example
-------------
::

    from cfexpress.integration.finaletoolkit import (
        load_finaletoolkit_coverage,
        load_finaletoolkit_endmotifs,
        load_finaletoolkit_fragment_lengths,
        merge_with_cfexpress,
    )
    import pandas as pd

    tss_df = pd.read_parquet("tss.parquet")
    ft_cov = load_finaletoolkit_coverage("coverage.bed", tss_df, window_size=1000)
    ft_fem = load_finaletoolkit_endmotifs("end_motifs.tsv")
    ft_fl  = load_finaletoolkit_fragment_lengths("frag_lengths.tsv")

    cf_features = pd.read_parquet("cfexpress_features.parquet")
    merged = merge_with_cfexpress(cf_features, ft_cov)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------

PathLike = Union[str, Path]

# Default column names expected in FinaleToolkit BED files
_FT_COV_COLS = ["chrom", "start", "end", "score"]

# Default column names in FinaleToolkit end-motif TSVs
_FT_FEM_COLS = ["motif", "frequency"]

# Default column names in FinaleToolkit fragment-length TSVs
_FT_FL_COLS = ["length", "count"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_bed(
    bed_path: PathLike,
    expected_cols: list[str],
    comment: str = "#",
    sep: str = "\t",
) -> pd.DataFrame:
    """
    Read a headerless BED / TSV file into a DataFrame.

    If the file has a header line (detected by checking whether the first
    non-comment line is numeric), the header is used directly; otherwise
    ``expected_cols`` are assigned.

    Parameters
    ----------
    bed_path :
        Path to the input file.
    expected_cols :
        Column names to assign when no header is present.
    comment :
        Character that introduces comment lines (skipped on read).
    sep :
        Field separator character.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``expected_cols`` as column names (or the file's own
        header if detected).
    """
    path = Path(bed_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Peek at the first non-comment line to detect a header
    has_header = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(comment) or not line.strip():
                continue
            # If first field is non-numeric → header row
            first_field = line.split(sep)[0].strip()
            try:
                float(first_field)
            except ValueError:
                has_header = True
            break

    df = pd.read_csv(
        path,
        sep=sep,
        comment=comment,
        header=0 if has_header else None,
    )

    if not has_header:
        if len(df.columns) >= len(expected_cols):
            df.columns = expected_cols + [
                f"col_{i}" for i in range(len(expected_cols), len(df.columns))
            ]
        else:
            raise ValueError(
                f"File {path.name} has {len(df.columns)} columns but expected "
                f"at least {len(expected_cols)} ({expected_cols})."
            )

    # Normalise column names to lowercase with underscores
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    return df


def _coverage_to_ndr_features(
    coverage: np.ndarray,
    tss_offset: int,
    ndr_half_width: int = 150,
    flank_inner: int = 200,
    flank_outer: int = 500,
) -> dict[str, float]:
    """
    Compute NDR-like coverage features from a 1-D coverage array.

    Mirrors the feature set produced by ``cfexpress.features.ndr.ndr_features``
    but operates on a pre-computed coverage vector (e.g. from FinaleToolkit).

    Parameters
    ----------
    coverage :
        Per-position coverage array.  Index 0 corresponds to the window start.
    tss_offset :
        Index within ``coverage`` that corresponds to the TSS position.
    ndr_half_width :
        Half-width of the NDR window centred on the TSS (bp).
    flank_inner :
        Inner boundary of each flanking region (bp from TSS).
    flank_outer :
        Outer boundary of each flanking region (bp from TSS).

    Returns
    -------
    dict[str, float]
        Keys: ``ft_ndr_score``, ``ft_flank_coverage``, ``ft_tss_coverage``,
        ``ft_coverage_asymmetry``, ``ft_coverage_peak_pos``.
    """
    cov = np.asarray(coverage, dtype=np.float64)
    n = len(cov)

    def _mean(lo: int, hi: int) -> float:
        lo_c, hi_c = max(0, lo), min(n, hi)
        if lo_c >= hi_c:
            return np.nan
        return float(np.mean(cov[lo_c:hi_c]))

    tss_cov = _mean(tss_offset - ndr_half_width, tss_offset + ndr_half_width + 1)
    upstream_cov = _mean(tss_offset - flank_outer, tss_offset - flank_inner + 1)
    downstream_cov = _mean(tss_offset + flank_inner, tss_offset + flank_outer + 1)

    if np.isnan(upstream_cov) and np.isnan(downstream_cov):
        flank_cov = np.nan
    elif np.isnan(upstream_cov):
        flank_cov = downstream_cov
    elif np.isnan(downstream_cov):
        flank_cov = upstream_cov
    else:
        flank_cov = 0.5 * (upstream_cov + downstream_cov)

    if not np.isnan(flank_cov) and not np.isnan(tss_cov):
        ndr_score = (flank_cov - tss_cov) / (flank_cov + 1e-9)
    else:
        ndr_score = np.nan

    up = upstream_cov if not np.isnan(upstream_cov) else 0.0
    down = downstream_cov if not np.isnan(downstream_cov) else 0.0
    cov_asym = (up - down) / (up + down + 1e-9)

    peak_idx = int(np.argmax(cov)) if n > 0 else 0
    peak_rel = float(peak_idx - tss_offset)

    return {
        "ft_ndr_score": ndr_score,
        "ft_flank_coverage": flank_cov if not np.isnan(flank_cov) else np.nan,
        "ft_tss_coverage": tss_cov if not np.isnan(tss_cov) else np.nan,
        "ft_coverage_asymmetry": cov_asym,
        "ft_coverage_peak_pos": peak_rel,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_finaletoolkit_coverage(
    bed_path: PathLike,
    tss_df: pd.DataFrame,
    window_size: int = 1000,
) -> pd.DataFrame:
    """
    Load a FinaleToolkit per-position coverage BED file and extract
    per-TSS feature vectors compatible with cfExpress FeatureMatrix format.

    FinaleToolkit BED columns: chrom, start, end, score (coverage depth).

    For each TSS in ``tss_df``, this function extracts the coverage profile in
    the ``±window_size`` bp window, then computes the same NDR/coverage
    features that ``cfexpress.features.ndr`` produces (prefixed with ``ft_``
    to indicate FinaleToolkit provenance).

    Parameters
    ----------
    bed_path :
        Path to the FinaleToolkit coverage BED file.  Can be plain text or
        gzip-compressed (detected automatically by pandas).
    tss_df :
        TSS annotation DataFrame with at minimum columns:
        ``gene_id``, ``chrom``, ``pos`` (0-based TSS position).
    window_size :
        Half-width (bp) of the window to extract around each TSS.

    Returns
    -------
    pd.DataFrame
        Indexed by ``gene_id`` with columns:
        ``ft_ndr_score``, ``ft_flank_coverage``, ``ft_tss_coverage``,
        ``ft_coverage_asymmetry``, ``ft_coverage_peak_pos``.
        Genes for which no coverage data is available receive NaN values.

    Raises
    ------
    FileNotFoundError
        If ``bed_path`` does not exist.
    ValueError
        If the BED file has fewer than 4 columns.

    Notes
    -----
    For large BED files the entire file is loaded into memory as a pandas
    DataFrame.  If memory is a constraint, consider pre-filtering the BED to
    only include regions near TSS positions.
    """
    bed_path = Path(bed_path)
    logger.info("Loading FinaleToolkit coverage BED: %s", bed_path)

    # Load the coverage BED
    try:
        cov_df = _read_bed(bed_path, expected_cols=_FT_COV_COLS)
    except Exception as exc:
        raise ValueError(f"Could not parse coverage BED {bed_path}: {exc}") from exc

    # Ensure required columns exist
    for col in ("chrom", "start", "end", "score"):
        if col not in cov_df.columns:
            raise ValueError(
                f"Coverage BED is missing required column '{col}'. "
                f"Available columns: {list(cov_df.columns)}"
            )

    # Coerce numeric types
    cov_df["start"] = cov_df["start"].astype(np.int64)
    cov_df["end"] = cov_df["end"].astype(np.int64)
    cov_df["score"] = pd.to_numeric(cov_df["score"], errors="coerce").fillna(0.0)

    logger.info("  Coverage BED: %d rows across %d chromosomes", len(cov_df), cov_df["chrom"].nunique())

    # Build a per-chromosome index: dict[chrom -> DataFrame sorted by start]
    chrom_groups: dict[str, pd.DataFrame] = {
        chrom: grp.sort_values("start").reset_index(drop=True)
        for chrom, grp in cov_df.groupby("chrom", sort=False)
    }

    # For each TSS, reconstruct the coverage array in [tss - window, tss + window)
    records: list[dict] = []

    for row in tss_df.itertuples(index=False):
        gene_id: str = row.gene_id
        chrom: str = row.chrom
        tss_pos: int = int(row.pos)

        win_start = max(0, tss_pos - window_size)
        win_end = tss_pos + window_size
        tss_offset = tss_pos - win_start  # index of TSS within the window array

        if chrom not in chrom_groups:
            # No coverage data for this chromosome — return NaN features
            records.append(
                {
                    "gene_id": gene_id,
                    "ft_ndr_score": np.nan,
                    "ft_flank_coverage": np.nan,
                    "ft_tss_coverage": np.nan,
                    "ft_coverage_asymmetry": np.nan,
                    "ft_coverage_peak_pos": np.nan,
                }
            )
            continue

        chrom_df = chrom_groups[chrom]

        # Filter to overlapping BED rows: rows where start < win_end AND end > win_start
        mask = (chrom_df["start"] < win_end) & (chrom_df["end"] > win_start)
        overlap = chrom_df.loc[mask]

        # Build a position → score lookup for the window
        window_len = win_end - win_start
        cov_array = np.zeros(window_len, dtype=np.float64)

        for bed_row in overlap.itertuples(index=False):
            row_start = max(bed_row.start, win_start)
            row_end = min(bed_row.end, win_end)
            if row_start >= row_end:
                continue
            local_start = row_start - win_start
            local_end = row_end - win_start
            cov_array[local_start:local_end] = float(bed_row.score)

        feat = _coverage_to_ndr_features(cov_array, tss_offset=tss_offset)
        feat["gene_id"] = gene_id
        records.append(feat)

    result = pd.DataFrame(records)
    if not result.empty:
        result = result.set_index("gene_id")

    logger.info("  Per-TSS FinaleToolkit coverage features computed for %d genes", len(result))
    return result


def load_finaletoolkit_endmotifs(
    tsv_path: PathLike,
) -> pd.DataFrame:
    """
    Load a FinaleToolkit end-motif frequency table.

    FinaleToolkit reports fragment end-motif (FEM) frequencies as a two-column
    TSV with k-mer strings and their relative frequencies across the sample.

    Parameters
    ----------
    tsv_path :
        Path to the FinaleToolkit end-motif TSV file.
        Expected columns: ``motif`` (k-mer string), ``frequency`` (float).

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with one column per motif, renamed to the
        ``fem_<MOTIF>`` prefix convention used by cfExpress.  The row index
        is 0.

    Raises
    ------
    FileNotFoundError
        If ``tsv_path`` does not exist.
    ValueError
        If the TSV cannot be parsed or is missing expected columns.

    Examples
    --------
    ::

        fem_df = load_finaletoolkit_endmotifs("end_motifs.tsv")
        # Returns a single-row DataFrame like:
        #   fem_AAAA  fem_AAAT  fem_AAAC  ...
        # 0  0.0032    0.0028    0.0021  ...
    """
    tsv_path = Path(tsv_path)
    logger.info("Loading FinaleToolkit end-motif table: %s", tsv_path)

    try:
        df = _read_bed(tsv_path, expected_cols=_FT_FEM_COLS, sep="\t")
    except Exception as exc:
        raise ValueError(f"Could not parse end-motif TSV {tsv_path}: {exc}") from exc

    for col in ("motif", "frequency"):
        if col not in df.columns:
            raise ValueError(
                f"End-motif TSV is missing required column '{col}'. "
                f"Available columns: {list(df.columns)}"
            )

    df["frequency"] = pd.to_numeric(df["frequency"], errors="coerce").fillna(0.0)

    # Pivot to a single-row DataFrame: one column per motif
    motif_dict: dict[str, float] = {
        f"fem_{str(row.motif).upper()}": float(row.frequency)
        for row in df.itertuples(index=False)
    }

    result = pd.DataFrame([motif_dict])

    logger.info("  Loaded %d end-motif features from %s", len(motif_dict), tsv_path.name)
    return result


def load_finaletoolkit_fragment_lengths(
    tsv_path: PathLike,
) -> pd.DataFrame:
    """
    Load a FinaleToolkit fragment-length histogram and compute summary features.

    FinaleToolkit fragment-length output is a two-column TSV reporting the count
    of fragments at each length bin.  This function computes the same summary
    statistics that ``cfexpress.features.fragment`` derives from raw BAM data,
    enabling direct comparison between the two pipelines.

    Parameters
    ----------
    tsv_path :
        Path to the FinaleToolkit fragment-length TSV file.
        Expected columns: ``length`` (int), ``count`` (int or float).

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with fragment-length summary features:

        ``ft_frag_mean``
            Weighted mean fragment length.
        ``ft_frag_median``
            Weighted median fragment length.
        ``ft_frag_std``
            Weighted standard deviation of fragment lengths.
        ``ft_frag_iqr``
            Weighted inter-quartile range (Q75 − Q25).
        ``ft_mono_fraction``
            Fraction of fragments in the mononucleosomal range (120–200 bp).
        ``ft_short_fraction``
            Fraction of fragments in the short range (100–150 bp).
        ``ft_long_fraction``
            Fraction of fragments in the long range (160–220 bp).
        ``ft_short_to_long_ratio``
            Ratio of short_fraction to long_fraction (+ 1e-9 to avoid /0).
        ``ft_frag_entropy``
            Shannon entropy of the normalised fragment-length distribution.

    Raises
    ------
    FileNotFoundError
        If ``tsv_path`` does not exist.
    ValueError
        If the TSV cannot be parsed or is missing expected columns.
    """
    tsv_path = Path(tsv_path)
    logger.info("Loading FinaleToolkit fragment-length histogram: %s", tsv_path)

    try:
        df = _read_bed(tsv_path, expected_cols=_FT_FL_COLS, sep="\t")
    except Exception as exc:
        raise ValueError(f"Could not parse fragment-length TSV {tsv_path}: {exc}") from exc

    for col in ("length", "count"):
        if col not in df.columns:
            raise ValueError(
                f"Fragment-length TSV is missing required column '{col}'. "
                f"Available columns: {list(df.columns)}"
            )

    df["length"] = pd.to_numeric(df["length"], errors="coerce")
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["length", "count"]).copy()
    df["length"] = df["length"].astype(int)
    df["count"] = df["count"].astype(float)
    df = df[df["count"] > 0].reset_index(drop=True)

    if df.empty:
        logger.warning("Fragment-length histogram is empty after filtering.")
        return pd.DataFrame(
            [
                {
                    "ft_frag_mean": np.nan,
                    "ft_frag_median": np.nan,
                    "ft_frag_std": np.nan,
                    "ft_frag_iqr": np.nan,
                    "ft_mono_fraction": np.nan,
                    "ft_short_fraction": np.nan,
                    "ft_long_fraction": np.nan,
                    "ft_short_to_long_ratio": np.nan,
                    "ft_frag_entropy": np.nan,
                }
            ]
        )

    lengths = df["length"].values.astype(np.float64)
    counts = df["count"].values.astype(np.float64)
    total = counts.sum()

    weights = counts / (total + 1e-9)

    # Weighted mean
    frag_mean = float(np.sum(lengths * weights))

    # Weighted std
    frag_std = float(np.sqrt(np.sum(weights * (lengths - frag_mean) ** 2)))

    # Weighted percentiles via cumulative distribution
    sort_idx = np.argsort(lengths)
    lengths_s = lengths[sort_idx]
    weights_s = weights[sort_idx]
    cumw = np.cumsum(weights_s)

    def _weighted_percentile(p: float) -> float:
        idx = np.searchsorted(cumw, p)
        if idx >= len(lengths_s):
            return float(lengths_s[-1])
        return float(lengths_s[idx])

    frag_median = _weighted_percentile(0.50)
    q25 = _weighted_percentile(0.25)
    q75 = _weighted_percentile(0.75)
    frag_iqr = q75 - q25

    # Fraction-based features
    mask_mono = (df["length"] >= 120) & (df["length"] <= 200)
    mask_short = (df["length"] >= 100) & (df["length"] <= 150)
    mask_long = (df["length"] >= 160) & (df["length"] <= 220)

    mono_frac = float(df.loc[mask_mono, "count"].sum() / (total + 1e-9))
    short_frac = float(df.loc[mask_short, "count"].sum() / (total + 1e-9))
    long_frac = float(df.loc[mask_long, "count"].sum() / (total + 1e-9))
    short_to_long = short_frac / (long_frac + 1e-9)

    # Shannon entropy of the distribution
    p = weights[weights > 0]
    entropy = float(-np.sum(p * np.log2(p + 1e-300)))

    result = pd.DataFrame(
        [
            {
                "ft_frag_mean": frag_mean,
                "ft_frag_median": frag_median,
                "ft_frag_std": frag_std,
                "ft_frag_iqr": frag_iqr,
                "ft_mono_fraction": mono_frac,
                "ft_short_fraction": short_frac,
                "ft_long_fraction": long_frac,
                "ft_short_to_long_ratio": short_to_long,
                "ft_frag_entropy": entropy,
            }
        ]
    )

    logger.info("  Fragment-length features computed from %d bins", len(df))
    return result


def merge_with_cfexpress(
    cfexpress_features: pd.DataFrame,
    finaletoolkit_features: pd.DataFrame,
    suffix_cf: str = "_cf",
    suffix_ft: str = "_ft",
) -> pd.DataFrame:
    """
    Merge cfExpress and FinaleToolkit feature tables on ``gene_id`` index.

    When both tables share column names (other than ``gene_id``), the
    ``suffix_cf`` and ``suffix_ft`` suffixes are appended to disambiguate
    overlapping feature names.

    Parameters
    ----------
    cfexpress_features :
        cfExpress feature DataFrame.  Must have either a ``gene_id`` column
        or a ``gene_id`` index.
    finaletoolkit_features :
        FinaleToolkit feature DataFrame in the same format (indexed by
        ``gene_id`` or with a ``gene_id`` column).
    suffix_cf :
        Suffix appended to ambiguous cfExpress column names.
    suffix_ft :
        Suffix appended to ambiguous FinaleToolkit column names.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame aligned on ``gene_id``.  Genes present in only one
        table will have NaN values for the absent feature columns
        (outer join semantics).

    Notes
    -----
    Non-overlapping columns (e.g. cfExpress ``ndr_score`` vs FinaleToolkit
    ``ft_ndr_score``) are preserved without renaming.  Only columns with
    identical names in both tables trigger suffix disambiguation.
    """
    # Normalise: ensure gene_id is a column, not the index
    def _reset(df: pd.DataFrame) -> pd.DataFrame:
        if df.index.name == "gene_id":
            return df.reset_index()
        return df.copy()

    cf = _reset(cfexpress_features)
    ft = _reset(finaletoolkit_features)

    # Identify overlapping non-key columns
    cf_cols = set(cf.columns) - {"gene_id"}
    ft_cols = set(ft.columns) - {"gene_id"}
    overlap = cf_cols & ft_cols

    if overlap:
        logger.debug("Disambiguating overlapping columns with suffixes: %s", overlap)
        cf = cf.rename(columns={c: f"{c}{suffix_cf}" for c in overlap})
        ft = ft.rename(columns={c: f"{c}{suffix_ft}" for c in overlap})

    merged = cf.merge(ft, on="gene_id", how="outer")

    logger.info(
        "Merged cfExpress (%d genes, %d cols) + FinaleToolkit (%d genes, %d cols) "
        "→ %d genes, %d cols",
        len(cf),
        len(cf.columns),
        len(ft),
        len(ft.columns),
        len(merged),
        len(merged.columns),
    )
    return merged
