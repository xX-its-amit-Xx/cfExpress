# SPDX-License-Identifier: GPL-3.0-or-later
"""
Benchmarking utilities comparing cfExpress TSS coverage features vs Griffin.

Griffin (https://github.com/GriffinLab/griffin) is a widely-used cfDNA
nucleosome profiling tool.  It computes per-site coverage profiles around
user-supplied genomic sites (e.g. TSS) and derives features such as the mean
coverage in the nucleosome-depleted region (NDR) around each site.

This module provides:

  1. ``parse_griffin_output`` — parse Griffin coverage output directory into a
     cfExpress-compatible per-gene DataFrame.
  2. ``compute_feature_correlation`` — compute Pearson r, Spearman rho, and
     Kendall tau between matched cfExpress and Griffin features.
  3. ``benchmark_report`` — end-to-end benchmark: correlation table + AUROC
     comparison + markdown / CSV report saved to a directory.

Typical benchmark workflow
--------------------------
::

    from cfexpress.integration.griffin import benchmark_report
    import pandas as pd

    cf_features = pd.read_parquet("cfexpress_features.parquet")
    griffin_dir = "griffin_output/"
    tss_df = pd.read_parquet("tss.parquet")

    griffin_features = parse_griffin_output(griffin_dir, tss_df)

    labels = cf_features.set_index("gene_id")["expression_label"].map(
        {"ACTIVE": 1, "SILENT": 0}
    )

    summary = benchmark_report(
        cfexpress_features=cf_features,
        griffin_features=griffin_features,
        labels=labels,
        output_dir=Path("benchmark_results/"),
    )
    print(summary)

Griffin output format
---------------------
Griffin writes one ``.bed`` file per sample (or one combined file) with the
following columns (4-column BED + mean_coverage)::

    chrom  start  end  site_name  mean_coverage

The ``site_name`` field usually encodes the gene identifier and can be mapped
back to ``gene_id`` via the TSS DataFrame.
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


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_griffin_bed(bed_path: Path) -> pd.DataFrame:
    """
    Load a single Griffin coverage BED file.

    Griffin BED format (minimal)::

        chrom  start  end  [site_name]  mean_coverage

    The site_name column may be absent in older versions.  Columns are detected
    heuristically based on column count.

    Parameters
    ----------
    bed_path :
        Path to the Griffin ``.bed`` file.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ``chrom``, ``start``, ``end``,
        ``site_name`` (may be empty string), ``griffin_mean_coverage``.
    """
    if not bed_path.exists():
        raise FileNotFoundError(f"Griffin BED file not found: {bed_path}")

    # Detect separator and header
    df = pd.read_csv(bed_path, sep="\t", comment="#", header=None)

    n_cols = df.shape[1]
    if n_cols >= 5:
        df.columns = ["chrom", "start", "end", "site_name", "griffin_mean_coverage"] + [
            f"extra_{i}" for i in range(5, n_cols)
        ]
    elif n_cols == 4:
        df.columns = ["chrom", "start", "end", "griffin_mean_coverage"]
        df.insert(3, "site_name", "")
    elif n_cols == 3:
        df.columns = ["chrom", "start", "end"]
        df.insert(3, "site_name", "")
        df["griffin_mean_coverage"] = np.nan
    else:
        raise ValueError(
            f"Griffin BED {bed_path.name} has only {n_cols} columns; expected at least 3."
        )

    df["start"] = pd.to_numeric(df["start"], errors="coerce").astype("Int64")
    df["end"] = pd.to_numeric(df["end"], errors="coerce").astype("Int64")
    df["griffin_mean_coverage"] = pd.to_numeric(df["griffin_mean_coverage"], errors="coerce")

    return df[["chrom", "start", "end", "site_name", "griffin_mean_coverage"]]


def _site_name_to_gene_id(site_name: str) -> str:
    """
    Attempt to extract an Ensembl gene ID from a Griffin site_name string.

    Griffin's site_name field often encodes annotations like
    ``ENSG00000139618_BRCA2`` or simply ``BRCA2::chr13:32315086``.
    This function checks for an ENSG pattern first, then returns the raw
    site_name unchanged.

    Parameters
    ----------
    site_name :
        Raw site name string from Griffin output.

    Returns
    -------
    str
        Ensembl gene ID (``ENSG…``) if found, otherwise the raw site_name.
    """
    import re

    m = re.search(r"(ENSG\d+)", str(site_name))
    return m.group(1) if m else str(site_name)


def _map_tss_to_griffin(
    tss_df: pd.DataFrame,
    griffin_df: pd.DataFrame,
    position_tolerance: int = 5,
) -> pd.DataFrame:
    """
    Map TSS records to Griffin coverage rows by genomic position.

    For each Griffin row the mid-point of ``[start, end)`` is computed and
    matched to the nearest TSS position within ``position_tolerance`` bp.

    Parameters
    ----------
    tss_df :
        TSS DataFrame with columns ``gene_id``, ``chrom``, ``pos``.
    griffin_df :
        Griffin BED DataFrame as returned by :func:`_load_griffin_bed`.
    position_tolerance :
        Maximum distance (bp) between Griffin row midpoint and TSS for a
        match to be accepted.

    Returns
    -------
    pd.DataFrame
        ``griffin_df`` with an additional ``gene_id`` column.  Rows that
        could not be matched receive an empty ``gene_id``.
    """
    griffin_df = griffin_df.copy()
    griffin_df["gene_id"] = ""

    # Build a positional lookup from TSS DataFrame: (chrom, pos) → gene_id
    tss_lookup: dict[tuple[str, int], str] = {
        (str(row.chrom), int(row.pos)): str(row.gene_id)
        for row in tss_df.itertuples(index=False)
        if hasattr(row, "gene_id") and hasattr(row, "chrom") and hasattr(row, "pos")
    }

    for idx, row in griffin_df.iterrows():
        # Try site_name → gene_id first
        if row["site_name"]:
            gid = _site_name_to_gene_id(str(row["site_name"]))
            if gid.startswith("ENSG"):
                griffin_df.at[idx, "gene_id"] = gid
                continue

        # Fall back to positional matching
        chrom = str(row["chrom"])
        mid = int((row["start"] + row["end"]) // 2) if pd.notna(row["start"]) and pd.notna(row["end"]) else None  # type: ignore[operator]
        if mid is None:
            continue

        for offset in range(0, position_tolerance + 1):
            for sign in (0, 1, -1):
                candidate_pos = mid + sign * offset
                gene_id = tss_lookup.get((chrom, candidate_pos))
                if gene_id:
                    griffin_df.at[idx, "gene_id"] = gene_id
                    break
            if griffin_df.at[idx, "gene_id"]:
                break

    return griffin_df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_griffin_output(
    griffin_coverage_dir: PathLike,
    tss_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Parse a Griffin output directory and return per-gene coverage features.

    Griffin produces one ``.bed`` file per sample (or one combined file) in
    its output directory.  All ``.bed`` files in the directory are loaded and
    concatenated; duplicate gene entries are resolved by taking the mean.

    Griffin coverage format (per row): chrom, start, end, site_name,
    mean_coverage.  The function maps each Griffin row back to a
    ``gene_id`` from ``tss_df`` either via the ``site_name`` field (if it
    contains an Ensembl ID) or by positional proximity to TSS coordinates.

    Parameters
    ----------
    griffin_coverage_dir :
        Path to the Griffin output directory containing ``.bed`` files.
        Can also be a path directly to a single ``.bed`` file.
    tss_df :
        TSS annotation DataFrame with columns ``gene_id``, ``chrom``, ``pos``
        (0-based).  Used to map Griffin sites to gene identifiers.

    Returns
    -------
    pd.DataFrame
        Indexed by ``gene_id`` with columns:
        ``griffin_mean_coverage``, ``griffin_ndr`` (alias for mean_coverage
        in the NDR region, equal to mean_coverage here), ``griffin_chrom``,
        ``griffin_tss_pos``.

        Genes not covered by Griffin output receive NaN values.

    Raises
    ------
    FileNotFoundError
        If ``griffin_coverage_dir`` does not exist.
    ValueError
        If no ``.bed`` files are found in the directory.

    Notes
    -----
    The ``griffin_ndr`` column is defined here as equal to
    ``griffin_mean_coverage`` because Griffin reports a single coverage value
    per site (the mean over the NDR window it was configured with).  For
    finer-grained comparison, run Griffin with ``--output_all_sites`` and
    use the full per-position profile.
    """
    cover_path = Path(griffin_coverage_dir)

    if not cover_path.exists():
        raise FileNotFoundError(f"Griffin output path not found: {cover_path}")

    # Collect BED files
    if cover_path.is_file():
        bed_files = [cover_path]
    else:
        bed_files = list(cover_path.glob("*.bed")) + list(cover_path.glob("*.bed.gz"))
        if not bed_files:
            raise ValueError(
                f"No .bed files found in Griffin output directory: {cover_path}"
            )

    logger.info("Parsing %d Griffin BED file(s) from %s", len(bed_files), cover_path)

    all_frames: list[pd.DataFrame] = []
    for bf in bed_files:
        try:
            df = _load_griffin_bed(bf)
            df = _map_tss_to_griffin(tss_df, df)
            all_frames.append(df)
            logger.debug("  Loaded %d rows from %s", len(df), bf.name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load Griffin BED %s: %s", bf.name, exc)

    if not all_frames:
        raise ValueError("No Griffin BED data could be loaded successfully.")

    combined = pd.concat(all_frames, ignore_index=True)

    # Keep only rows with a matched gene_id
    matched = combined[combined["gene_id"] != ""].copy()
    unmatched = len(combined) - len(matched)
    if unmatched > 0:
        logger.warning(
            "  %d / %d Griffin rows could not be mapped to a gene_id and were dropped.",
            unmatched,
            len(combined),
        )

    if matched.empty:
        logger.warning("No Griffin rows could be matched to TSS gene IDs.")
        return pd.DataFrame(
            columns=["griffin_mean_coverage", "griffin_ndr", "griffin_chrom", "griffin_tss_pos"]
        )

    # Aggregate: mean coverage per gene_id (in case multiple samples)
    agg = (
        matched.groupby("gene_id")
        .agg(
            griffin_mean_coverage=("griffin_mean_coverage", "mean"),
            griffin_chrom=("chrom", "first"),
        )
        .reset_index()
    )

    # Add griffin_ndr as alias for mean_coverage (NDR window coverage)
    agg["griffin_ndr"] = agg["griffin_mean_coverage"]

    # Add TSS positions from tss_df
    tss_pos_map = {
        str(r.gene_id): int(r.pos)
        for r in tss_df.itertuples(index=False)
        if hasattr(r, "gene_id") and hasattr(r, "pos")
    }
    agg["griffin_tss_pos"] = agg["gene_id"].map(tss_pos_map).astype("Int64")

    result = agg.set_index("gene_id")
    logger.info("  Parsed Griffin features for %d genes", len(result))
    return result


def compute_feature_correlation(
    cfexpress_df: pd.DataFrame,
    griffin_df: pd.DataFrame,
    cfexpress_feature: str = "ndr_score",
    griffin_feature: str = "griffin_ndr",
) -> pd.DataFrame:
    """
    Compute pairwise correlation between cfExpress and Griffin features.

    Three correlation coefficients are computed for each matched feature pair:
    Pearson r (linear), Spearman rho (rank-based, monotone), and Kendall tau
    (rank-based, concordance pairs).

    Parameters
    ----------
    cfexpress_df :
        cfExpress feature DataFrame.  Must have either a ``gene_id`` column
        or a ``gene_id`` index, plus numeric feature columns.
    griffin_df :
        Griffin feature DataFrame in the same format.
    cfexpress_feature :
        Name of the cfExpress feature column to correlate.  If ``"all"``,
        all numeric columns in cfExpress are correlated against all numeric
        columns in Griffin (pairwise).
    griffin_feature :
        Name of the Griffin feature column to correlate.

    Returns
    -------
    pd.DataFrame
        Columns: ``cfexpress_feature``, ``griffin_feature``, ``pearson_r``,
        ``pearson_pvalue``, ``spearman_rho``, ``spearman_pvalue``,
        ``kendall_tau``, ``kendall_pvalue``, ``n_genes``.
        One row per feature pair.

    Raises
    ------
    ValueError
        If neither DataFrame has a ``gene_id`` column or index, or if the
        specified feature columns are not present.

    Notes
    -----
    Only genes present in both DataFrames are used for correlation (inner
    join on ``gene_id``).  Genes with NaN in either feature are dropped
    pairwise.
    """
    from scipy import stats

    # Normalise to gene_id column
    def _to_gene_col(df: pd.DataFrame) -> pd.DataFrame:
        if df.index.name == "gene_id":
            return df.reset_index()
        return df.copy()

    cf = _to_gene_col(cfexpress_df)
    gr = _to_gene_col(griffin_df)

    if "gene_id" not in cf.columns:
        raise ValueError("cfexpress_df must have a 'gene_id' column or index.")
    if "gene_id" not in gr.columns:
        raise ValueError("griffin_df must have a 'gene_id' column or index.")

    merged = cf.merge(gr, on="gene_id", how="inner", suffixes=("_cf", "_gr"))

    if merged.empty:
        raise ValueError("No overlapping gene_ids between cfExpress and Griffin DataFrames.")

    logger.info(
        "Correlation analysis on %d overlapping genes", len(merged)
    )

    # Build list of (cf_col, gr_col) pairs
    if cfexpress_feature == "all":
        cf_feat_cols = [c for c in cf.columns if c != "gene_id" and pd.api.types.is_numeric_dtype(cf[c])]
        gr_feat_cols = [c for c in gr.columns if c != "gene_id" and pd.api.types.is_numeric_dtype(gr[c])]
        pairs: list[tuple[str, str]] = [(c, g) for c in cf_feat_cols for g in gr_feat_cols]
    else:
        # Resolve column name after merge (suffix may have been added)
        cf_col = cfexpress_feature
        if cf_col not in merged.columns:
            cf_col = f"{cfexpress_feature}_cf"
        gr_col = griffin_feature
        if gr_col not in merged.columns:
            gr_col = f"{griffin_feature}_gr"

        if cf_col not in merged.columns:
            raise ValueError(
                f"cfExpress feature '{cfexpress_feature}' not found in merged DataFrame. "
                f"Available columns: {list(merged.columns)}"
            )
        if gr_col not in merged.columns:
            raise ValueError(
                f"Griffin feature '{griffin_feature}' not found in merged DataFrame. "
                f"Available columns: {list(merged.columns)}"
            )
        pairs = [(cf_col, gr_col)]

    records: list[dict] = []

    for cf_col, gr_col in pairs:
        if cf_col not in merged.columns or gr_col not in merged.columns:
            continue

        sub = merged[[cf_col, gr_col]].dropna()
        n = len(sub)

        if n < 3:
            logger.debug("Skipping pair (%s, %s): only %d valid observations", cf_col, gr_col, n)
            records.append(
                {
                    "cfexpress_feature": cf_col,
                    "griffin_feature": gr_col,
                    "pearson_r": np.nan,
                    "pearson_pvalue": np.nan,
                    "spearman_rho": np.nan,
                    "spearman_pvalue": np.nan,
                    "kendall_tau": np.nan,
                    "kendall_pvalue": np.nan,
                    "n_genes": n,
                }
            )
            continue

        x = sub[cf_col].values.astype(np.float64)
        y = sub[gr_col].values.astype(np.float64)

        p_r, p_p = stats.pearsonr(x, y)
        s_r, s_p = stats.spearmanr(x, y)
        k_t, k_p = stats.kendalltau(x, y)

        records.append(
            {
                "cfexpress_feature": cf_col,
                "griffin_feature": gr_col,
                "pearson_r": float(p_r),
                "pearson_pvalue": float(p_p),
                "spearman_rho": float(s_r),
                "spearman_pvalue": float(s_p),
                "kendall_tau": float(k_t),
                "kendall_pvalue": float(k_p),
                "n_genes": n,
            }
        )

    return pd.DataFrame(records)


def benchmark_report(
    cfexpress_features: pd.DataFrame,
    griffin_features: pd.DataFrame,
    labels: "pd.Series[int]",
    output_dir: Path,
) -> pd.DataFrame:
    """
    Generate a comprehensive benchmark comparing cfExpress vs Griffin features.

    The report performs three analyses:

    1. **Correlation table** — Pearson r, Spearman rho, Kendall tau between
       matched cfExpress and Griffin NDR / coverage features.
    2. **AUROC comparison** — For each feature set, the AUROC for predicting
       binary expression labels using the most informative single feature is
       reported.
    3. **Markdown + CSV output** — Results are saved to ``output_dir``.

    Parameters
    ----------
    cfexpress_features :
        cfExpress feature DataFrame (gene_id column or index + numeric features).
    griffin_features :
        Griffin feature DataFrame in the same format.
    labels :
        Binary expression labels indexed by ``gene_id``.  1 = ACTIVE,
        0 = SILENT.  Should be the result of applying a TPM threshold to a
        GTEx expression table.
    output_dir :
        Directory to write ``benchmark_results.md`` and
        ``benchmark_results.csv``.  Created if it does not exist.

    Returns
    -------
    pd.DataFrame
        Summary DataFrame with columns: ``metric``, ``cfexpress_value``,
        ``griffin_value``.  Includes AUROC and top feature correlations.

    Notes
    -----
    AUROC is computed by training a single-feature logistic regression on the
    full dataset (no train/test split) to give a diagnostic sense of linear
    separability; it is not intended as a final model evaluation.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Normalise index → gene_id column for all DataFrames
    # ------------------------------------------------------------------
    def _reset(df: pd.DataFrame) -> pd.DataFrame:
        if df.index.name == "gene_id":
            return df.reset_index()
        return df.copy()

    cf = _reset(cfexpress_features)
    gr = _reset(griffin_features)
    labels_df = labels.reset_index()
    labels_df.columns = ["gene_id", "label"]

    # ------------------------------------------------------------------
    # Step 1: Correlation table
    # ------------------------------------------------------------------
    click_echo = logger.info  # use logging instead of click for library use

    click_echo("Computing feature correlations...")
    try:
        corr_df = compute_feature_correlation(
            cfexpress_df=cf,
            griffin_df=gr,
            cfexpress_feature="all",
            griffin_feature="griffin_ndr",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Feature correlation computation failed: %s", exc)
        corr_df = pd.DataFrame()

    # ------------------------------------------------------------------
    # Step 2: AUROC per feature set
    # ------------------------------------------------------------------
    def _best_auroc(feat_df: pd.DataFrame, lbl_df: pd.DataFrame, label_col: str = "label") -> tuple[float, str]:
        """
        Find the feature with the highest single-feature AUROC for predicting labels.
        Returns (best_auroc, feature_name).
        """
        merged = feat_df.merge(lbl_df, on="gene_id", how="inner")
        if merged.empty or label_col not in merged.columns:
            return np.nan, ""

        y = merged[label_col].values
        if len(np.unique(y)) < 2:
            return np.nan, ""

        numeric_cols = [
            c for c in merged.columns
            if c not in ("gene_id", label_col) and pd.api.types.is_numeric_dtype(merged[c])
        ]

        best_auc = 0.0
        best_feat = ""

        for col in numeric_cols:
            sub = merged[[col, label_col]].dropna()
            if len(sub) < 10 or len(np.unique(sub[label_col].values)) < 2:
                continue
            try:
                x = StandardScaler().fit_transform(sub[[col]])
                lr = LogisticRegression(max_iter=200, solver="lbfgs")
                lr.fit(x, sub[label_col].values)
                auc = float(roc_auc_score(sub[label_col].values, lr.predict_proba(x)[:, 1]))
                if auc > best_auc:
                    best_auc = auc
                    best_feat = col
            except Exception:  # noqa: BLE001
                continue

        return best_auc, best_feat

    logger.info("Computing cfExpress best single-feature AUROC...")
    cf_auroc, cf_best_feat = _best_auroc(cf, labels_df)

    logger.info("Computing Griffin best single-feature AUROC...")
    gr_auroc, gr_best_feat = _best_auroc(gr, labels_df)

    logger.info("  cfExpress best feature: %s (AUROC=%.4f)", cf_best_feat, cf_auroc)
    logger.info("  Griffin best feature:   %s (AUROC=%.4f)", gr_best_feat, gr_auroc)

    # ------------------------------------------------------------------
    # Step 3: Assemble summary DataFrame
    # ------------------------------------------------------------------
    summary_rows = [
        {
            "metric": "best_single_feature_auroc",
            "cfexpress_value": round(cf_auroc, 4),
            "griffin_value": round(gr_auroc, 4),
        },
        {
            "metric": "best_feature_name",
            "cfexpress_value": cf_best_feat,
            "griffin_value": gr_best_feat,
        },
    ]

    # Add top-3 correlation rows
    if not corr_df.empty:
        top3 = corr_df.nlargest(3, "pearson_r", keep="all").head(3)
        for i, row in enumerate(top3.itertuples(index=False)):
            summary_rows.append(
                {
                    "metric": f"top_corr_{i + 1}_pearson_r",
                    "cfexpress_value": round(float(row.pearson_r), 4),
                    "griffin_value": f"{row.cfexpress_feature} vs {row.griffin_feature}",
                }
            )

    summary_df = pd.DataFrame(summary_rows)

    # ------------------------------------------------------------------
    # Step 4: Save outputs
    # ------------------------------------------------------------------
    # Save benchmark_results.csv
    csv_path = output_dir / "benchmark_results.csv"
    summary_df.to_csv(str(csv_path), index=False)
    logger.info("Benchmark CSV saved to %s", csv_path)

    if not corr_df.empty:
        corr_path = output_dir / "feature_correlations.csv"
        corr_df.to_csv(str(corr_path), index=False)
        logger.info("Feature correlation table saved to %s", corr_path)

    # Save benchmark_results.md (markdown table)
    md_path = output_dir / "benchmark_results.md"
    _write_markdown_report(
        path=md_path,
        summary_df=summary_df,
        corr_df=corr_df,
        cf_auroc=cf_auroc,
        gr_auroc=gr_auroc,
        cf_best_feat=cf_best_feat,
        gr_best_feat=gr_best_feat,
    )
    logger.info("Benchmark markdown report saved to %s", md_path)

    return summary_df


def _write_markdown_report(
    path: Path,
    summary_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    cf_auroc: float,
    gr_auroc: float,
    cf_best_feat: str,
    gr_best_feat: str,
) -> None:
    """
    Write a human-readable Markdown benchmark report.

    Parameters
    ----------
    path :
        Output file path.
    summary_df :
        Summary table as returned by :func:`benchmark_report`.
    corr_df :
        Feature correlation table as returned by :func:`compute_feature_correlation`.
    cf_auroc :
        Best cfExpress single-feature AUROC.
    gr_auroc :
        Best Griffin single-feature AUROC.
    cf_best_feat :
        Best cfExpress feature name.
    gr_best_feat :
        Best Griffin feature name.
    """
    lines: list[str] = [
        "# cfExpress vs Griffin Benchmark Report",
        "",
        "Automatically generated by `cfexpress.integration.griffin.benchmark_report`.",
        "",
        "## Predictive Performance (Best Single-Feature AUROC)",
        "",
        "| Tool       | Best Feature              | AUROC  |",
        "|------------|---------------------------|--------|",
        f"| cfExpress  | `{cf_best_feat}`          | {cf_auroc:.4f} |",
        f"| Griffin    | `{gr_best_feat}`          | {gr_auroc:.4f} |",
        "",
        "AUROC is estimated via single-feature logistic regression on the full",
        "dataset — for diagnostic purposes only, not a held-out evaluation.",
        "",
    ]

    if not corr_df.empty:
        lines += [
            "## Feature Correlation Table (cfExpress vs Griffin)",
            "",
            "| cfExpress Feature | Griffin Feature | Pearson r | Spearman ρ | Kendall τ | N |",
            "|-------------------|-----------------|-----------|------------|-----------|---|",
        ]
        for row in corr_df.head(20).itertuples(index=False):
            pr = f"{row.pearson_r:.3f}" if pd.notna(row.pearson_r) else "—"
            sr = f"{row.spearman_rho:.3f}" if pd.notna(row.spearman_rho) else "—"
            kt = f"{row.kendall_tau:.3f}" if pd.notna(row.kendall_tau) else "—"
            lines.append(
                f"| `{row.cfexpress_feature}` | `{row.griffin_feature}` "
                f"| {pr} | {sr} | {kt} | {row.n_genes} |"
            )
        lines.append("")

    # Render summary table — tabulate optional dependency of pandas.to_markdown
    try:
        summary_md = summary_df.to_markdown(index=False)
    except ImportError:
        # tabulate not installed — fall back to simple pipe-separated table
        col_line = " | ".join(str(c) for c in summary_df.columns)
        sep_line = " | ".join("---" for _ in summary_df.columns)
        data_lines = [
            " | ".join(str(v) for v in row)
            for row in summary_df.itertuples(index=False)
        ]
        summary_md = "\n".join([col_line, sep_line] + data_lines)

    lines += [
        "## Summary Table",
        "",
        summary_md,
        "",
        "---",
        "*Generated by cfExpress integration.griffin module.*",
    ]

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
