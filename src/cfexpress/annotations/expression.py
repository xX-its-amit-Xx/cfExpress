# SPDX-License-Identifier: GPL-3.0-or-later
"""
GTEx-based expression label generation for cfExpress.

This module provides utilities for downloading the GTEx median-TPM table,
parsing the GCT format, and binarising continuous TPM values into
ACTIVE (1) / SILENT (0) labels that serve as training targets for the
cfExpress classifier.

Binarisation rationale
----------------------
A threshold of **1.0 TPM** is the de-facto community standard (Melé et al.
2015, Science 348:660-665).  The key intuition is:

* TPM < 1.0 — basal / leaky transcription; chromatin is effectively closed.
  The promoter nucleosome landscape resembles silent genes.
* TPM ≥ 1.0 — active transcription; the promoter has an open, nucleosome-
  depleted region that imprints a predictable short-fragment enrichment on
  cfDNA (Snyder et al. 2016, Ulz et al. 2016).

The threshold is configurable in all public functions.  Log₂(TPM + 1)
transformation is applied before thresholding when ``log_transform=True``
(the default) to stabilise variance, but the effective threshold is
converted to log space automatically so that the ``tpm_threshold`` parameter
is always interpreted in natural TPM units.

GCT format
----------
The GTEx GCT file starts with two header lines::

    #1.2
    <n_rows>\\t<n_cols>
    Name\\tDescription\\t<tissue_1>\\t...\\t<tissue_N>
    ENSG00000000003.14\\tTSPAN6\\t...

Column ``Name`` contains versioned Ensembl gene IDs; versions are stripped
before joining with TSS data.

References
----------
GTEx Consortium (2020) The GTEx Consortium atlas of genetic regulatory
effects across human tissues. Science 369:1318-1330.
https://doi.org/10.1126/science.aaz1776

Melé M et al. (2015) The human transcriptome across tissues and individuals.
Science 348:660-665. https://doi.org/10.1126/science.aaa0355
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GTEX_URLS: dict[str, str] = {
    "v8": (
        "https://storage.googleapis.com/gtex_analysis_v8/rna_seq_data/"
        "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
    ),
    "v10": (
        "https://storage.googleapis.com/gtex_analysis_v10/rna_seq_data/"
        "GTEx_Analysis_v10_RNASeQCv2.0.1_gene_median_tpm.gct.gz"
    ),
}

TISSUE_ALIASES: dict[str, str] = {
    # Common short names → GTEx column name (partial / canonical match)
    "blood": "Whole Blood",
    "liver": "Liver",
    "lung": "Lung",
    "brain": "Brain - Frontal Cortex (BA9)",
    "heart": "Heart - Left Ventricle",
    "colon": "Colon - Transverse",
    "kidney": "Kidney - Cortex",
    "prostate": "Prostate",
    "breast": "Breast - Mammary Tissue",
}


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_gtex_median_tpm(
    version: str = "v8",
    cache_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """
    Download the GTEx median-TPM GCT file to *cache_dir*.

    Parameters
    ----------
    version :
        GTEx data release version.  Must be a key of :data:`GTEX_URLS`
        (``"v8"`` or ``"v10"``).
    cache_dir :
        Local directory for the downloaded file.  Defaults to
        ``~/.cfexpress/annotations/``.  Created automatically if absent.
    force :
        If ``True``, re-download even when the local file already exists.

    Returns
    -------
    Path
        Absolute path to the local GCT file (may be gzip-compressed).

    Raises
    ------
    ValueError
        If *version* is not recognised.
    requests.HTTPError
        If the HTTP request fails.
    """
    if version not in GTEX_URLS:
        raise ValueError(
            f"Unknown GTEx version {version!r}.  Choose from: {list(GTEX_URLS)}"
        )

    if cache_dir is None:
        cache_dir = Path.home() / ".cfexpress" / "annotations"

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    url = GTEX_URLS[version]
    filename = url.rsplit("/", 1)[-1]
    dest = cache_dir / filename

    if dest.exists() and not force:
        logger.info("GTEx GCT already cached at %s — skipping download.", dest)
        return dest

    logger.info("Downloading GTEx median TPM (%s) from %s", version, url)

    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()

        total = int(resp.headers.get("content-length", 0)) or None
        chunk_size = 1 << 20  # 1 MiB

        with (
            open(dest, "wb") as fh,
            tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=filename,
                leave=True,
            ) as progress,
        ):
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    fh.write(chunk)
                    progress.update(len(chunk))

    logger.info("Saved GTEx GCT to %s", dest)
    return dest


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def load_gtex_expression(
    gtex_path: Path,
) -> pd.DataFrame:
    """
    Parse a GTEx median-TPM GCT file into a tidy DataFrame.

    The GCT format begins with two metadata lines before the column-header
    row, so the actual data starts at line 3 (0-indexed row 2).

    Parameters
    ----------
    gtex_path :
        Path to the GTEx GCT file (plain or gzip-compressed).

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by gene_id (Ensembl ID **without** version suffix).
        Columns are tissue names as they appear in the GCT header.
        Values are float TPM (median across donors for each tissue).

    Notes
    -----
    The ``Description`` column (gene symbol) is dropped from the returned
    DataFrame; tissue names are preserved exactly as they appear in the GCT
    header so that callers can match them against :data:`TISSUE_ALIASES`.

    Examples
    --------
    >>> expr = load_gtex_expression(Path("~/.cfexpress/annotations/GTEx_v8.gct.gz"))
    >>> expr.shape
    (56200, 54)
    """
    gtex_path = Path(gtex_path)

    logger.info("Parsing GTEx GCT file: %s", gtex_path)

    # GCT line 0: "#1.2"
    # GCT line 1: "<nrow>\t<ncol>"
    # GCT line 2: column headers (Name, Description, tissue_1, ..., tissue_N)
    # GCT lines 3+: data rows

    # pandas read_csv / read_table handles gzip automatically by extension
    compression = "gzip" if str(gtex_path).endswith(".gz") else "infer"

    df = pd.read_csv(
        gtex_path,
        sep="\t",
        skiprows=2,         # skip the two GCT metadata lines
        header=0,           # line 3 is the column header
        index_col=0,        # "Name" column → index
        compression=compression,
        low_memory=False,
    )

    # Drop the gene-symbol column; keep only tissue TPM columns
    if "Description" in df.columns:
        df = df.drop(columns=["Description"])

    # Strip Ensembl version from index (ENSG00000000003.14 → ENSG00000000003)
    df.index = df.index.str.split(".").str[0]
    df.index.name = "gene_id"

    # Ensure values are float (GCT files are always numeric, but be defensive)
    df = df.astype(float)

    logger.info(
        "Loaded GTEx expression table: %d genes × %d tissues.",
        len(df),
        df.shape[1],
    )
    return df


# ---------------------------------------------------------------------------
# Binarisation
# ---------------------------------------------------------------------------


def _resolve_tissue(tissue: str, available_columns: list[str]) -> str:
    """
    Resolve a tissue name or alias to the corresponding GCT column name.

    Matching order:
    1. Exact match against *available_columns*.
    2. Alias lookup via :data:`TISSUE_ALIASES` followed by exact match.
    3. Case-insensitive prefix / substring match against *available_columns*.

    Parameters
    ----------
    tissue :
        User-supplied tissue string (e.g. ``"blood"`` or ``"Whole Blood"``).
    available_columns :
        List of column names from the parsed GCT DataFrame.

    Returns
    -------
    str
        Matched column name.

    Raises
    ------
    ValueError
        If no match can be found.
    """
    # 1. Exact match
    if tissue in available_columns:
        return tissue

    # 2. Alias lookup
    canonical = TISSUE_ALIASES.get(tissue.lower())
    if canonical is not None and canonical in available_columns:
        return canonical

    # 3. Case-insensitive substring match
    tissue_lower = tissue.lower()
    matches = [c for c in available_columns if tissue_lower in c.lower()]
    if len(matches) == 1:
        logger.debug("Resolved tissue %r → %r via substring match.", tissue, matches[0])
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Tissue {tissue!r} is ambiguous; matches: {matches}.  "
            f"Please use one of these exact names."
        )

    raise ValueError(
        f"Tissue {tissue!r} not found in GTEx expression data.\n"
        f"Available tissues: {available_columns}"
    )


def binarize_expression(
    expression_df: pd.DataFrame,
    tissue: str,
    tpm_threshold: float = 1.0,
    log_transform: bool = True,
) -> pd.Series:
    """
    Binarise gene expression into ACTIVE (1) / SILENT (0) labels.

    Parameters
    ----------
    expression_df :
        DataFrame as returned by :func:`load_gtex_expression`; index is
        ``gene_id``, columns are tissue names.
    tissue :
        Tissue to use for labelling.  Accepts exact GCT column names or any
        key from :data:`TISSUE_ALIASES` (e.g. ``"blood"``, ``"liver"``).
    tpm_threshold :
        Genes with TPM ≥ this value are labelled ACTIVE (1); below → SILENT
        (0).  The default of 1.0 TPM follows Melé et al. (2015).  Must be > 0.
    log_transform :
        If ``True`` (default), apply log₂(TPM + 1) to the expression values
        before thresholding.  The threshold is transformed to log space
        consistently: ``log2(tpm_threshold + 1)``.  This improves numerical
        stability and reduces sensitivity to extreme outlier values.

    Returns
    -------
    pd.Series
        Boolean integer Series (dtype ``int8``), indexed by ``gene_id``,
        named ``"expression_label"``.  Values are 0 (SILENT) or 1 (ACTIVE).

    Raises
    ------
    ValueError
        If *tpm_threshold* ≤ 0 or the *tissue* cannot be resolved.

    Notes
    -----
    The 1.0 TPM cutoff is a widely adopted convention (Melé et al. 2015) that
    balances sensitivity and specificity when distinguishing biologically active
    promoters from leaky/baseline transcription.  Users working with cancer
    cfDNA may want a higher threshold (e.g. 3–5 TPM) because tumour-derived
    fragments tend to represent a small fraction of total cfDNA.
    """
    if tpm_threshold <= 0:
        raise ValueError(f"tpm_threshold must be > 0, got {tpm_threshold}")

    col = _resolve_tissue(tissue, list(expression_df.columns))
    tpm_values: pd.Series = expression_df[col]  # float, indexed by gene_id

    if log_transform:
        # Apply log₂(TPM + 1) and convert threshold consistently
        transformed = np.log2(tpm_values + 1.0)
        threshold_t = np.log2(tpm_threshold + 1.0)
    else:
        transformed = tpm_values
        threshold_t = tpm_threshold

    labels = (transformed >= threshold_t).astype("int8")
    labels.name = "expression_label"

    n_active = labels.sum()
    n_total = len(labels)
    logger.info(
        "Binarised expression for tissue %r (threshold=%.2f TPM): "
        "%d ACTIVE / %d SILENT out of %d genes.",
        col,
        tpm_threshold,
        n_active,
        n_total - n_active,
        n_total,
    )
    return labels


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------


def get_expression_labels(
    tss_df: pd.DataFrame,
    tissue: str,
    gtex_version: str = "v8",
    cache_dir: Path | None = None,
    tpm_threshold: float = 1.0,
) -> pd.DataFrame:
    """
    Download GTEx data, binarise expression, and join with a TSS DataFrame.

    This is the primary end-to-end entry point for generating training labels.
    It downloads the GTEx file if not cached, parses it, computes binary
    expression labels for *tissue*, and merges them onto *tss_df*.

    Parameters
    ----------
    tss_df :
        TSS DataFrame as returned by :func:`~cfexpress.annotations.gencode.load_tss`.
        Must have a ``gene_id`` column (Ensembl IDs without version suffixes).
    tissue :
        Target tissue for expression labelling (see :data:`TISSUE_ALIASES` for
        recognised short names).
    gtex_version :
        GTEx data release — ``"v8"`` (default) or ``"v10"``.
    cache_dir :
        Cache directory for the GTEx GCT file.  Defaults to
        ``~/.cfexpress/annotations/``.
    tpm_threshold :
        TPM threshold for ACTIVE / SILENT classification (default 1.0 TPM).

    Returns
    -------
    pd.DataFrame
        A copy of *tss_df* with two additional columns:

        * ``tpm_value`` (float): raw median TPM for the resolved tissue.
        * ``expression_label`` (Int8, nullable): 0 (SILENT) or 1 (ACTIVE).
          Genes not present in the GTEx data have ``NaN`` and are excluded
          from classifier training.

    Notes
    -----
    The returned DataFrame contains **all** rows from *tss_df* (left join).
    Rows without a GTEx match are retained with ``NaN`` in both added columns
    so callers can audit coverage and decide how to handle missing genes.

    Examples
    --------
    >>> from cfexpress.annotations import load_tss, get_expression_labels
    >>> tss = load_tss(genome="hg38")
    >>> labeled = get_expression_labels(tss, tissue="blood")
    >>> labeled[labeled["expression_label"].notna()].shape
    (19847, 8)
    """
    if cache_dir is None:
        cache_dir = Path.home() / ".cfexpress" / "annotations"
    cache_dir = Path(cache_dir)

    # Download GTEx if needed
    gtex_path = download_gtex_median_tpm(
        version=gtex_version, cache_dir=cache_dir, force=False
    )

    # Parse the GCT file
    expr_df = load_gtex_expression(gtex_path)

    # Binarise for the requested tissue
    labels: pd.Series = binarize_expression(
        expr_df, tissue=tissue, tpm_threshold=tpm_threshold, log_transform=True
    )

    # Extract raw TPM values for the resolved tissue column
    resolved_col = _resolve_tissue(tissue, list(expr_df.columns))
    tpm_raw: pd.Series = expr_df[resolved_col].rename("tpm_value")

    # Build a small annotation frame indexed by gene_id
    gtex_annot = pd.DataFrame({"tpm_value": tpm_raw, "expression_label": labels})

    # Left-join onto TSS DataFrame on gene_id
    result = tss_df.copy()
    result = result.merge(
        gtex_annot,
        left_on="gene_id",
        right_index=True,
        how="left",
    )

    # Convert expression_label to nullable Int8 to represent NaN properly
    result["expression_label"] = result["expression_label"].astype("Int8")

    n_matched = result["expression_label"].notna().sum()
    n_total = len(result)
    logger.info(
        "Joined GTEx labels: %d / %d TSS entries matched.",
        n_matched,
        n_total,
    )

    return result


# ---------------------------------------------------------------------------
# Introspection helpers
# ---------------------------------------------------------------------------


def list_gtex_tissues(gtex_path: Path) -> list[str]:
    """
    Return the list of tissue (column) names in a GTEx GCT file.

    Parameters
    ----------
    gtex_path :
        Path to the GTEx GCT file (plain or gzip-compressed).

    Returns
    -------
    list[str]
        Tissue column names in the order they appear in the GCT file,
        excluding the leading ``Name`` and ``Description`` columns.

    Examples
    --------
    >>> tissues = list_gtex_tissues(Path("~/.cfexpress/annotations/GTEx_v8.gct.gz"))
    >>> "Whole Blood" in tissues
    True
    """
    gtex_path = Path(gtex_path)
    compression = "gzip" if str(gtex_path).endswith(".gz") else "infer"

    # Read only the header row (nrows=0) — extremely fast even for large files
    header_df = pd.read_csv(
        gtex_path,
        sep="\t",
        skiprows=2,
        header=0,
        nrows=0,
        compression=compression,
    )

    cols = list(header_df.columns)
    # Drop the leading metadata columns
    for drop_col in ("Name", "Description"):
        if drop_col in cols:
            cols.remove(drop_col)

    return cols
