# SPDX-License-Identifier: GPL-3.0-or-later
"""
cfExpress annotations sub-package.

This package provides utilities for downloading and parsing genome annotations
(GENCODE GTF files) and reference expression data (GTEx median TPM tables) used
to label transcription-start sites as ACTIVE or SILENT for classifier training.

Typical usage
-------------
>>> from cfexpress.annotations import load_tss, get_expression_labels
>>> tss_df = load_tss(genome="hg38", gene_types=["protein_coding"])
>>> labeled = get_expression_labels(tss_df, tissue="blood")

Public API
----------
GENCODE / TSS utilities (gencode.py):
  download_gencode_gtf  -- download GENCODE GTF to a local cache
  parse_tss_from_gtf    -- parse GTF → one TSS per gene (DataFrame)
  load_tss              -- convenience wrapper: download + parse + cache
  subset_tss_to_region  -- filter TSS DataFrame to a genomic window

GTEx / expression utilities (expression.py):
  download_gtex_median_tpm  -- download GTEx median-TPM GCT file
  load_gtex_expression      -- parse GCT → DataFrame indexed by gene_id
  binarize_expression       -- apply TPM threshold → ACTIVE/SILENT labels
  get_expression_labels     -- end-to-end: download + parse + binarize + join
  list_gtex_tissues         -- list tissue column names in a GCT file
"""

from __future__ import annotations

from cfexpress.annotations.expression import (
    GTEX_URLS,
    TISSUE_ALIASES,
    binarize_expression,
    download_gtex_median_tpm,
    get_expression_labels,
    list_gtex_tissues,
    load_gtex_expression,
)
from cfexpress.annotations.gencode import (
    GENCODE_URLS,
    download_gencode_gtf,
    load_tss,
    parse_tss_from_gtf,
    subset_tss_to_region,
)

__all__: list[str] = [
    # GENCODE
    "GENCODE_URLS",
    "download_gencode_gtf",
    "parse_tss_from_gtf",
    "load_tss",
    "subset_tss_to_region",
    # GTEx
    "GTEX_URLS",
    "TISSUE_ALIASES",
    "download_gtex_median_tpm",
    "load_gtex_expression",
    "binarize_expression",
    "get_expression_labels",
    "list_gtex_tissues",
]
