# SPDX-License-Identifier: GPL-3.0-or-later
"""
GENCODE TSS annotation utilities for cfExpress.

This module handles downloading GENCODE GTF annotation files and extracting
one canonical transcription-start site (TSS) per gene.  The resulting DataFrame
is the primary input to all fragmentomic feature-extraction routines.

TSS definition
--------------
The TSS is always the 5' end of a transcript:

  * ``'+'`` strand: leftmost coordinate of the transcript (GTF ``start`` field).
  * ``'-'`` strand: rightmost coordinate of the transcript (GTF ``end`` field),
    because transcription runs right-to-left.

When a gene has multiple transcripts we keep the *most upstream* TSS — the one
furthest in the 5' direction — which reflects the gene's broadest promoter
activity window.

Coordinate convention
---------------------
GTF uses 1-based, fully-inclusive intervals.  All positions returned here are
**0-based** (BED / pysam convention): ``pos = gtf_start - 1`` for ``'+'``
strand and ``pos = gtf_end - 1`` for ``'-'`` strand.

Caching
-------
Parsed TSS tables are written to Parquet alongside the source GTF.  On
subsequent calls ``load_tss`` checks the mtime of the GTF against the Parquet
file; if the GTF is newer the Parquet is regenerated.

References
----------
Frankish A et al. (2023) GENCODE: reference annotation for the human and mouse
genomes in 2023. Nucleic Acids Res 51:D942-D949.
https://doi.org/10.1093/nar/gkac1071
"""

from __future__ import annotations

import gzip
import io
import logging
import re
from pathlib import Path
from typing import IO

import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GENCODE_URLS: dict[str, str] = {
    "hg38": (
        "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/"
        "release_44/gencode.v44.annotation.gtf.gz"
    ),
    "hg19": (
        "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/"
        "release_44/GRCh37_mapping/gencode.v44lift37.annotation.gtf.gz"
    ),
}

# Chromosomes retained by default (canonical autosomes + sex chromosomes)
_DEFAULT_CHROMS: list[str] = (
    [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
)

# Default gene biotypes to include
_DEFAULT_GENE_TYPES: list[str] = ["protein_coding"]

# Regex patterns for GTF attribute extraction
_RE_GENE_ID = re.compile(r'gene_id "([^"]+)"')
_RE_GENE_NAME = re.compile(r'gene_name "([^"]+)"')
_RE_GENE_TYPE = re.compile(r'gene_type "([^"]+)"')
_RE_TRANSCRIPT_SUPPORT = re.compile(r'transcript_support_level "([^"]+)"')


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_gencode_gtf(
    genome: str = "hg38",
    cache_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """
    Download GENCODE annotation GTF (gzipped) to *cache_dir*.

    Parameters
    ----------
    genome :
        Genome assembly.  Must be a key of :data:`GENCODE_URLS`
        (``"hg38"`` or ``"hg19"``).
    cache_dir :
        Directory to store the downloaded file.  Defaults to
        ``~/.cfexpress/annotations/``.  Created automatically if absent.
    force :
        If ``True``, re-download even when the local file already exists.

    Returns
    -------
    Path
        Absolute path to the local ``.gtf.gz`` file.

    Raises
    ------
    ValueError
        If *genome* is not recognised.
    requests.HTTPError
        If the download request fails.
    """
    if genome not in GENCODE_URLS:
        raise ValueError(
            f"Unknown genome {genome!r}.  Choose from: {list(GENCODE_URLS)}"
        )

    if cache_dir is None:
        cache_dir = Path.home() / ".cfexpress" / "annotations"

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    url = GENCODE_URLS[genome]
    filename = url.rsplit("/", 1)[-1]  # e.g. gencode.v44.annotation.gtf.gz
    dest = cache_dir / filename

    if dest.exists() and not force:
        logger.info("GTF already cached at %s — skipping download.", dest)
        return dest

    logger.info("Downloading GENCODE GTF (%s) from %s", genome, url)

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

    logger.info("Saved to %s", dest)
    return dest


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _open_gtf(gtf_path: Path) -> IO[str]:
    """Return a text-mode file handle for a plain or gzipped GTF."""
    raw: bytes = open(gtf_path, "rb").read(2)  # noqa: WPS515 — peek magic bytes
    if raw[:2] == b"\x1f\x8b":
        return io.TextIOWrapper(gzip.open(gtf_path, "rb"), encoding="utf-8")
    return open(gtf_path, encoding="utf-8")  # noqa: WPS515


def _extract_attr(pattern: re.Pattern[str], attributes: str, default: str = "") -> str:
    """Extract a single value from a GTF attribute string using *pattern*."""
    m = pattern.search(attributes)
    return m.group(1) if m else default


def _strip_version(ensembl_id: str) -> str:
    """Remove Ensembl version suffix: ``ENSG00000139618.2`` → ``ENSG00000139618``."""
    return ensembl_id.split(".")[0]


def parse_tss_from_gtf(
    gtf_path: Path,
    gene_types: list[str] | None = None,
    chromosomes: list[str] | None = None,
) -> pd.DataFrame:
    """
    Parse a GENCODE GTF file and extract one TSS record per gene.

    The function scans ``transcript`` feature lines only (not ``gene`` lines),
    because the GTF ``gene`` record's start/end can span the full gene body and
    does not encode individual transcript 5' ends.  For each gene the most
    upstream TSS across all transcript records is retained.

    Parameters
    ----------
    gtf_path :
        Path to the GENCODE ``.gtf`` or ``.gtf.gz`` file.
    gene_types :
        List of ``gene_type`` biotype values to include.  Defaults to
        ``["protein_coding"]``.
    chromosomes :
        Chromosomes to retain.  Defaults to ``chr1``–``chr22``, ``chrX``,
        ``chrY``.  Pass an explicit list to override (e.g., to include ``chrM``
        or to use bare integer names for non-UCSC references).

    Returns
    -------
    pd.DataFrame
        Columns: ``chrom``, ``pos`` (int, 0-based TSS), ``strand``,
        ``gene_id`` (ENSG without version), ``gene_name``, ``gene_type``.
        Sorted by ``(chrom, pos)``.  One row per gene.

    Notes
    -----
    Memory usage is dominated by the size of the GTF.  For a full hg38 GENCODE
    annotation the compressed GTF is ~50 MB; the resulting TSS table for
    protein-coding genes has ~20 000 rows and is negligible.
    """
    if gene_types is None:
        gene_types = _DEFAULT_GENE_TYPES
    if chromosomes is None:
        chromosomes = _DEFAULT_CHROMS

    chrom_set = set(chromosomes)
    gene_type_set = set(gene_types)

    # Per-gene accumulator: gene_id → best TSS position (int, 0-based)
    # We separately track metadata (strand, gene_name, gene_type) which is
    # constant across transcripts of the same gene.
    best_tss: dict[str, int] = {}  # gene_id → 0-based TSS
    meta: dict[str, tuple[str, str, str, str]] = {}  # gene_id → (chrom, strand, gene_name, gene_type)

    gtf_path = Path(gtf_path)

    with _open_gtf(gtf_path) as fh:
        for line in fh:
            # Skip comment / track lines
            if line.startswith("#"):
                continue

            # Fast pre-filter on the feature column (column 2, 0-indexed)
            # to avoid splitting every line.
            if "\ttranscript\t" not in line:
                continue

            fields = line.rstrip("\n").split("\t", 8)
            if len(fields) < 9:
                continue

            seqname, _source, feature, start_str, end_str, _score, strand, _frame, attributes = fields

            # Double-check feature (split already confirmed it)
            if feature != "transcript":
                continue

            # Chromosome filter
            if seqname not in chrom_set:
                continue

            # Gene type filter — check attribute string before full extraction
            if not any(gt in attributes for gt in gene_type_set):
                continue

            gene_type = _extract_attr(_RE_GENE_TYPE, attributes)
            if gene_type not in gene_type_set:
                continue

            # Extract identifiers
            gene_id_raw = _extract_attr(_RE_GENE_ID, attributes)
            if not gene_id_raw:
                continue
            gene_id = _strip_version(gene_id_raw)

            gene_name = _extract_attr(_RE_GENE_NAME, attributes, default=gene_id)

            # Compute 0-based TSS
            # GTF is 1-based inclusive → subtract 1 for 0-based
            try:
                start_1based = int(start_str)  # transcript start in GTF coords
                end_1based = int(end_str)       # transcript end in GTF coords
            except ValueError:
                logger.warning("Non-integer coordinates in line, skipping: %s", line[:120])
                continue

            if strand == "+":
                tss_0based = start_1based - 1  # leftmost base → 5' end
            elif strand == "-":
                tss_0based = end_1based - 1    # rightmost base → 5' end on minus strand
            else:
                logger.debug("Unknown strand %r for gene %s, skipping.", strand, gene_id)
                continue

            # Keep the most upstream TSS (furthest 5' across all transcripts)
            if gene_id not in best_tss:
                best_tss[gene_id] = tss_0based
                meta[gene_id] = (seqname, strand, gene_name, gene_type)
            else:
                current_best = best_tss[gene_id]
                if strand == "+" and tss_0based < current_best:
                    best_tss[gene_id] = tss_0based
                elif strand == "-" and tss_0based > current_best:
                    best_tss[gene_id] = tss_0based

    if not best_tss:
        logger.warning(
            "No TSS records found in %s with gene_types=%s, chromosomes=%s.",
            gtf_path,
            gene_types,
            chromosomes,
        )
        return pd.DataFrame(
            columns=["chrom", "pos", "strand", "gene_id", "gene_name", "gene_type"]
        )

    # Assemble DataFrame
    rows = []
    for gene_id, tss in best_tss.items():
        chrom, strand, gene_name, gene_type = meta[gene_id]
        rows.append(
            {
                "chrom": chrom,
                "pos": tss,
                "strand": strand,
                "gene_id": gene_id,
                "gene_name": gene_name,
                "gene_type": gene_type,
            }
        )

    df = pd.DataFrame(rows)

    # Sort by chromosome order then position
    # Build a categorical for natural chromosome ordering
    chrom_order = [c for c in _DEFAULT_CHROMS if c in df["chrom"].values]
    extra_chroms = sorted(set(df["chrom"].values) - set(chrom_order))
    chrom_order = chrom_order + extra_chroms

    df["chrom"] = pd.Categorical(df["chrom"], categories=chrom_order, ordered=True)
    df = df.sort_values(["chrom", "pos"]).reset_index(drop=True)
    df["chrom"] = df["chrom"].astype(str)  # convert back from Categorical

    logger.info(
        "Parsed %d TSS records from %s (gene_types=%s).",
        len(df),
        gtf_path.name,
        gene_types,
    )
    return df


# ---------------------------------------------------------------------------
# High-level convenience
# ---------------------------------------------------------------------------


def load_tss(
    genome: str = "hg38",
    cache_dir: Path | None = None,
    gene_types: list[str] | None = None,
    chromosomes: list[str] | None = None,
    force_download: bool = False,
) -> pd.DataFrame:
    """
    Download (if needed) and parse GENCODE annotations into a TSS DataFrame.

    The parsed DataFrame is cached as a Parquet file alongside the source GTF
    for fast subsequent loads.  The Parquet cache is invalidated automatically
    whenever the source GTF file is newer (based on file modification time).

    Parameters
    ----------
    genome :
        Genome assembly — ``"hg38"`` (default) or ``"hg19"``.
    cache_dir :
        Directory for downloaded GTF and derived Parquet files.  Defaults to
        ``~/.cfexpress/annotations/``.
    gene_types :
        Gene biotypes to include; defaults to ``["protein_coding"]``.
    chromosomes :
        Chromosomes to retain; defaults to canonical autosomes + sex chromosomes.
    force_download :
        If ``True``, re-download the GTF even when a local copy already exists.

    Returns
    -------
    pd.DataFrame
        TSS table with columns ``chrom``, ``pos``, ``strand``, ``gene_id``,
        ``gene_name``, ``gene_type``.

    Examples
    --------
    >>> tss = load_tss(genome="hg38")
    >>> tss.head()
       chrom    pos strand           gene_id gene_name    gene_type
    0   chr1  11868      +  ENSG00000223972    DDX11L1  ...
    """
    if cache_dir is None:
        cache_dir = Path.home() / ".cfexpress" / "annotations"
    cache_dir = Path(cache_dir)

    # Download GTF
    gtf_path = download_gencode_gtf(genome=genome, cache_dir=cache_dir, force=force_download)

    # Build a Parquet cache path that encodes the filter parameters so that
    # changing gene_types or chromosomes triggers a re-parse.
    _gt_tag = "_".join(sorted(gene_types or _DEFAULT_GENE_TYPES))
    parquet_name = gtf_path.stem.replace(".gtf", "") + f"__tss__{_gt_tag}.parquet"
    parquet_path = cache_dir / parquet_name

    # Check whether the Parquet cache is fresh
    if parquet_path.exists():
        gtf_mtime = gtf_path.stat().st_mtime
        parquet_mtime = parquet_path.stat().st_mtime
        if parquet_mtime >= gtf_mtime:
            logger.info("Loading TSS from Parquet cache: %s", parquet_path)
            df = pd.read_parquet(parquet_path)
            # If the caller has requested a different chromosome set, apply it now
            # (chromosome filter is cheap and doesn't warrant invalidating the cache)
            if chromosomes is not None:
                df = df[df["chrom"].isin(chromosomes)].reset_index(drop=True)
            return df
        else:
            logger.info(
                "GTF is newer than Parquet cache — regenerating TSS table."
            )

    # Parse and cache
    df = parse_tss_from_gtf(gtf_path, gene_types=gene_types, chromosomes=chromosomes)
    df.to_parquet(parquet_path, index=False)
    logger.info("Cached TSS Parquet to %s", parquet_path)

    return df


# ---------------------------------------------------------------------------
# Region subsetting
# ---------------------------------------------------------------------------


def subset_tss_to_region(
    tss_df: pd.DataFrame,
    chrom: str,
    start: int,
    end: int,
) -> pd.DataFrame:
    """
    Filter a TSS DataFrame to TSSs that fall within a genomic region.

    Parameters
    ----------
    tss_df :
        DataFrame as returned by :func:`parse_tss_from_gtf` or :func:`load_tss`.
    chrom :
        Chromosome name (must match the values in ``tss_df["chrom"]``).
    start :
        Region start, 0-based inclusive.
    end :
        Region end, 0-based exclusive (half-open / BED convention).

    Returns
    -------
    pd.DataFrame
        Subset of *tss_df* where ``chrom == chrom`` and
        ``start <= pos < end``, with a reset index.

    Examples
    --------
    >>> tss = load_tss()
    >>> brca1_region = subset_tss_to_region(tss, "chr17", 43_044_295, 43_125_483)
    """
    if start >= end:
        raise ValueError(
            f"start ({start}) must be strictly less than end ({end})."
        )
    mask = (tss_df["chrom"] == chrom) & (tss_df["pos"] >= start) & (tss_df["pos"] < end)
    return tss_df.loc[mask].reset_index(drop=True)
