"""Snakemake script: download GTEx median TPM expression data."""
from cfexpress.data import download_gtex

download_gtex(
    output_path=snakemake.output[0],
    version=snakemake.params.version,
)
