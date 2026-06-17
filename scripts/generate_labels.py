"""Snakemake script: generate expression labels from GTEx data."""
from cfexpress.labels import generate_labels

generate_labels(
    features_path=snakemake.input.features,
    gtex_path=snakemake.input.gtex,
    output_path=snakemake.output[0],
    tissue=snakemake.params.tissue,
    tpm_threshold=snakemake.params.tpm_threshold,
)
