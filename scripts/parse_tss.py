"""Snakemake script: parse TSS positions from GENCODE GTF."""
from cfexpress.annotations import parse_tss

parse_tss(
    gtf_path=snakemake.input[0],
    output_path=snakemake.output[0],
    genome=snakemake.params.genome,
    gene_types=snakemake.params.gene_types,
)
