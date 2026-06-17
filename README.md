# cfExpress 🧬

**Infer gene-expression status from cell-free DNA whole-genome sequencing**

[![CI](https://github.com/your-org/cfexpress/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/cfexpress/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![codecov](https://codecov.io/gh/your-org/cfexpress/branch/main/graph/badge.svg)](https://codecov.io/gh/your-org/cfexpress)

---

## The Biology

### Cell-Free DNA and Liquid Biopsy

When cells in the body die, they release small fragments of their DNA into the bloodstream. This circulating cell-free DNA (cfDNA) can be collected from a simple blood draw and sequenced by whole-genome sequencing (WGS). Because tumor cells, immune cells, and organ-specific cells all contribute to the cfDNA pool, a single plasma sample contains a molecular snapshot of what is happening across many tissues simultaneously. This concept — extracting diagnostic information from blood without a tissue biopsy — is called **liquid biopsy**. It is revolutionizing early cancer detection, treatment monitoring, and the study of inflammatory and autoimmune diseases.

### Nucleosomes, NDRs, and Active Promoters

In human cells, genomic DNA is not free-floating. It is wrapped around octamers of histone proteins to form **nucleosomes**, the fundamental unit of chromatin. Nucleosomes act as physical barriers: wherever a nucleosome sits, the underlying DNA sequence is protected from most DNA-binding proteins. Conversely, at the promoters of actively transcribed genes, the transcription machinery physically displaces nucleosomes, creating an open, nucleosome-depleted stretch of 150–300 base pairs called the **Nucleosome-Depleted Region (NDR)** or Nucleosome-Free Region (NFR). Active promoters therefore have a characteristic chromatin architecture: an NDR flanked by a strongly positioned nucleosome on each side (the −1 and +1 nucleosomes relative to the transcription start site, TSS).

### cfDNA Fragment Patterns Encode Chromatin State

Here is the key insight that makes cfExpress possible. When cells die and release DNA into the bloodstream, plasma nucleases preferentially digest the linker DNA that connects adjacent nucleosomes — but they cannot efficiently digest DNA that is wrapped inside a nucleosome. As a result, cfDNA fragments are not randomly sized: the majority are ~167 bp (one nucleosome plus one linker) or ~134 bp (sub-nucleosomal). More importantly, at sites that were **transcriptionally active** in the cell of origin, the open NDR means there was no nucleosome to protect the DNA — so that region is poorly covered, or the fragments spanning it are unusually short. Conversely, the flanking positioned nucleosomes generate a periodic, high-coverage footprint. By computing the **Windowed Protection Score (WPS)** — essentially the excess of fragment midpoints inside vs. outside a sliding window — and related features such as coverage depth, short-to-long fragment ratios, and fragment-length entropy, one can reconstruct the nucleosome positioning landscape at any genomic locus directly from a cfDNA sequencing file. This approach was pioneered by Snyder et al. (Cell, 2016).

### Clinical Relevance

In a typical cancer patient, tumor-derived cfDNA may constitute only 1–30% of total plasma cfDNA; the rest comes from white blood cells, liver, lung, and many other tissues. cfExpress uses the aggregate fragmentomic signal across thousands of gene promoters to infer which cell types are most actively represented in the cfDNA mixture, and which genes were expressed in those cells. This transforms a cfDNA WGS run (already performed for somatic mutation or copy-number analysis) into a transcriptome surrogate — with no need for RNA extraction or additional sequencing. Potential clinical applications include early detection of organ-specific stress or malignancy, monitoring of treatment response, and classification of cancer tissue-of-origin.

---

## Architecture

```
cfDNA BAM
    │
    ├─► WPS (L-WPS + std) ──────┐
    │   [Snyder 2016]           │
    ├─► NDR score               │
    │   [coverage depletion]    ├─► Feature Matrix ─► LightGBM ──► ACTIVE/SILENT
    ├─► Fragment-length stats   │   (per-gene)       + SHAP       (per gene)
    │   [mono/short fractions]  │
    └─► FEM k-mers (optional) ──┘
        [nuclease preferences]

                                         └─► 1D-CNN (optional, --model cnn)
```

Each row in the feature matrix corresponds to one gene (anchored at its TSS). The LightGBM classifier is trained on GTEx-derived binary labels (expressed / not expressed in a given tissue) and outputs per-gene probabilities at inference time. SHAP values provide interpretable feature attributions.

---

## Installation

```bash
git clone https://github.com/your-org/cfexpress
cd cfexpress
pip install -e .                    # core (LightGBM + fragmentomics)
pip install -e ".[deep]"            # + PyTorch CNN model
pip install -e ".[mcp]"             # + MCP server
pip install -e ".[dev]"             # + dev tools (pytest, ruff, snakemake)
```

**Requirements:** Python ≥ 3.10, samtools ≥ 1.15 (must be on `PATH`).

---

## Quickstart

```bash
# 1. Extract fragmentomic features from a cfDNA BAM
cfexpress extract patient.bam \
    --genome hg38 \
    --tissue blood \
    --output features.parquet

# 2. Train a LightGBM model with cross-validation and SHAP explanations
cfexpress train features.parquet \
    --tissue "Whole Blood" \
    --output-dir model/ \
    --cv --shap

# 3. Predict expression status on a new sample
cfexpress predict new_sample.bam \
    --model-dir model/ \
    --output predictions.tsv

# 4. Evaluate predictions against a ground-truth label set
cfexpress evaluate predictions.tsv \
    --labels ground_truth.parquet \
    --output-dir eval/
```

---

## Snakemake Pipeline

The full end-to-end pipeline (download annotations → extract features → train → evaluate) is managed by Snakemake.

```bash
# Dry run to see the execution plan
snakemake -n --cores 8 --configfile config/workflow_config.yaml

# Full run
snakemake --cores 8 --configfile config/workflow_config.yaml
```

Edit `config/workflow_config.yaml` to add your BAM files:

```yaml
genome: hg38
tissue: "Whole Blood"

samples:
  patient_001:
    bam: data/bams/patient_001.bam
  patient_002:
    bam: data/bams/patient_002.bam
```

Pipeline DAG:

```
download_gencode
      │
   parse_tss ──────────────────┐
                               │
   download_gtex           extract_features
         │                     │
   generate_labels ────────────┘
         │
    train_model
         │
       predict
         │
      evaluate
```

---

## Feature Descriptions

| Feature | Description | Reference |
|---|---|---|
| `wps` | Windowed Protection Score: fraction of fragment midpoints inside a ±60 bp window minus those just outside. High WPS = protected (nucleosome present). | Snyder et al., Cell 2016 |
| `lwps` | Long-fragment WPS (fragments 120–180 bp). Enriches for mono-nucleosomal signal and reduces sub-nucleosomal noise. | Snyder et al., Cell 2016 |
| `wps_std` | Standard deviation of WPS signal across the TSS ±500 bp window. Captures nucleosome periodicity strength. | Derived |
| `ndr_score` | Mean coverage depletion in the NDR window (TSS ±75 bp) normalized to flanking coverage. Lower scores indicate a more open promoter. | Derived |
| `mono_fraction` | Fraction of fragments that fall in the mono-nucleosomal size range (120–180 bp). | Cristiano et al., Nature 2019 |
| `short_long_ratio` | Ratio of short (<150 bp) to long (≥150 bp) fragments at the TSS window. Higher in open/active regions. | Cristiano et al., Nature 2019 |
| `fragment_entropy` | Shannon entropy of the fragment-length distribution at the TSS window. Active regions tend toward higher entropy. | Derived |
| `fem_kmer_{k}` | Fragment-End Motif (FEM) k-mer frequencies (k=4 by default) at fragment ends overlapping the TSS. Encodes nuclease sequence preferences that reflect local chromatin context. | Zhou et al., Nat Commun 2022 |

---

## Integration

### FinaleToolkit Adapter

cfExpress can consume WPS/coverage tracks produced by [FinaleToolkit](https://github.com/epifluidlab/FinaleToolkit) instead of computing features from scratch:

```python
from cfexpress.integration.finaletoolkit import load_finaletoolkit_features

features = load_finaletoolkit_features(
    wps_bigwig="finaletoolkit_wps.bw",
    coverage_bigwig="finaletoolkit_coverage.bw",
    tss_parquet="data/annotations/tss_hg38.parquet",
)
```

### Griffin Benchmarking

To compare cfExpress results against [Griffin](https://github.com/GriffinLab/griffin) GC-corrected site-level coverage scores:

```python
from cfexpress.integration.griffin import griffin_to_features

features = griffin_to_features(
    griffin_tsv="griffin_output.tsv",
    tss_parquet="data/annotations/tss_hg38.parquet",
)
```

### MCP Server

cfExpress ships with an [MCP (Model Context Protocol)](https://modelcontextprotocol.io) server that exposes the `predict` command as an agentic tool. This lets AI assistants (Claude, GPT-4, etc.) call cfExpress predictions programmatically.

```bash
pip install cfexpress[mcp]
python -m cfexpress.mcp_server --port 8000
```

The server exposes a `cfexpress_predict` tool that accepts a BAM path and model directory and returns a JSON prediction payload.

---

## MCP Server on Cloudflare Workers

To make the cfExpress MCP server accessible over HTTPS from an AI agent:

1. **Start the MCP server** on a machine with BAM access:
   ```bash
   pip install cfexpress[mcp]
   python -m cfexpress.mcp_server --host 0.0.0.0 --port 8000
   ```

2. **Deploy a Cloudflare Worker** that acts as an authenticated HTTPS proxy to your server. The Worker receives MCP JSON-RPC requests, validates an API key, and forwards them to your server's internal address.

3. **Point your AI agent** at the Worker's `*.workers.dev` URL as the MCP endpoint. The agent can now call `cfexpress_predict` as a tool in its reasoning loop, enabling automated liquid-biopsy analysis pipelines within agentic workflows.

> Note: Ensure your Cloudflare Worker and origin server share a secret for request authentication. Do not expose raw BAM data over the MCP interface — only pass file paths resolvable on the server.

---

## Cookbook

Example notebooks are in [`notebooks/`](notebooks/):

| Notebook | Description |
|---|---|
| `01_feature_extraction.ipynb` | Extract and inspect WPS features from a cfDNA BAM |
| `02_label_generation.ipynb` | Build binary expression labels from GTEx TPM data |
| `03_model_training.ipynb` | Train, cross-validate, and interpret a LightGBM model |
| `04_cohort_analysis.ipynb` | Run cfExpress across a multi-sample cohort |
| `05_cnn_model.ipynb` | Train and evaluate the optional 1D-CNN model |

---

## Citation

If you use cfExpress in your research, please cite:

- **Snyder MW**, Kircher M, Hill AJ, Daza RM, Shendure J. (2016). Cell-free DNA comprises an in vivo nucleosome footprint that informs its tissues-of-origin. *Cell*, 164(1–2), 57–68. https://doi.org/10.1016/j.cell.2015.11.050

- **Cristiano S**, Leal A, Phallen J, et al. (2019). Genome-wide cell-free DNA fragmentation in patients with cancer. *Nature*, 570, 385–389. https://doi.org/10.1038/s41586-019-1272-6

- **FinaleToolkit**: Zheng H et al. FinaleToolkit: a high-performance toolkit for cfDNA fragmentomics. *Bioinformatics* (2024). https://github.com/epifluidlab/FinaleToolkit

- **Griffin**: Doebley A-L et al. A framework for clinical cancer subtyping from nucleosome profiling of cell-free DNA. *Nature Communications* (2022). https://doi.org/10.1038/s41467-022-35076-6

---

## License

cfExpress is released under the [GNU General Public License v3.0](LICENSE).

© 2024 Amit Shenoy. All rights reserved.
