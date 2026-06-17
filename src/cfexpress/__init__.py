# SPDX-License-Identifier: GPL-3.0-or-later
"""
cfExpress — Infer gene-expression status from cell-free DNA (cfDNA) whole-genome
sequencing using fragmentomic features.

Background
----------
Cell-free DNA (cfDNA) circulating in blood plasma is shed predominantly from
apoptotic cells. The chromatin architecture of the cell-of-origin is imprinted
on cfDNA as predictable fragment-length patterns and nucleosome-positioning
signals at regulatory elements such as transcription-start sites (TSS).

Actively transcribed genes have open, nucleosome-depleted regions around their
TSS, producing a characteristic short-fragment enrichment and elevated
Windowed Protection Score (WPS) periodicity signal. Silent genes retain
positioned nucleosomes, yielding longer fragments and a dampened WPS.

cfExpress extracts these fragmentomic features genome-wide, trains lightweight
classifiers, and infers tissue-of-origin gene expression from a single
low-pass cfDNA WGS BAM file.

Key references
--------------
- Snyder et al. (2016) Cell 164:57-68
  "Cell-free DNA Comprises an In Vivo Nucleosome Footprint that Informs Its
  Tissues-Of-Origin"
- Ulz et al. (2016) Nat Genet 48:1273-1278
  "Inferring expressed genes by whole-genome sequencing of plasma DNA"
- Cristiano et al. (2019) Nature 570:385-389
  "Genome-wide cell-free DNA fragmentation in patients with cancer"

Public API
----------
>>> from cfexpress import __version__, ExtractionConfig, TSSRecord
"""

from __future__ import annotations

__version__: str = "0.1.0"
__author__: str = "cfExpress Contributors"
__license__: str = "GPL-3.0-or-later"

# Re-export key public types so callers can do `from cfexpress import TSSRecord`
from cfexpress._types import (
    ExtractionConfig,
    FeatureDict,
    GenomeInterval,
    TSSRecord,
)

__all__: list[str] = [
    "__version__",
    "__author__",
    "__license__",
    # Types
    "TSSRecord",
    "ExtractionConfig",
    "FeatureDict",
    "GenomeInterval",
]
