# SPDX-License-Identifier: GPL-3.0-or-later
"""
Optional MCP (Model Context Protocol) server exposing cfExpress as a single tool.

This module implements an HTTP/SSE MCP server that wraps cfExpress prediction
in a single tool named ``cfexpress_predict``.  It is an optional component
requiring the ``[mcp]`` extra::

    pip install cfexpress[mcp]

Tool: cfexpress_predict
-----------------------
:Input:
    ``bam_path`` (str)
        Local filesystem path or ``gs://`` GCS URL to a cfDNA BAM file.
    ``genome`` (str, default ``"hg38"``)
        Reference genome assembly — ``"hg38"`` or ``"hg19"``.
    ``tissue`` (str, default ``"Whole Blood"``)
        GTEx tissue name used to resolve expression labels (informational;
        the model itself is tissue-agnostic).

:Output:
    JSON list of per-gene prediction objects::

        [
          {
            "gene_id": "ENSG00000139618",
            "gene_name": "BRCA2",
            "chrom": "chr13",
            "tss_pos": 32315086,
            "label": "ACTIVE",
            "probability": 0.912
          },
          ...
        ]

Cloudflare Workers deployment
------------------------------
This server uses HTTP/SSE transport (not stdio) so it can be deployed behind
a Cloudflare Worker HTTPS proxy.  The Cloudflare Worker acts as an HTTPS
relay: browser/agent → Worker (Cloudflare edge) → this MCP server.

Deployment steps (see README.md#mcp-server for full instructions):

1.  Start this server on a machine with BAM access::

        cfexpress-mcp  # or: python -m cfexpress.mcp_server

2.  Deploy the included Cloudflare Worker (``deploy/cloudflare_worker.js``)
    pointing its ``UPSTREAM_URL`` binding at the server's address.

3.  Agents connect to the Worker's ``*.workers.dev`` HTTPS URL.

Environment variables
---------------------
CFEXPRESS_MODEL_DIR
    Path to the directory containing a trained cfExpress model (as written by
    ``cfexpress train``).  Defaults to ``~/.cfexpress/models/default``.
CFEXPRESS_CACHE_DIR
    Directory for coverage array cache.  Defaults to ``~/.cfexpress/cache``.
CFEXPRESS_HOST
    Host address for the uvicorn server.  Defaults to ``0.0.0.0``.
CFEXPRESS_PORT
    Port for the uvicorn server.  Defaults to ``8000``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional import guard
# ---------------------------------------------------------------------------

try:
    from fastapi import FastAPI
    from mcp.server.fastapi import MCPRouter

    HAS_MCP = True
except ImportError:
    HAS_MCP = False

# ---------------------------------------------------------------------------
# Constants / defaults
# ---------------------------------------------------------------------------

_DEFAULT_MODEL_DIR = Path.home() / ".cfexpress" / "models" / "default"
_DEFAULT_CACHE_DIR = Path.home() / ".cfexpress" / "cache"
_DEFAULT_HOST = "0.0.0.0"
_DEFAULT_PORT = 8000


def _get_model_dir() -> Path:
    """Return the model directory from env var or default."""
    env_val = os.environ.get("CFEXPRESS_MODEL_DIR")
    return Path(env_val) if env_val else _DEFAULT_MODEL_DIR


def _get_cache_dir() -> Path:
    """Return the cache directory from env var or default."""
    env_val = os.environ.get("CFEXPRESS_CACHE_DIR")
    return Path(env_val) if env_val else _DEFAULT_CACHE_DIR


# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _validate_bam_path(bam_path: str) -> None:
    """
    Validate the ``bam_path`` argument supplied to the MCP tool.

    Accepts:
    - Local filesystem paths (must exist and be a file).
    - ``gs://`` GCS URLs (format is validated; existence is not checked here
      because GCS auth is handled at extraction time).

    Parameters
    ----------
    bam_path :
        The path string from the tool invocation.

    Raises
    ------
    ValueError
        If the path is neither a valid local file nor a well-formed ``gs://`` URL.
    """
    if bam_path.startswith("gs://"):
        # Validate GCS URL format: gs://bucket-name/path/to/file.bam
        rest = bam_path[5:]  # strip gs://
        if "/" not in rest or not rest.split("/")[0]:
            raise ValueError(
                f"Malformed GCS URL {bam_path!r}. "
                "Expected format: gs://bucket-name/path/to/file.bam"
            )
        if not (bam_path.endswith(".bam") or bam_path.endswith(".cram")):
            raise ValueError(
                f"GCS URL {bam_path!r} does not end in .bam or .cram. "
                "cfExpress requires a BAM or CRAM file."
            )
        return  # GCS path — existence checked at extraction time

    # Local path
    local = Path(bam_path)
    if not local.exists():
        raise ValueError(f"BAM file not found on local filesystem: {local}")
    if not local.is_file():
        raise ValueError(f"BAM path is not a file: {local}")
    if local.suffix.lower() not in (".bam", ".cram"):
        raise ValueError(
            f"File {local.name!r} does not appear to be a BAM or CRAM file "
            f"(unexpected extension: {local.suffix!r})."
        )


def _validate_genome(genome: str) -> None:
    """
    Validate the genome assembly argument.

    Parameters
    ----------
    genome :
        Genome assembly string supplied by the caller.

    Raises
    ------
    ValueError
        If the genome is not one of ``"hg38"`` or ``"hg19"``.
    """
    supported = {"hg38", "hg19"}
    if genome not in supported:
        raise ValueError(
            f"Unsupported genome {genome!r}. Supported values: {sorted(supported)}"
        )


# ---------------------------------------------------------------------------
# Core prediction logic (called by the MCP tool handler)
# ---------------------------------------------------------------------------


def _run_prediction(
    bam_path: str,
    genome: str = "hg38",
    tissue: str = "Whole Blood",
) -> list[dict[str, Any]]:
    """
    Extract features from a BAM file and return per-gene predictions.

    This is the core logic called by the MCP tool handler.  It:

    1. Validates the BAM path and genome.
    2. Loads TSS annotations (cached locally after first download).
    3. Extracts fragmentomic features using :func:`cfexpress.features.extractor.extract_tss_features`.
    4. Loads the trained model from ``CFEXPRESS_MODEL_DIR``.
    5. Runs inference and returns a list of per-gene prediction dicts.

    Parameters
    ----------
    bam_path :
        Local path or ``gs://`` URL to the cfDNA BAM file.
    genome :
        Reference genome assembly (``"hg38"`` or ``"hg19"``).
    tissue :
        GTEx tissue name (informational; logged but not used for inference).

    Returns
    -------
    list[dict[str, Any]]
        List of dicts with keys: ``gene_id``, ``gene_name``, ``chrom``,
        ``tss_pos``, ``label``, ``probability``.

    Raises
    ------
    ValueError
        If validation of any input argument fails.
    FileNotFoundError
        If the model directory or BAM file does not exist.
    RuntimeError
        If feature extraction or inference fails.
    """
    import pandas as pd

    _validate_bam_path(bam_path)
    _validate_genome(genome)

    model_dir = _get_model_dir()
    cache_dir = _get_cache_dir()

    logger.info(
        "cfexpress_predict: bam=%s, genome=%s, tissue=%r, model_dir=%s",
        bam_path,
        genome,
        tissue,
        model_dir,
    )

    if not model_dir.exists():
        raise FileNotFoundError(
            f"Model directory not found: {model_dir}. "
            "Train a model first with 'cfexpress train', then set "
            "CFEXPRESS_MODEL_DIR to the output directory."
        )

    # ------------------------------------------------------------------
    # 1. Load TSS annotations
    # ------------------------------------------------------------------
    try:
        from cfexpress.annotations.gencode import load_tss

        tss_df = load_tss(genome=genome, cache_dir=cache_dir)
        logger.info("Loaded %d TSS records for %s", len(tss_df), genome)
    except Exception as exc:
        raise RuntimeError(f"Failed to load TSS annotations for {genome}: {exc}") from exc

    # ------------------------------------------------------------------
    # 2. Extract features
    # ------------------------------------------------------------------
    try:
        from cfexpress._types import ExtractionConfig
        from cfexpress.features.extractor import extract_tss_features

        config = ExtractionConfig(n_jobs=4, cache_dir=cache_dir)
        features_df = extract_tss_features(
            bam_path=bam_path,
            tss_df=tss_df,
            config=config,
            include_fem=True,
        )
        logger.info("Extracted features for %d genes", len(features_df))
    except Exception as exc:
        raise RuntimeError(f"Feature extraction failed: {exc}") from exc

    # ------------------------------------------------------------------
    # 3. Load model
    # ------------------------------------------------------------------
    try:
        from cfexpress.models.gbm import CFExpressGBM

        model = CFExpressGBM.load(model_dir)
        logger.info("Model loaded from %s (best_iter=%d)", model_dir, model.n_estimators_best_)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from {model_dir}: {exc}") from exc

    # ------------------------------------------------------------------
    # 4. Run inference
    # ------------------------------------------------------------------
    try:
        # Reset index so gene_id is a column, build feature matrix aligned to training columns
        if features_df.index.name == "gene_id":
            features_df = features_df.reset_index()

        meta_cols = {"gene_id", "gene_name", "chrom", "pos", "strand", "gene_type",
                     "expression_label", "extraction_failed"}
        feat_cols = model.feature_names_ if model.feature_names_ else [
            c for c in features_df.columns
            if c not in meta_cols and pd.to_numeric(features_df[c], errors="coerce").notna().any()
        ]

        # Fill any missing feature columns with 0
        for c in feat_cols:
            if c not in features_df.columns:
                features_df[c] = 0.0

        X_pred = features_df[feat_cols].fillna(0.0)
        probas = model.predict_proba(X_pred)
        labels = ["ACTIVE" if p >= 0.5 else "SILENT" for p in probas]
        logger.info("Inference complete: %d predictions", len(labels))
    except Exception as exc:
        raise RuntimeError(f"Model inference failed: {exc}") from exc

    # ------------------------------------------------------------------
    # 5. Build output list
    # ------------------------------------------------------------------
    output: list[dict[str, Any]] = []
    for i, row in enumerate(features_df.itertuples(index=False)):
        gene_id = str(getattr(row, "gene_id", ""))
        gene_name = str(getattr(row, "gene_name", ""))
        chrom = str(getattr(row, "chrom", ""))
        tss_raw = getattr(row, "pos", None)
        tss_pos = int(tss_raw) if tss_raw is not None and pd.notna(tss_raw) else None  # type: ignore[arg-type]
        entry: dict[str, Any] = {
            "gene_id": gene_id,
            "gene_name": gene_name,
            "chrom": chrom,
            "tss_pos": tss_pos,
            "label": labels[i],
            "probability": float(probas[i]),
        }
        output.append(entry)

    logger.info("cfexpress_predict: returning %d gene predictions", len(output))
    return output


# ---------------------------------------------------------------------------
# MCP app factory
# ---------------------------------------------------------------------------


def create_mcp_app() -> "FastAPI":
    """
    Create and return the FastAPI application with the MCP router attached.

    The app exposes a single MCP tool: ``cfexpress_predict``.

    Returns
    -------
    FastAPI
        Configured FastAPI application.  Can be served with any ASGI-compatible
        server (e.g. uvicorn, hypercorn).

    Raises
    ------
    ImportError
        If the ``[mcp]`` optional dependencies are not installed.

    Example
    -------
    ::

        app = create_mcp_app()
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000)
    """
    if not HAS_MCP:
        raise ImportError(
            "MCP server dependencies are not installed. "
            "Run: pip install 'cfexpress[mcp]'"
        )

    from mcp.server import Server
    from mcp.server.fastapi import MCPRouter
    from mcp.types import CallToolResult, TextContent, Tool
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    # ------------------------------------------------------------------
    # Create MCP server instance
    # ------------------------------------------------------------------
    mcp_server = Server(name="cfexpress", version="0.1.0")

    # ------------------------------------------------------------------
    # Register the cfexpress_predict tool
    # ------------------------------------------------------------------
    @mcp_server.list_tools()
    async def list_tools() -> list[Tool]:
        """Return the list of tools this MCP server exposes."""
        return [
            Tool(
                name="cfexpress_predict",
                description=(
                    "Predict per-gene expression status (ACTIVE or SILENT) from a "
                    "cfDNA whole-genome sequencing BAM file using fragmentomic features. "
                    "Returns a JSON list of per-gene predictions with probability scores."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "bam_path": {
                            "type": "string",
                            "description": (
                                "Path to the cfDNA BAM or CRAM file. "
                                "Can be a local filesystem path (e.g. /data/sample.bam) "
                                "or a Google Cloud Storage URL (e.g. gs://bucket/sample.bam). "
                                "The file must be indexed (*.bai / *.crai)."
                            ),
                        },
                        "genome": {
                            "type": "string",
                            "enum": ["hg38", "hg19"],
                            "default": "hg38",
                            "description": "Reference genome assembly.",
                        },
                        "tissue": {
                            "type": "string",
                            "default": "Whole Blood",
                            "description": (
                                "GTEx tissue name (informational; used for logging and "
                                "metadata. The model itself is tissue-agnostic)."
                            ),
                        },
                    },
                    "required": ["bam_path"],
                },
            )
        ]

    @mcp_server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        """Dispatch incoming tool calls to the appropriate handler."""
        if name != "cfexpress_predict":
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": f"Unknown tool: {name!r}"}),
                )
            ]

        bam_path: str = arguments.get("bam_path", "")
        genome: str = arguments.get("genome", "hg38")
        tissue: str = arguments.get("tissue", "Whole Blood")

        if not bam_path:
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": "bam_path is required"}),
                )
            ]

        try:
            predictions = _run_prediction(
                bam_path=bam_path,
                genome=genome,
                tissue=tissue,
            )
            result_text = json.dumps(predictions, indent=2)
            return [TextContent(type="text", text=result_text)]
        except (ValueError, FileNotFoundError) as exc:
            # Input / configuration error — return as MCP error payload
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": str(exc), "error_type": type(exc).__name__}),
                )
            ]
        except RuntimeError as exc:
            logger.exception("cfexpress_predict runtime error")
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": str(exc), "error_type": "RuntimeError"}),
                )
            ]
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected error in cfexpress_predict")
            return [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {"error": f"Unexpected error: {exc}", "error_type": type(exc).__name__}
                    ),
                )
            ]

    # ------------------------------------------------------------------
    # Build FastAPI app and mount the MCP router
    # ------------------------------------------------------------------
    app = FastAPI(
        title="cfExpress MCP Server",
        description=(
            "MCP (Model Context Protocol) server exposing cfExpress gene-expression "
            "inference from cfDNA fragmentomics as a single HTTP/SSE tool."
        ),
        version="0.1.0",
    )

    # Health check endpoint (useful for Cloudflare Worker health probes)
    @app.get("/health")
    async def health() -> JSONResponse:
        """Return server health status."""
        from cfexpress import __version__

        return JSONResponse(
            {
                "status": "ok",
                "cfexpress_version": __version__,
                "model_dir": str(_get_model_dir()),
                "model_dir_exists": _get_model_dir().exists(),
            }
        )

    # Mount the MCP router at /mcp (SSE transport)
    mcp_router = MCPRouter(mcp_server, path="/mcp")
    app.include_router(mcp_router)

    logger.info(
        "cfExpress MCP server created. Tool: cfexpress_predict. "
        "Model dir: %s",
        _get_model_dir(),
    )
    return app


# ---------------------------------------------------------------------------
# Server runner
# ---------------------------------------------------------------------------


def run_mcp_server(host: str = _DEFAULT_HOST, port: int = _DEFAULT_PORT) -> None:
    """
    Start the cfExpress MCP server using uvicorn.

    The server listens on ``host:port`` and exposes the MCP SSE endpoint at
    ``/mcp`` and a health check at ``/health``.

    Parameters
    ----------
    host :
        Bind address.  Defaults to ``CFEXPRESS_HOST`` env var or ``"0.0.0.0"``.
    port :
        TCP port.  Defaults to ``CFEXPRESS_PORT`` env var or ``8000``.

    Raises
    ------
    ImportError
        If ``cfexpress[mcp]`` dependencies are not installed.

    Notes
    -----
    Override host/port via environment variables::

        CFEXPRESS_HOST=127.0.0.1 CFEXPRESS_PORT=9000 cfexpress-mcp
    """
    if not HAS_MCP:
        raise ImportError(
            "MCP server dependencies are not installed. "
            "Run: pip install 'cfexpress[mcp]'"
        )

    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "uvicorn is required to run the MCP server. "
            "Run: pip install 'cfexpress[mcp]'"
        ) from exc

    # Allow env var overrides
    _host = os.environ.get("CFEXPRESS_HOST", host)
    _port = int(os.environ.get("CFEXPRESS_PORT", str(port)))

    app = create_mcp_app()

    logger.info("Starting cfExpress MCP server on %s:%d", _host, _port)
    uvicorn.run(app, host=_host, port=_port, log_level="info")


# ---------------------------------------------------------------------------
# CLI entry point (cfexpress-mcp console script)
# ---------------------------------------------------------------------------


def _mcp_entrypoint() -> None:
    """
    Console-script entry point for ``cfexpress-mcp``.

    Reads host/port from environment variables
    ``CFEXPRESS_HOST`` and ``CFEXPRESS_PORT``, then starts the server.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="cfexpress-mcp",
        description="Start the cfExpress MCP server.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("CFEXPRESS_HOST", _DEFAULT_HOST),
        help="Bind address (default: 0.0.0.0 or $CFEXPRESS_HOST).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("CFEXPRESS_PORT", str(_DEFAULT_PORT))),
        help="TCP port (default: 8000 or $CFEXPRESS_PORT).",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error"],
        help="Logging verbosity.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    run_mcp_server(host=args.host, port=args.port)


if __name__ == "__main__":
    _mcp_entrypoint()
