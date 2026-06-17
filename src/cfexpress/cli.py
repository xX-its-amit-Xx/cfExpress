# SPDX-License-Identifier: GPL-3.0-or-later
"""
Command-line interface for cfExpress.

Four subcommands are provided:

  extract   — extract fragmentomic features from a cfDNA BAM file
  train     — train a cfExpress classifier on extracted features
  predict   — predict ACTIVE/SILENT labels for genes in a BAM or feature file
  evaluate  — evaluate predictions against ground-truth expression labels

Entry point configured in pyproject.toml::

    [project.scripts]
    cfexpress = "cfexpress.cli:main"

Example workflow::

    cfexpress extract sample.bam -o features.parquet --genome hg38 --tissue "Whole Blood"
    cfexpress train features.parquet -o model/ --tissue "Whole Blood" --cv --shap
    cfexpress predict sample.bam -m model/ -o predictions.tsv
    cfexpress evaluate predictions.tsv --labels labels.parquet -o eval/
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import click

from cfexpress import __version__

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _configure_logging(verbose: bool) -> None:
    """Configure root-level logging based on verbosity flag."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _mkdir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist. Return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _fail(msg: str, exit_code: int = 1) -> None:
    """Print an error message and exit."""
    click.echo(f"Error: {msg}", err=True)
    sys.exit(exit_code)


# ---------------------------------------------------------------------------
# Root group
# ---------------------------------------------------------------------------


@click.group()
@click.version_option(version=__version__, prog_name="cfexpress")
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    default=False,
    help="Enable DEBUG-level logging.",
)
@click.pass_context
def main(ctx: click.Context, verbose: bool) -> None:
    """
    cfExpress — infer gene-expression status from cfDNA WGS fragmentomics.

    Use one of the subcommands below. Pass --help after any subcommand for
    detailed usage information.
    """
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    _configure_logging(verbose)


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------


@main.command("extract")
@click.argument("bam_path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--tss",
    "tss_path",
    type=click.Path(),
    default=None,
    help="Pre-computed TSS Parquet file. Downloads GENCODE if omitted.",
)
@click.option(
    "--genome",
    default="hg38",
    show_default=True,
    type=click.Choice(["hg38", "hg19"]),
    help="Reference genome assembly.",
)
@click.option(
    "--tissue",
    default=None,
    help="GTEx tissue name (needed to attach expression labels to output).",
)
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(),
    help="Output feature Parquet file path.",
)
@click.option(
    "--window-size",
    default=1000,
    show_default=True,
    type=int,
    help="Half-width (bp) of the genomic window around each TSS.",
)
@click.option(
    "--no-fem",
    is_flag=True,
    default=False,
    help="Skip Fragment-End Motif (FEM) features (faster extraction).",
)
@click.option(
    "--jobs",
    "-j",
    default=4,
    show_default=True,
    type=int,
    help="Number of parallel worker processes.",
)
@click.option(
    "--cache-dir",
    type=click.Path(),
    default=None,
    help="Directory for coverage array cache. Defaults to ~/.cfexpress/cache.",
)
@click.option(
    "--chrom",
    multiple=True,
    help="Restrict extraction to these chromosomes (can repeat: --chrom chr1 --chrom chr2).",
)
@click.pass_context
def extract_cmd(
    ctx: click.Context,
    bam_path: str,
    tss_path: Optional[str],
    genome: str,
    tissue: Optional[str],
    output: str,
    window_size: int,
    no_fem: bool,
    jobs: int,
    cache_dir: Optional[str],
    chrom: tuple[str, ...],
) -> None:
    """
    Extract fragmentomic features from a cfDNA BAM file.

    Downloads GENCODE TSS annotations if --tss is not provided.
    Outputs a Parquet file with one row per gene containing WPS, NDR,
    fragment-length, and (optionally) FEM features.

    \b
    Example:
        cfexpress extract sample.bam -o features.parquet --genome hg38 --tissue "Whole Blood"
        cfexpress extract sample.bam -o features.parquet --tss tss.parquet --chrom chr1
    """
    import pandas as pd

    from cfexpress._types import ExtractionConfig
    from cfexpress.annotations.gencode import load_tss
    from cfexpress.features.extractor import extract_tss_features

    verbose: bool = ctx.obj.get("verbose", False)

    # ------------------------------------------------------------------
    # Validate BAM
    # ------------------------------------------------------------------
    try:
        from cfexpress.utils.bam import validate_bam

        validate_bam(bam_path)
    except FileNotFoundError as exc:
        _fail(str(exc))

    # ------------------------------------------------------------------
    # Load TSS annotations
    # ------------------------------------------------------------------
    click.echo(f"Loading TSS annotations for {genome}...")
    try:
        if tss_path is not None:
            tss_df = pd.read_parquet(tss_path)
            click.echo(f"  Loaded {len(tss_df):,} TSS records from {tss_path}")
        else:
            _cache = Path(cache_dir) if cache_dir else None
            tss_df = load_tss(genome=genome, cache_dir=_cache)
            click.echo(f"  Loaded {len(tss_df):,} TSS records from GENCODE ({genome})")
    except Exception as exc:  # noqa: BLE001
        _fail(f"Failed to load TSS annotations: {exc}")

    # Chromosome filter
    if chrom:
        before = len(tss_df)
        tss_df = tss_df[tss_df["chrom"].isin(chrom)].reset_index(drop=True)
        click.echo(f"  Filtered to {len(tss_df):,} TSS records on chroms: {', '.join(chrom)} (was {before:,})")

    if tss_df.empty:
        _fail("No TSS records remain after filtering — check --chrom / --tss arguments.")

    # ------------------------------------------------------------------
    # Build ExtractionConfig
    # ------------------------------------------------------------------
    _cache_path: Optional[Path] = Path(cache_dir) if cache_dir else None
    config = ExtractionConfig(
        window_size=window_size,
        n_jobs=jobs,
        cache_dir=_cache_path,
    )

    # ------------------------------------------------------------------
    # Extract features
    # ------------------------------------------------------------------
    click.echo(f"Extracting features from {bam_path}...")
    click.echo(f"  window_size={window_size} bp, jobs={jobs}, fem={'off' if no_fem else 'on'}")

    try:
        features_df = extract_tss_features(
            bam_path=bam_path,
            tss_df=tss_df,
            config=config,
            include_fem=not no_fem,
            n_jobs=jobs,
        )
    except Exception as exc:  # noqa: BLE001
        _fail(f"Feature extraction failed: {exc}")

    click.echo(f"  Extracted features for {len(features_df):,} genes, {features_df.shape[1]} columns")

    # ------------------------------------------------------------------
    # Optionally attach expression labels
    # ------------------------------------------------------------------
    if tissue is not None:
        click.echo(f"Attaching GTEx expression labels for tissue: {tissue!r}...")
        try:
            from cfexpress.annotations.expression import get_expression_labels

            labeled = get_expression_labels(
                tss_df=features_df,
                tissue=tissue,
            )
            features_df = labeled
            click.echo(f"  Labels attached. Active genes: {(features_df.get('expression_label', pd.Series()) == 'ACTIVE').sum():,}")
        except Exception as exc:  # noqa: BLE001
            click.echo(
                f"Warning: Could not attach expression labels: {exc}",
                err=True,
            )

    # ------------------------------------------------------------------
    # Write output
    # ------------------------------------------------------------------
    out_path = Path(output)
    _mkdir(out_path.parent)
    try:
        features_df.to_parquet(str(out_path), index=False)
    except Exception as exc:  # noqa: BLE001
        _fail(f"Failed to write output Parquet: {exc}")

    click.echo(f"Features saved to {out_path}")


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------


@main.command("train")
@click.argument("features_parquet", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--labels",
    "labels_path",
    type=click.Path(),
    default=None,
    help="Parquet with gene_id and expression_label columns. Auto-downloads GTEx if omitted.",
)
@click.option(
    "--tissue",
    default="Whole Blood",
    show_default=True,
    help="GTEx tissue name used for auto-label generation when --labels is omitted.",
)
@click.option(
    "--output-dir",
    "-o",
    required=True,
    type=click.Path(),
    help="Directory to write model artefacts (model.pkl, metadata.json, shap/).",
)
@click.option(
    "--model",
    "model_type",
    default="gbm",
    show_default=True,
    type=click.Choice(["gbm", "cnn"]),
    help="Model architecture to train.",
)
@click.option(
    "--cv",
    is_flag=True,
    default=False,
    help="Run leave-one-chromosome-out cross-validation.",
)
@click.option(
    "--shap",
    "run_shap",
    is_flag=True,
    default=True,
    help="Compute SHAP feature importances after training.",
)
@click.option(
    "--tpm-threshold",
    default=1.0,
    show_default=True,
    type=float,
    help="TPM threshold for binarising expression into ACTIVE / SILENT.",
)
@click.pass_context
def train_cmd(
    ctx: click.Context,
    features_parquet: str,
    labels_path: Optional[str],
    tissue: str,
    output_dir: str,
    model_type: str,
    cv: bool,
    run_shap: bool,
    tpm_threshold: float,
) -> None:
    """
    Train a cfExpress model on extracted features.

    The model is saved to OUTPUT_DIR alongside training metadata and
    (optionally) SHAP feature-importance plots.

    \b
    Example:
        cfexpress train features.parquet -o model/ --tissue "Whole Blood" --cv --shap
        cfexpress train features.parquet -o model/ --labels labels.parquet --model gbm
    """
    import pandas as pd

    out_path = _mkdir(output_dir)

    # ------------------------------------------------------------------
    # Load features
    # ------------------------------------------------------------------
    click.echo(f"Loading features from {features_parquet}...")
    try:
        features_df = pd.read_parquet(features_parquet)
    except Exception as exc:  # noqa: BLE001
        _fail(f"Failed to load features Parquet: {exc}")

    click.echo(f"  {len(features_df):,} genes × {features_df.shape[1]} columns")

    # ------------------------------------------------------------------
    # Load / generate labels
    # ------------------------------------------------------------------
    if labels_path is not None:
        click.echo(f"Loading labels from {labels_path}...")
        try:
            labels_df = pd.read_parquet(labels_path)
        except Exception as exc:  # noqa: BLE001
            _fail(f"Failed to load labels Parquet: {exc}")
    else:
        click.echo(f"Auto-generating GTEx labels for tissue: {tissue!r} (TPM >= {tpm_threshold})...")
        try:
            from cfexpress.annotations.expression import get_expression_labels

            labels_df = get_expression_labels(
                tss_df=features_df,
                tissue=tissue,
                tpm_threshold=tpm_threshold,
            )
        except Exception as exc:  # noqa: BLE001
            _fail(f"Failed to generate expression labels: {exc}")

    # Merge labels onto features
    if "expression_label" not in features_df.columns:
        if "gene_id" in features_df.columns and "gene_id" in labels_df.columns:
            label_cols = ["gene_id", "expression_label"]
            merge_cols = [c for c in label_cols if c in labels_df.columns]
            features_df = features_df.merge(
                labels_df[merge_cols],
                on="gene_id",
                how="inner",
            )
        else:
            _fail(
                "Cannot merge labels: features Parquet is missing 'gene_id' column "
                "or labels file is missing 'gene_id' / 'expression_label' columns."
            )

    if "expression_label" not in features_df.columns:
        _fail("No 'expression_label' column found after merging. Cannot train.")

    n_active = (features_df["expression_label"] == "ACTIVE").sum()
    n_silent = (features_df["expression_label"] == "SILENT").sum()
    click.echo(f"  Labels: ACTIVE={n_active:,}, SILENT={n_silent:,}")

    if n_active == 0 or n_silent == 0:
        _fail("Training requires both ACTIVE and SILENT genes. Check labels.")

    # ------------------------------------------------------------------
    # Build feature matrix X and label vector y
    # ------------------------------------------------------------------
    # Identify numeric feature columns (exclude metadata columns)
    meta_cols = {"gene_id", "gene_name", "chrom", "pos", "strand", "gene_type",
                 "expression_label", "extraction_failed"}
    feature_cols = [c for c in features_df.columns if c not in meta_cols
                    and pd.api.types.is_numeric_dtype(features_df[c])]

    if not feature_cols:
        _fail("No numeric feature columns found in the features Parquet.")

    # Drop genes where extraction failed
    if "extraction_failed" in features_df.columns:
        before_drop = len(features_df)
        features_df = features_df[features_df["extraction_failed"] != 1.0].copy()
        dropped = before_drop - len(features_df)
        if dropped > 0:
            click.echo(f"  Dropped {dropped:,} genes with extraction_failed=1")

    # Set gene_id as index if it exists as a column
    if "gene_id" in features_df.columns:
        features_df = features_df.set_index("gene_id")

    X = features_df[feature_cols].fillna(0.0)
    y_raw = features_df["expression_label"]
    y = y_raw.map({"ACTIVE": 1, "SILENT": 0})
    if y.isna().any():
        n_invalid = y.isna().sum()
        click.echo(f"  Warning: {n_invalid:,} genes have unknown labels (not ACTIVE/SILENT) — dropped.")
        valid_mask = y.notna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask].astype(int)

    chrom_map: Optional["pd.Series"] = None
    if "chrom" in features_df.columns:
        chrom_map = features_df.loc[X.index, "chrom"]

    # ------------------------------------------------------------------
    # Train model
    # ------------------------------------------------------------------
    click.echo(f"Training {model_type.upper()} model on {len(X):,} genes × {len(feature_cols)} features...")
    metrics: dict = {}

    if model_type == "gbm":
        try:
            from cfexpress.models.gbm import CFExpressGBM
            from cfexpress.models.evaluate import compute_metrics

            model = CFExpressGBM()
            model.fit(X, y, chrom_map=chrom_map)

            # Compute in-sample metrics as a sanity check
            y_score = model.predict_proba(X)
            metrics = compute_metrics(y.values, y_score)
            click.echo(f"  In-sample AUROC: {metrics.get('auroc', float('nan')):.4f}")

            # Optional cross-validation
            if cv:
                click.echo("Running leave-one-chromosome-out cross-validation...")
                if chrom_map is None:
                    click.echo("  Warning: --cv requires a 'chrom' column in features; skipping CV.", err=True)
                else:
                    cv_results = model.chromosome_cv(X, y, chrom_map)
                    import numpy as np
                    metrics["cv_auroc_mean"] = float(np.mean(cv_results["auroc"]))
                    metrics["cv_auroc_std"] = float(np.std(cv_results["auroc"]))
                    metrics["cv_auprc_mean"] = float(np.mean(cv_results["auprc"]))
                    click.echo(
                        f"  CV AUROC (mean ± std): "
                        f"{metrics['cv_auroc_mean']:.4f} ± {metrics['cv_auroc_std']:.4f}"
                    )

            # Optional SHAP
            if run_shap:
                click.echo("Computing SHAP feature importances...")
                try:
                    shap_dir = out_path / "shap"
                    model.compute_shap(X, output_dir=shap_dir)
                    click.echo(f"  SHAP plots saved to {shap_dir}")
                except Exception as shap_exc:  # noqa: BLE001
                    click.echo(f"  Warning: SHAP computation failed: {shap_exc}", err=True)

            # Save model
            model.save(out_path)

        except Exception as exc:  # noqa: BLE001
            _fail(f"GBM training failed: {exc}")

    elif model_type == "cnn":
        try:
            from cfexpress.models.cnn import CFExpressCNN, HAS_TORCH

            if not HAS_TORCH:
                _fail("CNN model requires PyTorch. Install with: pip install cfexpress[deep]")

            click.echo("  Note: CNN model trains on scalar features (not raw profiles) for CLI use.")
            cnn_model = CFExpressCNN(in_channels=len(feature_cols), window_size=1)
            # CFExpressCNN expects profile tensors; expose basic fallback
            _fail(
                "CNN training via CLI requires pre-extracted TSS profiles. "
                "Use cfexpress.models.CFExpressCNN directly for programmatic CNN training."
            )

        except ImportError:
            _fail("CNN model requires the [deep] extra: pip install cfexpress[deep]")
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            _fail(f"CNN training failed: {exc}")
    else:
        _fail(f"Unknown model type: {model_type!r}")

    # ------------------------------------------------------------------
    # Save metrics
    # ------------------------------------------------------------------
    metrics_path = out_path / "metrics.json"
    try:
        with open(metrics_path, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        click.echo(f"Training metrics saved to {metrics_path}")
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Warning: could not write metrics.json: {exc}", err=True)

    click.echo(f"Model artefacts written to {out_path}")
    if "auroc" in metrics:
        click.echo(f"  AUROC: {metrics['auroc']:.4f}")
    if "cv_auroc_mean" in metrics:
        click.echo(f"  CV AUROC (mean ± std): {metrics['cv_auroc_mean']:.4f} ± {metrics['cv_auroc_std']:.4f}")


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------


@main.command("predict")
@click.argument("bam_or_features", type=click.Path(exists=True))
@click.option(
    "--model-dir",
    "-m",
    required=True,
    type=click.Path(exists=True),
    help="Directory containing a trained cfExpress model (from cfexpress train).",
)
@click.option(
    "--output",
    "-o",
    required=True,
    type=click.Path(),
    help="Output predictions file.",
)
@click.option(
    "--format",
    "out_format",
    default="tsv",
    show_default=True,
    type=click.Choice(["tsv", "parquet", "json"]),
    help="Output file format.",
)
@click.option(
    "--genome",
    default="hg38",
    show_default=True,
    type=click.Choice(["hg38", "hg19"]),
    help="Reference genome assembly (used when input is a BAM file).",
)
@click.pass_context
def predict_cmd(
    ctx: click.Context,
    bam_or_features: str,
    model_dir: str,
    output: str,
    out_format: str,
    genome: str,
) -> None:
    """
    Predict ACTIVE/SILENT labels for all genes in a BAM file.

    Input can be a BAM file (features are extracted on-the-fly) or a
    pre-computed features Parquet (faster for repeated inference).

    \b
    Example:
        cfexpress predict sample.bam -m model/ -o predictions.tsv
        cfexpress predict features.parquet -m model/ -o predictions.json --format json
    """
    import pandas as pd

    model_path = Path(model_dir)
    out_path = Path(output)
    _mkdir(out_path.parent)

    # ------------------------------------------------------------------
    # Detect input type: BAM or Parquet
    # ------------------------------------------------------------------
    input_path = Path(bam_or_features)
    is_bam = input_path.suffix.lower() in (".bam", ".cram")

    if is_bam:
        # Extract features on-the-fly
        click.echo(f"Input detected as BAM: {input_path}")
        try:
            from cfexpress.utils.bam import validate_bam

            validate_bam(str(input_path))
        except FileNotFoundError as exc:
            _fail(str(exc))

        click.echo(f"Loading TSS annotations for {genome}...")
        try:
            from cfexpress.annotations.gencode import load_tss

            tss_df = load_tss(genome=genome)
            click.echo(f"  {len(tss_df):,} TSS records loaded")
        except Exception as exc:  # noqa: BLE001
            _fail(f"Failed to load TSS annotations: {exc}")

        click.echo("Extracting features...")
        try:
            from cfexpress._types import ExtractionConfig
            from cfexpress.features.extractor import extract_tss_features

            config = ExtractionConfig()
            features_df = extract_tss_features(
                bam_path=str(input_path),
                tss_df=tss_df,
                config=config,
                include_fem=True,
            )
        except Exception as exc:  # noqa: BLE001
            _fail(f"Feature extraction failed: {exc}")

        click.echo(f"  {len(features_df):,} genes extracted")
    else:
        # Treat as pre-computed features Parquet
        click.echo(f"Input detected as features Parquet: {input_path}")
        try:
            features_df = pd.read_parquet(str(input_path))
            click.echo(f"  {len(features_df):,} genes loaded")
        except Exception as exc:  # noqa: BLE001
            _fail(f"Failed to read features Parquet: {exc}")

    # ------------------------------------------------------------------
    # Load model and run inference
    # ------------------------------------------------------------------
    click.echo(f"Loading model from {model_path}...")
    try:
        from cfexpress.models.gbm import CFExpressGBM

        model = CFExpressGBM.load(model_path)
    except Exception as exc:  # noqa: BLE001
        _fail(f"Failed to load model: {exc}")

    # Prepare feature matrix — align to the columns model was trained on
    meta_cols = {"gene_id", "gene_name", "chrom", "pos", "strand", "gene_type",
                 "expression_label", "extraction_failed"}
    if features_df.index.name == "gene_id":
        features_df = features_df.reset_index()

    feat_cols = model.feature_names_ if model.feature_names_ else [
        c for c in features_df.columns if c not in meta_cols
        and pd.api.types.is_numeric_dtype(features_df[c])
    ]

    # Only keep columns that were present at training time
    available = [c for c in feat_cols if c in features_df.columns]
    missing_feat = [c for c in feat_cols if c not in features_df.columns]
    if missing_feat:
        click.echo(
            f"  Warning: {len(missing_feat)} feature columns from training "
            "are absent in this input — filling with 0.",
            err=True,
        )
        for c in missing_feat:
            features_df[c] = 0.0

    X_pred = features_df[feat_cols].fillna(0.0)
    if features_df.index.name != "gene_id" and "gene_id" in features_df.columns:
        X_pred.index = features_df["gene_id"]

    click.echo("Running inference...")
    try:
        probas = model.predict_proba(X_pred)
        labels = ["ACTIVE" if p >= 0.5 else "SILENT" for p in probas]
    except Exception as exc:  # noqa: BLE001
        _fail(f"Inference failed: {exc}")

    # Build predictions DataFrame
    predictions_df = pd.DataFrame(
        {
            "gene_id": features_df.get("gene_id", X_pred.index).values
            if "gene_id" in features_df.columns else X_pred.index.values,
            "gene_name": features_df["gene_name"].values if "gene_name" in features_df.columns else "",
            "chrom": features_df["chrom"].values if "chrom" in features_df.columns else "",
            "tss_pos": features_df["pos"].values if "pos" in features_df.columns else None,
            "label": labels,
            "probability": probas,
        }
    )

    n_active = (predictions_df["label"] == "ACTIVE").sum()
    n_silent = (predictions_df["label"] == "SILENT").sum()
    click.echo(f"  Predicted ACTIVE={n_active:,}, SILENT={n_silent:,}")

    # ------------------------------------------------------------------
    # Write output
    # ------------------------------------------------------------------
    try:
        if out_format == "tsv":
            predictions_df.to_csv(str(out_path), sep="\t", index=False)
        elif out_format == "parquet":
            predictions_df.to_parquet(str(out_path), index=False)
        elif out_format == "json":
            predictions_df.to_json(str(out_path), orient="records", indent=2)
    except Exception as exc:  # noqa: BLE001
        _fail(f"Failed to write predictions: {exc}")

    click.echo(f"Predictions saved to {out_path}")


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------


@main.command("evaluate")
@click.argument("predictions_path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--labels",
    "labels_path",
    required=True,
    type=click.Path(exists=True),
    help="Ground-truth labels: Parquet with gene_id and expression_label columns.",
)
@click.option(
    "--output-dir",
    "-o",
    required=True,
    type=click.Path(),
    help="Directory for evaluation outputs (metrics.json, roc_curve.png, pr_curve.png).",
)
@click.option(
    "--model-dir",
    "-m",
    type=click.Path(),
    default=None,
    help="Optional: model directory to load feature importances for reporting.",
)
@click.pass_context
def evaluate_cmd(
    ctx: click.Context,
    predictions_path: str,
    labels_path: str,
    output_dir: str,
    model_dir: Optional[str],
) -> None:
    """
    Evaluate cfExpress predictions against ground-truth expression labels.

    Outputs metrics.json, roc_curve.png, and pr_curve.png to OUTPUT_DIR.

    \b
    Metrics computed:
      - AUROC (Area Under the ROC Curve)
      - AUPRC (Area Under the Precision-Recall Curve)
      - Accuracy, precision, recall, F1 at 0.5 probability threshold
      - Matthews Correlation Coefficient (MCC)

    \b
    Example:
        cfexpress evaluate predictions.tsv --labels labels.parquet -o eval/
    """
    import pandas as pd

    out_path = _mkdir(output_dir)

    # ------------------------------------------------------------------
    # Load predictions
    # ------------------------------------------------------------------
    click.echo(f"Loading predictions from {predictions_path}...")
    pred_path = Path(predictions_path)
    try:
        if pred_path.suffix.lower() == ".parquet":
            pred_df = pd.read_parquet(str(pred_path))
        elif pred_path.suffix.lower() == ".json":
            pred_df = pd.read_json(str(pred_path), orient="records")
        else:
            pred_df = pd.read_csv(str(pred_path), sep="\t")
    except Exception as exc:  # noqa: BLE001
        _fail(f"Failed to load predictions: {exc}")

    click.echo(f"  {len(pred_df):,} prediction rows loaded")

    # ------------------------------------------------------------------
    # Load ground-truth labels
    # ------------------------------------------------------------------
    click.echo(f"Loading ground-truth labels from {labels_path}...")
    try:
        labels_df = pd.read_parquet(labels_path)
    except Exception as exc:  # noqa: BLE001
        _fail(f"Failed to load labels: {exc}")

    click.echo(f"  {len(labels_df):,} label rows loaded")

    # ------------------------------------------------------------------
    # Merge predictions with ground truth
    # ------------------------------------------------------------------
    for col in ("gene_id",):
        if col not in pred_df.columns:
            _fail(f"Predictions file is missing required column: '{col}'")
        if col not in labels_df.columns:
            _fail(f"Labels file is missing required column: '{col}'")

    merged = pred_df.merge(
        labels_df[["gene_id", "expression_label"]].rename(
            columns={"expression_label": "true_label"}
        ),
        on="gene_id",
        how="inner",
    )

    if merged.empty:
        _fail("No overlapping gene_ids between predictions and labels. Cannot evaluate.")

    click.echo(f"  {len(merged):,} matched genes for evaluation")

    # Require probability column for AUROC
    prob_col = None
    for candidate in ("probability", "prob_active", "score"):
        if candidate in merged.columns:
            prob_col = candidate
            break

    label_col = "label" if "label" in merged.columns else None

    # ------------------------------------------------------------------
    # Compute metrics
    # ------------------------------------------------------------------
    click.echo("Computing evaluation metrics...")
    try:
        import numpy as np
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            f1_score,
            matthews_corrcoef,
            precision_score,
            recall_score,
            roc_auc_score,
            roc_curve,
            precision_recall_curve,
        )

        y_true = (merged["true_label"] == "ACTIVE").astype(int).values

        metrics: dict[str, float] = {}

        if prob_col is not None:
            y_score = merged[prob_col].values
            metrics["auroc"] = float(roc_auc_score(y_true, y_score))
            metrics["auprc"] = float(average_precision_score(y_true, y_score))
            y_pred = (y_score >= 0.5).astype(int)
        elif label_col is not None:
            y_pred = (merged[label_col] == "ACTIVE").astype(int).values
            y_score = y_pred.astype(float)
            click.echo("  Warning: no probability column found; AUROC/AUPRC will be approximate.", err=True)
            metrics["auroc"] = float(roc_auc_score(y_true, y_score))
            metrics["auprc"] = float(average_precision_score(y_true, y_score))
        else:
            _fail("Predictions file must contain a 'probability' or 'label' column.")

        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
        metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
        metrics["mcc"] = float(matthews_corrcoef(y_true, y_pred))
        metrics["n_genes"] = int(len(y_true))
        metrics["n_active"] = int(y_true.sum())
        metrics["n_silent"] = int(len(y_true) - y_true.sum())

    except Exception as exc:  # noqa: BLE001
        _fail(f"Metric computation failed: {exc}")

    # Print summary
    click.echo("")
    click.echo("  Evaluation Results:")
    click.echo(f"    Genes evaluated : {metrics['n_genes']:,}")
    click.echo(f"    AUROC           : {metrics.get('auroc', float('nan')):.4f}")
    click.echo(f"    AUPRC           : {metrics.get('auprc', float('nan')):.4f}")
    click.echo(f"    Accuracy        : {metrics.get('accuracy', float('nan')):.4f}")
    click.echo(f"    F1              : {metrics.get('f1', float('nan')):.4f}")
    click.echo(f"    MCC             : {metrics.get('mcc', float('nan')):.4f}")
    click.echo("")

    # ------------------------------------------------------------------
    # Save metrics.json
    # ------------------------------------------------------------------
    metrics_path = out_path / "metrics.json"
    try:
        with open(metrics_path, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)
        click.echo(f"Metrics saved to {metrics_path}")
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Warning: could not write metrics.json: {exc}", err=True)

    # ------------------------------------------------------------------
    # Generate plots
    # ------------------------------------------------------------------
    click.echo("Generating ROC and PR curve plots...")
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve, precision_recall_curve

        # ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_score)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, lw=2, color="steelblue", label=f"AUROC = {metrics.get('auroc', float('nan')):.3f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("cfExpress ROC Curve")
        ax.legend(loc="lower right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        fig.tight_layout()
        roc_path = out_path / "roc_curve.png"
        fig.savefig(str(roc_path), dpi=150)
        plt.close(fig)
        click.echo(f"  ROC curve saved to {roc_path}")

        # PR curve
        prec, rec, _ = precision_recall_curve(y_true, y_score)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(rec, prec, lw=2, color="darkorange", label=f"AUPRC = {metrics.get('auprc', float('nan')):.3f}")
        baseline = float(y_true.mean())
        ax.axhline(y=baseline, color="k", linestyle="--", lw=1, label=f"Baseline = {baseline:.3f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("cfExpress Precision-Recall Curve")
        ax.legend(loc="upper right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        fig.tight_layout()
        pr_path = out_path / "pr_curve.png"
        fig.savefig(str(pr_path), dpi=150)
        plt.close(fig)
        click.echo(f"  PR curve saved to {pr_path}")

    except Exception as exc:  # noqa: BLE001
        click.echo(f"Warning: plot generation failed: {exc}", err=True)

    click.echo(f"\nEvaluation complete. Results in {out_path}")


# ---------------------------------------------------------------------------
# Entrypoint guard
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
