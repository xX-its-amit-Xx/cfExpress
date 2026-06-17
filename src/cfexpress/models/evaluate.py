# SPDX-License-Identifier: MIT
# Copyright (c) 2024 Amit Shenoy
"""
Evaluation utilities for cfExpress classifiers.

This module provides:
- :func:`compute_metrics`            — full suite of binary-classification metrics
- :func:`chromosome_stratified_split` — gene-index split respecting chromosome boundaries
- :func:`plot_roc_curve`             — ROC curve with AUROC annotation
- :func:`plot_pr_curve`              — Precision-Recall curve with AUPRC annotation
- :func:`evaluation_report`          — end-to-end report: metrics + plots + JSON export

Design note
-----------
Chromosome-aware splitting is critical for cfDNA models.  Fragment-level signals
are correlated across nearby TSS sites on the same chromosome (shared GC content,
local sequencing depth, chromatin neighbourhood effects).  Random train/test splits
that mix genes from the same chromosome will produce overly optimistic estimates
of generalisation performance.  Use :func:`chromosome_stratified_split` to hold out
entire chromosomes as test folds.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------


def compute_metrics(
    y_true: np.ndarray | pd.Series | Sequence[int],
    y_score: np.ndarray | pd.Series | Sequence[float],
    threshold: float = 0.5,
) -> dict[str, float]:
    """
    Compute a comprehensive suite of binary-classification metrics.

    Parameters
    ----------
    y_true :
        Ground-truth binary labels (0 = SILENT, 1 = ACTIVE).
    y_score :
        Predicted probability scores for class 1 (ACTIVE).
    threshold :
        Decision boundary applied to ``y_score`` to produce hard predictions.
        Default 0.5.

    Returns
    -------
    dict[str, float]
        Keys: ``auroc``, ``auprc``, ``accuracy``, ``f1``, ``precision``,
        ``recall``, ``specificity``, ``mcc``.  Any metric that cannot be
        computed (e.g. AUROC when all labels are the same class) is returned
        as ``float('nan')``.

    Notes
    -----
    Specificity (True Negative Rate) = TN / (TN + FP).  It is derived from
    the confusion matrix rather than from sklearn directly, since sklearn does
    not expose a ``specificity_score`` function.

    Matthews Correlation Coefficient (MCC) is a balanced metric that accounts
    for all four quadrants of the confusion matrix and is robust to class
    imbalance, making it well-suited for cfDNA expression inference where
    ACTIVE/SILENT ratios vary across tissues.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)

    # AUROC — undefined when only one class is present
    if len(np.unique(y_true_arr)) < 2:
        logger.warning(
            "Only one class present in y_true; AUROC and AUPRC are undefined."
        )
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(y_true_arr, y_score_arr))
        auprc = float(average_precision_score(y_true_arr, y_score_arr))

    y_pred = (y_score_arr >= threshold).astype(int)

    accuracy = float(accuracy_score(y_true_arr, y_pred))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
    precision = float(precision_score(y_true_arr, y_pred, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred, zero_division=0))
    mcc = float(matthews_corrcoef(y_true_arr, y_pred))

    # Specificity from confusion matrix
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    return {
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": accuracy,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "mcc": mcc,
    }


# ---------------------------------------------------------------------------
# Chromosome-stratified split
# ---------------------------------------------------------------------------


def chromosome_stratified_split(
    gene_ids: pd.Index | Sequence[str],
    chrom_map: pd.Series,
    test_chroms: list[str],
) -> tuple[pd.Index, pd.Index]:
    """
    Partition *gene_ids* into train and test sets based on chromosome membership.

    Genes whose chromosome is in *test_chroms* are assigned to the test set;
    all others form the training set.  This prevents data leakage due to the
    spatial correlation of cfDNA fragment signals along chromosomes.

    Parameters
    ----------
    gene_ids :
        Ordered collection of Ensembl gene identifiers (``ENSG…``) to split.
    chrom_map :
        :class:`pandas.Series` mapping ``gene_id → chromosome`` (e.g. ``"chr1"``).
        Must contain entries for all genes in *gene_ids*.
    test_chroms :
        List of chromosome names to assign to the test fold (e.g.
        ``["chr1", "chr2"]``).

    Returns
    -------
    tuple[pd.Index, pd.Index]
        ``(train_ids, test_ids)`` — both as :class:`pandas.Index` objects
        preserving the original order within each partition.

    Raises
    ------
    KeyError
        If any gene in *gene_ids* is absent from *chrom_map*.

    Examples
    --------
    >>> train_ids, test_ids = chromosome_stratified_split(
    ...     X.index, chrom_map, test_chroms=["chr1"]
    ... )
    >>> X_train, X_test = X.loc[train_ids], X.loc[test_ids]
    """
    gene_ids_idx = pd.Index(gene_ids)
    chroms = chrom_map.loc[gene_ids_idx]
    test_mask = chroms.isin(test_chroms)
    train_ids = gene_ids_idx[~test_mask.values]
    test_ids = gene_ids_idx[test_mask.values]
    return train_ids, test_ids


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def plot_roc_curve(
    y_true: np.ndarray | pd.Series | Sequence[int],
    y_score: np.ndarray | pd.Series | Sequence[float],
    label: str = "cfExpress",
    output_path: str | Path | None = None,
) -> None:
    """
    Plot a Receiver Operating Characteristic (ROC) curve.

    Parameters
    ----------
    y_true :
        Ground-truth binary labels.
    y_score :
        Predicted probability scores for class 1.
    label :
        Legend label prefix; AUROC will be appended automatically.
    output_path :
        If given, the figure is saved to this path and the matplotlib figure
        is closed.  If ``None``, :func:`matplotlib.pyplot.show` is called.

    Notes
    -----
    The diagonal reference line represents a random (no-skill) classifier
    (AUROC = 0.5).  A perfect classifier hugs the top-left corner.
    """
    import matplotlib.pyplot as plt  # local import — matplotlib is optional runtime

    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)

    fpr, tpr, _ = roc_curve(y_true_arr, y_score_arr)
    auroc = roc_auc_score(y_true_arr, y_score_arr) if len(np.unique(y_true_arr)) >= 2 else float("nan")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, lw=2, label=f"{label} (AUROC = {auroc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — cfExpress Gene Expression Classifier")
    ax.legend(loc="lower right")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("ROC curve saved to %s", output_path)
    else:
        plt.show()


def plot_pr_curve(
    y_true: np.ndarray | pd.Series | Sequence[int],
    y_score: np.ndarray | pd.Series | Sequence[float],
    label: str = "cfExpress",
    output_path: str | Path | None = None,
) -> None:
    """
    Plot a Precision-Recall (PR) curve.

    Parameters
    ----------
    y_true :
        Ground-truth binary labels.
    y_score :
        Predicted probability scores for class 1.
    label :
        Legend label prefix; AUPRC will be appended automatically.
    output_path :
        If given, the figure is saved to this path and closed.  Otherwise
        :func:`matplotlib.pyplot.show` is called.

    Notes
    -----
    The no-skill baseline for a PR curve is a horizontal line at the
    positive class prevalence (fraction of ACTIVE genes).  PR curves are
    especially informative when the positive class is rare.
    """
    import matplotlib.pyplot as plt

    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)

    precision_vals, recall_vals, _ = precision_recall_curve(y_true_arr, y_score_arr)
    auprc = (
        average_precision_score(y_true_arr, y_score_arr)
        if len(np.unique(y_true_arr)) >= 2
        else float("nan")
    )
    prevalence = float(np.mean(y_true_arr))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(recall_vals, precision_vals, lw=2, label=f"{label} (AUPRC = {auprc:.4f})")
    ax.axhline(
        y=prevalence,
        linestyle="--",
        color="grey",
        lw=1,
        label=f"No-skill baseline ({prevalence:.3f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — cfExpress Gene Expression Classifier")
    ax.legend(loc="upper right")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    fig.tight_layout()

    if output_path is not None:
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("PR curve saved to %s", output_path)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Full evaluation report
# ---------------------------------------------------------------------------


def evaluation_report(
    y_true: np.ndarray | pd.Series | Sequence[int],
    y_score: np.ndarray | pd.Series | Sequence[float],
    feature_names: list[str] | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, float]:
    """
    Compute a complete evaluation report and optionally write artefacts to disk.

    This is the recommended entry point for assessing a trained cfExpress model.
    It computes all metrics, prints a formatted table, and (if *output_dir* is
    given) persists metrics as JSON and saves ROC and PR curve PNGs.

    Parameters
    ----------
    y_true :
        Ground-truth binary labels (0 = SILENT, 1 = ACTIVE).
    y_score :
        Predicted probability scores for class 1.
    feature_names :
        Optional list of feature names.  Currently unused but reserved for
        future feature-importance table extensions.
    output_dir :
        Directory to write evaluation artefacts.  Created automatically if
        it does not exist.  Artefacts written:

        * ``metrics.json``    — all metrics as a JSON object
        * ``roc_curve.png``   — ROC curve figure (150 dpi)
        * ``pr_curve.png``    — Precision-Recall curve figure (150 dpi)

    Returns
    -------
    dict[str, float]
        Same dict as :func:`compute_metrics`.

    Examples
    --------
    >>> metrics = evaluation_report(y_test, probas, output_dir=Path("results/eval"))
    >>> print(f"AUROC: {metrics['auroc']:.4f}")
    """
    metrics = compute_metrics(y_true, y_score)

    # ---- Formatted console table ----
    col_width = 16
    print("\n" + "=" * 40)
    print(f"{'Metric':<{col_width}} {'Value':>10}")
    print("-" * 40)
    for name, value in metrics.items():
        if np.isnan(value):
            print(f"{name:<{col_width}} {'NaN':>10}")
        else:
            print(f"{name:<{col_width}} {value:>10.4f}")
    print("=" * 40 + "\n")

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Metrics JSON
        metrics_path = out / "metrics.json"
        # Replace NaN with null for JSON compatibility
        json_safe = {k: (None if np.isnan(v) else v) for k, v in metrics.items()}
        with open(metrics_path, "w", encoding="utf-8") as fh:
            json.dump(json_safe, fh, indent=2)
        logger.info("Metrics written to %s", metrics_path)

        # ROC curve
        plot_roc_curve(y_true, y_score, output_path=out / "roc_curve.png")

        # PR curve
        plot_pr_curve(y_true, y_score, output_path=out / "pr_curve.png")

    return metrics


__all__: list[str] = [
    "compute_metrics",
    "chromosome_stratified_split",
    "plot_roc_curve",
    "plot_pr_curve",
    "evaluation_report",
]
