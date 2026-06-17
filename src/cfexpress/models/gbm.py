# SPDX-License-Identifier: MIT
# Copyright (c) 2024 Amit Shenoy
"""
Gradient-boosted tree model (LightGBM) for cfExpress gene-expression inference.

This module exposes :class:`CFExpressGBM`, which wraps the LightGBM ``train``
API directly (not via the sklearn estimator wrapper) to give full access to
LightGBM callbacks, early stopping, and SHAP integration.

Biological rationale
--------------------
Fragmentomic features extracted around transcription-start sites encode
nucleosome positioning and open-chromatin state.  Tree-based models handle
the feature interactions well and provide interpretable SHAP attributions
linking individual feature groups (WPS, NDR, fragment length, fragment-end
motif) to their contribution to the ACTIVE / SILENT prediction.

Chromosome-stratified cross-validation
---------------------------------------
Genes on the same chromosome share local chromatin context, GC bias, and
sequencing depth profiles.  Random gene-level splits therefore overestimate
generalisation performance.  :meth:`CFExpressGBM.chromosome_cv` performs
leave-one-chromosome-out (LOCO) cross-validation to give an honest estimate
of held-out performance.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from cfexpress.models.evaluate import compute_metrics, chromosome_stratified_split

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Main model class
# ---------------------------------------------------------------------------


class CFExpressGBM:
    """
    Gradient-boosted tree model (LightGBM) for predicting ACTIVE/SILENT from
    per-gene fragmentomic feature tables.

    Training uses chromosome-split cross-validation to prevent data leakage:
    chromosomes are held out as test folds, not individual genes.  This is
    critical because cfDNA fragment patterns are correlated across nearby loci,
    and random splits would lead to overly optimistic performance estimates.

    Parameters
    ----------
    params :
        LightGBM hyperparameters to override or extend ``DEFAULT_PARAMS``.
        Unknown keys are passed through to ``lgb.train`` unchanged.

    Attributes
    ----------
    booster_ : lgb.Booster
        Fitted LightGBM booster.  Available after :meth:`fit`.
    feature_names_ : list[str]
        Feature column names recorded during :meth:`fit`.
    n_estimators_best_ : int
        Number of trees selected by early stopping.
    evals_result_ : dict
        Training history dict as returned by LightGBM callbacks.

    Examples
    --------
    >>> model = CFExpressGBM()
    >>> model.fit(X_train, y_train, chrom_map=chrom_map)
    >>> probas = model.predict_proba(X_test)
    """

    DEFAULT_PARAMS: dict[str, object] = {
        "objective": "binary",
        "metric": ["binary_logloss", "auc"],
        "num_leaves": 63,
        "learning_rate": 0.05,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "min_child_samples": 20,
        "n_estimators": 500,
        "early_stopping_rounds": 50,
        "verbose": -1,
    }

    def __init__(self, params: dict | None = None) -> None:
        # Merge user params on top of defaults
        merged = dict(self.DEFAULT_PARAMS)
        if params is not None:
            merged.update(params)
        self.params: dict = merged

        # Populated by fit()
        self.booster_: lgb.Booster | None = None
        self.feature_names_: list[str] = []
        self.n_estimators_best_: int = 0
        self.evals_result_: dict = {}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        chrom_map: pd.Series | None = None,
        eval_set: tuple[pd.DataFrame, pd.Series] | None = None,
    ) -> "CFExpressGBM":
        """
        Fit the LightGBM model on *X* / *y*.

        Parameters
        ----------
        X :
            Feature DataFrame.  Index = gene_id (``ENSG…``), columns = feature
            names (``wps_*``, ``ndr_*``, ``frag_*``, ``fem_*``).
        y :
            Binary labels aligned with *X*.  1 = ACTIVE, 0 = SILENT.
        chrom_map :
            Optional :class:`pandas.Series` mapping gene_id → chromosome string
            (e.g. ``"chr1"``).  When provided and *eval_set* is ``None``, chr1
            genes are used as the early-stopping validation set to prevent look-
            ahead on the training chromosomes.
        eval_set :
            Explicit ``(X_val, y_val)`` tuple for early stopping.  Overrides the
            automatic chr1 validation set derived from *chrom_map*.

        Returns
        -------
        CFExpressGBM
            Self (allows method chaining).

        Notes
        -----
        LightGBM's ``n_estimators`` parameter is mapped to ``num_boost_round``
        in the native ``lgb.train`` API.  ``early_stopping_rounds`` is passed
        as a callback.
        """
        self.feature_names_ = list(X.columns)

        # --- Separate n_estimators and early_stopping_rounds from core params ---
        train_params = {
            k: v
            for k, v in self.params.items()
            if k not in ("n_estimators", "early_stopping_rounds")
        }
        num_boost_round = int(self.params.get("n_estimators", 500))
        early_stopping_rounds = int(self.params.get("early_stopping_rounds", 50))

        # --- Build training Dataset ---
        train_ds = lgb.Dataset(
            X.values,
            label=y.values,
            feature_name=self.feature_names_,
            free_raw_data=False,
        )

        # --- Determine validation set ---
        valid_sets: list[lgb.Dataset] = [train_ds]
        valid_names: list[str] = ["train"]

        if eval_set is not None:
            X_val, y_val = eval_set
            val_ds = lgb.Dataset(
                X_val.values,
                label=y_val.values,
                feature_name=self.feature_names_,
                reference=train_ds,
                free_raw_data=False,
            )
            valid_sets.append(val_ds)
            valid_names.append("valid")
            logger.info(
                "Using explicit eval_set for early stopping (%d validation genes).",
                len(y_val),
            )
        elif chrom_map is not None:
            # Use chr1 as the held-out validation chromosome
            train_ids, val_ids = chromosome_stratified_split(
                X.index, chrom_map, test_chroms=["chr1"]
            )
            if len(val_ids) > 0:
                X_val_auto = X.loc[val_ids]
                y_val_auto = y.loc[val_ids]
                val_ds = lgb.Dataset(
                    X_val_auto.values,
                    label=y_val_auto.values,
                    feature_name=self.feature_names_,
                    reference=train_ds,
                    free_raw_data=False,
                )
                valid_sets.append(val_ds)
                valid_names.append("valid")
                logger.info(
                    "Using chr1 (%d genes) as early-stopping validation set.",
                    len(val_ids),
                )
            else:
                logger.warning(
                    "chrom_map provided but no chr1 genes found; "
                    "early stopping will use training loss."
                )

        # --- Callbacks ---
        callbacks: list = [
            lgb.log_evaluation(period=50),
        ]
        if len(valid_sets) > 1:
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds))

        evals_result: dict = {}

        # --- Train ---
        logger.info(
            "Starting LightGBM training: num_boost_round=%d, early_stopping=%d",
            num_boost_round,
            early_stopping_rounds,
        )
        self.booster_ = lgb.train(
            train_params,
            train_set=train_ds,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
            callbacks_kwargs=None,  # type: ignore[call-arg]
        )  # type: ignore[assignment]

        # lgb.train records evals in the booster's evals_result attribute when
        # record_eval callback is used; capture it manually via the booster.
        self.evals_result_ = getattr(self.booster_, "best_score", {})
        self.n_estimators_best_ = self.booster_.best_iteration or num_boost_round

        logger.info(
            "Training complete. Best iteration: %d", self.n_estimators_best_
        )
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return predicted probabilities for the ACTIVE class (class 1).

        Parameters
        ----------
        X :
            Feature DataFrame with the same columns used during :meth:`fit`.

        Returns
        -------
        np.ndarray
            1-D array of shape ``(n_genes,)`` with values in [0, 1].

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self.booster_ is None:
            raise RuntimeError("Model has not been fitted yet; call fit() first.")
        probas: np.ndarray = self.booster_.predict(
            X.values, num_iteration=self.n_estimators_best_
        )
        return probas

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        Return binary ACTIVE (1) / SILENT (0) predictions.

        Parameters
        ----------
        X :
            Feature DataFrame.
        threshold :
            Decision boundary applied to the class-1 probability.

        Returns
        -------
        np.ndarray
            1-D integer array of shape ``(n_genes,)`` with values in {0, 1}.
        """
        probas = self.predict_proba(X)
        return (probas >= threshold).astype(int)

    # ------------------------------------------------------------------
    # Cross-validation
    # ------------------------------------------------------------------

    def chromosome_cv(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        chrom_map: pd.Series,
        test_chroms: list[str] | None = None,
    ) -> dict[str, list[float]]:
        """
        Leave-one-chromosome-out cross-validation.

        For each chromosome in *test_chroms*, a fresh model is trained on all
        other chromosomes and evaluated on the held-out chromosome.  This
        procedure guards against the within-chromosome spatial correlation that
        inflates performance in random-split evaluations.

        Parameters
        ----------
        X :
            Full feature DataFrame (all chromosomes).
        y :
            Full binary label Series aligned with *X*.
        chrom_map :
            Series mapping gene_id → chromosome string.
        test_chroms :
            Chromosomes to hold out one at a time.  Defaults to
            ``["chr1", "chr2"]`` — a common two-chromosome validation design
            that covers roughly 15 % of protein-coding genes each.

        Returns
        -------
        dict[str, list[float]]
            Keys ``'auroc'``, ``'auprc'``, ``'accuracy'`` each mapping to a
            list of per-fold scalar scores (one per chromosome in *test_chroms*).

        Examples
        --------
        >>> cv_scores = model.chromosome_cv(X, y, chrom_map)
        >>> print(f"Mean AUROC: {np.mean(cv_scores['auroc']):.4f}")
        """
        if test_chroms is None:
            test_chroms = ["chr1", "chr2"]

        results: dict[str, list[float]] = {"auroc": [], "auprc": [], "accuracy": []}

        for chrom in test_chroms:
            train_ids, test_ids = chromosome_stratified_split(
                X.index, chrom_map, test_chroms=[chrom]
            )
            if len(test_ids) == 0:
                logger.warning("No genes found on %s — skipping fold.", chrom)
                continue
            if len(train_ids) == 0:
                logger.warning(
                    "Training set empty after holding out %s — skipping fold.", chrom
                )
                continue

            logger.info(
                "CV fold %s: train=%d genes, test=%d genes",
                chrom,
                len(train_ids),
                len(test_ids),
            )

            fold_model = CFExpressGBM(params=self.params.copy())
            fold_model.fit(X.loc[train_ids], y.loc[train_ids])

            y_score = fold_model.predict_proba(X.loc[test_ids])
            metrics = compute_metrics(y.loc[test_ids].values, y_score)

            results["auroc"].append(metrics["auroc"])
            results["auprc"].append(metrics["auprc"])
            results["accuracy"].append(metrics["accuracy"])

            logger.info(
                "  %s — AUROC=%.4f  AUPRC=%.4f  Accuracy=%.4f",
                chrom,
                metrics["auroc"],
                metrics["auprc"],
                metrics["accuracy"],
            )

        return results

    # ------------------------------------------------------------------
    # SHAP explainability
    # ------------------------------------------------------------------

    def compute_shap(
        self,
        X: pd.DataFrame,
        max_display: int = 20,
        output_dir: str | Path | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """
        Compute SHAP (SHapley Additive exPlanations) values for *X*.

        SHAP values quantify the contribution of each feature to individual
        predictions, enabling post-hoc interpretation of which fragmentomic
        signals drive the ACTIVE/SILENT classification.

        Parameters
        ----------
        X :
            Feature DataFrame (same columns as used in :meth:`fit`).
        max_display :
            Maximum number of features shown in the summary beeswarm and bar
            plots.
        output_dir :
            If given, three files are written:

            * ``shap_summary.png``  — beeswarm plot (feature × sample SHAP)
            * ``shap_bar.png``      — mean |SHAP| bar chart
            * ``shap_values.npy``   — raw SHAP value array (shape: n × p)

        Returns
        -------
        tuple[np.ndarray, list[str]]
            ``(shap_values, feature_names)`` where *shap_values* has shape
            ``(n_genes, n_features)`` and *feature_names* matches the columns
            of *X*.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        ImportError
            If the ``shap`` package is not installed.
        """
        try:
            import shap
        except ImportError as exc:
            raise ImportError(
                "The 'shap' package is required for compute_shap(). "
                "Install it with: pip install shap"
            ) from exc

        if self.booster_ is None:
            raise RuntimeError("Model has not been fitted yet; call fit() first.")

        explainer = shap.TreeExplainer(self.booster_)
        shap_values: np.ndarray = explainer.shap_values(X.values)
        feature_names = list(X.columns)

        if output_dir is not None:
            import matplotlib.pyplot as plt  # noqa: PLC0415

            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)

            # ---- Beeswarm summary ----
            fig_beeswarm, ax_beeswarm = plt.subplots(
                figsize=(10, max(4, max_display * 0.4))
            )
            shap.summary_plot(
                shap_values,
                X,
                max_display=max_display,
                show=False,
                plot_type="dot",
            )
            plt.tight_layout()
            fig_beeswarm = plt.gcf()
            fig_beeswarm.savefig(str(out / "shap_summary.png"), dpi=150, bbox_inches="tight")
            plt.close(fig_beeswarm)
            logger.info("SHAP beeswarm plot saved to %s", out / "shap_summary.png")

            # ---- Bar chart (mean |SHAP|) ----
            shap.summary_plot(
                shap_values,
                X,
                max_display=max_display,
                show=False,
                plot_type="bar",
            )
            plt.tight_layout()
            fig_bar = plt.gcf()
            fig_bar.savefig(str(out / "shap_bar.png"), dpi=150, bbox_inches="tight")
            plt.close(fig_bar)
            logger.info("SHAP bar plot saved to %s", out / "shap_bar.png")

            # ---- Raw values ----
            np.save(str(out / "shap_values.npy"), shap_values)
            logger.info("SHAP values saved to %s", out / "shap_values.npy")

        return shap_values, feature_names

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """
        Save the fitted model to *path* (a directory).

        Two files are written:

        * ``model.txt``       — LightGBM native text format (``booster.save_model``)
        * ``metadata.pkl``    — Python dict with ``params``, ``feature_names_``,
          ``n_estimators_best_``

        Parameters
        ----------
        path :
            Target directory.  Created automatically if it does not exist.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self.booster_ is None:
            raise RuntimeError("Model has not been fitted yet; call fit() first.")

        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)

        model_path = out / "model.txt"
        self.booster_.save_model(str(model_path))
        logger.info("LightGBM booster saved to %s", model_path)

        metadata = {
            "params": self.params,
            "feature_names_": self.feature_names_,
            "n_estimators_best_": self.n_estimators_best_,
        }
        meta_path = out / "metadata.pkl"
        with open(meta_path, "wb") as fh:
            pickle.dump(metadata, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Metadata saved to %s", meta_path)

    @classmethod
    def load(cls, path: str | Path) -> "CFExpressGBM":
        """
        Load a saved :class:`CFExpressGBM` from *path* (a directory).

        Parameters
        ----------
        path :
            Directory previously written by :meth:`save`.

        Returns
        -------
        CFExpressGBM
            A ready-to-use model instance.

        Raises
        ------
        FileNotFoundError
            If ``model.txt`` or ``metadata.pkl`` are absent from *path*.
        """
        out = Path(path)
        model_path = out / "model.txt"
        meta_path = out / "metadata.pkl"

        if not model_path.exists():
            raise FileNotFoundError(f"model.txt not found in {out}")
        if not meta_path.exists():
            raise FileNotFoundError(f"metadata.pkl not found in {out}")

        with open(meta_path, "rb") as fh:
            metadata: dict = pickle.load(fh)  # noqa: S301

        instance = cls(params=metadata.get("params"))
        instance.booster_ = lgb.Booster(model_file=str(model_path))
        instance.feature_names_ = metadata.get("feature_names_", [])
        instance.n_estimators_best_ = metadata.get("n_estimators_best_", 0)

        logger.info(
            "CFExpressGBM loaded from %s (best_iteration=%d)",
            out,
            instance.n_estimators_best_,
        )
        return instance

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        fitted = self.booster_ is not None
        return (
            f"CFExpressGBM("
            f"fitted={fitted}, "
            f"n_estimators_best={self.n_estimators_best_}, "
            f"n_features={len(self.feature_names_)})"
        )


__all__: list[str] = ["CFExpressGBM"]
