# SPDX-License-Identifier: MIT
# Copyright (c) 2024 Amit Shenoy
"""
Convolutional neural network model for cfExpress gene-expression inference.

This module is *optionally* available: it requires ``torch`` and ``torchvision``
(the ``cfexpress[deep]`` extra).  When PyTorch is absent the module still
imports cleanly; attempting to instantiate :class:`CFExpressCNN` raises an
informative :class:`ImportError`.

Architecture overview
---------------------
:class:`TSSCONV1D` is a 1-D CNN that operates on multi-channel nucleotide-
resolution profiles centred on the TSS:

* Channel 0 — total cfDNA coverage (read depth per bp)
* Channel 1 — Windowed Protection Score (WPS)
* Channel 2 — Long WPS (LWPS)

The network learns local motifs via successive convolutional blocks, pools
globally, and reduces to a single sigmoid output representing P(ACTIVE).

:class:`TSSProfileDataset` wraps the raw per-gene profile arrays and labels
into a :class:`torch.utils.data.Dataset` suitable for DataLoader batching.

:class:`CFExpressCNN` is the sklearn-style wrapper that handles training,
inference, and serialisation.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional PyTorch imports
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# ---------------------------------------------------------------------------
# Neural network architecture
# ---------------------------------------------------------------------------

if HAS_TORCH:

    class TSSCONV1D(nn.Module):
        """
        1-D convolutional neural network for TSS-centred cfDNA profile classification.

        The model operates on multi-channel nucleotide-resolution signals across a
        symmetric window around each TSS.  Successive convolutional blocks capture
        short-range periodicity (nucleosome spacing ~147 bp, linker ~20-60 bp) and
        broader chromatin-architecture features.

        Parameters
        ----------
        in_channels :
            Number of input signal channels.  Default 3 (coverage, WPS, LWPS).
        window_size :
            Half-width (bp) of the input window.  The full input length is
            ``2 * window_size`` positions.  Default 1000 → 2000 bp inputs.

        Input shape
        -----------
        ``(batch_size, in_channels, 2 * window_size)``

        Output shape
        ------------
        ``(batch_size, 1)`` — logit in [0, 1] after Sigmoid.

        Examples
        --------
        >>> model = TSSCONV1D(in_channels=3, window_size=1000)
        >>> x = torch.randn(8, 3, 2000)
        >>> out = model(x)  # shape: (8, 1)
        """

        def __init__(self, in_channels: int = 3, window_size: int = 1000) -> None:
            super().__init__()
            self.in_channels = in_channels
            self.window_size = window_size

            # ---- Block 1: broad receptive field to capture nucleosome footprints ----
            self.block1 = nn.Sequential(
                nn.Conv1d(in_channels, 32, kernel_size=15, padding="same"),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
            )

            # ---- Block 2: finer motif detection ----
            self.block2 = nn.Sequential(
                nn.Conv1d(32, 64, kernel_size=9, padding="same"),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
            )
            self.pool1 = nn.MaxPool1d(kernel_size=4)

            # ---- Block 3: high-level feature integration ----
            self.block3 = nn.Sequential(
                nn.Conv1d(64, 128, kernel_size=7, padding="same"),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
            )
            self.pool2 = nn.MaxPool1d(kernel_size=4)

            # ---- Block 4: final spatial refinement ----
            self.block4 = nn.Sequential(
                nn.Conv1d(128, 128, kernel_size=5, padding="same"),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
            )

            # ---- Global average pooling → collapses spatial dimension ----
            self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

            # ---- Fully connected classifier head ----
            self.classifier = nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.3),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            """
            Forward pass.

            Parameters
            ----------
            x :
                Input tensor of shape ``(batch, in_channels, 2 * window_size)``.

            Returns
            -------
            torch.Tensor
                Probability tensor of shape ``(batch, 1)``, values in [0, 1].
            """
            x = self.block1(x)
            x = self.block2(x)
            x = self.pool1(x)
            x = self.block3(x)
            x = self.pool2(x)
            x = self.block4(x)
            x = self.global_avg_pool(x)   # (batch, 128, 1)
            x = x.squeeze(-1)             # (batch, 128)
            x = self.classifier(x)        # (batch, 1)
            return x

    class TSSProfileDataset(Dataset):  # type: ignore[type-arg]
        """
        PyTorch Dataset wrapping per-gene TSS signal profiles and binary labels.

        Only genes present in *both* ``profiles`` and ``labels`` are included;
        any mismatches are silently dropped.

        Parameters
        ----------
        profiles :
            Mapping from gene_id (``ENSG…``) to a numpy array of shape
            ``(channels, 2 * window_size)``.  The channel ordering should
            match the :class:`TSSCONV1D` constructor (coverage, WPS, LWPS).
        labels :
            :class:`pandas.Series` with gene_id as index and integer labels
            (0 = SILENT, 1 = ACTIVE) as values.

        Examples
        --------
        >>> ds = TSSProfileDataset(profiles, labels)
        >>> profile_tensor, label_tensor = ds[0]
        >>> profile_tensor.shape
        torch.Size([3, 2000])
        """

        def __init__(
            self,
            profiles: dict[str, np.ndarray],
            labels: pd.Series,
        ) -> None:
            # Keep only the intersection of genes with both a profile and a label
            profile_genes = set(profiles.keys())
            label_genes = set(labels.index.tolist())
            shared = profile_genes & label_genes
            dropped = (profile_genes | label_genes) - shared
            if dropped:
                logger.debug(
                    "TSSProfileDataset: %d gene(s) have no matching counterpart "
                    "and will be excluded.",
                    len(dropped),
                )

            self.gene_ids: list[str] = sorted(shared)
            self.profiles = profiles
            self.labels = labels

        def __len__(self) -> int:
            return len(self.gene_ids)

        def __getitem__(self, idx: int) -> tuple["torch.Tensor", "torch.Tensor"]:
            """
            Return the (profile_tensor, label_tensor) pair for gene at index *idx*.

            Returns
            -------
            tuple[torch.Tensor, torch.Tensor]
                ``profile`` of shape ``(channels, seq_len)`` and scalar ``label``
                — both as ``torch.float32``.
            """
            gene_id = self.gene_ids[idx]
            profile = torch.tensor(
                self.profiles[gene_id], dtype=torch.float32
            )
            label = torch.tensor(
                float(self.labels.loc[gene_id]), dtype=torch.float32
            )
            return profile, label


# ---------------------------------------------------------------------------
# High-level sklearn-style wrapper
# ---------------------------------------------------------------------------


class CFExpressCNN:
    """
    Convolutional neural network wrapper for cfExpress gene-expression inference.

    This class follows a fit/predict_proba interface similar to sklearn estimators
    but internally manages a :class:`TSSCONV1D` PyTorch module.

    Requires the ``cfexpress[deep]`` optional dependency (``torch>=2.2``).

    Parameters
    ----------
    in_channels :
        Number of signal channels in the profile arrays.  Default 3.
    window_size :
        Half-width (bp) of the TSS window.  Full input length = 2 × window_size.
        Default 1000.

    Attributes
    ----------
    model_ : TSSCONV1D
        The fitted PyTorch model.  Available after :meth:`fit`.
    device_ : torch.device
        Device used for training and inference.
    history_ : dict[str, list[float]]
        Training history with keys ``train_loss`` and ``val_loss``.

    Examples
    --------
    >>> cnn = CFExpressCNN(in_channels=3, window_size=1000)
    >>> cnn.fit(train_profiles, train_labels, val_profiles=val_profiles,
    ...         val_labels=val_labels, n_epochs=50)
    >>> probas = cnn.predict_proba(test_profiles)
    """

    def __init__(self, in_channels: int = 3, window_size: int = 1000) -> None:
        if not HAS_TORCH:
            raise ImportError(
                "Install cfexpress[deep] to use the CNN model: "
                "pip install cfexpress[deep]"
            )
        self.in_channels = in_channels
        self.window_size = window_size

        self.model_: "TSSCONV1D | None" = None
        self.device_: "torch.device | None" = None
        self.history_: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    def fit(
        self,
        profiles: dict[str, np.ndarray],
        labels: pd.Series,
        val_profiles: dict[str, np.ndarray] | None = None,
        val_labels: pd.Series | None = None,
        n_epochs: int = 50,
        batch_size: int = 64,
        lr: float = 1e-3,
        device: str = "auto",
    ) -> "CFExpressCNN":
        """
        Train the CNN on TSS profile data.

        Parameters
        ----------
        profiles :
            Training profile dict: gene_id → array ``(channels, 2*window_size)``.
        labels :
            Training labels: gene_id → 0/1.
        val_profiles :
            Optional validation profile dict for tracking val loss each epoch.
        val_labels :
            Optional validation labels aligned with *val_profiles*.
        n_epochs :
            Number of full passes over the training data.  Default 50.
        batch_size :
            Mini-batch size for the DataLoader.  Default 64.
        lr :
            Adam optimiser learning rate.  Default 1e-3.
        device :
            ``"auto"`` selects CUDA if available, else CPU.  Can also be
            ``"cuda"``, ``"cpu"``, or a specific device string (e.g. ``"cuda:1"``).

        Returns
        -------
        CFExpressCNN
            Self, for method chaining.
        """
        # Device resolution
        if device == "auto":
            resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_device = torch.device(device)
        self.device_ = resolved_device
        logger.info("CFExpressCNN training on device: %s", self.device_)

        # Build model
        self.model_ = TSSCONV1D(
            in_channels=self.in_channels, window_size=self.window_size
        ).to(self.device_)

        # Data loaders
        train_ds = TSSProfileDataset(profiles, labels)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, drop_last=False
        )

        has_val = val_profiles is not None and val_labels is not None
        if has_val:
            val_ds = TSSProfileDataset(val_profiles, val_labels)  # type: ignore[arg-type]
            val_loader = DataLoader(
                val_ds, batch_size=batch_size, shuffle=False, drop_last=False
            )

        # Optimiser and loss
        optimiser = torch.optim.Adam(self.model_.parameters(), lr=lr)
        criterion = nn.BCELoss()

        self.history_ = {"train_loss": [], "val_loss": []}

        for epoch in range(1, n_epochs + 1):
            # ---- Training phase ----
            self.model_.train()
            epoch_train_loss = 0.0
            n_train_batches = 0
            for batch_profiles, batch_labels in train_loader:
                batch_profiles = batch_profiles.to(self.device_)
                batch_labels = batch_labels.to(self.device_).unsqueeze(1)  # (B, 1)

                optimiser.zero_grad()
                preds = self.model_(batch_profiles)  # (B, 1)
                loss = criterion(preds, batch_labels)
                loss.backward()
                optimiser.step()

                epoch_train_loss += loss.item()
                n_train_batches += 1

            avg_train_loss = epoch_train_loss / max(n_train_batches, 1)
            self.history_["train_loss"].append(avg_train_loss)

            # ---- Validation phase ----
            if has_val:
                self.model_.eval()
                epoch_val_loss = 0.0
                n_val_batches = 0
                with torch.no_grad():
                    for batch_profiles, batch_labels in val_loader:
                        batch_profiles = batch_profiles.to(self.device_)
                        batch_labels = batch_labels.to(self.device_).unsqueeze(1)
                        preds = self.model_(batch_profiles)
                        loss = criterion(preds, batch_labels)
                        epoch_val_loss += loss.item()
                        n_val_batches += 1
                avg_val_loss = epoch_val_loss / max(n_val_batches, 1)
                self.history_["val_loss"].append(avg_val_loss)
                logger.info(
                    "Epoch %d/%d — train_loss=%.4f  val_loss=%.4f",
                    epoch,
                    n_epochs,
                    avg_train_loss,
                    avg_val_loss,
                )
            else:
                logger.info(
                    "Epoch %d/%d — train_loss=%.4f", epoch, n_epochs, avg_train_loss
                )

        logger.info("CFExpressCNN training complete (%d epochs).", n_epochs)
        return self

    def predict_proba(self, profiles: dict[str, np.ndarray]) -> np.ndarray:
        """
        Return predicted ACTIVE probabilities for each gene in *profiles*.

        Parameters
        ----------
        profiles :
            Profile dict: gene_id → array ``(channels, 2*window_size)``.

        Returns
        -------
        np.ndarray
            1-D float32 array of shape ``(n_genes,)`` with values in [0, 1].
            Genes are returned in the sorted order of ``profiles.keys()``.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self.model_ is None or self.device_ is None:
            raise RuntimeError("Model has not been fitted yet; call fit() first.")

        gene_ids = sorted(profiles.keys())
        arrays = [profiles[g] for g in gene_ids]
        tensor = torch.tensor(np.stack(arrays, axis=0), dtype=torch.float32)
        tensor = tensor.to(self.device_)

        self.model_.eval()
        with torch.no_grad():
            output = self.model_(tensor)  # (n_genes, 1)
        probas: np.ndarray = output.squeeze(1).cpu().numpy()
        return probas

    def save(self, path: Path | str) -> None:
        """
        Save the model state dict and configuration to *path*.

        The file is a ``torch.save`` checkpoint containing:

        * ``state_dict`` — ``model_.state_dict()``
        * ``config``     — ``{in_channels, window_size}``

        Parameters
        ----------
        path :
            Destination file path (e.g. ``"models/cnn_checkpoint.pt"``).

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self.model_ is None:
            raise RuntimeError("Model has not been fitted yet; call fit() first.")

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "state_dict": self.model_.state_dict(),
            "config": {
                "in_channels": self.in_channels,
                "window_size": self.window_size,
            },
        }
        torch.save(checkpoint, str(out))
        logger.info("CFExpressCNN checkpoint saved to %s", out)

    @classmethod
    def load(cls, path: Path | str) -> "CFExpressCNN":
        """
        Load a :class:`CFExpressCNN` from a previously saved checkpoint.

        Parameters
        ----------
        path :
            Path to a ``.pt`` checkpoint file written by :meth:`save`.

        Returns
        -------
        CFExpressCNN
            A model instance with weights loaded and ready for inference.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        ImportError
            If PyTorch is not installed.
        """
        if not HAS_TORCH:
            raise ImportError(
                "Install cfexpress[deep] to use the CNN model: "
                "pip install cfexpress[deep]"
            )

        out = Path(path)
        if not out.exists():
            raise FileNotFoundError(f"Checkpoint not found: {out}")

        checkpoint: dict = torch.load(str(out), map_location="cpu", weights_only=True)
        config: dict = checkpoint["config"]

        instance = cls(
            in_channels=config["in_channels"],
            window_size=config["window_size"],
        )
        instance.model_ = TSSCONV1D(
            in_channels=config["in_channels"],
            window_size=config["window_size"],
        )
        instance.model_.load_state_dict(checkpoint["state_dict"])
        instance.device_ = torch.device("cpu")
        instance.model_.to(instance.device_)
        instance.model_.eval()

        logger.info(
            "CFExpressCNN loaded from %s (in_channels=%d, window_size=%d)",
            out,
            config["in_channels"],
            config["window_size"],
        )
        return instance

    def __repr__(self) -> str:
        fitted = self.model_ is not None
        return (
            f"CFExpressCNN("
            f"in_channels={self.in_channels}, "
            f"window_size={self.window_size}, "
            f"fitted={fitted})"
        )


# ---------------------------------------------------------------------------
# Conditional __all__
# ---------------------------------------------------------------------------

if HAS_TORCH:
    __all__: list[str] = [
        "TSSCONV1D",
        "TSSProfileDataset",
        "CFExpressCNN",
        "HAS_TORCH",
    ]
else:
    __all__ = [
        "CFExpressCNN",
        "HAS_TORCH",
    ]
