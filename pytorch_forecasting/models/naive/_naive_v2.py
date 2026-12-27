"""
Naive baseline model for PyTorch Forecasting v2.
------------------------------------------------
"""

#################################################
# NOTE: This is an experimental implementation  #
# of Naive for PyTorch Forecasting v2.          #
# It is an unstable API and subject to change.  #
#################################################

from typing import Any

import torch
import torch.nn as nn

from pytorch_forecasting.metrics import MAE
from pytorch_forecasting.models.base._base_model_v2 import BaseModel


class Naive(BaseModel):
    """
    Naive baseline model that repeats the last observed target value.

    Parameters
    ----------
    loss : nn.Module, optional
        Loss function used for metric calculation and logging.
        Defaults to :class:`~pytorch_forecasting.metrics.MAE`.
    logging_metrics : list[nn.Module] | None, default=None
        List of metrics to log during training, validation, and testing.
    metadata : dict | None, default=None
        Dataset metadata produced by
        :class:`~pytorch_forecasting.data.data_module.EncoderDecoderTimeSeriesDataModule`.
        Must contain ``"max_prediction_length"``.
    **kwargs
        Additional keyword arguments forwarded to
        :class:`~pytorch_forecasting.models.base._base_model_v2.BaseModel`.
    """

    @classmethod
    def _forecaster(cls):
        """Forecaster containing the model."""
        from pytorch_forecasting.models.naive._naive_forecaster_v2 import (
            NaiveForecaster,
        )

        return NaiveForecaster

    def __init__(
        self,
        loss: nn.Module | None = None,
        logging_metrics: list[nn.Module] | None = None,
        metadata: dict | None = None,
        **kwargs: Any,
    ):
        if metadata is None:
            raise ValueError("metadata is required")
        if loss is None:
            loss = MAE()

        super().__init__(
            loss=loss,
            logging_metrics=logging_metrics,
            **kwargs,
        )
        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])
        self.metadata = metadata
        self.prediction_length = metadata["max_prediction_length"]

        self.target_dim = metadata.get("target", 1)
        if self.target_dim != 1:
            raise ValueError(
                "Naive currently only supports single-target forecasting "
                f"(target=1), got target={self.target_dim}."
            )

    def configure_optimizers(self):
        return None

    @staticmethod
    def _validate_datamodule_normalizer(datamodule: Any) -> None:
        normalizer = getattr(datamodule, "_target_normalizer", None)
        if normalizer is not None and getattr(normalizer, "fit_per_sequence", False):
            raise ValueError(
                "Naive does not support per-window target normalizers "
                "(e.g. EncoderNormalizer) because v2 BaseModel does not invert "
                "per-window scaling on predictions."
            )

    def setup(self, stage: str | None = None) -> None:
        super().setup(stage)
        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            self._validate_datamodule_normalizer(getattr(trainer, "datamodule", None))

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Forward pass repeating the last observed target value.

        Parameters
        ----------
        x : dict[str, torch.Tensor]
            Dictionary containing input tensors, including ``"target_past"``
            of shape ``(batch_size, encoder_length)`` or
            ``(batch_size, encoder_length, n_targets)``.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing the model prediction under ``"prediction"``
            with shape ``(batch_size, prediction_length, n_targets)``.
        """
        if "target_past" not in x or x["target_past"].size(1) == 0:
            raise ValueError("Input dictionary must contain non-empty 'target_past'.")

        target_past = x["target_past"]
        if target_past.dim() == 2:
            target_past = target_past.unsqueeze(-1)
        if target_past.shape[-1] != 1:
            raise ValueError(
                "Naive currently only supports single-target inputs "
                f"(last dim 1), got shape {tuple(target_past.shape)}."
            )

        last_value = target_past[:, -1:, :]
        prediction = last_value.repeat(1, self.prediction_length, 1)

        return {"prediction": prediction}

    def training_step(self, batch, batch_idx):
        super().training_step(batch, batch_idx)
        return None
