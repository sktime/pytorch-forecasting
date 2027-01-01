"""Spacetimeformer forecaster (v2)."""

from pathlib import Path
from typing import Any

from lightning.pytorch import Trainer
from torch import nn

from pytorch_forecasting.models.base._base_forecaster import BaseForecaster


class SpacetimeformerForecaster(BaseForecaster):
    """Spacetimeformer forecaster (v2)."""

    _tags = {
        "info:name": "Spacetimeformer",
        "authors": ["Ayushagrawal-cse"],
        "info:compute": 3,
        "info:y_type": ["numeric"],
        "capability:exogenous": True,
        "capability:multivariate": False,
        "capability:pred_int": False,
        "capability:flexible_history_length": False,
        "capability:cold_start": False,
    }

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 1,
        dropout_rate: float = 0.1,
        loss: nn.Module | None = None,
        trainer: Trainer | None = None,
        datamodule: Any = None,
        ckpt_path: str | Path | None = None,
    ):
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout_rate = dropout_rate
        self.loss = loss
        self.trainer = trainer
        self.datamodule = datamodule
        self.ckpt_path = ckpt_path
        super().__init__(
            trainer=self.trainer, datamodule=self.datamodule, ckpt_path=self.ckpt_path
        )

    @classmethod
    def get_cls(cls):
        """Get model class."""
        from ._spacetimeformer_v2 import Spacetimeformer

        return Spacetimeformer

    @classmethod
    def get_datamodule_cls(cls):
        """Get the underlying DataModule class."""
        from pytorch_forecasting.data.data_module import (
            EncoderDecoderTimeSeriesDataModule,
        )

        return EncoderDecoderTimeSeriesDataModule

    def get_model_params(self) -> dict[str, Any]:
        """Kwargs for ``get_cls()``, with ``None`` sentinels resolved."""
        from pytorch_forecasting.metrics import MAE

        return dict(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            dropout_rate=self.dropout_rate,
            loss=MAE() if self.loss is None else self.loss,
        )

    @classmethod
    def get_test_train_params(cls):
        """Return testing parameter settings for the trainer."""
        import torch.nn as nn

        from pytorch_forecasting.metrics import MAE

        params = [
            dict(
                d_model=16, n_heads=2, n_layers=1, dropout_rate=0.1, loss=nn.MSELoss()
            ),
            dict(
                d_model=16,
                n_heads=2,
                n_layers=1,
                dropout_rate=0.2,
                datamodule_cfg=dict(max_encoder_length=5, max_prediction_length=3),
                loss=MAE(),
            ),
        ]
        default_dm_cfg = {"max_encoder_length": 4, "max_prediction_length": 3}
        for param in params:
            param["datamodule_cfg"] = {
                **default_dm_cfg,
                **param.get("datamodule_cfg", {}),
            }
        return params
