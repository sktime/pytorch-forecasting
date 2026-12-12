"""
MultiPatchFormer forecaster (v2 P-layer).
"""

from pathlib import Path
from typing import Any

from lightning.pytorch import Trainer
from lightning.pytorch.core.datamodule import LightningDataModule
import numpy as np
import pandas as pd
from torch import nn
from torch.optim import Optimizer

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.models.base._base_forecaster import BaseForecaster


class MultiPatchFormerForecaster(BaseForecaster):
    """MultiPatchFormer forecaster (v2).

    High-level ``sklearn``-like wrapper for ``MultiPatchFormer``.

    Parameters
    ----------
    d_model : int, default=256
        Dimension of the multi-scale patch embeddings and hidden states.
        Must be divisible by 4 and by ``n_heads``.
    n_heads : int, default=8
        Number of attention heads in the multi-head attention blocks.
    e_layers : int, default=1
        Number of temporal encoder layers.
    d_ff : int, default=512
        Hidden dimension of the feed-forward sub-layer inside each encoder.
    dropout : float, default=0.1
        Dropout rate used inside encoder blocks.
    use_norm : bool, default=True
        Whether to apply instance normalisation inside the model.
        See ``MultiPatchFormer`` docstring for details.
    loss : nn.Module, optional
        Loss function for training step. Defaults to ``MAE()``.
    logging_metrics : list[nn.Module] | None, default=None
        List of metrics to log during training, validation, and testing.
    optimizer : Optimizer | str | None, default='adam'
        Optimizer to use for training.
    optimizer_params : dict | None, default=None
        Parameters for the optimizer.
    lr_scheduler : str | None, default=None
        Learning rate scheduler.
    lr_scheduler_params : dict | None, default=None
        Parameters for the learning rate scheduler.
    trainer : lightning.pytorch.Trainer, optional
        See :class:`~pytorch_forecasting.models.base.BaseForecaster`.
    datamodule : TslibDataModule, optional
        Configured, data-less datamodule. See
        :class:`~pytorch_forecasting.models.base.BaseForecaster`. If omitted,
        the forecaster uses a default ``context_length`` of 96, valid for
        MultiPatchFormer's patch alignment.
    ckpt_path : str or Path, optional
        See :class:`~pytorch_forecasting.models.base.BaseForecaster`.
    """

    _tags = {
        "info:name": "MultiPatchFormer",
        "info:compute": 3,
        "authors": ["Dhruv-Kumar-Singh"],
        "info:y_type": ["numeric"],
        "capability:exogenous": True,
        "capability:multivariate": True,
        "capability:pred_int": True,
        "capability:flexible_history_length": False,
        "capability:cold_start": False,
        # test_minimal_vignette uses a 40-step series, shorter than this model's
        # default context_length and minimum valid context_length of 62.
        "tests:skip_by_name": ["test_minimal_vignette"],
    }

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        e_layers: int = 1,
        d_ff: int = 512,
        dropout: float = 0.1,
        use_norm: bool = True,
        loss: nn.Module | None = None,
        logging_metrics: list[nn.Module] | None = None,
        optimizer: Optimizer | str | None = "adam",
        optimizer_params: dict | None = None,
        lr_scheduler: str | None = None,
        lr_scheduler_params: dict | None = None,
        trainer: Trainer | None = None,
        datamodule: Any = None,
        ckpt_path: str | Path | None = None,
    ):
        self.d_model = d_model
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_ff = d_ff
        self.dropout = dropout
        self.use_norm = use_norm
        self.loss = loss
        self.logging_metrics = logging_metrics
        self.optimizer = optimizer
        self.optimizer_params = optimizer_params
        self.lr_scheduler = lr_scheduler
        self.lr_scheduler_params = lr_scheduler_params
        self.trainer = trainer
        self.datamodule = datamodule
        self.ckpt_path = ckpt_path
        super().__init__(
            trainer=self.trainer,
            datamodule=self.datamodule,
            ckpt_path=self.ckpt_path,
        )

    @classmethod
    def get_cls(cls):
        """Get model class."""
        from pytorch_forecasting.models.multipatchformer._multipatchformer_v2 import (
            MultiPatchFormer,
        )

        return MultiPatchFormer

    @classmethod
    def get_datamodule_cls(cls):
        """Get the underlying DataModule class."""
        from pytorch_forecasting.data.data_module import TslibDataModule

        return TslibDataModule

    def _build_datamodule(self, data: TimeSeries) -> LightningDataModule:
        """Attach data, using a MultiPatchFormer-compatible context by default."""
        if self.datamodule is not None or self._loaded_datamodule_cfg:
            return super()._build_datamodule(data)

        dm = self.get_datamodule_cls()(context_length=96)
        return dm.with_data(data)

    def get_model_params(self) -> dict[str, Any]:
        """Kwargs for ``get_cls()``, with ``None`` sentinels resolved."""
        from pytorch_forecasting.metrics import MAE

        return dict(
            d_model=self.d_model,
            n_heads=self.n_heads,
            e_layers=self.e_layers,
            d_ff=self.d_ff,
            dropout=self.dropout,
            use_norm=self.use_norm,
            loss=MAE() if self.loss is None else self.loss,
            logging_metrics=self.logging_metrics,
            optimizer=self.optimizer,
            optimizer_params=self.optimizer_params,
            lr_scheduler=self.lr_scheduler,
            lr_scheduler_params=self.lr_scheduler_params,
        )

    @classmethod
    def get_test_dataset_from(cls, **kwargs):
        """Create synthetic ``TimeSeries`` datasets long enough for MultiPatchFormer."""
        from pytorch_forecasting.data import TimeSeries

        context_length = kwargs.get("context_length", 96)
        prediction_length = kwargs.get("prediction_length", 24)
        total_steps = max(180, context_length + prediction_length + 30)
        train_cutoff = max(140, context_length + prediction_length + 10)

        rng = np.random.default_rng(42)
        rows = []
        for group_id in (0, 1):
            for t in range(total_steps):
                target = (
                    5.0 + 0.05 * t + np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.1)
                )
                rows.append(
                    {
                        "time_idx": t,
                        "group_id": group_id,
                        "target": float(max(0.01, target)),
                        "known_feat": float(np.cos(2 * np.pi * t / 12)),
                        "unknown_feat": float(rng.normal(0, 1)),
                    }
                )
        df = pd.DataFrame(rows)

        def _make_ts(sub_df: pd.DataFrame) -> TimeSeries:
            return TimeSeries(
                data=sub_df.reset_index(drop=True),
                time="time_idx",
                target=["target"],
                group=["group_id"],
                num=["known_feat", "unknown_feat"],
                known=["known_feat"],
                unknown=["unknown_feat"],
                static=["group_id"],
            )

        return {
            "train": _make_ts(df[df["time_idx"] < train_cutoff]),
            "predict": _make_ts(df),
        }

    @classmethod
    def get_test_train_params(cls):
        """Return testing parameter settings for the trainer.

        Returns
        -------
        params : list of dict
            Each dict is a parameter configuration for constructing a test
            instance of ``MultiPatchFormerForecaster``. The first element is
            always ``{}`` to test the class defaults.
        """
        from pytorch_forecasting.metrics import SMAPE, QuantileLoss

        params = [
            {},
            dict(
                d_model=16,
                n_heads=2,
                e_layers=1,
                d_ff=32,
                dropout=0.0,
                datamodule_cfg=dict(context_length=96, prediction_length=24),
            ),
            dict(
                d_model=16,
                n_heads=2,
                e_layers=1,
                d_ff=32,
                use_norm=False,
                logging_metrics=[SMAPE()],
                datamodule_cfg=dict(context_length=96, prediction_length=8),
            ),
            dict(
                d_model=16,
                n_heads=2,
                e_layers=1,
                d_ff=32,
                loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
                datamodule_cfg=dict(context_length=96, prediction_length=24),
            ),
            dict(
                optimizer="adamw",
                lr_scheduler="cosine_annealing",
                lr_scheduler_params={"T_max": 5},
                d_model=16,
                n_heads=2,
                e_layers=1,
                d_ff=32,
            ),
        ]

        default_dm_cfg = {"context_length": 96, "prediction_length": 24}

        for param in params:
            current_dm_cfg = param.get("datamodule_cfg", {})
            param["datamodule_cfg"] = {**default_dm_cfg, **current_dm_cfg}

        return params
