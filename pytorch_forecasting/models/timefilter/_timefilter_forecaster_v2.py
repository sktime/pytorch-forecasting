"""
TimeFilter forecaster.
"""

from pathlib import Path
from typing import Any

from lightning.pytorch import Trainer
from torch import nn
from torch.optim import Optimizer

from pytorch_forecasting.models.base._base_forecaster import BaseForecaster


class TimeFilterForecaster(BaseForecaster):
    """TimeFilter forecaster (v2).

    Parameters
    ----------
    d_model: int, default=32
        Embedding dimension of each patch.
    d_ff: int, default=64
        Hidden dimension of the feed-forward networks.
    n_heads: int, default=4
        Number of attention heads per graph block. Must divide ``d_model``.
    e_layers: int, default=2
        Number of stacked graph blocks.
    patch_len: int, default=8
        Length of each non-overlapping patch. Histories shorter than a
        multiple of ``patch_len`` are zero-padded, following PatchTST.
    dropout: float, default=0.1
        Dropout probability.
    alpha: float, default=0.1
        Fraction of smallest affinities discarded by the KNN mask.
    top_p: float, default=0.5
        Cumulative probability threshold of the MoE router.
    use_pos_embed: bool, default=True
        Whether to add sinusoidal positional encodings to the patch
        embeddings.
    loss: nn.Module, optional
        Loss function for training step. Defaults to ``MAE()``.
    logging_metrics: Optional[list[nn.Module]], default=None
        List of metrics to log during training, validation, and testing.
    optimizer: Optional[Union[Optimizer, str]], default='adam'
        Optimizer to use for training.
    optimizer_params: Optional[dict], default=None
        Parameters for the optimizer.
    lr_scheduler: Optional[str], default=None
        Learning rate scheduler to use.
    lr_scheduler_params: Optional[dict], default=None
        Parameters for the learning rate scheduler.
    trainer : lightning.pytorch.Trainer, optional
        See :class:`~pytorch_forecasting.models.base.BaseForecaster`.
    datamodule : TslibDataModule, optional
        Configured, data-less datamodule. See
        :class:`~pytorch_forecasting.models.base.BaseForecaster`.
    ckpt_path : str or Path, optional
        See :class:`~pytorch_forecasting.models.base.BaseForecaster`.
    """

    _tags = {
        "info:name": "TimeFilter",
        "info:compute": 2,
        "authors": ["thuml"],
        "info:y_type": ["numeric"],
        "capability:exogenous": True,
        "capability:multivariate": True,
        "capability:pred_int": True,
        "capability:flexible_history_length": True,
        "capability:cold_start": False,
    }

    def __init__(
        self,
        d_model: int = 32,
        d_ff: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        patch_len: int = 8,
        dropout: float = 0.1,
        alpha: float = 0.1,
        top_p: float = 0.5,
        use_pos_embed: bool = True,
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
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.patch_len = patch_len
        self.dropout = dropout
        self.alpha = alpha
        self.top_p = top_p
        self.use_pos_embed = use_pos_embed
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
            trainer=self.trainer, datamodule=self.datamodule, ckpt_path=self.ckpt_path
        )

    @classmethod
    def get_cls(cls):
        """Get model class."""
        from pytorch_forecasting.models.timefilter._timefilter_v2 import TimeFilter

        return TimeFilter

    @classmethod
    def get_datamodule_cls(cls):
        """Get the underlying DataModule class."""
        from pytorch_forecasting.data.data_module import TslibDataModule

        return TslibDataModule

    def get_model_params(self) -> dict[str, Any]:
        """Kwargs for ``get_cls()``, with ``None`` sentinels resolved."""
        from pytorch_forecasting.metrics import MAE

        return dict(
            d_model=self.d_model,
            d_ff=self.d_ff,
            n_heads=self.n_heads,
            e_layers=self.e_layers,
            patch_len=self.patch_len,
            dropout=self.dropout,
            alpha=self.alpha,
            top_p=self.top_p,
            use_pos_embed=self.use_pos_embed,
            loss=MAE() if self.loss is None else self.loss,
            logging_metrics=self.logging_metrics,
            optimizer=self.optimizer,
            optimizer_params=self.optimizer_params,
            lr_scheduler=self.lr_scheduler,
            lr_scheduler_params=self.lr_scheduler_params,
        )

    @classmethod
    def get_test_train_params(cls):
        """Return testing parameter settings for the trainer.

        Returns
        -------
        params : list of dict
            Parameters to create testing instances of the class.
            Each dict is passed as keyword arguments to the forecaster.
            The key ``"datamodule_cfg"`` inside each dict is forwarded to
            the datamodule constructor.
        """
        import torch.nn as nn

        from pytorch_forecasting.metrics import SMAPE, QuantileLoss

        params = [
            {},
            dict(d_model=16, e_layers=1),
            dict(d_model=16, patch_len=4),
            dict(
                d_model=16,
                logging_metrics=[SMAPE()],
            ),
            dict(
                d_model=16,
                loss=nn.MSELoss(),
            ),
            dict(
                d_model=16,
                patch_len=4,
                datamodule_cfg=dict(context_length=16, prediction_length=4),
            ),
            dict(
                d_model=16,
                loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
            ),
            dict(
                d_model=16,
                datamodule_cfg=dict(
                    context_length=12,
                    prediction_length=3,
                    add_relative_time_idx=False,
                ),
            ),
            dict(
                optimizer="adamw",
                loss=nn.HuberLoss(),
                lr_scheduler="cosine_annealing",
                lr_scheduler_params={"T_max": 5},
            ),
            dict(
                optimizer="adagrad",
                optimizer_params={"lr": 1e-3},
            ),
        ]

        default_dm_cfg = {"context_length": 12, "prediction_length": 4}

        for param in params:
            current_dm_cfg = param.get("datamodule_cfg", {})
            dm_cfg = default_dm_cfg.copy()
            dm_cfg.update(current_dm_cfg)
            param["datamodule_cfg"] = dm_cfg

        return params
