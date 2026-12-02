"""MSGNet forecaster."""

from pathlib import Path
from typing import Any

from lightning.pytorch import Trainer
from torch import nn
from torch.optim import Optimizer

from pytorch_forecasting.models.base._base_forecaster import BaseForecaster


class MSGNetForecaster(BaseForecaster):
    """MSGNet forecaster (v2).

    Parameters
    ----------
    hidden_size : int, default=64
        Width of the MSGNet embeddings and graph blocks.
    d_ff : int, default=64
        Hidden width of the attention feed-forward blocks.
    n_heads : int, default=4
        Number of attention heads.
    e_layers : int, default=1
        Number of stacked scale graph blocks.
    top_k : int, default=2
        Number of dominant periods to process at each layer.
    conv_channel : int, default=16
        Width of graph-block input convolutions.
    skip_channel : int, default=16
        Width of graph propagation outputs.
    gcn_depth : int, default=2
        Number of graph propagation steps.
    dropout : float, default=0.1
        Dropout rate.
    propalpha : float, default=0.05
        Residual mixing coefficient for graph propagation.
    node_dim : int, default=8
        Dimension of the learned node embeddings.
    individual : bool, default=False
        Whether to use a separate prediction layer for each output channel.
    loss : nn.Module, optional
        Loss function used for training. Defaults to ``MAE()``.
    logging_metrics : list[nn.Module], optional
        Metrics to log during training, validation, and testing.
    optimizer : Optimizer or str, optional
        Optimizer used for training.
    optimizer_params : dict, optional
        Parameters forwarded to the optimizer constructor.
    lr_scheduler : str, optional
        Learning rate scheduler name.
    lr_scheduler_params : dict, optional
        Parameters forwarded to the scheduler constructor.
    trainer : lightning.pytorch.Trainer, optional
        See :class:`~pytorch_forecasting.models.base.BaseForecaster`.
    datamodule : TslibDataModule, optional
        Configured, data-less datamodule.
    ckpt_path : str or Path, optional
        See :class:`~pytorch_forecasting.models.base.BaseForecaster`.
    """

    _tags = {
        "info:name": "MSGNet",
        "info:compute": 2,
        "authors": ["saptadeep12"],
        "info:y_type": ["numeric"],
        "capability:exogenous": True,
        "capability:multivariate": True,
        "capability:pred_int": True,
        "capability:flexible_history_length": False,
        "capability:cold_start": False,
    }

    def __init__(
        self,
        hidden_size: int = 64,
        d_ff: int = 64,
        n_heads: int = 4,
        e_layers: int = 1,
        top_k: int = 2,
        conv_channel: int = 16,
        skip_channel: int = 16,
        gcn_depth: int = 2,
        dropout: float = 0.1,
        propalpha: float = 0.05,
        node_dim: int = 8,
        individual: bool = False,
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
        self.hidden_size = hidden_size
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.top_k = top_k
        self.conv_channel = conv_channel
        self.skip_channel = skip_channel
        self.gcn_depth = gcn_depth
        self.dropout = dropout
        self.propalpha = propalpha
        self.node_dim = node_dim
        self.individual = individual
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
        """Return the underlying MSGNet model class."""
        from pytorch_forecasting.models.msgnet._msgnet_v2 import MSGNet

        return MSGNet

    @classmethod
    def get_datamodule_cls(cls):
        """Return the data module used by MSGNet."""
        from pytorch_forecasting.data.data_module import TslibDataModule

        return TslibDataModule

    def get_model_params(self) -> dict[str, Any]:
        """Return model kwargs, resolving the default loss."""
        from pytorch_forecasting.metrics import MAE

        return dict(
            hidden_size=self.hidden_size,
            d_ff=self.d_ff,
            n_heads=self.n_heads,
            e_layers=self.e_layers,
            top_k=self.top_k,
            conv_channel=self.conv_channel,
            skip_channel=self.skip_channel,
            gcn_depth=self.gcn_depth,
            dropout=self.dropout,
            propalpha=self.propalpha,
            node_dim=self.node_dim,
            individual=self.individual,
            loss=MAE() if self.loss is None else self.loss,
            logging_metrics=self.logging_metrics,
            optimizer=self.optimizer,
            optimizer_params=self.optimizer_params,
            lr_scheduler=self.lr_scheduler,
            lr_scheduler_params=self.lr_scheduler_params,
        )

    @classmethod
    def get_test_train_params(cls):
        """Return compact parameter combinations for estimator testing."""
        from pytorch_forecasting.metrics import SMAPE, QuantileLoss

        params = [
            {},
            dict(
                hidden_size=16,
                d_ff=32,
                n_heads=4,
                e_layers=1,
                conv_channel=8,
                skip_channel=8,
                gcn_depth=1,
                node_dim=4,
                individual=True,
                logging_metrics=[SMAPE()],
            ),
            dict(
                hidden_size=16,
                d_ff=16,
                n_heads=4,
                e_layers=1,
                conv_channel=8,
                skip_channel=8,
                gcn_depth=1,
                node_dim=4,
                loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
            ),
        ]
        default_dm_cfg = {"context_length": 8, "prediction_length": 2}

        for param in params:
            datamodule_cfg = default_dm_cfg.copy()
            datamodule_cfg.update(param.get("datamodule_cfg", {}))
            param["datamodule_cfg"] = datamodule_cfg

        return params
