"""MSGNet model for PyTorch Forecasting v2."""

import torch
import torch.nn as nn
from torch.optim import Optimizer

from pytorch_forecasting.layers import DataEmbedding, Predict, ScaleGraphBlock
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.models.base._tslib_base_model_v2 import TslibBaseModel


class MSGNet(TslibBaseModel):
    """Multi-Scale Graph Neural Network for time series forecasting.

    This implementation ports the forecasting path of MSGNet from the
    Time-Series-Library. It uses learned channel graphs and dominant-period
    attention blocks to encode the historical target and continuous features.

    Parameters
    ----------
    loss : nn.Module
        Loss function used for training.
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
    metadata : dict, optional
        Dataset metadata from
        :class:`~pytorch_forecasting.data.data_module.TslibDataModule`.

    Notes
    -----
    Multi-target training is not supported because v2's ``MultiHorizonMetric.update``
    unpacks a two-target list as ``(target, weight)``, although raw forward output for
    multiple targets is supported.

    References
    ----------
    [1] https://github.com/thuml/Time-Series-Library/blob/main/models/MSGNet.py
    """

    @classmethod
    def _pkg(cls):
        """Return the package class associated with this model."""
        from pytorch_forecasting.models.msgnet._msgnet_forecaster_v2 import (
            MSGNetForecaster,
        )

        return MSGNetForecaster

    def __init__(
        self,
        loss: nn.Module,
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
        logging_metrics: list[nn.Module] | None = None,
        optimizer: Optimizer | str | None = "adam",
        optimizer_params: dict | None = None,
        lr_scheduler: str | None = None,
        lr_scheduler_params: dict | None = None,
        metadata: dict | None = None,
    ):
        if metadata is None:
            raise ValueError("metadata is required")

        super().__init__(
            loss=loss,
            logging_metrics=logging_metrics,
            optimizer=optimizer,
            optimizer_params=optimizer_params,
            lr_scheduler=lr_scheduler,
            lr_scheduler_params=lr_scheduler_params,
            metadata=metadata,
        )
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
        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])
        self._init_network()

    def _init_network(self):
        """Initialize the MSGNet embedding, graph blocks, and prediction head."""
        if self.context_length < 2:
            raise ValueError("MSGNet requires a context length of at least two.")
        if self.e_layers < 1:
            raise ValueError("e_layers must be at least one.")
        if self.hidden_size < self.target_dim:
            raise ValueError(
                "hidden_size must be greater than or equal to the target dimension."
            )
        if self.n_heads < 1 or self.hidden_size % self.n_heads != 0:
            raise ValueError("hidden_size must be divisible by a positive n_heads.")

        self.enc_in = self.cont_dim + self.target_dim
        self.n_quantiles = (
            len(self._loss.quantiles) if isinstance(self._loss, QuantileLoss) else None
        )
        output_channels = self.target_dim * (self.n_quantiles or 1)

        self.enc_embedding = DataEmbedding(
            self.enc_in,
            self.hidden_size,
            self.dropout,
            self.context_length,
        )
        self.model = nn.ModuleList(
            [
                ScaleGraphBlock(
                    seq_len=self.context_length,
                    c_out=self.target_dim,
                    d_model=self.hidden_size,
                    d_ff=self.d_ff,
                    n_heads=self.n_heads,
                    top_k=self.top_k,
                    conv_channel=self.conv_channel,
                    skip_channel=self.skip_channel,
                    gcn_depth=self.gcn_depth,
                    dropout=self.dropout,
                    propalpha=self.propalpha,
                    node_dim=self.node_dim,
                )
                for _ in range(self.e_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        self.projection = nn.Linear(self.hidden_size, output_channels)
        self.seq2pred = Predict(
            self.individual,
            output_channels,
            self.context_length,
            self.prediction_length,
            self.dropout,
        )

    def to_prediction(self, out: dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        prediction = out["prediction"]
        if isinstance(self._loss, QuantileLoss) and prediction.ndim in (3, 4):
            quantile_index = min(
                range(len(self._loss.quantiles)),
                key=lambda i: abs(self._loss.quantiles[i] - 0.5),
            )
            return prediction[..., quantile_index]

        return super().to_prediction(out, **kwargs)

    def _prepare_input_data(
        self, x: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Combine historical continuous covariates and target values."""
        features = []
        if "history_cont" in x and x["history_cont"].size(-1) > 0:
            features.append(x["history_cont"])

        if "history_target" in x:
            history_target = x["history_target"]
            if isinstance(history_target, (list, tuple)):
                history_target = torch.stack(history_target, dim=-1)
            if history_target.ndim == 2:
                history_target = history_target.unsqueeze(-1)
            if history_target.size(-1) != self.target_dim:
                raise ValueError(
                    "The number of historical target channels does not match "
                    "the model metadata."
                )
            target_start = sum(feature.size(-1) for feature in features)
            features.append(history_target)
        else:
            raise ValueError("MSGNet requires `history_target` in its input.")

        if not features:
            raise ValueError("MSGNet requires historical continuous input.")
        input_data = torch.cat(features, dim=-1)
        if input_data.size(-1) != self.enc_in:
            raise ValueError(
                f"MSGNet was initialized for {self.enc_in} input channels, but the "
                f"batch contains {input_data.size(-1)}."
            )

        target_indices = torch.arange(
            target_start,
            target_start + self.target_dim,
            device=input_data.device,
        )
        return input_data, target_indices

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forecast the target from its history and continuous covariates."""
        input_data, target_indices = self._prepare_input_data(x)

        means = input_data.mean(dim=1, keepdim=True).detach()
        centered = input_data - means
        stdev = torch.sqrt(
            torch.var(centered, dim=1, keepdim=True, unbiased=False) + 1e-5
        )
        encoded = self.enc_embedding(centered / stdev)
        for layer in self.model:
            encoded = self.layer_norm(layer(encoded))

        prediction = self.projection(encoded).transpose(1, 2)
        prediction = self.seq2pred(prediction).transpose(1, 2)
        batch_size = prediction.shape[0]

        target_means = means.index_select(-1, target_indices)
        target_stdev = stdev.index_select(-1, target_indices)
        if self.n_quantiles is not None:
            prediction = prediction.reshape(
                batch_size,
                self.prediction_length,
                self.target_dim,
                self.n_quantiles,
            )
            prediction = prediction * target_stdev.unsqueeze(
                -1
            ) + target_means.unsqueeze(-1)
            if self.target_dim == 1:
                prediction = prediction.squeeze(2)
        else:
            prediction = prediction.reshape(
                batch_size, self.prediction_length, self.target_dim
            )
            prediction = prediction * target_stdev + target_means

        if "target_scale" in x and hasattr(self, "transform_output"):
            prediction = self.transform_output(prediction, x["target_scale"])

        return {"prediction": prediction}
