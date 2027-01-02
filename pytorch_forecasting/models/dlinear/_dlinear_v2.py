"""
LTSF-DLinear model for Pytorch Forecasting.
-------------------------------------------
"""

#################################################
# NOTE: This is an experimental implementation  #
# of LTSF-DLinear model for PTF v2.             #
# It is an unstable API and subject to change.  #
#################################################

from typing import Any, Optional, Union
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer

from pytorch_forecasting.layers._decomposition import SeriesDecomposition
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.models.base._tslib_base_model_v2 import TslibBaseModel


class DLinear(TslibBaseModel):
    """
    DLinear: Decomposition Linear Model for Long-Term Time Series Forecasting.

    DLinear decomposes time series into trend and seasonal components and applies
    separate linear layers to each component. The final prediction is the sum of
    both components.

    Parameters
    ----------
    loss: nn.Module
        Loss function for training step.
    moving_avg: int , default=25
        Kernel size for moving average decomposition.
    individual: bool, default=False
        Whether to use individual linear layers for each variate (True) or
        shared layers across all variates (False).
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
    metadata: Optional[dict], default=None
        Metadata for the model from TslibDataModule.

    References
    ----------
    [1] https://arxiv.org/pdf/2205.13504
    [2] https://github.com/thuml/Time-Series-Library/blob/main/models/DLinear.py

    Notes
    -----
    [1] This implementation supports only continuous features. Categorical variables
        will be accommodated in future versions.
    """

    @classmethod
    def _forecaster(cls):
        """Forecaster containing the model."""
        from pytorch_forecasting.models.dlinear._dlinear_forecaster_v2 import (
            DLinearForecaster,
        )

        return DLinearForecaster

    def __init__(
        self,
        loss: nn.Module,
        moving_avg: int = 25,
        individual: bool = False,
        logging_metrics: list[nn.Module] | None = None,
        optimizer: Optimizer | str | None = "adam",
        optimizer_params: dict | None = None,
        lr_scheduler: str | None = None,
        lr_scheduler_params: dict | None = None,
        metadata: dict | None = None,
        **kwargs: Any,
    ):
        super().__init__(
            loss=loss,
            logging_metrics=logging_metrics,
            optimizer=optimizer,
            optimizer_params=optimizer_params,
            lr_scheduler=lr_scheduler,
            lr_scheduler_params=lr_scheduler_params,
            metadata=metadata,
        )

        warnings.warn(
            "DLinear is an experimental model implemented on TslibBaseModelV2. "
            "It is an unstable version and may be subject to unannounced changes. "
            "Please use with caution."
        )
        self.moving_avg = moving_avg
        self.individual = individual

        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])

        self._init_network()

        self.apply(self._weight_init)

    def _weight_init(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.constant_(m.weight.data, 1.0 / self.context_length)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)

    def _init_network(self):
        """
        Initialise the DLinear model network layer components.
        """

        self.enc_in = self.cont_dim + self.target_dim

        self.decomposition = SeriesDecomposition(self.moving_avg)

        self.n_quantiles = None

        if isinstance(self._loss, QuantileLoss):
            self.n_quantiles = len(self._loss.quantiles)

        output_dim = self.prediction_length

        if self.n_quantiles is not None:
            output_dim = self.prediction_length * self.n_quantiles

        if self.individual:
            self.linear_seasonal = nn.ModuleList()
            self.linear_trend = nn.ModuleList()

            for i in range(self.enc_in):
                seasonal_layer = nn.Linear(self.context_length, output_dim)
                trend_layer = nn.Linear(self.context_length, output_dim)

                self.linear_seasonal.append(seasonal_layer)
                self.linear_trend.append(trend_layer)
        else:
            self.linear_seasonal = nn.Linear(self.context_length, output_dim)
            self.linear_trend = nn.Linear(self.context_length, output_dim)

    @staticmethod
    def _try_extract_contiguous_slice(
        target_indices: torch.Tensor | list[int] | None, total_channels: int
    ) -> slice | None:
        """Convert a contiguous index tensor/list into a zero-copy Python slice."""
        if target_indices is None:
            return None
        if isinstance(target_indices, torch.Tensor):
            if target_indices.device.type != "cpu":
                return None
            n = int(target_indices.numel())
            if n == 0:
                return None
            if n == 1:
                idx = int(target_indices.item())
                return slice(idx, idx + 1)
            # Avoid device sync if possible; check monotonic contiguous range.
            first = int(target_indices[0].item())
            last = int(target_indices[-1].item())
            if last - first + 1 == n:
                expected = torch.arange(
                    first, last + 1, dtype=target_indices.dtype, device="cpu"
                )
                if torch.equal(target_indices.detach().cpu(), expected):
                    return slice(first, last + 1)
        elif isinstance(target_indices, list) and target_indices:
            first = target_indices[0]
            last = target_indices[-1]
            if target_indices == list(range(first, last + 1)):
                return slice(first, last + 1)
        return None

    @staticmethod
    def _can_use_batched_linear(layers: nn.ModuleList) -> bool:
        if not layers:
            return False
        first = layers[0]
        if type(first) is not nn.Linear:
            return False
        has_bias = first.bias is not None
        if (
            first._forward_hooks
            or first._forward_pre_hooks
            or nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
        ):
            return False
        in_f = first.in_features
        out_f = first.out_features
        for layer in layers:
            if (
                type(layer) is not nn.Linear
                or layer.in_features != in_f
                or layer.out_features != out_f
                or (layer.bias is not None) != has_bias
                or layer._forward_hooks
                or layer._forward_pre_hooks
            ):
                return False
        return True

    def _apply_channel_layers(
        self,
        x: torch.Tensor,
        layers: nn.ModuleList,
        channel_indices: list[int] | None = None,
    ) -> torch.Tensor:
        selected = (
            [layers[idx] for idx in channel_indices]
            if channel_indices is not None
            else [layers[i] for i in range(x.size(1))]
        )
        if len(selected) == 1:
            return selected[0](x[:, 0, :]).unsqueeze(1)

        # Batched GEMM eliminates per-channel slice writes and sequential autograd.
        if torch.is_grad_enabled() and self._can_use_batched_linear(selected):
            weight = torch.stack([layer.weight for layer in selected], dim=0)
            out = torch.bmm(x.transpose(0, 1), weight.transpose(1, 2)).transpose(0, 1)
            if selected[0].bias is not None:
                bias = torch.stack([layer.bias for layer in selected], dim=0)
                out = out + bias
            return out

        if not torch.is_grad_enabled() and self._can_use_batched_linear(selected):
            return torch.stack(
                [
                    F.linear(x[:, i, :], layer.weight, layer.bias)
                    for i, layer in enumerate(selected)
                ],
                dim=1,
            )

        return torch.stack(
            [layer(x[:, i, :]) for i, layer in enumerate(selected)], dim=1
        )

    def _encoder(self, x: torch.Tensor, target_indices: torch.Tensor) -> torch.Tensor:
        """
        Encoder the input time series through decompoosition and linear layers.

        Parameters
        ----------
        x: torch.Tensor
            Input data fed into the encoder.
        target_indices: torch.Tensor
            Indices of target features to be extracted from the output. If None, all features are returned.

        Returns
        -------
        output: torch.Tensor
            Encoded output tensor of shape (batch_size, prediction_length, n_features)
        """  # noqa: E501

        seasonal_init, trend_init = self.decomposition(x)
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)

        if target_indices is not None:
            # All channels are decomposed independently and projected either with
            # shared weights (individual=False) or independent per-channel weights
            # (individual=True), so selecting target channels before projection is
            # exact and avoids computing unused output channels.
            target_slice = self._try_extract_contiguous_slice(target_indices, x.size(2))
            if target_slice is not None:
                seasonal_init = seasonal_init[:, target_slice, :]
                trend_init = trend_init[:, target_slice, :]
                selected_channel_indices = (
                    list(range(target_slice.start, target_slice.stop))
                    if self.individual
                    else None
                )
            else:
                seasonal_init = seasonal_init[:, target_indices, :]
                trend_init = trend_init[:, target_indices, :]
                selected_channel_indices = (
                    [int(i) for i in target_indices.tolist()]
                    if self.individual and isinstance(target_indices, torch.Tensor)
                    else (
                        list(target_indices)
                        if self.individual and isinstance(target_indices, list)
                        else None
                    )
                )
        else:
            selected_channel_indices = None

        if self.individual:
            seasonal_output = self._apply_channel_layers(
                seasonal_init, self.linear_seasonal, selected_channel_indices
            )
            trend_output = self._apply_channel_layers(
                trend_init, self.linear_trend, selected_channel_indices
            )
        else:
            seasonal_output = self.linear_seasonal(seasonal_init)
            trend_output = self.linear_trend(trend_init)

        output = seasonal_output + trend_output

        # Keep skipped per-channel layers attached to autograd during training so
        # DDP with find_unused_parameters=False reduces all parameter buckets.
        if (
            self.individual
            and selected_channel_indices is not None
            and len(selected_channel_indices) < len(self.linear_seasonal)
            and torch.is_grad_enabled()
        ):
            selected_set = set(selected_channel_indices)
            unused_terms = []
            for idx in range(len(self.linear_seasonal)):
                if idx not in selected_set:
                    for mod_list in (self.linear_seasonal, self.linear_trend):
                        for param in mod_list[idx].parameters():
                            if param.requires_grad and param.numel() > 0:
                                unused_terms.append(param.reshape(-1)[0] * 0.0)
            if unused_terms:
                zero_anchor = torch.stack(unused_terms).sum().to(output.dtype)
                output = output + zero_anchor

        output = self._reshape_output(output)

        return output

    def _process_individual_features(
        self, seasonal_init: torch.Tensor, trend_init: torch.Tensor
    ):  # noqa: E501
        """
        Process features individually when self.individual=True.

        Parameters
        ----------
        seasonal_init: Seasonal component tensor
        trend_init: Trend component tensor

        Returns
        -------
            tuple: (seasonal_output, trend_output)
        """
        seasonal_output = self._apply_channel_layers(
            seasonal_init, self.linear_seasonal
        )
        trend_output = self._apply_channel_layers(trend_init, self.linear_trend)
        return seasonal_output, trend_output

    def _reshape_output(self, output: torch.Tensor) -> torch.Tensor:
        """
        Reshape output tensor for quantile predictions.

        Parameters
        ----------
        output: torch.Tensor
            Output tensor from the encoder, expected to be of shape
            (batch_size, n_features, prediction_length) or
            (batch_size, n_features, prediction_length, n_quantiles).
        Returns
        -------
        output: torch.Tensor
            Reshaped tensor (batch_size, prediction_length, n_quantiles)
            or (batch_size, prediction_length, n_features) if n_quantiles is None.
        """
        if self.n_quantiles is not None:
            batch_size = output.shape[0]
            output = output.reshape(
                batch_size, self.prediction_length, self.n_quantiles
            )
        else:
            output = output.permute(0, 2, 1)  # (batch, time, features)

        return output

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Forward pass of the DLinear model.

        Parameters
        ----------
        x: dict[str, torch.Tensor]
            Dictionary containing input tensors.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing output tensors. These can include
            - predictions: Prediction_output of shape (batch_size, prediction_length, target_dim)
            - attention_weights: Optionally, output attention weights
        """  # noqa: E501
        input_data, target_indices = self._prepare_input_data(x)

        prediction = self._encoder(input_data, target_indices)

        if "target_scale" in x and hasattr(self, "transform_output"):
            prediction = self.transform_output(prediction, x["target_scale"])

        return {"prediction": prediction}

    def _prepare_input_data(self, x: dict[str, torch.Tensor]):
        """Prepare input data and target indices for model input."""

        available_features = []
        target_indices = []
        current_idx = 0

        if "history_cont" in x and x["history_cont"].size(-1) > 0:
            available_features.append(x["history_cont"])
            current_idx += x["history_cont"].size(-1)

        if "history_target" in x and x["history_target"].size(-1) > 0:
            n_targets = x["history_target"].size(-1)
            target_indices = list(range(current_idx, current_idx + n_targets))
            available_features.append(x["history_target"])

        if not available_features:
            raise ValueError("No valid input features found in the input dictionary.")

        input_data = (
            available_features[0]
            if len(available_features) == 1
            else torch.cat(available_features, dim=-1)
        )

        target_indices = (
            torch.tensor(target_indices, dtype=torch.long, device=input_data.device)
            if target_indices
            else None
        )

        return input_data, target_indices
