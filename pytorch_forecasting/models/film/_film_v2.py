"""
FiLM model for Pytorch Forecasting.
------------------------------------
"""

#################################################
# NOTE: This is an experimental implementation  #
# of FiLM model for PTF v2.                     #
# It is an unstable API and subject to change.  #
#################################################

from typing import Any
import warnings

import torch
import torch.nn as nn
from torch.optim import Optimizer

from pytorch_forecasting.layers._convolution import SpectralConv1d
from pytorch_forecasting.layers._hippo import HiPPOLegT
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.models.base._tslib_base_model_v2 import TslibBaseModel


class FiLM(TslibBaseModel):
    """FiLM: Frequency improved Legendre Memory model for forecasting.

    FiLM normalizes the input with a RevIN-style normalization, projects
    the recent history of several horizons onto Legendre polynomials with
    the HiPPO-LegT operator, filters the coefficients in the frequency
    domain with :class:`SpectralConv1d` layers, reconstructs the forecast
    horizons from the filtered coefficients and mixes the multiscale
    branches with a linear layer.

    Parameters
    ----------
    loss: nn.Module
        Loss function for training step.
    window_size: int, default=256
        Order of the HiPPO-LegT projection (number of Legendre
        polynomials).
    modes: int, default=32
        Maximum number of lowest Fourier modes kept in the spectral
        convolution layers.
    multiscale: tuple[int, ...] or list[int], default=(1, 2, 4)
        Multiples of ``prediction_length`` defining the input horizon of
        each spectral branch.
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
    [1] https://arxiv.org/abs/2205.08897
    [2] https://github.com/thuml/Time-Series-Library/blob/main/models/FiLM.py

    Notes
    -----
    [1] This implementation supports only continuous features. Categorical
        variables will be accommodated in future versions.
    [2] Only the forecasting task of the original implementation is ported.
    """

    @classmethod
    def _pkg(cls):
        """Package containing the model."""
        from pytorch_forecasting.models.film._film_forecaster_v2 import (
            FiLMForecaster,
        )

        return FiLMForecaster

    def __init__(
        self,
        loss: nn.Module,
        window_size: int = 256,
        modes: int = 32,
        multiscale: tuple[int, ...] | list[int] = (1, 2, 4),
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
            "FiLM is an experimental model implemented on TslibBaseModelV2. "
            "It is an unstable version and may be subject to unannounced changes. "
            "Please use with caution."
        )
        self.window_size = window_size
        self.modes = modes
        self.multiscale = multiscale

        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])

        self._init_network()

    def _init_network(self):
        """Initialise the FiLM model network layer components."""
        self.enc_in = self.cont_dim + self.target_dim

        self.n_quantiles = None

        if isinstance(self._loss, QuantileLoss):
            self.n_quantiles = len(self._loss.quantiles)

        # RevIN-style per-channel affine parameters
        self.affine_weight = nn.Parameter(torch.ones(1, 1, self.enc_in))
        self.affine_bias = nn.Parameter(torch.zeros(1, 1, self.enc_in))

        self.legts = nn.ModuleList(
            [
                HiPPOLegT(
                    order=self.window_size,
                    dt=1.0 / (self.prediction_length * scale),
                )
                for scale in self.multiscale
            ]
        )
        spectral_len = min(self.prediction_length, self.context_length)
        n_modes = max(1, min(self.modes, spectral_len // 2))
        self.spec_convs = nn.ModuleList(
            [
                SpectralConv1d(
                    in_channels=self.window_size,
                    out_channels=self.window_size,
                    modes=n_modes,
                )
                for _ in self.multiscale
            ]
        )
        self.mlp = nn.Linear(len(self.multiscale), 1)

        if self.n_quantiles is not None:
            self.quantile_head = nn.Linear(
                self.prediction_length,
                self.prediction_length * self.n_quantiles,
            )

    def _encoder(
        self, x: torch.Tensor, target_indices: torch.Tensor | None
    ) -> torch.Tensor:
        """Encode the input time series through the FiLM branches.

        Parameters
        ----------
        x: torch.Tensor
            Input data of shape (batch_size, context_length, n_features).
        target_indices: torch.Tensor or None
            Indices of target features to be extracted from the output.
            If None, all features are returned.

        Returns
        -------
        torch.Tensor
            Forecast of shape (batch_size, prediction_length, n_targets),
            or (batch_size, prediction_length, n_quantiles) for quantile
            losses with a single target.
        """
        # RevIN-style normalization
        means = x.mean(dim=1, keepdim=True).detach()
        x_norm = x - means
        stdev = torch.sqrt(
            torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5
        ).detach()
        x_norm = x_norm / stdev
        x_norm = x_norm * self.affine_weight + self.affine_bias

        branch_outputs = []
        for pos, scale in enumerate(self.multiscale):
            x_in = x_norm[:, -scale * self.prediction_length :]
            legt = self.legts[pos]
            # (batch, features, order, horizon)
            coeffs = legt(x_in.transpose(1, 2)).permute(1, 2, 3, 0)
            filtered = self.spec_convs[pos](coeffs)
            if self.context_length >= self.prediction_length:
                horizon_idx = self.prediction_length - 1
            else:
                horizon_idx = -1
            # (batch, features, order)
            selected = filtered.transpose(2, 3)[:, :, horizon_idx, :]
            # (batch, features, prediction_length)
            branch_outputs.append(
                selected @ legt.eval_matrix[-self.prediction_length :].T
            )

        stacked = torch.stack(branch_outputs, dim=-1)
        combined = self.mlp(stacked).squeeze(-1).transpose(1, 2)

        # RevIN-style de-normalization
        forecast = combined - self.affine_bias
        forecast = forecast / (self.affine_weight + 1e-10)
        forecast = forecast * stdev + means

        if target_indices is not None:
            forecast = forecast[:, :, target_indices]

        if self.n_quantiles is None:
            return forecast

        if forecast.shape[-1] != 1:
            raise ValueError(
                "Quantile forecasting currently only supports a single target."
            )
        batch_size = forecast.shape[0]
        return (
            self.quantile_head(forecast.transpose(1, 2))
            .transpose(1, 2)
            .reshape(batch_size, self.prediction_length, self.n_quantiles)
        )

    def _prepare_input_data(self, x: dict[str, torch.Tensor]):
        """Prepare input data and target indices for model input."""
        available_features = []
        current_idx = 0

        if "history_cont" in x and x["history_cont"].size(-1) > 0:
            available_features.append(x["history_cont"])
            current_idx += x["history_cont"].size(-1)

        if "history_target" not in x or x["history_target"].size(-1) == 0:
            raise ValueError("No target history found in the input dictionary.")

        n_targets = x["history_target"].size(-1)
        target_indices = list(range(current_idx, current_idx + n_targets))
        available_features.append(x["history_target"])

        input_data = torch.cat(available_features, dim=-1)

        target_indices = torch.tensor(
            target_indices, dtype=torch.long, device=input_data.device
        )

        return input_data, target_indices

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forward pass of the FiLM model.

        Parameters
        ----------
        x: dict[str, torch.Tensor]
            Dictionary containing input tensors.

        Returns
        -------
        dict[str, torch.Tensor]
            Dictionary containing output tensors with
            ``prediction`` of shape
            (batch_size, prediction_length, target_dim).
        """
        input_data, target_indices = self._prepare_input_data(x)

        prediction = self._encoder(input_data, target_indices)

        if "target_scale" in x and hasattr(self, "transform_output"):
            prediction = self.transform_output(prediction, x["target_scale"])

        return {"prediction": prediction}
