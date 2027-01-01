"""N-HiTS v2 model for time series forecasting."""

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer

from pytorch_forecasting.metrics import MASE, Metric, QuantileLoss
from pytorch_forecasting.models.base._base_model_v2 import BaseModel
from pytorch_forecasting.models.nhits.sub_modules import NHiTS as NHiTSModule


class NHiTS_v2(BaseModel):
    """N-HiTS model for time series forecasting.

    Based on the article
    `N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting
    <https://arxiv.org/abs/2201.12886>`_.

    Parameters
    ----------
    naive_level : bool, default=True
        Whether to use a naive (last-observation) level at the start of the
        residual loop.
    shared_weights : bool, default=True
        Whether to share weights across blocks within each stack.
    activation : str, default="ReLU"
        Activation function for MLP layers.
        One of ``"ReLU"``, ``"Softplus"``, ``"Tanh"``, ``"SELU"``,
        ``"LeakyReLU"``, ``"PReLU"``, ``"Sigmoid"``.
    initialization : str, default="lecun_normal"
        Weight initialisation scheme.
        One of ``"orthogonal"``, ``"he_uniform"``, ``"he_normal"``,
        ``"glorot_uniform"``, ``"glorot_normal"``, ``"lecun_normal"``.
    n_blocks : list of int, default=[1, 1, 1]
        Number of blocks per stack.
    n_layers : int or list of int, default=2
        Number of fully-connected layers per block.
        If int, the same value is used for all stacks.
        Older checkpoints used two hidden layers regardless of this setting.
        To restore those weights, pass ``n_layers=2`` and the original
        ``metadata`` to ``NHiTS_v2.load_from_checkpoint``.
    hidden_size : int, default=512
        Width of the fully-connected layers inside each block.
    pooling_sizes : list of int, optional
        Pooling kernel sizes per stack.
        Defaults to an exponential schedule derived from ``prediction_length``.
    downsample_frequencies : list of int, optional
        Downsampling factors for the forecast interpolation per stack.
        Defaults to a heuristic based on ``pooling_sizes``.
    pooling_mode : str, default="max"
        Pooling mode, one of ``"max"`` or ``"average"``.
    interpolation_mode : str, default="linear"
        Interpolation mode for the identity basis function.
        One of ``"linear"``, ``"nearest"``, or ``"cubic-<batch_size>"``.
    batch_normalization : bool, default=False
        Whether to apply batch normalisation in the MLP layers.
    dropout : float, default=0.0
        Dropout probability applied in the MLP layers.
    backcast_loss_ratio : float, default=0.0
        Weight of the backcast loss relative to the forecast loss.
        When 0, only the forecast loss is used. When greater than 0, the
        backcast weight is ``w = ratio * prediction_length / context_length``
        normalized as ``w / (w + 1)``, and the forecast receives the
        complementary weight ``1 - w / (w + 1)``. This matches the weighting
        used by the v1 ``NHiTS``.
    loss : Metric, optional
        Loss to optimise. Defaults to
        :class:`~pytorch_forecasting.metrics.MASE`.
    logging_metrics : list of nn.Module, optional
        Additional metrics logged during training and validation.
    optimizer : Optimizer or str, optional
        Optimizer used for training. Default is ``"adam"``.
    optimizer_params : dict, optional
        Parameters forwarded to the optimizer constructor.
    lr_scheduler : str, optional
        Learning rate scheduler name.
    lr_scheduler_params : dict, optional
        Parameters forwarded to the LR scheduler constructor.
    metadata : dict, optional
        Dataset metadata produced by
        :class:`~pytorch_forecasting.data.data_module\
.EncoderDecoderTimeSeriesDataModule`.
        Must contain keys ``"max_encoder_length"`` and
        ``"max_prediction_length"``.
    **kwargs
        Additional keyword arguments forwarded to
        :class:`~pytorch_forecasting.models.base._base_model_v2.BaseModel`.
    """

    @classmethod
    def _forecaster(cls):
        """Return the forecaster class for this model.

        Returns
        -------
        NHiTSForecaster : type
            Forecaster class associated with this model.
        """
        from pytorch_forecasting.models.nhits._nhits_forecaster_v2 import (
            NHiTSForecaster,
        )

        return NHiTSForecaster

    def __init__(
        self,
        naive_level: bool = True,
        shared_weights: bool = True,
        activation: str = "ReLU",
        initialization: str = "lecun_normal",
        n_blocks: list[int] | None = None,
        n_layers: int | list[int] = 2,
        hidden_size: int = 512,
        pooling_sizes: list[int] | None = None,
        downsample_frequencies: list[int] | None = None,
        pooling_mode: str = "max",
        interpolation_mode: str = "linear",
        batch_normalization: bool = False,
        dropout: float = 0.0,
        backcast_loss_ratio: float = 0.0,
        loss: Metric | None = None,
        logging_metrics: list[nn.Module] | None = None,
        optimizer: Optimizer | str | None = "adam",
        optimizer_params: dict | None = None,
        lr_scheduler: str | None = None,
        lr_scheduler_params: dict | None = None,
        metadata: dict | None = None,
        **kwargs,
    ):
        if loss is None:
            loss = MASE()

        super().__init__(
            loss=loss,
            logging_metrics=logging_metrics,
            optimizer=optimizer,
            optimizer_params=optimizer_params,
            lr_scheduler=lr_scheduler,
            lr_scheduler_params=lr_scheduler_params,
        )

        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])
        self.metadata = metadata

        self.context_length = metadata["max_encoder_length"]
        self.prediction_length = metadata["max_prediction_length"]
        n_targets = metadata["target"]
        # The number of network outputs per target is dictated by the loss:
        # a quantile loss needs one output per quantile, point losses need one.
        if isinstance(loss, QuantileLoss):
            n_outputs_per_target = len(loss.quantiles)
        else:
            n_outputs_per_target = 1
        output_size = [n_outputs_per_target] * n_targets

        if backcast_loss_ratio > 0.0 and n_outputs_per_target > 1:
            raise ValueError(
                "backcast_loss_ratio > 0 is only supported for point forecasts "
                "(one output per target). Set backcast_loss_ratio=0 to use a "
                "quantile loss."
            )
        static_size = (
            metadata["static_categorical_features"]
            + metadata["static_continuous_features"]
        )
        encoder_covariate_size = metadata["encoder_cont"]
        decoder_covariate_size = metadata["decoder_cont"]

        if n_blocks is None:
            n_blocks = [1, 1, 1]
        n_stacks = len(n_blocks)

        if pooling_sizes is None:
            pooling_sizes = np.exp2(
                np.round(
                    np.linspace(0.49, np.log2(self.prediction_length / 2), n_stacks)
                )
            )
            pooling_sizes = [max(1, int(x)) for x in pooling_sizes[::-1]]

        if downsample_frequencies is None:
            downsample_frequencies = [
                max(1, min(self.prediction_length, int(np.power(x, 1.5))))
                for x in pooling_sizes
            ]

        if isinstance(n_layers, int):
            n_layers = [n_layers] * n_stacks

        self._n_stacks = n_stacks
        self._backcast_loss_ratio = backcast_loss_ratio

        # NHiTSModule expects hidden_size as a nested list of shape
        # [n_stacks, n_layers_per_block], where each value is the MLP layer width.
        # This is different from the hidden_size parameter above, which is a single int.
        hidden_size_per_stack = [[hidden_size] * depth for depth in n_layers]

        self.model = NHiTSModule(
            context_length=self.context_length,
            prediction_length=self.prediction_length,
            # Sizes are derived from DataModule metadata so they automatically
            # reflect the actual dataset configuration. When the v2 DataModule
            # adds covariate or static feature support, these values will update
            # without any changes required here.
            output_size=output_size,
            static_size=static_size,
            encoder_covariate_size=encoder_covariate_size,
            decoder_covariate_size=decoder_covariate_size,
            static_hidden_size=hidden_size,
            n_blocks=n_blocks,
            n_layers=n_layers,
            hidden_size=hidden_size_per_stack,
            pooling_sizes=pooling_sizes,
            downsample_frequencies=downsample_frequencies,
            pooling_mode=pooling_mode,
            interpolation_mode=interpolation_mode,
            dropout=dropout,
            activation=activation,
            initialization=initialization,
            batch_normalization=batch_normalization,
            shared_weights=shared_weights,
            naive_level=naive_level,
        )

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forward pass of the NHiTS model.

        Parameters
        ----------
        x : dict[str, torch.Tensor]
            Input batch containing:

            * ``"target_past"`` : tensor of shape
              ``(batch_size, context_length, 1)``
            * ``"encoder_mask"`` : tensor of shape
              ``(batch_size, context_length, 1)`` or
              ``(batch_size, context_length)``, 1 for valid, 0 for padded
            * ``"encoder_cont"`` : tensor of shape
              ``(batch_size, context_length, n_encoder_cont)``, optional
            * ``"decoder_cont"`` : tensor of shape
              ``(batch_size, prediction_length, n_decoder_cont)``, optional
            * ``"static_categorical_features"`` : tensor of shape
              ``(batch_size, 1, n_static_cat)``, optional
            * ``"static_continuous_features"`` : tensor of shape
              ``(batch_size, 1, n_static_cont)``, optional

        Returns
        -------
        out : dict[str, torch.Tensor]
            Dictionary containing:

            * ``"prediction"`` : tensor of shape
              ``(batch_size, prediction_length, 1)``
            * ``"backcast"`` : tensor of shape
              ``(batch_size, context_length, 1)``, the reconstruction of the
              encoder window
            * ``"block_forecasts"`` : stacked block forecast contributions
            * ``"block_backcasts"`` : stacked block backcast contributions
        """
        target = x["target_past"]  # [batch, context_length, 1]
        encoder_mask = x["encoder_mask"]
        if encoder_mask.dim() == 3:
            encoder_mask = encoder_mask.squeeze(-1)  # [batch, context_length]

        # Continuous covariates: (batch, seq_len, n_features) or None.
        # NHiTSBlock guards with ``if self.encoder/decoder_covariate_size > 0``.
        encoder_x_t = x.get("encoder_cont")  # (batch, context_length, n_enc_cont)
        decoder_x_t = x.get(
            "decoder_cont"
        )  # (batch, prediction_length, n_decoder_cont)

        # Static features: concatenate categorical and continuous into
        # x_s of shape (batch, static_size).  DataModule stores them as
        # (batch, 1, n_feats), so squeeze the middle dim before cat.
        x_s = None
        st_parts = []
        for key in ("static_categorical_features", "static_continuous_features"):
            feat = x.get(key)
            if feat is not None:
                feat = feat.squeeze(1).float()  # (batch, n_feats)
                if feat.shape[-1] > 0:
                    st_parts.append(feat)
        if st_parts:
            x_s = torch.cat(st_parts, dim=-1)  # (batch, static_size)

        forecast, residual, block_forecasts, block_backcasts = self.model(
            encoder_y=target,
            encoder_mask=encoder_mask,
            encoder_x_t=encoder_x_t,
            decoder_x_t=decoder_x_t,
            x_s=x_s,
        )
        # NHiTSModule returns the residual left after all blocks have subtracted
        # their backcasts, not the reconstruction itself. Convert it the same way
        # the v1 NHiTS wrapper does, so that "backcast" is the reconstruction of
        # the encoder window and can be scored directly against the history.
        backcast = target - residual

        return {
            "prediction": forecast,
            "backcast": backcast,
            "block_forecasts": block_forecasts,
            "block_backcasts": block_backcasts,
        }

    def _call_loss(self, y_pred, target, encoder_target):
        """Evaluate ``self.loss``.

        Scale-dependent losses such as :class:`~pytorch_forecasting.metrics.MASE`
        need the encoder history to compute their scaling and are called with
        ``encoder_target``; all other losses take only prediction and target.
        """
        if isinstance(self.loss, MASE):
            return self.loss(y_pred, target, encoder_target=encoder_target)
        return self.loss(y_pred, target)

    def _compute_loss(
        self,
        x: dict[str, torch.Tensor],
        y: torch.Tensor,
        prefix: str,
    ) -> tuple[torch.Tensor, dict]:
        """Compute the combined forecast and optional backcast loss.

        Parameters
        ----------
        x : dict[str, torch.Tensor]
            Input batch, as produced by the dataloader.
        y : torch.Tensor
            Ground-truth future target of shape
            ``(batch_size, prediction_length)``.
        prefix : str
            Logging prefix, one of ``"train"``, ``"val"`` or ``"test"``.

        Returns
        -------
        loss : torch.Tensor
            Scalar loss value.
        out : dict[str, torch.Tensor]
            Raw model output from :meth:`forward`.
        """
        out = self(x)
        encoder_target = x["target_past"].squeeze(-1)  # [batch, context_length]
        forecast_loss = self._call_loss(out["prediction"], y, encoder_target)

        if self._backcast_loss_ratio > 0.0:
            # The backcast reconstructs the encoder window, so the encoder
            # target is what it is scored against. Scale-dependent losses take
            # the future target as their scaling reference here: MASE builds its
            # denominator from the scaling series concatenated with the target,
            # and v1 NHiTS pairs the encoder window with the decoder target in
            # exactly this way. Only reached for point forecasts (guarded in
            # __init__).
            backcast_loss = self._call_loss(out["backcast"], encoder_target, y)
            # Same weighting as v1 NHiTS: scale the ratio by prediction over
            # context length, normalize it, and give the forecast the
            # complementary weight.
            backcast_weight = (
                self._backcast_loss_ratio * self.prediction_length / self.context_length
            )
            backcast_weight = backcast_weight / (backcast_weight + 1)
            forecast_weight = 1 - backcast_weight
            loss = forecast_weight * forecast_loss + backcast_weight * backcast_loss
        else:
            loss = forecast_loss

        self.log(
            f"{prefix}_loss",
            loss,
            on_step=(prefix == "train"),
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        # Point logging metrics reject the quantile dimension, so log on the
        # point-reduced prediction (identity-shaped for point losses).
        self.log_metrics(self.to_prediction(out), y, prefix=prefix)
        return loss, out

    def training_step(self, batch, batch_idx):
        """Training step.

        Parameters
        ----------
        batch : tuple of (dict[str, torch.Tensor], torch.Tensor)
            Batch of data from the dataloader.
        batch_idx : int
            Index of the current batch.

        Returns
        -------
        output : dict[str, torch.Tensor]
            Dictionary with key ``"loss"``.
        """
        x, y = batch
        loss, _ = self._compute_loss(x, y, "train")
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        """Validation step.

        Parameters
        ----------
        batch : tuple of (dict[str, torch.Tensor], torch.Tensor)
            Batch of data from the dataloader.
        batch_idx : int
            Index of the current batch.

        Returns
        -------
        output : dict[str, torch.Tensor]
            Dictionary with key ``"val_loss"``.
        """
        x, y = batch
        loss, _ = self._compute_loss(x, y, "val")
        return {"val_loss": loss}

    def test_step(self, batch, batch_idx):
        """Test step.

        Overridden so the weighted forecast/backcast loss (controlled by
        ``backcast_loss_ratio``) is applied consistently with
        :meth:`training_step` and :meth:`validation_step`, rather than the
        forecast-only loss from the v2 :class:`BaseModel`.

        Parameters
        ----------
        batch : tuple of (dict[str, torch.Tensor], torch.Tensor)
            Batch of data from the dataloader.
        batch_idx : int
            Index of the current batch.

        Returns
        -------
        output : dict[str, torch.Tensor]
            Dictionary with key ``"test_loss"``.
        """
        x, y = batch
        loss, _ = self._compute_loss(x, y, "test")
        return {"test_loss": loss}
