"""
MultiPatchFormer: Multi-Scale Patching Transformer for Time Series Forecasting.
-----------------------------------------------------------------------------

Ported from THUML Time-Series-Library (models/MultiPatchFormer.py), MIT licensed
(Copyright (c) 2021 THUML @ Tsinghua University).
"""

#################################################
# NOTE: This is an experimental implementation  #
# of MultiPatchFormer for PTF v2.               #
# It is an unstable API and subject to change.  #
#################################################

import math
from typing import Any
import warnings

import torch
import torch.nn as nn
from torch.optim import Optimizer

from pytorch_forecasting.layers import AttentionLayer, FullAttention
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.models.base._tslib_base_model_v2 import TslibBaseModel

_PATCH_SCALES: tuple[tuple[int, int, bool], ...] = (
    (8, 8, False),
    (16, 8, True),
    (24, 7, True),
    (32, 6, True),
)
_MIN_CONTEXT_LENGTH = 26


def _compute_patch_counts(seq_len: int) -> tuple[int, int, int, int]:
    """Compute output patch counts for the four fixed multi-scale Conv1d branches."""
    counts = []
    for patch_len, stride, use_pad in _PATCH_SCALES:
        effective_len = seq_len + stride if use_pad else seq_len
        counts.append((effective_len - patch_len) // stride + 1)
    return tuple(counts)  # type: ignore[return-value]


def _valid_context_lengths(max_len: int = 1024) -> list[int]:
    """Return all context lengths <= max_len where all four scales align."""
    valid = []
    for length in range(_MIN_CONTEXT_LENGTH, max_len + 1):
        counts = _compute_patch_counts(length)
        if counts[0] > 0 and len(set(counts)) == 1:
            valid.append(length)
    return valid


_VALID_CONTEXT_LENGTHS: tuple[int, ...] = tuple(_valid_context_lengths())


class _FeedForward(nn.Module):
    """Position-wise GELU feed-forward network used inside ``_Encoder``."""

    def __init__(self, d_model: int, d_hidden: int = 512):
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_hidden)
        self.linear_2 = nn.Linear(d_hidden, d_model)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear_1(x)
        x = self.activation(x)
        x = self.linear_2(x)
        return x


class _Encoder(nn.Module):
    """Temporal or channel-wise attention encoder block for MultiPatchFormer."""

    def __init__(
        self,
        d_model: int,
        mha: AttentionLayer,
        d_hidden: int,
        dropout: float = 0.0,
        channel_wise: bool = False,
    ):
        super().__init__()
        self.channel_wise = channel_wise
        if self.channel_wise:
            self.conv = nn.Conv1d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=1,
                stride=1,
                padding=0,
                padding_mode="reflect",
            )
        self.MHA = mha
        self.feedforward = _FeedForward(d_model=d_model, d_hidden=d_hidden)
        self.dropout = nn.Dropout(p=dropout)
        self.layerNormal_1 = nn.LayerNorm(d_model)
        self.layerNormal_2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = x
        q = residual
        if self.channel_wise:
            x_r = self.conv(x.permute(0, 2, 1)).transpose(1, 2)
            k = x_r
            v = x_r
        else:
            k = residual
            v = residual
        x, score = self.MHA(q, k, v, attn_mask=None)
        x = self.dropout(x)
        x = self.layerNormal_1(x + residual)

        residual = x
        x = self.feedforward(residual)
        x = self.dropout(x)
        x = self.layerNormal_2(x + residual)

        return x, score


class MultiPatchFormer(TslibBaseModel):
    """MultiPatchFormer: Multi-Scale Patching Transformer for Time Series Forecasting.

    MultiPatchFormer embeds each input variate at four fixed patch scales
    ``(patch_len, stride)`` in ``{(8, 8), (16, 8), (24, 7), (32, 6)}``,
    concatenates the resulting patch embeddings with fixed sinusoidal positional
    encodings, processes temporal dependencies with ``e_layers`` causal
    self-attention encoder blocks, aggregates across patches into a per-variate
    representation processed by a channel-wise attention block, and produces
    predictions through an 8-stage semi-autoregressive linear decoder.

    Parameters
    ----------
    loss : nn.Module
        Loss function for training step.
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
        Whether to apply per-variate instance normalisation (subtract mean,
        divide by standard deviation) before encoding and reverse it on the
        output. Set to ``False`` if the datamodule already normalises targets.
    logging_metrics : list[nn.Module] | None, default=None
        List of metrics to log during training, validation, and testing.
    optimizer : Optimizer | str | None, default='adam'
        Optimizer to use for training.
    optimizer_params : dict | None, default=None
        Parameters for the optimizer.
    lr_scheduler : str | None, default=None
        Learning rate scheduler to use.
    lr_scheduler_params : dict | None, default=None
        Parameters for the learning rate scheduler.
    metadata : dict | None, default=None
        Metadata dict injected by ``TslibDataModule``; provides
        ``context_length``, ``prediction_length``, ``n_features``, etc.

    References
    ----------
    .. [1] Naiman, I. et al. (2024). "Utilizing Patch-Based Multi-Scale
       Transformer for Multivariate Time Series Forecasting."
    .. [2] THUML Time-Series-Library MultiPatchFormer:
       https://github.com/thuml/Time-Series-Library/blob/main/models/MultiPatchFormer.py

    Notes
    -----
    **Context length constraint.** Because the four fixed patch scales must
    produce identical patch counts, only 24 context lengths satisfy the
    alignment constraint (``62-63``, ``68-71``, ``74-85``, ``88-91``, ``96``,
    ``97``; ``96`` gives 12 patches per scale).

    **Continuous features only.** Categorical variables are not supported by
    this implementation; they will be ignored if present in the datamodule.
    """

    @classmethod
    def _pkg(cls):
        """Package containing the model."""
        from pytorch_forecasting.models.multipatchformer._multipatchformer_forecaster_v2 import (  # noqa: E501
            MultiPatchFormerForecaster,
        )

        return MultiPatchFormerForecaster

    def __init__(
        self,
        loss: nn.Module,
        d_model: int = 256,
        n_heads: int = 8,
        e_layers: int = 1,
        d_ff: int = 512,
        dropout: float = 0.1,
        use_norm: bool = True,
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
            "MultiPatchFormer is an experimental model implemented on "
            "TslibBaseModel (v2). It is an unstable version and may be subject "
            "to unannounced changes. Please use with caution.",
            UserWarning,
            stacklevel=2,
        )

        self.d_model = d_model
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_ff = d_ff
        self.dropout = dropout
        self.use_norm = use_norm

        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])

        self._init_network()

    def _validate_hyperparameters(self) -> int:
        """Validate dimensions, horizon, and multi-scale patch count alignment."""
        if self.d_model <= 0 or self.d_model % 4 != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be a positive multiple of 4 so "
                "each of the four patch scales receives d_model // 4 channels."
            )
        if self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads "
                f"({self.n_heads}) for multi-head attention."
            )
        if self.e_layers < 1:
            raise ValueError(f"e_layers ({self.e_layers}) must be at least 1.")
        if self.prediction_length <= 0:
            raise ValueError(
                f"prediction_length ({self.prediction_length}) must be positive."
            )

        nearest = sorted(
            _VALID_CONTEXT_LENGTHS,
            key=lambda v: (abs(v - self.context_length), v),
        )[:5]

        if self.context_length < _MIN_CONTEXT_LENGTH:
            raise ValueError(
                f"Invalid context_length ({self.context_length}): must be at "
                f"least {_MIN_CONTEXT_LENGTH} for patch_len=32, stride=6. "
                f"Nearest valid context_length values: {nearest}."
            )

        counts = _compute_patch_counts(self.context_length)
        if counts[0] <= 0 or len(set(counts)) != 1:
            raise ValueError(
                f"Invalid context_length ({self.context_length}): the four "
                f"multi-scale patch branches produce unequal patch counts "
                f"{counts}. Nearest valid context_length values: {nearest}."
            )
        return counts[0]

    @staticmethod
    def _build_positional_encoding(patch_num: int, d_model: int) -> torch.Tensor:
        """Build fixed sinusoidal positional encoding matching TSLib's formula."""
        pe = torch.zeros(patch_num, d_model)
        for pos in range(patch_num):
            for i in range(0, d_model, 2):
                wavelength = 10000 ** ((2 * i) / d_model)
                pe[pos, i] = math.sin(pos / wavelength)
                pe[pos, i + 1] = math.cos(pos / wavelength)
        return pe.unsqueeze(0)

    def _init_network(self):
        """Initialise the MultiPatchFormer network layers."""
        if self.target_dim > 1 and not isinstance(self._loss, QuantileLoss):
            raise ValueError(
                "Multi-target point losses are not supported by MultiPatchFormer."
            )

        self.patch_num1 = self._validate_hyperparameters()

        self.enc_in = self.cont_dim + self.target_dim
        self.n_quantiles = (
            len(self._loss.quantiles) if isinstance(self._loss, QuantileLoss) else None
        )

        self.stride1, self.patch_len1 = 8, 8
        self.stride2, self.patch_len2 = 8, 16
        self.stride3, self.patch_len3 = 7, 24
        self.stride4, self.patch_len4 = 6, 32

        self.padding_patch_layer2 = nn.ReplicationPad1d((0, self.stride2))
        self.padding_patch_layer3 = nn.ReplicationPad1d((0, self.stride3))
        self.padding_patch_layer4 = nn.ReplicationPad1d((0, self.stride4))

        self.shared_MHA = nn.ModuleList(
            [
                AttentionLayer(
                    FullAttention(mask_flag=True),
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                )
                for _ in range(self.e_layers)
            ]
        )
        self.shared_MHA_ch = nn.ModuleList(
            [
                AttentionLayer(
                    FullAttention(mask_flag=True),
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                )
            ]
        )

        self.encoder_list = nn.ModuleList(
            [
                _Encoder(
                    d_model=self.d_model,
                    mha=self.shared_MHA[layer_idx],
                    d_hidden=self.d_ff,
                    dropout=self.dropout,
                    channel_wise=False,
                )
                for layer_idx in range(self.e_layers)
            ]
        )
        self.encoder_list_ch = nn.ModuleList(
            [
                _Encoder(
                    d_model=self.d_model,
                    mha=self.shared_MHA_ch[0],
                    d_hidden=self.d_ff,
                    dropout=self.dropout,
                    channel_wise=True,
                )
            ]
        )

        self.register_buffer(
            "pe", self._build_positional_encoding(self.patch_num1, self.d_model)
        )

        self.embedding_channel = nn.Conv1d(
            in_channels=self.d_model * self.patch_num1,
            out_channels=self.d_model,
            kernel_size=1,
        )

        patch_dim = self.d_model // 4
        for idx, (patch_len, stride, _) in enumerate(_PATCH_SCALES, start=1):
            setattr(
                self,
                f"embedding_patch_{idx}",
                nn.Conv1d(
                    in_channels=1,
                    out_channels=patch_dim,
                    kernel_size=patch_len,
                    stride=stride,
                ),
            )

        q_mult = self.n_quantiles if self.n_quantiles is not None else 1
        chunk = self.prediction_length // 8
        rem = self.prediction_length - 7 * chunk
        head_out = chunk * q_mult
        last_head_out = rem * q_mult

        for idx in range(1, 8):
            setattr(
                self,
                f"out_linear_{idx}",
                nn.Linear(self.d_model + (idx - 1) * head_out, head_out),
            )
        self.out_linear_8 = nn.Linear(self.d_model + 7 * head_out, last_head_out)

    def _prepare_input_data(
        self, x: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Concatenate history_cont and history_target; return target indices."""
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

        input_data = torch.cat(available_features, dim=-1)
        target_idx_tensor = (
            torch.tensor(target_indices, dtype=torch.long, device=input_data.device)
            if target_indices
            else None
        )
        return input_data, target_idx_tensor

    def _encode_patches(self, x_enc: torch.Tensor) -> torch.Tensor:
        """Apply multi-scale patching and temporal encoders."""
        batch_size, _, n_channels = x_enc.shape
        x_i = x_enc.permute(0, 2, 1)

        scale_branches = (
            (None, self.embedding_patch_1),
            (self.padding_patch_layer2, self.embedding_patch_2),
            (self.padding_patch_layer3, self.embedding_patch_3),
            (self.padding_patch_layer4, self.embedding_patch_4),
        )

        patch_embeddings = []
        for pad_layer, embed_layer in scale_branches:
            x_padded = pad_layer(x_i) if pad_layer is not None else x_i
            x_flat = x_padded.reshape(batch_size * n_channels, 1, x_padded.shape[-1])
            patch_embeddings.append(embed_layer(x_flat).permute(0, 2, 1))

        encoding_patch = torch.cat(patch_embeddings, dim=-1) + self.pe
        for encoder in self.encoder_list:
            encoding_patch = encoder(encoding_patch)[0]
        return encoding_patch

    def _decode_semi_autoregressive(self, encoding_ch: torch.Tensor) -> torch.Tensor:
        """Run the 8-stage semi-autoregressive linear output heads."""
        heads = (
            self.out_linear_1,
            self.out_linear_2,
            self.out_linear_3,
            self.out_linear_4,
            self.out_linear_5,
            self.out_linear_6,
            self.out_linear_7,
            self.out_linear_8,
        )
        head_inputs = [encoding_ch]
        forecasts = []
        for head in heads:
            forecast_k = head(torch.cat(head_inputs, dim=-1))
            forecasts.append(forecast_k)
            head_inputs.append(forecast_k)
        return torch.cat(forecasts, dim=-1)

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Forward pass of the MultiPatchFormer model.

        Parameters
        ----------
        x : dict[str, torch.Tensor]
            Batch dictionary from ``TslibDataModule``, expected to contain at
            least ``history_target`` ``(B, T, n_targets)`` and optionally
            ``history_cont`` ``(B, T, n_cont)`` and ``target_scale``.

        Returns
        -------
        dict[str, torch.Tensor]
            ``{"prediction": tensor}`` where ``tensor`` has shape
            ``(B, prediction_length, n_targets)`` for point losses, or
            ``(B, prediction_length, n_targets * n_quantiles)`` for
            ``QuantileLoss``.
        """
        input_data, target_indices = self._prepare_input_data(x)
        if input_data.shape[1] != self.context_length:
            raise ValueError(
                f"Input sequence length ({input_data.shape[1]}) does not match "
                f"configured context_length ({self.context_length})."
            )

        batch_size, _, n_channels = input_data.shape

        if self.use_norm:
            means = input_data.mean(dim=1, keepdim=True).detach()
            x_enc = input_data - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )
            x_enc = x_enc / stdev
        else:
            means = None
            stdev = None
            x_enc = input_data

        encoding_patch = self._encode_patches(x_enc)

        x_patch_c = encoding_patch.reshape(
            batch_size, n_channels, self.patch_num1 * self.d_model
        )
        x_ch = self.embedding_channel(x_patch_c.permute(0, 2, 1)).transpose(1, 2)
        encoding_1_ch = self.encoder_list_ch[0](x_ch)[0]

        raw_forecast = self._decode_semi_autoregressive(encoding_1_ch)

        if target_indices is not None:
            raw_forecast = raw_forecast[:, target_indices, :]

        if self.n_quantiles is None:
            prediction = raw_forecast.permute(0, 2, 1)
            if self.use_norm:
                means_t = (
                    means[:, :, target_indices] if target_indices is not None else means
                )
                stdev_t = (
                    stdev[:, :, target_indices] if target_indices is not None else stdev
                )
                prediction = prediction * stdev_t + means_t
        else:
            n_targets = raw_forecast.shape[1]
            dec_out = raw_forecast.reshape(
                batch_size, n_targets, self.prediction_length, self.n_quantiles
            )
            if self.use_norm:
                means_t = (
                    means[:, :, target_indices] if target_indices is not None else means
                )
                stdev_t = (
                    stdev[:, :, target_indices] if target_indices is not None else stdev
                )
                stdev_t = stdev_t.permute(0, 2, 1).unsqueeze(-1)
                means_t = means_t.permute(0, 2, 1).unsqueeze(-1)
                dec_out = dec_out * stdev_t + means_t
            prediction = dec_out.permute(0, 2, 1, 3).reshape(
                batch_size, self.prediction_length, n_targets * self.n_quantiles
            )

        if "target_scale" in x and hasattr(self, "transform_output"):
            target_scale = x["target_scale"]
            if (
                "scale" in target_scale
                and "center" in target_scale
                and target_scale["scale"].ndim == 2
                and target_scale["scale"].shape[0] == batch_size
            ):
                scale = target_scale["scale"].unsqueeze(1)
                center = target_scale["center"].unsqueeze(1)
                if scale.shape[-1] == 1 and self.target_dim > 1:
                    scale = scale.expand(-1, -1, self.target_dim)
                    center = center.expand(-1, -1, self.target_dim)
                if self.n_quantiles is not None:
                    scale = scale.repeat_interleave(self.n_quantiles, dim=-1)
                    center = center.repeat_interleave(self.n_quantiles, dim=-1)
                target_scale = {
                    **target_scale,
                    "scale": scale,
                    "center": center,
                }
            prediction = self.transform_output(prediction, target_scale)

        return {"prediction": prediction}
