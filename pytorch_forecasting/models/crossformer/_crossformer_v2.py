"""
Crossformer model for PyTorch Forecasting.
------------------------------------------
"""

#################################################
# NOTE: This is an experimental implementation  #
# of Crossformer for PyTorch Forecasting v2.    #
# It is an unstable API and subject to change.  #
#################################################

from math import ceil
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

from pytorch_forecasting.layers._attention import AttentionLayer, FullAttention
from pytorch_forecasting.layers._embeddings import PatchEmbedding
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.models.base._tslib_base_model_v2 import TslibBaseModel


class SegMerging(nn.Module):
    """Merge adjacent segments along the time dimension."""

    def __init__(self, d_model: int, win_size: int, norm_layer=nn.LayerNorm):
        super().__init__()
        self.d_model = d_model
        self.win_size = win_size
        self.linear_trans = nn.Linear(win_size * d_model, d_model)
        self.norm = norm_layer(win_size * d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D, seg_num, d_model)
        B, D, seg_num, d_model = x.shape
        pad_num = seg_num % self.win_size
        if pad_num != 0:
            pad_num = self.win_size - pad_num
            if seg_num >= pad_num:
                pad = x[:, :, -pad_num:, :]
            else:
                pad = x[:, :, -1:, :].expand(-1, -1, pad_num, -1)
            x = torch.cat([x, pad], dim=2)

        new_seg_num = x.shape[2] // self.win_size
        x = x.reshape(B, D, new_seg_num, self.win_size * d_model)
        x = self.norm(x)
        return self.linear_trans(x)


class TwoStageAttentionLayer(nn.Module):
    """Two-Stage Attention (Cross-Time + Cross-Dimension with router)."""

    def __init__(
        self,
        seg_num: int,
        factor: int,
        d_model: int,
        n_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.factor = factor

        self.time_attention = AttentionLayer(
            FullAttention(
                mask_flag=False,
                factor=factor,
                attention_dropout=dropout,
                output_attention=False,
            ),
            d_model=d_model,
            n_heads=n_heads,
        )
        self.dim_sender = AttentionLayer(
            FullAttention(
                mask_flag=False,
                factor=factor,
                attention_dropout=dropout,
                output_attention=False,
            ),
            d_model=d_model,
            n_heads=n_heads,
        )
        self.dim_receiver = AttentionLayer(
            FullAttention(
                mask_flag=False,
                factor=factor,
                attention_dropout=dropout,
                output_attention=False,
            ),
            d_model=d_model,
            n_heads=n_heads,
        )
        self.router = nn.Parameter(torch.randn(seg_num, factor, d_model))

        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)

        self.mlp1 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D, seg_num, d_model)
        B, D, seg_num, d_model = x.shape

        # Cross-Time stage
        time_in = x.reshape(B * D, seg_num, d_model)
        time_enc, _ = self.time_attention(time_in, time_in, time_in, attn_mask=None)
        dim_in = self.norm1(time_in + self.dropout(time_enc))
        dim_in = self.norm2(dim_in + self.dropout(self.mlp1(dim_in)))

        # Cross-Dimension stage
        dim_send = (
            dim_in.reshape(B, D, seg_num, d_model)
            .permute(0, 2, 1, 3)
            .reshape(B * seg_num, D, d_model)
        )
        batch_router = (
            self.router.unsqueeze(0)
            .expand(B, -1, -1, -1)
            .reshape(B * seg_num, self.factor, d_model)
        )
        dim_buffer, _ = self.dim_sender(
            batch_router, dim_send, dim_send, attn_mask=None
        )
        dim_receive, _ = self.dim_receiver(
            dim_send, dim_buffer, dim_buffer, attn_mask=None
        )
        dim_enc = self.norm3(dim_send + self.dropout(dim_receive))
        dim_enc = self.norm4(dim_enc + self.dropout(self.mlp2(dim_enc)))

        return dim_enc.reshape(B, seg_num, D, d_model).permute(0, 2, 1, 3)


class ScaleBlock(nn.Module):
    """Single scale block in the Crossformer hierarchical encoder."""

    def __init__(
        self,
        win_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        depth: int,
        dropout: float,
        seg_num: int,
        factor: int,
    ):
        super().__init__()
        self.merge_layer = (
            SegMerging(d_model, win_size, nn.LayerNorm) if win_size > 1 else None
        )
        self.encode_layers = nn.ModuleList(
            [
                TwoStageAttentionLayer(
                    seg_num=seg_num,
                    factor=factor,
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merge_layer is not None:
            x = self.merge_layer(x)
        for layer in self.encode_layers:
            x = layer(x)
        return x


class CrossformerEncoder(nn.Module):
    """Hierarchical encoder producing multi-scale representations."""

    def __init__(self, scale_blocks: list[ScaleBlock]):
        super().__init__()
        self.encode_blocks = nn.ModuleList(scale_blocks)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        encode_x = [x]
        for block in self.encode_blocks:
            x = block(x)
            encode_x.append(x)
        return encode_x


class CrossformerDecoderLayer(nn.Module):
    """Single decoder layer attending to one encoder scale."""

    def __init__(
        self,
        seg_len: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        out_seg_num: int,
        factor: int,
        output_multiplier: int = 1,
    ):
        super().__init__()
        self.self_attention = TwoStageAttentionLayer(
            seg_num=out_seg_num,
            factor=factor,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
        )
        self.cross_attention = AttentionLayer(
            FullAttention(
                mask_flag=False,
                factor=factor,
                attention_dropout=dropout,
                output_attention=False,
            ),
            d_model=d_model,
            n_heads=n_heads,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.linear_pred = nn.Linear(d_model, seg_len * output_multiplier)
        self.seg_len = seg_len
        self.output_multiplier = output_multiplier

    def forward(
        self, x: torch.Tensor, cross: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, D, out_seg_num, d_model), cross: (B, D, enc_seg_num, d_model)
        B, D, out_seg_num, d_model = x.shape
        x = self.self_attention(x)

        x_flat = x.reshape(B * D, out_seg_num, d_model)
        cross_flat = cross.reshape(B * D, cross.shape[2], d_model)

        tmp, _ = self.cross_attention(x_flat, cross_flat, cross_flat, attn_mask=None)
        x_flat = self.norm1(x_flat + self.dropout(tmp))
        y = self.norm2(x_flat + self.dropout(self.mlp(x_flat)))

        dec_output = y.reshape(B, D, out_seg_num, d_model)
        layer_predict = self.linear_pred(dec_output)
        # (B, D, out_seg_num, seg_len * M) -> (B, out_seg_num * seg_len, D, M)
        layer_predict = layer_predict.reshape(
            B, D, out_seg_num * self.seg_len, self.output_multiplier
        ).permute(0, 2, 1, 3)
        return dec_output, layer_predict


class CrossformerDecoder(nn.Module):
    """Multi-scale decoder summing predictions across encoder scales."""

    def __init__(self, layers: list[CrossformerDecoderLayer]):
        super().__init__()
        self.decode_layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, cross: list[torch.Tensor]) -> torch.Tensor:
        final_predict = None
        for i, layer in enumerate(self.decode_layers):
            x, layer_predict = layer(x, cross[i])
            final_predict = (
                layer_predict
                if final_predict is None
                else final_predict + layer_predict
            )
        return final_predict


class Crossformer(TslibBaseModel):
    """
    Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate
    Time Series Forecasting.

    Parameters
    ----------
    loss : nn.Module
        Loss function for training step.
    seg_len : int, default=6
        Segment length for Dimension-Segment-Wise (DSW) embedding.
    win_size : int, default=2
        Window size for hierarchical segment merging in the encoder.
    factor : int, default=10
        Number of router vectors in the Cross-Dimension attention stage.
    d_model : int, default=64
        Dimension of the model embeddings.
    d_ff : int, default=128
        Hidden dimension of the feed-forward networks.
    n_heads : int, default=4
        Number of attention heads.
    e_layers : int, default=2
        Number of hierarchical encoder layers.
    dropout : float, default=0.1
        Dropout probability.
    logging_metrics : list[nn.Module] | None, default=None
        List of metrics to log during training, validation and testing.
    optimizer : Optimizer | str | None, default="adam"
        Optimizer used for training.
    optimizer_params : dict | None, default=None
        Parameters passed to the optimizer.
    lr_scheduler : str | None, default=None
        Learning rate scheduler utilised.
    lr_scheduler_params : dict | None, default=None
        Parameters passed to the learning rate scheduler.
    metadata : dict | None, default=None
        Metadata for the model from TslibDataModule.

    References
    ----------
    [1] Crossformer: Transformer Utilizing Cross-Dimension Dependency for
        Multivariate Time Series Forecasting (ICLR 2023,
        https://openreview.net/forum?id=vSVLM2j9eie).
    [2] https://github.com/thuml/Time-Series-Library/blob/main/models/Crossformer.py
    """

    @classmethod
    def _pkg(cls):
        """Package containing the model."""
        from pytorch_forecasting.models.crossformer._crossformer_forecaster_v2 import (
            CrossformerForecaster,
        )

        return CrossformerForecaster

    def __init__(
        self,
        loss: nn.Module,
        seg_len: int = 6,
        win_size: int = 2,
        factor: int = 10,
        d_model: int = 64,
        d_ff: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        dropout: float = 0.1,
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

        self.seg_len = seg_len
        self.win_size = win_size
        self.factor = factor
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.dropout = dropout

        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])

        self._init_network()

    def _init_network(self):
        """Initialize the Crossformer network components."""
        self.enc_in = self.cont_dim + self.target_dim

        self.pad_in_len = ceil(self.context_length / self.seg_len) * self.seg_len
        self.pad_out_len = ceil(self.prediction_length / self.seg_len) * self.seg_len
        self.in_seg_num = self.pad_in_len // self.seg_len
        self.out_seg_num = self.pad_out_len // self.seg_len
        self.in_len_add = self.pad_in_len - self.context_length

        self.n_quantiles = None
        output_multiplier = 1
        if isinstance(self._loss, QuantileLoss):
            self.n_quantiles = len(self._loss.quantiles)
            output_multiplier = self.n_quantiles

        self.enc_value_embedding = PatchEmbedding(
            d_model=self.d_model,
            patch_len=self.seg_len,
            stride=self.seg_len,
            padding=self.in_len_add,
            dropout=0.0,
        )
        self.enc_pos_embedding = nn.Parameter(
            torch.randn(1, self.enc_in, self.in_seg_num, self.d_model)
        )
        self.pre_norm = nn.LayerNorm(self.d_model)

        # Build hierarchical encoder blocks tracking exact segment count per scale
        scale_blocks = []
        curr_seg_num = self.in_seg_num
        for layer_idx in range(self.e_layers):
            block_win = 1 if layer_idx == 0 else self.win_size
            if block_win > 1:
                curr_seg_num = ceil(curr_seg_num / block_win)
            scale_blocks.append(
                ScaleBlock(
                    win_size=block_win,
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    depth=1,
                    dropout=self.dropout,
                    seg_num=curr_seg_num,
                    factor=self.factor,
                )
            )
        self.encoder = CrossformerEncoder(scale_blocks)

        self.dec_pos_embedding = nn.Parameter(
            torch.randn(1, self.enc_in, self.out_seg_num, self.d_model)
        )
        self.decoder = CrossformerDecoder(
            [
                CrossformerDecoderLayer(
                    seg_len=self.seg_len,
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_ff=self.d_ff,
                    dropout=self.dropout,
                    out_seg_num=self.out_seg_num,
                    factor=self.factor,
                    output_multiplier=output_multiplier,
                )
                for _ in range(self.e_layers + 1)
            ]
        )

    def _prepare_input_data(self, x: dict[str, torch.Tensor]):
        """Prepare input data and target indices for model input."""
        for key in ("history_cat", "future_cat", "static_categorical_features"):
            val = x.get(key)
            if (
                val is not None
                and hasattr(val, "ndim")
                and val.ndim > 0
                and val.size(-1) > 0
            ):
                raise ValueError(
                    "Crossformer supports continuous covariates only; "
                    "categorical covariates are not supported."
                )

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
        """Forward pass of the Crossformer model."""
        input_data, target_indices = self._prepare_input_data(x)
        B, L, D = input_data.shape
        enc_in = self.enc_value_embedding(
            input_data.permute(0, 2, 1).reshape(B * D, 1, L)
        )
        enc_in = enc_in.reshape(B, D, self.in_seg_num, self.d_model)
        enc_in = self.pre_norm(enc_in + self.enc_pos_embedding)
        enc_out = self.encoder(enc_in)

        dec_in = self.dec_pos_embedding.expand(B, -1, -1, -1)
        # (B, pad_out_len, enc_in, output_multiplier)
        dec_out = self.decoder(dec_in, enc_out)
        dec_out = dec_out[:, -self.prediction_length :, target_indices, :]

        if self.n_quantiles is None:
            prediction = dec_out.squeeze(-1)
        else:
            if dec_out.shape[2] != 1:
                raise ValueError(
                    "Quantile forecasting currently only supports a single target."
                )
            prediction = dec_out.squeeze(2)

        if "target_scale" in x and hasattr(self, "transform_output"):
            prediction = self.transform_output(prediction, x["target_scale"])

        return {"prediction": prediction}
