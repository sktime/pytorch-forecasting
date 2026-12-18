"""Embedding layers used by MSGNet."""

import torch
import torch.nn as nn

from pytorch_forecasting.layers._embeddings._positional_embedding import (
    PositionalEmbedding,
)


class TokenEmbedding(nn.Module):
    """Embed input channels with a circular 1D convolution."""

    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.token_conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        nn.init.kaiming_normal_(
            self.token_conv.weight, mode="fan_in", nonlinearity="leaky_relu"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.token_conv(x.transpose(1, 2)).transpose(1, 2)


class DataEmbedding(nn.Module):
    """Combine MSGNet's value and positional embeddings."""

    def __init__(self, c_in: int, d_model: int, dropout: float, max_len: int):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))
