"""MSGNet scale and graph blocks."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch_forecasting.layers._attention._msgnet_attention import SelfAttention
from pytorch_forecasting.layers._convolution._msgnet_convolution import MixProp


class AttentionBlock(nn.Module):
    """Attention and feed-forward block used within each scale."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_heads: int,
        dropout: float,
        activation: str = "gelu",
    ):
        super().__init__()
        self.attention = SelfAttention(d_model, n_heads, dropout)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU() if activation == "gelu" else nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.attention(x)))
        y = self.dropout(self.activation(self.conv1(x.transpose(1, 2))))
        y = self.dropout(self.conv2(y).transpose(1, 2))
        return self.norm2(x + y)


class GraphBlock(nn.Module):
    """Learn a dynamic graph over output nodes and map it to MSGNet's hidden size."""

    def __init__(
        self,
        c_out: int,
        d_model: int,
        conv_channel: int,
        skip_channel: int,
        gcn_depth: int,
        propalpha: float,
        seq_len: int,
        node_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.nodevec1 = nn.Parameter(torch.randn(c_out, node_dim))
        self.nodevec2 = nn.Parameter(torch.randn(node_dim, c_out))
        self.start_conv = nn.Conv2d(1, conv_channel, (d_model - c_out + 1, 1))
        self.gconv = MixProp(conv_channel, skip_channel, gcn_depth, propalpha)
        self.end_conv = nn.Conv2d(skip_channel, seq_len, (1, seq_len))
        self.linear = nn.Linear(c_out, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        adjacency = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
        out = self.start_conv(x.unsqueeze(1).transpose(2, 3))
        out = self.dropout(self.gelu(self.gconv(out, adjacency)))
        out = self.end_conv(out).squeeze(-1)
        out = self.linear(out)
        return self.norm(x + out)


def fft_for_period(x: torch.Tensor, k: int) -> tuple[list[int], torch.Tensor]:
    """Find dominant non-DC periods and their per-sample amplitudes."""
    spectrum = torch.fft.rfft(x, dim=1)
    amplitudes = spectrum.abs().mean(-1)
    frequencies = amplitudes.mean(0)
    if frequencies.numel() <= 1:
        raise ValueError("MSGNet requires a context length of at least two.")
    frequencies = frequencies.clone()
    frequencies[0] = -torch.inf

    available_frequencies = frequencies.numel() - 1
    if k > available_frequencies:
        raise ValueError(
            f"top_k ({k}) exceeds the {available_frequencies} non-DC frequency "
            f"bins available for this context length."
        )

    top_indices = torch.topk(frequencies, k).indices
    periods = (x.size(1) // top_indices).tolist()
    scale_weights = amplitudes.index_select(1, top_indices)
    return periods, scale_weights


class ScaleGraphBlock(nn.Module):
    """Apply learned graph propagation and attention at dominant periods."""

    def __init__(
        self,
        seq_len: int,
        c_out: int,
        d_model: int,
        d_ff: int,
        n_heads: int,
        top_k: int,
        conv_channel: int,
        skip_channel: int,
        gcn_depth: int,
        dropout: float,
        propalpha: float,
        node_dim: int,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.top_k = top_k
        self.attention = AttentionBlock(d_model, d_ff, n_heads, dropout, "gelu")
        self.norm = nn.LayerNorm(d_model)
        self.gelu = nn.GELU()
        self.graph_blocks = nn.ModuleList(
            [
                GraphBlock(
                    c_out,
                    d_model,
                    conv_channel,
                    skip_channel,
                    gcn_depth,
                    propalpha,
                    seq_len,
                    node_dim,
                    dropout,
                )
                for _ in range(top_k)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, time_steps, channels = x.shape
        if time_steps != self.seq_len:
            raise ValueError(
                f"MSGNet expects context length {self.seq_len}, got {time_steps}."
            )

        scales, scale_weights = fft_for_period(x, self.top_k)
        results = []
        for graph_block, scale in zip(self.graph_blocks, scales):
            x = graph_block(x)
            padded_length = math.ceil(self.seq_len / scale) * scale
            if padded_length != self.seq_len:
                x_padded = F.pad(x, (0, 0, 0, padded_length - self.seq_len))
            else:
                x_padded = x
            out = x_padded.reshape(batch_size, padded_length // scale, scale, channels)
            out = out.reshape(-1, scale, channels)
            out = self.gelu(self.norm(self.attention(out)))
            out = out.reshape(batch_size, -1, scale, channels)
            out = out.reshape(batch_size, -1, channels)[:, : self.seq_len, :]
            results.append(out)

        result = torch.stack(results, dim=-1)
        scale_weights = F.softmax(scale_weights, dim=1)
        result = torch.sum(
            result * scale_weights[:, None, None, :],
            dim=-1,
        )
        return result + x
