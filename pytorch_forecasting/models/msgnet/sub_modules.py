"""Building blocks for MSGNet."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class PositionalEmbedding(nn.Module):
    """Fixed sinusoidal positional embeddings."""

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        positional_encoding = torch.zeros(max_len, d_model)
        positional_encoding[:, 0::2] = torch.sin(position * div_term)
        positional_encoding[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("positional_encoding", positional_encoding.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.positional_encoding[:, : x.size(1)]


class DataEmbedding(nn.Module):
    """Combine MSGNet's value and positional embeddings."""

    def __init__(self, c_in: int, d_model: int, dropout: float, max_len: int):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


class Predict(nn.Module):
    """Project each output channel from context length to prediction length."""

    def __init__(
        self,
        individual: bool,
        c_out: int,
        seq_len: int,
        pred_len: int,
        dropout: float,
    ):
        super().__init__()
        self.individual = individual
        self.c_out = c_out
        if individual:
            self.seq2pred = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(c_out)]
            )
            self.dropout = nn.ModuleList([nn.Dropout(dropout) for _ in range(c_out)])
        else:
            self.seq2pred = nn.Linear(seq_len, pred_len)
            self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.individual:
            return self.dropout(self.seq2pred(x))
        return torch.stack(
            [self.dropout[i](self.seq2pred[i](x[:, i, :])) for i in range(self.c_out)],
            dim=1,
        )


class FullAttention(nn.Module):
    """Causal full attention used inside each MSGNet scale."""

    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> torch.Tensor:
        _, query_length, _, key_size = queries.shape
        key_length = keys.shape[1]
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        scores = scores / math.sqrt(key_size)

        causal_mask = torch.triu(
            torch.ones(
                query_length,
                key_length,
                dtype=torch.bool,
                device=queries.device,
            ),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, torch.finfo(scores.dtype).min)
        attention = self.dropout(torch.softmax(scores, dim=-1))
        return torch.einsum("bhls,bshd->blhd", attention, values)


class SelfAttention(nn.Module):
    """Multi-head self-attention for MSGNet scale blocks."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        head_size = d_model // n_heads
        self.query_projection = nn.Linear(d_model, head_size * n_heads)
        self.key_projection = nn.Linear(d_model, head_size * n_heads)
        self.value_projection = nn.Linear(d_model, head_size * n_heads)
        self.out_projection = nn.Linear(head_size * n_heads, d_model)
        self.n_heads = n_heads
        self.inner_attention = FullAttention(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, length, _ = x.shape
        queries = self.query_projection(x).view(batch_size, length, self.n_heads, -1)
        keys = self.key_projection(x).view(batch_size, length, self.n_heads, -1)
        values = self.value_projection(x).view(batch_size, length, self.n_heads, -1)
        attended = self.inner_attention(queries, keys, values)
        return self.out_projection(attended.reshape(batch_size, length, -1))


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


class NConv(nn.Module):
    """Propagate node features over a learned adjacency matrix."""

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        return torch.einsum("ncwl,vw->ncvl", x, adjacency).contiguous()


class ConvLinear(nn.Module):
    """Pointwise convolution used by graph propagation."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.mlp = nn.Conv2d(c_in, c_out, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class MixProp(nn.Module):
    """Mix graph-propagated features across multiple propagation depths."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        gdep: int,
        alpha: float,
    ):
        super().__init__()
        self.nconv = NConv()
        self.mlp = ConvLinear((gdep + 1) * c_in, c_out)
        self.gdep = gdep
        self.alpha = alpha

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        adjacency = adjacency + torch.eye(adjacency.size(0), device=x.device)
        degree = adjacency.sum(1)
        normalized_adjacency = adjacency / degree.unsqueeze(-1)
        hidden = x
        propagated = [hidden]
        for _ in range(self.gdep):
            hidden = self.alpha * x + (1 - self.alpha) * self.nconv(
                hidden, normalized_adjacency
            )
            propagated.append(hidden)
        return self.mlp(torch.cat(propagated, dim=1))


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
