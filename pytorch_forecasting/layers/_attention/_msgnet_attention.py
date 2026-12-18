"""Self-attention layer used by MSGNet."""

import torch
import torch.nn as nn

from pytorch_forecasting.layers._attention._full_attention import FullAttention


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
        self.inner_attention = FullAttention(
            attention_dropout=dropout,
            use_finfo_mask=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, length, _ = x.shape
        queries = self.query_projection(x).view(batch_size, length, self.n_heads, -1)
        keys = self.key_projection(x).view(batch_size, length, self.n_heads, -1)
        values = self.value_projection(x).view(batch_size, length, self.n_heads, -1)
        attended, _ = self.inner_attention(queries, keys, values, attn_mask=None)
        return self.out_projection(attended.reshape(batch_size, length, -1))
