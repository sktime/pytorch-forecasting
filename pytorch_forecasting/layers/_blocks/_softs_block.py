"""
SOFTS Blocks for Star Aggregate-Dispatch Network.
"""

import torch
import torch.nn as nn


class STADModule(nn.Module):
    """
    Star Aggregate-Dispatch (STAD) Module for capturing inter-series dependencies.

    Uses a star-topology to aggregate all channels into a central node,
    process it via an MLP, and dispatch back — achieving O(C) cross-channel
    mixing instead of O(C²) self-attention.

    Parameters
    ----------
    d_model : int
        Embedding dimension per channel per time step.
    d_core : int
        Dimension of the central star node (information bottleneck).
    dropout : float, default=0.0
        Dropout probability inside the channel-mixing MLP.
    """

    def __init__(self, d_model: int, d_core: int, dropout: float = 0.0):
        super().__init__()
        self.channel_mixing = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.gen_weight = nn.Linear(d_model, d_core)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aggregate channel features into a star node and dispatch back.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(batch_size, n_channels, seq_len, d_model)``.

        Returns
        -------
        torch.Tensor
            Same shape as input, enriched with cross-channel context.
        """

        x_pooled = x.mean(dim=2)
        w = torch.softmax(self.gen_weight(x_pooled), dim=1)

        core_node = torch.bmm(w.transpose(1, 2), x_pooled)
        core_node = self.channel_mixing(core_node)
        dispatch_out = torch.bmm(w, core_node)

        return x + dispatch_out.unsqueeze(2)
