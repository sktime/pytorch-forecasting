"""Graph propagation convolution layers used by MSGNet."""

import torch
import torch.nn as nn


class NConv(nn.Module):
    """Propagate node features over an adjacency matrix."""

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
