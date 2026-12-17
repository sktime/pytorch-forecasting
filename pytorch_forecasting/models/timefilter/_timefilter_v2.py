"""
TimeFilter model for Pytorch Forecasting.
-------------------------------------------
"""

#################################################
# NOTE: This is an experimental implementation  #
# of TimeFilter model for PTF v2.               #
# It is an unstable API and subject to change.  #
#################################################

from typing import Any
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer

from pytorch_forecasting.layers import PositionalEmbedding, RevIN
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.models.base._tslib_base_model_v2 import TslibBaseModel


class TimeFilterPatchEmbed(nn.Module):
    """Non-overlapping patch embedding with sinusoidal positional encoding.

    Ports ``PatchEmbed`` from the TimeFilter implementation in TSLib,
    replacing its positional embedding with
    :class:`~pytorch_forecasting.layers.PositionalEmbedding`
    (same sinusoidal formulation).

    Parameters
    ----------
    dim: int
        Embedding dimension of each patch.
    patch_len: int
        Length of each non-overlapping patch.
    pos: bool, default=True
        Whether to add sinusoidal positional encodings to the patch
        embeddings.
    """

    def __init__(self, dim: int, patch_len: int, pos: bool = True):
        super().__init__()
        self.patch_len = patch_len
        self.patch_proj = nn.Linear(self.patch_len, dim)
        self.pos = pos
        if self.pos:
            self.pe = PositionalEmbedding(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed the flattened input into patches.

        Parameters
        ----------
        x: torch.Tensor
            Input of shape ``(batch_size, n_vars * time_steps)``.

        Returns
        -------
        torch.Tensor
            Patch embeddings of shape
            ``(batch_size, n_patches, dim)``.
        """
        # x: [B, N, P]
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)
        # x: [B, N, D]
        x = self.patch_proj(x)
        if self.pos:
            x = x + self.pe(x)
        return x


def mask_topk(x: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    """Keep-nearest-neighbour mask for the learned adjacency matrix.

    Ports ``mask_topk`` from TSLib. Entries holding the ``alpha`` fraction
    of smallest affinities are zeroed out so only the strongest
    ``(1 - alpha)`` dependencies are kept.

    Parameters
    ----------
    x: torch.Tensor
        Affinity tensor of shape ``(batch_size, n_heads, length, length)``.
    alpha: float, default=0.5
        Fraction of smallest affinities to discard.

    Returns
    -------
    torch.Tensor
        Binary keep mask of the same shape as ``x``.
    """
    k = int(alpha * x.shape[-1])
    _, topk_indices = torch.topk(x, k, dim=-1, largest=False)
    mask = torch.ones_like(x, dtype=torch.float32)
    mask.scatter_(-1, topk_indices, 0)
    return mask


class TimeFilterGCN(nn.Module):
    """Multi-head graph convolution over patch nodes.

    Ports ``GCN`` from TSLib. Each head aggregates neighbour patch
    representations with the (row-normalized) learned adjacency matrix.

    Parameters
    ----------
    dim: int
        Feature dimension of the patch representations.
    n_heads: int
        Number of attention heads.
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)
        self.n_heads = n_heads

    def forward(self, adj: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Aggregate patch representations along the learned graph.

        Parameters
        ----------
        adj: torch.Tensor
            Adjacency matrices of shape ``(batch_size, n_heads, L, L)``.
        x: torch.Tensor
            Patch representations of shape ``(batch_size, L, dim)``.

        Returns
        -------
        torch.Tensor
            Aggregated representations of shape ``(batch_size, L, dim)``.
        """
        # adj [B, H, L, L]
        batch_size, length, _ = x.shape
        x = self.proj(x).view(batch_size, length, self.n_heads, -1)
        adj = F.normalize(adj, p=1, dim=-1)
        # [B, L, H, D_]
        x = torch.einsum("bhij,bjhd->bihd", adj, x).contiguous()
        return x.view(batch_size, length, -1)


class TimeFilterMaskMoE(nn.Module):
    """Mixture-of-experts router over dependency regions.

    Ports ``mask_moe`` from TSLib. For every patch, a noisy top-p gate
    selects which of the three dependency regions (same position across
    variables, same variable across time, cross variable-time) contribute
    to the patch-specific filter mask.

    Parameters
    ----------
    n_vars: int
        Number of input variables (used to rebuild region masks when none
        are provided).
    top_p: float, default=0.5
        Cumulative probability threshold of the noisy top-p gate.
    num_experts: int, default=3
        Number of routed dependency regions.
    in_dim: int, default=96
        Length of the patch affinity rows the gate is applied to. Must match
        the total number of patches at runtime.
    """

    def __init__(
        self,
        n_vars: int,
        top_p: float = 0.5,
        num_experts: int = 3,
        in_dim: int = 96,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.n_vars = n_vars
        self.in_dim = in_dim

        self.gate = nn.Linear(self.in_dim, num_experts, bias=False)
        self.noise = nn.Linear(self.in_dim, num_experts, bias=False)
        self.noisy_gating = 1  # True
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(2)
        self.top_p = top_p

    def cv_squared(self, x: torch.Tensor) -> torch.Tensor:
        """Squared coefficient of variation, used as importance loss."""
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    def cross_entropy(self, x: torch.Tensor) -> torch.Tensor:
        """Entropy of the routing distribution, used as dynamic loss."""
        eps = 1e-10
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return -torch.mul(x, torch.log(x + eps)).sum(dim=1).mean()

    def noisy_top_k_gating(
        self, x: torch.Tensor, is_training: bool, noise_epsilon: float = 1e-2
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route each patch to dependency regions with a noisy top-p gate."""
        clean_logits = self.gate(x)
        if self.noisy_gating and is_training:
            raw_noise = self.noise(x)
            noise_stddev = self.softplus(raw_noise) + noise_epsilon
            noisy_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
            logits = noisy_logits
        else:
            logits = clean_logits

        # Convert logits to probabilities
        logits = self.softmax(logits)
        loss_dynamic = self.cross_entropy(logits)

        sorted_probs, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        mask = cumulative_probs > self.top_p

        threshold_indices = mask.long().argmax(dim=-1)
        threshold_mask = torch.nn.functional.one_hot(
            threshold_indices, num_classes=sorted_indices.size(-1)
        ).bool()
        mask = mask & ~threshold_mask

        top_p_mask = torch.zeros_like(mask)
        zero_indices = (mask == 0).nonzero(as_tuple=True)
        top_p_mask[
            zero_indices[0],
            zero_indices[1],
            sorted_indices[zero_indices[0], zero_indices[1], zero_indices[2]],
        ] = 1

        sorted_probs = torch.where(mask, 0.0, sorted_probs)
        loss_importance = self.cv_squared(sorted_probs.sum(0))
        lambda_2 = 0.1
        loss = loss_importance + lambda_2 * loss_dynamic

        return top_p_mask, loss

    def forward(
        self, x: torch.Tensor, masks: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the patch-specific filter mask.

        Parameters
        ----------
        x: torch.Tensor
            Patch affinities of shape ``(batch_size, n_heads, L, L)``.
        masks: torch.Tensor or None, default=None
            Region masks of shape ``(L, 3, L)``. Rebuilt from ``n_vars``
            when not provided, as in TSLib.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The filter mask and the auxiliary MoE balancing loss.
        """
        # x [B, H, L, L]
        batch_size, _, length, _ = x.shape
        device = x.device
        dtype = torch.float32

        mask_base = (
            torch.eye(length, device=device, dtype=dtype).unsqueeze(0).unsqueeze(0)
        )
        if self.top_p == 0.0:
            return mask_base, 0.0

        n_heads = x.shape[1]
        x = x.reshape(batch_size * n_heads, length, length)
        gates, loss = self.noisy_top_k_gating(x, self.training)
        gates = gates.reshape(batch_size, n_heads, length, -1).float()
        # [B, H, L, 3]

        if masks is None:
            masks = []
            n_patches = length // self.n_vars
            for k in range(length):
                s = (
                    (torch.arange(length) % n_patches == k % n_patches)
                    & (torch.arange(length) != k)
                ).to(dtype)
                t = (
                    (torch.arange(length) >= k // n_patches * n_patches)
                    & (torch.arange(length) < k // n_patches * n_patches + n_patches)
                ).to(dtype)
                st = torch.ones(length, dtype=dtype) - s - t
                masks.append(torch.stack([s, t, st], dim=0))
            # [L, 3, L]
            masks = torch.stack(masks, dim=0).to(device)

        mask = torch.einsum("bhli,lid->bhld", gates, masks) + mask_base

        return mask, loss


class TimeFilterGraphLearner(nn.Module):
    """Adaptive spatial-temporal graph learner.

    Ports ``GraphLearner`` from TSLib. Pairwise patch affinities are
    sparsified with a k-nearest-neighbour mask and refined with the
    patch-specific MoE filter mask.

    Parameters
    ----------
    dim: int
        Feature dimension of the patch representations (per head).
    n_vars: int
        Number of input variables.
    top_p: float, default=0.5
        Cumulative probability threshold of the MoE router.
    in_dim: int, default=96
        Total number of patches the MoE gate is sized for.
    """

    def __init__(
        self,
        dim: int,
        n_vars: int,
        top_p: float = 0.5,
        in_dim: int = 96,
    ):
        super().__init__()
        self.dim = dim
        self.proj_1 = nn.Linear(dim, dim)
        self.proj_2 = nn.Linear(dim, dim)
        self.n_vars = n_vars
        self.mask_moe = TimeFilterMaskMoE(n_vars, top_p=top_p, in_dim=in_dim)

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor | None = None,
        alpha: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Learn the patch adjacency matrix.

        Parameters
        ----------
        x: torch.Tensor
            Patch representations of shape ``(batch_size, n_heads, L, dim)``.
        masks: torch.Tensor or None, default=None
            Region masks of shape ``(L, 3, L)``.
        alpha: float, default=0.5
            Fraction of smallest affinities discarded by the KNN mask.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The filtered adjacency matrix and the auxiliary MoE loss.
        """
        # x: [B, H, L, D]
        adj = F.gelu(torch.einsum("bhid,bhjd->bhij", self.proj_1(x), self.proj_2(x)))
        adj = adj * mask_topk(adj, alpha)  # KNN
        mask, loss = self.mask_moe(adj, masks)
        adj = adj * mask

        return adj, loss  # [B, H, L, L]


class TimeFilterGraphFilter(nn.Module):
    """Graph filtering layer over patch nodes.

    Ports ``GraphFilter`` from TSLib. Applies the learned patch-specific
    filter before aggregating neighbours with a multi-head graph
    convolution.

    Parameters
    ----------
    dim: int
        Feature dimension of the patch representations.
    n_vars: int
        Number of input variables.
    n_heads: int, default=4
        Number of attention heads.
    scale: float or None, default=None
        Softmax temperature. Defaults to ``dim ** -0.5``.
    top_p: float, default=0.5
        Cumulative probability threshold of the MoE router.
    dropout: float, default=0.0
        Dropout applied to the adjacency matrix.
    in_dim: int, default=96
        Total number of patches the MoE gate is sized for.
    """

    def __init__(
        self,
        dim: int,
        n_vars: int,
        n_heads: int = 4,
        scale: float | None = None,
        top_p: float = 0.5,
        dropout: float = 0.0,
        in_dim: int = 96,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        # Kept for fidelity with upstream TSLib; not applied, same as upstream.
        self.scale = dim ** (-0.5) if scale is None else scale
        self.dropout = nn.Dropout(dropout)
        self.graph_learner = TimeFilterGraphLearner(
            self.dim // self.n_heads, n_vars, top_p, in_dim=in_dim
        )
        self.graph_conv = TimeFilterGCN(self.dim, self.n_heads)

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor | None = None,
        alpha: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Filter and aggregate the patch representations.

        Parameters
        ----------
        x: torch.Tensor
            Patch representations of shape ``(batch_size, L, dim)``.
        masks: torch.Tensor or None, default=None
            Region masks of shape ``(L, 3, L)``.
        alpha: float, default=0.5
            Fraction of smallest affinities discarded by the KNN mask.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Filtered representations and the auxiliary MoE loss.
        """
        # x: [B, L, D]
        batch_size, length, _ = x.shape

        adj, loss = self.graph_learner(
            x.reshape(batch_size, length, self.n_heads, -1).permute(0, 2, 1, 3),
            masks,
            alpha,
        )  # [B, H, L, L]

        adj = torch.softmax(adj, dim=-1)
        adj = self.dropout(adj)
        out = self.graph_conv(adj, x)
        return out, loss  # [B, L, D]


class TimeFilterGraphBlock(nn.Module):
    """Pre-norm graph block with feed-forward network.

    Ports ``GraphBlock`` from TSLib.

    Parameters
    ----------
    dim: int
        Feature dimension of the patch representations.
    n_vars: int
        Number of input variables.
    d_ff: int or None, default=None
        Feed-forward hidden dimension. Defaults to ``4 * dim``.
    n_heads: int, default=4
        Number of attention heads.
    top_p: float, default=0.5
        Cumulative probability threshold of the MoE router.
    dropout: float, default=0.0
        Dropout probability.
    in_dim: int, default=96
        Total number of patches the MoE gate is sized for.
    """

    def __init__(
        self,
        dim: int,
        n_vars: int,
        d_ff: int | None = None,
        n_heads: int = 4,
        top_p: float = 0.5,
        dropout: float = 0.0,
        in_dim: int = 96,
    ):
        super().__init__()
        self.dim = dim
        self.d_ff = dim * 4 if d_ff is None else d_ff
        self.gnn = TimeFilterGraphFilter(
            self.dim, n_vars, n_heads, top_p=top_p, dropout=dropout, in_dim=in_dim
        )
        self.norm1 = nn.LayerNorm(self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_ff, self.dim),
        )
        self.norm2 = nn.LayerNorm(self.dim)

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor | None = None,
        alpha: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply graph filtering and feed-forward refinement."""
        out, loss = self.gnn(self.norm1(x), masks, alpha)
        x = x + out
        x = x + self.ffn(self.norm2(x))
        return x, loss


class TimeFilterBackbone(nn.Module):
    """Stack of graph blocks forming the TimeFilter backbone.

    Ports ``TimeFilter_Backbone`` from TSLib.

    Parameters
    ----------
    hidden_dim: int
        Feature dimension of the patch representations.
    n_vars: int
        Number of input variables.
    d_ff: int or None, default=None
        Feed-forward hidden dimension. Defaults to ``2 * hidden_dim``.
    n_heads: int, default=4
        Number of attention heads per block.
    n_blocks: int, default=3
        Number of stacked graph blocks.
    top_p: float, default=0.5
        Cumulative probability threshold of the MoE router.
    dropout: float, default=0.0
        Dropout probability.
    in_dim: int, default=96
        Total number of patches the MoE gates are sized for.
    """

    def __init__(
        self,
        hidden_dim: int,
        n_vars: int,
        d_ff: int | None = None,
        n_heads: int = 4,
        n_blocks: int = 3,
        top_p: float = 0.5,
        dropout: float = 0.0,
        in_dim: int = 96,
    ):
        super().__init__()
        self.dim = hidden_dim
        self.d_ff = self.dim * 2 if d_ff is None else d_ff
        # graph blocks
        self.blocks = nn.ModuleList(
            [
                TimeFilterGraphBlock(
                    self.dim, n_vars, self.d_ff, n_heads, top_p, dropout, in_dim
                )
                for _ in range(n_blocks)
            ]
        )
        self.n_blocks = n_blocks

    def forward(
        self,
        x: torch.Tensor,
        masks: torch.Tensor | None = None,
        alpha: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Filter the patch embeddings through the graph blocks.

        Parameters
        ----------
        x: torch.Tensor
            Patch embeddings of shape ``(batch_size, L, hidden_dim)``.
        masks: torch.Tensor or None, default=None
            Region masks of shape ``(L, 3, L)``.
        alpha: float, default=0.5
            Fraction of smallest affinities discarded by the KNN mask.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Filtered patch embeddings and the mean auxiliary MoE loss.
        """
        # x: [B, N, T]
        moe_loss = 0.0
        for block in self.blocks:
            x, loss = block(x, masks, alpha)
            moe_loss += loss
        moe_loss /= self.n_blocks
        return x, moe_loss  # [B, N, T]


def _build_region_masks(n_total_patches: int, n_patches_per_var: int) -> torch.Tensor:
    """Build the spatial/temporal/cross dependency region masks.

    Ports ``Model._get_mask`` from TSLib. For every patch ``k``, three
    binary regions are defined over all patches: patches at the same
    within-variable position across variables (S), patches of the same
    variable across time (T), and the remaining cross variable-time
    patches (ST), excluding ``k`` itself.

    Parameters
    ----------
    n_total_patches: int
        Total number of patches across all variables.
    n_patches_per_var: int
        Number of patches per variable.

    Returns
    -------
    torch.Tensor
        Region masks of shape ``(n_total_patches, 3, n_total_patches)``.
    """
    masks = []
    for k in range(n_total_patches):
        s = (
            (torch.arange(n_total_patches) % n_patches_per_var == k % n_patches_per_var)
            & (torch.arange(n_total_patches) != k)
        ).to(torch.float32)
        t = (
            (
                torch.arange(n_total_patches)
                >= k // n_patches_per_var * n_patches_per_var
            )
            & (
                torch.arange(n_total_patches)
                < k // n_patches_per_var * n_patches_per_var + n_patches_per_var
            )
            & (torch.arange(n_total_patches) != k)
        ).to(torch.float32)
        st = torch.ones(n_total_patches, dtype=torch.float32) - s - t
        st[k] = 0.0
        masks.append(torch.stack([s, t, st], dim=0))
    return torch.stack(masks, dim=0)


class TimeFilter(TslibBaseModel):
    """TimeFilter: patch-specific spatial-temporal graph filtering.

    TimeFilter flattens all input variables into one sequence, embeds it
    into non-overlapping patches, and filters patch dependencies with a
    mixture-of-experts router over spatial, temporal and cross
    variable-time regions before forecasting with a linear head. Inputs
    are normalized with a non-affine RevIN-style normalization
    (:class:`~pytorch_forecasting.layers.RevIN`), as in the original
    implementation.

    Parameters
    ----------
    loss: nn.Module
        Loss function for training step.
    d_model: int, default=32
        Embedding dimension of each patch.
    d_ff: int, default=64
        Hidden dimension of the feed-forward networks.
    n_heads: int, default=4
        Number of attention heads per graph block. Must divide ``d_model``.
    e_layers: int, default=2
        Number of stacked graph blocks.
    patch_len: int, default=8
        Length of each non-overlapping patch. Histories shorter than a
        multiple of ``patch_len`` are zero-padded, following PatchTST.
    dropout: float, default=0.1
        Dropout probability.
    alpha: float, default=0.1
        Fraction of smallest affinities discarded by the KNN mask.
    top_p: float, default=0.5
        Cumulative probability threshold of the MoE router.
    use_pos_embed: bool, default=True
        Whether to add sinusoidal positional encodings to the patch
        embeddings.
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
    [1] https://arxiv.org/abs/2501.13041
    [2] https://github.com/thuml/Time-Series-Library/blob/main/models/TimeFilter.py
    [3] https://github.com/thuml/Time-Series-Library/blob/main/layers/TimeFilter_layers.py

    Notes
    -----
    [1] This implementation supports only continuous features. Categorical
        variables will be accommodated in future versions.
    [2] Only the forecasting task of the original implementation is ported.
    [3] The auxiliary MoE balancing loss of the backbone is not added to the
        training objective, matching the upstream ``forecast`` path which
        likewise optimizes the task loss only.
    """

    @classmethod
    def _pkg(cls):
        """Package containing the model."""
        from pytorch_forecasting.models.timefilter._timefilter_forecaster_v2 import (
            TimeFilterForecaster,
        )

        return TimeFilterForecaster

    def __init__(
        self,
        loss: nn.Module,
        d_model: int = 32,
        d_ff: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        patch_len: int = 8,
        dropout: float = 0.1,
        alpha: float = 0.1,
        top_p: float = 0.5,
        use_pos_embed: bool = True,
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
            "TimeFilter is an experimental model implemented on TslibBaseModelV2. "
            "It is an unstable version and may be subject to unannounced changes. "
            "Please use with caution."
        )
        self.d_model = d_model
        self.d_ff = d_ff
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.patch_len = patch_len
        self.dropout = dropout
        self.alpha = alpha
        self.top_p = top_p
        self.use_pos_embed = use_pos_embed

        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])

        self._init_network()

    def _init_network(self):
        """Initialise the TimeFilter model network layer components."""
        self.enc_in = self.cont_dim + self.target_dim

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"n_heads ({self.n_heads})."
            )

        self.n_quantiles = None

        if isinstance(self._loss, QuantileLoss):
            self.n_quantiles = len(self._loss.quantiles)

        # Pad the per-variable history up to a multiple of patch_len,
        # following the PatchTST convention.
        rem = self.context_length % self.patch_len
        self.pad_len = 0 if rem == 0 else self.patch_len - rem
        self.n_patches_per_var = (self.context_length + self.pad_len) // self.patch_len
        self.n_total_patches = self.enc_in * self.n_patches_per_var

        # Non-affine RevIN-style normalization, as in the original code.
        self.revin = RevIN(self.enc_in, affine=False)

        self.patch_embed = TimeFilterPatchEmbed(
            self.d_model, self.patch_len, self.use_pos_embed
        )

        self.backbone = TimeFilterBackbone(
            self.d_model,
            self.enc_in,
            self.d_ff,
            self.n_heads,
            self.e_layers,
            self.top_p,
            self.dropout,
            self.n_total_patches,
        )

        # Precompute the dependency region masks once; the buffer follows
        # the model across devices.
        self.register_buffer(
            "region_masks",
            _build_region_masks(self.n_total_patches, self.n_patches_per_var),
        )

        self.head = nn.Linear(
            self.d_model * self.n_patches_per_var, self.prediction_length
        )

        if self.n_quantiles is not None:
            self.quantile_head = nn.Linear(
                self.prediction_length,
                self.prediction_length * self.n_quantiles,
            )

    def _encoder(
        self, x: torch.Tensor, target_indices: torch.Tensor | None
    ) -> torch.Tensor:
        """Encode the input time series through the TimeFilter backbone.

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
        batch_size = x.shape[0]

        # RevIN-style normalization
        x_norm = self.revin(x, "norm")

        # Slice trailing context_length steps when a longer history is
        # provided, following FiLM.
        if x_norm.size(1) > self.context_length:
            x_norm = x_norm[:, -self.context_length :, :]

        # [B, C, T] with per-variable zero padding to a patch multiple
        x_vars = x_norm.permute(0, 2, 1)
        total_pad_len = max(0, self.context_length + self.pad_len - x_vars.size(-1))
        if total_pad_len > 0:
            x_vars = F.pad(x_vars, (0, total_pad_len))

        # Flatten variables into one sequence, as in the original code
        x_flat = x_vars.reshape(batch_size, -1)
        x_emb = self.patch_embed(x_flat)

        # The auxiliary MoE balancing loss is not optimized, matching the
        # upstream ``forecast`` path.
        x_filt, _ = self.backbone(x_emb, self.region_masks, self.alpha)

        # [B, C, pred_len]
        x_head = self.head(
            x_filt.reshape(
                batch_size,
                self.enc_in,
                self.n_patches_per_var,
                self.d_model,
            ).flatten(start_dim=-2)
        )
        forecast = self.revin(x_head.permute(0, 2, 1), "denorm")

        if target_indices is not None:
            forecast = forecast[:, :, target_indices]

        if self.n_quantiles is None:
            return forecast

        if forecast.shape[-1] != 1:
            raise ValueError(
                "Quantile forecasting currently only supports a single target."
            )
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
        """Forward pass of the TimeFilter model.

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
