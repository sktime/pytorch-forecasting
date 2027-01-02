"""Tests for the FullAttention layer."""

import pytest
import torch

from pytorch_forecasting.layers._attention import FullAttention, TriangularCausalMask


@pytest.mark.parametrize("use_efficient_attention", [False, True])
def test_causal_mask_blocks_future_positions(use_efficient_attention):
    """With mask_flag=True, outputs must not depend on future time steps."""
    torch.manual_seed(0)
    B, L, H, E = 2, 6, 2, 4
    attention = FullAttention(
        mask_flag=True,
        attention_dropout=0.0,
        use_efficient_attention=use_efficient_attention,
    )
    attention.eval()

    q = torch.randn(B, L, H, E)
    k = torch.randn(B, L, H, E)
    v = torch.randn(B, L, H, E)

    out, _ = attention(q, k, v, attn_mask=None)
    assert out.shape == (B, L, H, E)
    assert torch.isfinite(out).all()

    # changing the last time step must leave all earlier outputs unchanged
    k2, v2 = k.clone(), v.clone()
    k2[:, -1] += 10.0
    v2[:, -1] += 10.0
    out2, _ = attention(q, k2, v2, attn_mask=None)
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-5)


def test_explicit_mask_gives_zero_weight_to_masked_positions():
    """Masked positions must receive exactly zero attention weight."""
    B, L, H, E = 1, 4, 1, 3
    attention = FullAttention(
        mask_flag=True, attention_dropout=0.0, output_attention=True
    )
    x = torch.randn(B, L, H, E)
    mask = TriangularCausalMask(B, L)

    _, A = attention(x, x, x, attn_mask=mask)

    assert torch.all(A.masked_select(mask.mask) == 0)
    assert torch.allclose(A.sum(-1), torch.ones(B, H, L))
