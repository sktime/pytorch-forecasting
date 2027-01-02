"""Tests for STADModule and SOFTSEncoderLayer."""

import pytest
import torch

from pytorch_forecasting.layers._blocks._softs_block import STADModule
from pytorch_forecasting.layers._encoders._softs_encoder import SOFTSEncoderLayer


def _reference_stad(module: STADModule, x: torch.Tensor) -> torch.Tensor:
    """Original STAD formulation using einsum and explicit sequence repeat."""
    _, _, seq_len, _ = x.shape
    w = torch.softmax(module.gen_weight(x).mean(dim=2), dim=1)
    x_pooled = x.mean(dim=2)
    core_node = torch.einsum("bcd,bce->bed", x_pooled, w)
    core_node = module.channel_mixing(core_node)
    dispatch_out = torch.einsum("bed,bce->bcd", core_node, w)
    return x + dispatch_out.unsqueeze(2).repeat(1, 1, seq_len, 1)


@pytest.mark.parametrize(
    "shape,d_model,d_core",
    [
        ((2, 5, 8), 16, 12),
        ((1, 1, 1), 8, 4),
        ((3, 7, 13), 32, 32),
    ],
)
def test_stad_module_matches_reference_forward_and_backward(shape, d_model, d_core):
    """Optimized STADModule matches reference outputs and gradients."""
    torch.manual_seed(0)
    module_opt = STADModule(d_model=d_model, d_core=d_core, dropout=0.0)
    module_ref = STADModule(d_model=d_model, d_core=d_core, dropout=0.0)
    module_ref.load_state_dict(module_opt.state_dict())

    x_opt = torch.randn(*shape, d_model, requires_grad=True)
    x_ref = x_opt.detach().clone().requires_grad_(True)

    out_opt = module_opt(x_opt)
    out_ref = _reference_stad(module_ref, x_ref)

    assert out_opt.shape == x_opt.shape
    assert torch.allclose(out_opt, out_ref, atol=1e-5, rtol=1e-5)

    grad_out = torch.randn_like(out_opt)
    out_opt.backward(grad_out)
    out_ref.backward(grad_out)

    assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (name, p_opt), (_, p_ref) in zip(
        module_opt.named_parameters(), module_ref.named_parameters(), strict=True
    ):
        assert torch.allclose(
            p_opt.grad, p_ref.grad, atol=1e-5, rtol=1e-5
        ), f"Gradient mismatch for {name}"


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_stad_module_dtypes(dtype):
    """STADModule preserves floating-point dtypes."""
    module = STADModule(d_model=16, d_core=8, dropout=0.0).to(dtype)
    x = torch.randn(2, 4, 6, 16, dtype=dtype)
    out = module(x)
    assert out.dtype == dtype
    assert out.shape == x.shape


def test_softs_encoder_layer_forward():
    """SOFTSEncoderLayer runs cleanly with optimized STADModule."""
    layer = SOFTSEncoderLayer(d_model=16, d_core=8, d_ff=32, dropout=0.0)
    x = torch.randn(2, 5, 10, 16, requires_grad=True)
    out = layer(x)
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None
