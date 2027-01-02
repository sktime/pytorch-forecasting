"""Tests for Reverse Instance Normalization (RevIN) layer."""

import pytest
import torch

from pytorch_forecasting.layers._normalization._revin import RevIN


def _reference_revin_norm(
    layer: RevIN, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent merge-base RevIN normalization reference."""
    dim2reduce = tuple(range(1, x.ndim - 1))
    if layer.subtract_last:
        center = x[:, -1, :].unsqueeze(1)
    else:
        center = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
    stdev = torch.sqrt(
        torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + layer.eps
    ).detach()
    y = (x - center) / stdev
    if layer.affine:
        y = y * layer.affine_weight
        y = y + layer.affine_bias
    return y, center, stdev


def _reference_revin_denorm(
    layer: RevIN, x: torch.Tensor, center: torch.Tensor, stdev: torch.Tensor
) -> torch.Tensor:
    """Independent merge-base RevIN denormalization reference."""
    y = x
    if layer.affine:
        y = y - layer.affine_bias
        y = y / (layer.affine_weight + layer.eps * layer.eps)
    y = y * stdev
    y = y + center
    return y


@pytest.mark.parametrize("affine", [True, False])
@pytest.mark.parametrize("subtract_last", [False, True])
@pytest.mark.parametrize("shape", [(8, 64, 16), (4, 3, 12, 8), (8, 16)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_revin_norm_and_denorm_parity(affine, subtract_last, shape, dtype):
    if subtract_last and len(shape) < 3:
        pytest.skip("subtract_last requires a time dimension")
    torch.manual_seed(0)
    ref = RevIN(shape[-1], eps=1e-5, affine=affine, subtract_last=subtract_last).to(
        dtype
    )
    opt = RevIN(shape[-1], eps=1e-5, affine=affine, subtract_last=subtract_last).to(
        dtype
    )
    if affine:
        with torch.no_grad():
            ref.affine_weight.uniform_(0.5, 1.5)
            ref.affine_bias.uniform_(-0.5, 0.5)
    opt.load_state_dict(ref.state_dict())

    x = torch.randn(*shape, dtype=dtype)
    x_orig = x.clone()

    with torch.no_grad():
        y_ref, c_ref, s_ref = _reference_revin_norm(ref, x)
        d_ref = _reference_revin_denorm(ref, y_ref, c_ref, s_ref)

        y_opt = opt(x, mode="norm")
        stdev_opt = opt.stdev.clone()
        d_opt = opt(y_opt, mode="denorm")

    assert torch.equal(x, x_orig)
    stdev_tol = 3e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(stdev_opt, s_ref, atol=stdev_tol, rtol=stdev_tol)
    tol = 3e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(y_opt, y_ref, atol=tol, rtol=tol)
    assert torch.allclose(d_opt, d_ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("subtract_last", [False, True])
def test_revin_autograd_parity_against_independent_reference(subtract_last):
    torch.manual_seed(1)
    ref = RevIN(16, eps=1e-5, affine=True, subtract_last=subtract_last)
    opt = RevIN(16, eps=1e-5, affine=True, subtract_last=subtract_last)
    with torch.no_grad():
        ref.affine_weight.uniform_(0.5, 1.5)
        ref.affine_bias.uniform_(-0.5, 0.5)
    opt.load_state_dict(ref.state_dict())

    x_ref = torch.randn(4, 32, 16, requires_grad=True)
    x_opt = x_ref.detach().clone().requires_grad_(True)
    w_grad = torch.randn(4, 32, 16)

    y_ref, _, _ = _reference_revin_norm(ref, x_ref)
    (y_ref * w_grad).mean().backward()

    y_opt = opt(x_opt, mode="norm")
    (y_opt * w_grad).mean().backward()

    assert torch.allclose(y_opt, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        opt.affine_weight.grad, ref.affine_weight.grad, atol=1e-5, rtol=1e-5
    )
    assert torch.allclose(
        opt.affine_bias.grad, ref.affine_bias.grad, atol=1e-5, rtol=1e-5
    )


def test_revin_constant_input_and_large_dc_offset():
    torch.manual_seed(2)
    opt = RevIN(8, eps=1e-5, affine=True, subtract_last=False).eval()
    const_x = torch.full((4, 32, 8), 42.0)
    with torch.no_grad():
        y = opt(const_x, mode="norm")
        assert torch.isfinite(y).all()
        d = opt(y, mode="denorm")
        assert torch.allclose(d, const_x, atol=1e-3, rtol=1e-4)

    x_dc = torch.randn(4, 64, 8) + 1e6
    y_dc = opt(x_dc, mode="norm")
    d_dc = opt(y_dc, mode="denorm")
    assert torch.allclose(d_dc, x_dc, atol=1e-1, rtol=1e-5)


def test_revin_direct_hook_methods_and_subclass():
    torch.manual_seed(3)
    rev = RevIN(8, affine=True).eval()
    x = torch.randn(4, 16, 8)
    with torch.no_grad():
        rev._get_statistics(x)
        y1 = rev._normalize(x)
        d1 = rev._denormalize(y1)
        y2 = rev(x, mode="norm")
        d2 = rev(y2, mode="denorm")
    assert torch.allclose(y1, y2, atol=1e-6)
    assert torch.allclose(d1, d2, atol=1e-5)

    # Direct _get_statistics with subtract_last=True must keep last attached
    rev_last = RevIN(4, affine=False, subtract_last=True)
    xl = torch.tensor([[[1.0], [2.0], [4.0]]], requires_grad=True)
    rev_last._get_statistics(xl)
    inv_s = 1.0 / rev_last.stdev.item()
    yn = rev_last._normalize(xl)
    yn.sum().backward()
    expected_g = torch.tensor([[[inv_s], [inv_s], [-2.0 * inv_s]]])
    assert torch.allclose(xl.grad, expected_g, atol=1e-5)

    # Subclass computing float32 stats on float16 input must not mutate self.stdev
    class FloatStatsRevIN(RevIN):
        def _get_statistics(self, inp):
            super()._get_statistics(inp.float())

    sub = FloatStatsRevIN(2, affine=False).eval()
    xh = torch.tensor([[[0.0, 4.0], [2.0, 0.0]]], dtype=torch.float16)
    with torch.no_grad():
        yh = sub(xh, mode="norm")
        dh = sub(yh, mode="denorm")
    assert sub.stdev.dtype == torch.float32
    assert torch.allclose(sub.stdev, torch.tensor([[[1.0, 2.0]]]), atol=1e-3)
    assert dh.dtype == torch.float32
    assert torch.allclose(dh, xh.float(), atol=1e-2)


def test_revin_float16_no_overflow_and_rounding_and_2d_semantics():
    torch.manual_seed(4)
    rev = RevIN(8, affine=True).half().eval()
    x = torch.randn(4, 128, 8, dtype=torch.float16) * 50.0
    with torch.no_grad():
        y = rev(x, mode="norm")
        d = rev(y, mode="denorm")
    assert torch.isfinite(y).all()
    assert torch.isfinite(d).all()

    # 1. Extreme float32 magnitude must not overflow variance intermediate
    rev_f32 = RevIN(1, affine=False).eval()
    x_big = torch.tensor([1e18, -1e18] * 1024).view(1, 2048, 1)
    with torch.no_grad():
        y_big = rev_f32(x_big, mode="norm")
        d_big = rev_f32(y_big, mode="denorm")
    assert torch.isfinite(y_big).all()
    assert torch.isfinite(d_big).all()
    assert torch.allclose(d_big, x_big, atol=1e-3, rtol=1e-5)

    rev_grad = RevIN(1, affine=False)
    x_big_g = torch.tensor([1e19, -1e19] * 8, requires_grad=True).view(1, 16, 1)
    y_big_g = rev_grad(x_big_g, mode="norm")
    assert torch.isfinite(y_big_g).all()

    # 2. Float16 [2048, 2050] round-trip and unrounded-mean variance consistency
    rev_fp16 = RevIN(1, affine=False).eval()
    x_round = torch.tensor([[[2048.0], [2050.0]]], dtype=torch.float16)
    with torch.no_grad():
        y_round = rev_fp16(x_round, mode="norm")
        d_round = rev_fp16(y_round, mode="denorm")
    assert torch.allclose(rev_fp16.stdev, torch.ones_like(rev_fp16.stdev), atol=1e-2)
    assert torch.equal(d_round, x_round)

    class _SubRevIN(RevIN):
        def _get_statistics(self, inp):
            super()._get_statistics(inp)

    sub_fp16 = _SubRevIN(1, affine=False).eval()
    with torch.no_grad():
        y_sub = sub_fp16(x_round, mode="norm")
    assert torch.allclose(sub_fp16.stdev, torch.ones_like(sub_fp16.stdev), atol=1e-2)
    assert torch.allclose(y_sub, y_round, atol=1e-2)

    # 3. 2D input preserves torch.var(x, dim=()) full-reduction semantics
    rev_2d = RevIN(2, affine=False).eval()
    x_2d = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    with torch.no_grad():
        y_2d_ref, _, _ = _reference_revin_norm(rev_2d, x_2d)
        y_2d_opt = rev_2d(x_2d, mode="norm")
    assert torch.allclose(y_2d_opt, y_2d_ref, atol=1e-5, rtol=1e-5)

    # 4. Denormalize avoids bias-center catastrophic cancellation
    rev_cancel = RevIN(1, affine=True).eval()
    with torch.no_grad():
        rev_cancel.affine_bias.fill_(1000.0)
        rev_cancel.affine_weight.fill_(1.0)
        rev_cancel.mean = torch.tensor([[[1.0]]])
        rev_cancel.stdev = torch.tensor([[[100000.0]]])
        d_cancel = rev_cancel._denormalize(torch.tensor([[[1000.0]]]))
    assert torch.allclose(d_cancel, torch.tensor([[[1.0]]]), atol=1e-5)

    # 5. Mixed-precision denormalize preserves float32 promotion
    rev_mix = RevIN(4, affine=True).eval()
    x_src = torch.randn(2, 16, 4) * 1e4 + 1e5
    with torch.no_grad():
        y_src = rev_mix(x_src, mode="norm")
        y_bf16 = y_src.to(torch.bfloat16)
        d_mix = rev_mix(y_bf16, mode="denorm")
    assert d_mix.dtype == torch.float32
    assert torch.isfinite(d_mix).all()
    assert torch.allclose(d_mix, x_src, atol=5e2, rtol=1e-2)


def test_revin_invalid_mode_raises():
    rev = RevIN(4)
    with pytest.raises(NotImplementedError):
        rev(torch.randn(2, 4, 4), mode="invalid")
