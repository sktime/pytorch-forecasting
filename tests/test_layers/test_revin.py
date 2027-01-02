"""Tests for Reverse Instance Normalization (RevIN) layer."""

import pytest
import torch

from pytorch_forecasting.layers._normalization._revin import RevIN


def _reference_revin_norm(
    layer: RevIN, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dim2reduce = tuple(range(1, x.ndim - 1))
    work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    if layer.subtract_last:
        center = work[:, -1, :].unsqueeze(1).detach()
    else:
        center = work.mean(dim=dim2reduce, keepdim=True).detach()
    if dim2reduce:
        var = torch.var(work, dim=dim2reduce, keepdim=True, unbiased=False)
    else:
        var = torch.zeros_like(work)
    stdev = torch.sqrt(var + layer.eps).detach()
    y = (work - center) / stdev
    if layer.affine:
        y = y * layer.affine_weight.to(work.dtype) + layer.affine_bias.to(work.dtype)
    return (
        y.to(x.dtype),
        center.to(x.dtype),
        stdev.to(x.dtype),
    )


def _reference_revin_denorm(
    layer: RevIN, x: torch.Tensor, center: torch.Tensor, stdev: torch.Tensor
) -> torch.Tensor:
    work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    c_w = center.to(work.dtype)
    s_w = stdev.to(work.dtype)
    if layer.affine:
        w = layer.affine_weight.to(work.dtype)
        b = layer.affine_bias.to(work.dtype)
        y = (work - b) / (w + layer.eps * layer.eps) * s_w + c_w
    else:
        y = work * s_w + c_w
    return y.to(x.dtype)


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
    assert torch.allclose(stdev_opt, s_ref, atol=1e-5, rtol=1e-4)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(y_opt, y_ref, atol=tol, rtol=tol)
    assert torch.allclose(d_opt, d_ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("subtract_last", [False, True])
def test_revin_autograd_parity(subtract_last):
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

    y_ref = ref(x_ref, mode="norm")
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

    class SubRevIN(RevIN):
        called = False

        def _get_statistics(self, x):
            SubRevIN.called = True
            super()._get_statistics(x)

    sub = SubRevIN(8, affine=True).eval()
    with torch.no_grad():
        y_sub = sub(x, mode="norm")
    assert SubRevIN.called
    assert torch.allclose(y_sub, y2, atol=1e-6)


def test_revin_float16_no_overflow():
    torch.manual_seed(4)
    rev = RevIN(8, affine=True).half().eval()
    x = torch.randn(4, 128, 8, dtype=torch.float16) * 50.0
    with torch.no_grad():
        y = rev(x, mode="norm")
        d = rev(y, mode="denorm")
    assert torch.isfinite(y).all()
    assert torch.isfinite(d).all()


def test_revin_invalid_mode_raises():
    rev = RevIN(4)
    with pytest.raises(NotImplementedError):
        rev(torch.randn(2, 4, 4), mode="invalid")
