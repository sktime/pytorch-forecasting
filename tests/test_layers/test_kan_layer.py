"""Tests for KANLayer and B-spline utility algorithmic optimizations."""

import pytest
import torch

from pytorch_forecasting.layers._kan._kan_layer import KANLayer
from pytorch_forecasting.layers._kan._utils import (
    b_batch,
    coef2curve,
    curve2coef,
    extend_grid,
)


def _reference_b_batch(x, grid, k=0):
    x = x.unsqueeze(dim=2)
    grid = grid.unsqueeze(dim=0)
    if k == 0:
        value = (x >= grid[:, :, :-1]) * (x < grid[:, :, 1:])
    else:
        b_km1 = _reference_b_batch(x[:, :, 0], grid=grid[0], k=k - 1)
        value = (x - grid[:, :, : -(k + 1)]) / (
            grid[:, :, k:-1] - grid[:, :, : -(k + 1)]
        ) * b_km1[:, :, :-1] + (grid[:, :, k + 1 :] - x) / (
            grid[:, :, k + 1 :] - grid[:, :, 1:(-k)]
        ) * b_km1[:, :, 1:]
    return torch.nan_to_num(value)


def _reference_kan_forward(layer: KANLayer, x: torch.Tensor) -> torch.Tensor:
    base = layer.base_fun(x)
    bs = _reference_b_batch(x, layer.grid, k=layer.k)
    y = torch.einsum("ijk,jlk->ijl", bs, layer.coef.to(bs))
    y = layer.scale_base[None, :, :] * base[:, :, None] + layer.scale_sp[None, :, :] * y
    y = layer.mask[None, :, :] * y
    return torch.sum(y, dim=1)


def _reference_curve2coef(x_eval, y_eval, grid, k):
    batch, in_dim = x_eval.shape
    out_dim = y_eval.shape[2]
    n_coef = grid.shape[1] - k - 1
    mat = _reference_b_batch(x_eval, grid, k)
    mat = mat.permute(1, 0, 2)[:, None, :, :].expand(in_dim, out_dim, batch, n_coef)
    rhs = y_eval.permute(1, 2, 0).unsqueeze(dim=3)
    return torch.linalg.lstsq(mat, rhs).solution[:, :, :, 0]


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_b_batch_matches_reference_and_handles_degenerate_grid(k):
    torch.manual_seed(0)
    x = torch.randn(16, 4)
    grid = extend_grid(
        torch.linspace(-1.0, 1.0, 6).unsqueeze(0).expand(4, -1).clone(),
        k_extend=k,
    )
    out = b_batch(x, grid, k=k)
    ref = _reference_b_batch(x, grid, k=k).to(out.dtype)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-6)

    if k >= 1:
        # Degenerate/repeated knot: finite outputs, finite gradients, partition of unity
        grid_deg = grid.clone()
        grid_deg[0, k] = grid_deg[0, k + 1]
        grid_deg.requires_grad_(True)
        out_deg = b_batch(x, grid_deg, k=k)
        assert torch.isfinite(out_deg).all()
        out_deg.sum().backward()
        assert torch.isfinite(grid_deg.grad).all()
        # Inside active domain [grid[k], grid[-k-1]), B-spline basis sums to 1
        in_domain = (x[:, 0] >= grid_deg[0, k]) & (x[:, 0] < grid_deg[0, -k - 1])
        if in_domain.any():
            assert torch.allclose(
                out_deg[in_domain, 0].sum(dim=-1),
                torch.ones(in_domain.sum()),
                atol=1e-5,
            )


def test_coef2curve_matches_einsum_reference():
    torch.manual_seed(1)
    layer = KANLayer(in_dim=6, out_dim=8, num=5, k=3)
    x = torch.randn(20, 6)
    out = coef2curve(x, layer.grid, layer.coef, k=3)
    ref = torch.einsum("ijk,jlk->ijl", _reference_b_batch(x, layer.grid, 3), layer.coef)
    assert torch.allclose(out, ref, atol=1e-6, rtol=1e-6)


def test_curve2coef_matches_reference_full_rank_and_rank_deficient():
    torch.manual_seed(2)
    layer = KANLayer(in_dim=4, out_dim=6, num=5, k=3)
    # Well-conditioned uniform coverage across grid (Cholesky path)
    x_uniform = torch.linspace(-0.95, 0.95, 32).unsqueeze(1).expand(32, 4).contiguous()
    y_uniform = coef2curve(x_uniform, layer.grid, layer.coef, k=3)
    c_opt = curve2coef(x_uniform, y_uniform, layer.grid, k=3)
    c_ref = _reference_curve2coef(x_uniform, y_uniform, layer.grid, k=3)
    assert torch.allclose(c_opt, c_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(c_opt, layer.coef, atol=1e-4, rtol=1e-4)

    # Rank-deficient (batch < n_coef -> lstsq fallback path)
    x_small = torch.randn(3, 4) * 0.5
    y_small = coef2curve(x_small, layer.grid, layer.coef, k=3)
    c_small = curve2coef(x_small, y_small, layer.grid, k=3)
    assert c_small.shape == layer.coef.shape
    assert torch.isfinite(c_small).all()
    # Must reproduce y_small on the training samples
    y_recon = coef2curve(x_small, layer.grid, c_small, k=3)
    assert torch.allclose(y_recon, y_small, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("sparse_init", [False, True])
@pytest.mark.parametrize("rect_shape", [(7, 11), (11, 7), (8, 8)])
def test_kan_layer_forward_backward_and_grid_update(sparse_init, rect_shape):
    torch.manual_seed(3)
    in_d, out_d = rect_shape
    layer = KANLayer(in_dim=in_d, out_dim=out_d, num=5, k=3, sparse_init=sparse_init)
    x = torch.randn(24, in_d, requires_grad=True)

    out = layer(x)
    ref = _reference_kan_forward(layer, x)
    assert out.shape == (24, out_d)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    out.sum().backward()
    gx_opt = x.grad.clone()
    gc_opt = layer.coef.grad.clone()
    x.grad = None
    layer.zero_grad(set_to_none=True)
    ref.sum().backward()
    assert torch.allclose(gx_opt, x.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gc_opt, layer.coef.grad, atol=1e-5, rtol=1e-5)

    # Grid update end-to-end
    layer.eval()
    with torch.no_grad():
        layer.update_grid_from_samples(torch.randn(64, in_d) * 0.5)
        updated = layer(torch.randn(10, in_d))
        assert updated.shape == (10, out_d)
        assert torch.isfinite(updated).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kan_layer_dtypes(dtype):
    torch.manual_seed(4)
    layer = KANLayer(in_dim=6, out_dim=4, num=5, k=3).to(dtype)
    x = torch.randn(12, 6, dtype=dtype, requires_grad=True)
    out = layer(x)
    assert out.dtype == dtype
    ref = _reference_kan_forward(layer, x)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    out.sum().backward()
    assert layer.coef.grad.dtype == dtype


@pytest.mark.parametrize("autocast_dtype", [torch.bfloat16, torch.float16])
def test_kan_layer_autocast_and_empty_batch_and_narrow_fp16_grid(autocast_dtype):
    if autocast_dtype == torch.float16:
        ver_parts = torch.__version__.split("+")[0].split(".")[:2]
        if tuple(int(p) for p in ver_parts) < (2, 3):
            pytest.skip("CPU float16 autocast requires PyTorch >= 2.3")

    torch.manual_seed(5)
    layer = KANLayer(in_dim=3, out_dim=2, num=5, k=3)
    x = torch.randn(8, 3)
    with torch.amp.autocast("cpu", dtype=autocast_dtype):
        out = layer(x)
    assert out.shape == (8, 2)
    assert torch.isfinite(out).all()

    with torch.no_grad(), torch.amp.autocast("cpu", dtype=autocast_dtype):
        out_ng = layer(x)
    assert out_ng.shape == (8, 2)
    assert torch.isfinite(out_ng).all()

    # Empty batch must not crash on reshape
    empty_out = layer(torch.empty(0, 3))
    assert empty_out.shape == (0, 2)

    # Narrow float16 grid whose squared denominators underflow float16 must stay finite
    narrow_grid = torch.linspace(0.0, 1e-5, 11, dtype=torch.float16).unsqueeze(0)
    x_fp16 = torch.linspace(0.0, 1e-5, 6, dtype=torch.float16).unsqueeze(1)
    b_fp16 = b_batch(x_fp16, narrow_grid, k=3)
    assert torch.isfinite(b_fp16).all()


def test_kan_curve2coef_clustered_grid_update_and_extreme_out_of_grid():
    # Default KANLayer init (underdetermined) must match float64 SVD minimum-norm
    torch.manual_seed(0)
    noises = (torch.rand(6, 3, 2) - 1 / 2) * 0.5 / 5
    torch.manual_seed(0)
    layer_opt = KANLayer(in_dim=3, out_dim=2)
    x_knots = layer_opt.grid[:, layer_opt.k : -layer_opt.k].permute(1, 0)
    mat64 = _reference_b_batch(x_knots.double(), layer_opt.grid.double(), layer_opt.k)
    mat64 = mat64.permute(1, 0, 2)
    rhs64 = noises.double().permute(1, 0, 2)
    c_ref_init = (
        torch.linalg.lstsq(mat64, rhs64, driver="gelsd")
        .solution.transpose(1, 2)
        .float()
    )
    assert torch.allclose(layer_opt.coef, c_ref_init, atol=1e-4, rtol=1e-4)
    assert layer_opt.coef.abs().max() < 1.0
    y_knots = coef2curve(x_knots, layer_opt.grid, layer_opt.coef, layer_opt.k)
    assert torch.allclose(y_knots, noises, atol=1e-5, rtol=1e-4)

    # Clustered samples in update_grid_from_samples must match SVD between knots
    torch.manual_seed(1489)
    l1 = KANLayer(1, 1, num=20, grid_eps=0.02)
    _ = KANLayer(1, 1, num=20, grid_eps=0.02)
    x_clustered = torch.cat([torch.linspace(-1, 1, 8), torch.randn(56) * 0.01])[:, None]
    x_pos = torch.sort(x_clustered, dim=0)[0]
    y_before = coef2curve(x_pos, l1.grid, l1.coef, l1.k)
    l1.update_grid_from_samples(x_clustered)
    mat_c64 = _reference_b_batch(x_pos.double(), l1.grid.double(), l1.k).permute(
        1, 0, 2
    )
    rhs_c64 = y_before.double().permute(1, 0, 2)
    c_ref_clustered = (
        torch.linalg.lstsq(mat_c64, rhs_c64, driver="gelsd")
        .solution.transpose(1, 2)
        .float()
    )
    assert torch.allclose(l1.coef, c_ref_clustered, atol=1e-4, rtol=1e-4)
    probe = torch.linspace(-1, 1, 51)[:, None]
    y_after = coef2curve(probe, l1.grid, l1.coef, l1.k)
    y_ref_probe = coef2curve(probe, l1.grid, c_ref_clustered, l1.k)
    assert l1.coef.abs().max() < 1.0
    assert y_after.abs().max() < 1.0
    assert torch.allclose(y_after, y_ref_probe, atol=1e-4, rtol=1e-4)

    # Extreme out-of-grid input with tiny grid range must stay finite in forward
    layer_tiny = KANLayer(in_dim=1, out_dim=1, num=10, grid_range=[0.0, 1e-30])
    x_far = torch.tensor([[1e10]], requires_grad=True)
    y_grad = layer_tiny(x_far)
    assert torch.isfinite(y_grad).all()
    with torch.no_grad():
        y_ng = layer_tiny(x_far.detach())
    assert torch.isfinite(y_ng).all()
    assert torch.allclose(y_grad, y_ng, atol=1e-6, rtol=1e-6)
