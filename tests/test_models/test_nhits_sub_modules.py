"""Tests for NHiTS IdentityBasis interpolation GEMM and stack hot path."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from pytorch_forecasting.models.nhits.sub_modules import IdentityBasis, NHiTS


def _reference_identity_basis_forward(
    basis: IdentityBasis,
    backcast_theta: torch.Tensor,
    forecast_theta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    backcast = backcast_theta
    knots = forecast_theta
    if basis.interpolation_mode == "nearest":
        forecast = F.interpolate(
            knots[:, None, :], size=basis.forecast_size, mode="nearest"
        )[:, 0, :]
    elif basis.interpolation_mode == "linear":
        forecast = F.interpolate(
            knots[:, None, :], size=basis.forecast_size, mode="linear"
        )[:, 0, :]
    else:
        batch_size = int(basis.interpolation_mode.split("-")[-1])
        knots_4d = knots[:, None, None, :]
        forecast = torch.zeros(
            (len(knots_4d), basis.forecast_size),
            device=knots.device,
            dtype=knots.dtype,
        )
        n_batches = int(np.ceil(len(knots_4d) / batch_size))
        for i in range(n_batches):
            forecast_i = F.interpolate(
                knots_4d[i * batch_size : (i + 1) * batch_size],
                size=basis.forecast_size,
                mode="bicubic",
            )
            forecast[i * batch_size : (i + 1) * batch_size] += forecast_i[:, 0, 0, :]
    return backcast, forecast


@pytest.mark.parametrize("mode", ["nearest", "linear", "cubic-4", "cubic-32"])
@pytest.mark.parametrize("n_theta,forecast_size", [(1, 12), (5, 24), (12, 48), (8, 96)])
def test_identity_basis_matches_f_interpolate_forward_and_backward(
    mode, n_theta, forecast_size
):
    torch.manual_seed(0)
    basis = IdentityBasis(
        backcast_size=32, forecast_size=forecast_size, interpolation_mode=mode
    )
    assert len(basis.state_dict()) == 0

    bc = torch.randn(17, 32, requires_grad=True)
    fc = torch.randn(17, n_theta, requires_grad=True)
    bc_out, fc_out = basis(bc, fc, None, None)
    bc_ref, fc_ref = _reference_identity_basis_forward(basis, bc, fc)

    assert torch.equal(bc_out, bc_ref)
    assert torch.allclose(fc_out, fc_ref, atol=1e-5, rtol=1e-5)

    fc_out.sum().backward()
    grad_opt = fc.grad.clone()
    fc.grad = None
    fc_ref.sum().backward()
    assert torch.allclose(grad_opt, fc.grad, atol=1e-4, rtol=1e-4)


def test_identity_basis_float64_and_meta_to_empty():
    torch.manual_seed(1)
    basis = IdentityBasis(24, 36, "cubic-8")
    fc64 = torch.randn(10, 7, dtype=torch.float64, requires_grad=True)
    _, out64 = basis(torch.empty(10, 24, dtype=torch.float64), fc64, None, None)
    _, ref64 = _reference_identity_basis_forward(
        basis, torch.empty(10, 24, dtype=torch.float64), fc64
    )
    assert out64.dtype == torch.float64
    assert torch.allclose(out64, ref64, atol=1e-12, rtol=1e-12)

    with torch.device("meta"):
        meta_basis = IdentityBasis(24, 36, "cubic-8")
    meta_basis.to_empty(device="cpu")
    meta_basis.load_state_dict(basis.state_dict())
    fc32 = torch.randn(5, 7)
    _, out_meta = meta_basis(torch.empty(5, 24), fc32, None, None)
    _, out_cpu = basis(torch.empty(5, 24), fc32, None, None)
    assert torch.equal(out_meta, out_cpu)


@pytest.mark.parametrize("mode", ["cubic-8", "linear", "nearest"])
@pytest.mark.parametrize("naive_level", [True, False])
@pytest.mark.parametrize("output_size", [[1], [1, 3]])
def test_nhits_stack_matches_reference_with_and_without_covariates(
    mode, naive_level, output_size
):
    torch.manual_seed(2)
    net = NHiTS(
        context_length=24,
        prediction_length=12,
        output_size=output_size,
        static_size=3,
        encoder_covariate_size=2,
        decoder_covariate_size=2,
        static_hidden_size=6,
        n_blocks=[1, 1],
        n_layers=[[2], [2]],
        hidden_size=[[16], [16]],
        pooling_sizes=[4, 2],
        downsample_frequencies=[4, 2],
        pooling_mode="max",
        interpolation_mode=mode,
        dropout=0.0,
        activation="ReLU",
        initialization="lecun_normal",
        batch_normalization=False,
        shared_weights=False,
        naive_level=naive_level,
    ).eval()

    ey = torch.randn(6, 24, len(output_size))
    em = torch.ones(6, 24)
    ex = torch.randn(6, 24, 2)
    dx = torch.randn(6, 12, 2)
    xs = torch.randn(6, 3)

    with torch.no_grad():
        forecast, backcast, b_fc, b_bc = net(ey, em, ex, dx, xs)
        # Compare against per-block F.interpolate reference
        residuals = ey
        em_u = em.unsqueeze(-1)
        last = ey[:, -1:]
        rep = torch.tensor(output_size, dtype=torch.long)
        fc_level = last.repeat(1, 12, 1).repeat_interleave(rep, dim=2)
        ref_b_fc = [fc_level] if naive_level else []
        ref_b_bc = [last.repeat(1, 24, 1)] if naive_level else []
        ref_fc = fc_level.clone() if naive_level else torch.zeros_like(fc_level)
        for blk in net.blocks:
            pooled = (
                blk.pooling_layer(residuals.transpose(1, 2))
                .transpose(1, 2)
                .reshape(6, -1)
            )
            inp = torch.cat(
                [pooled, ex.reshape(6, -1), dx.reshape(6, -1), blk.static_encoder(xs)],
                dim=1,
            )
            theta = blk.layers(inp)
            n_out = len(output_size)
            bc_t = theta[:, : 24 * n_out].reshape(-1, 24)
            fc_t = theta[:, 24 * n_out :].reshape(-1, blk.n_theta)
            bc_i, fc_i = _reference_identity_basis_forward(blk.basis, bc_t, fc_t)
            bc_i = bc_i.reshape(-1, n_out, 24).transpose(1, 2)
            fc_i = fc_i.reshape(-1, sum(output_size), 12).transpose(1, 2)
            residuals = (residuals - bc_i) * em_u
            ref_fc = ref_fc + fc_i
            ref_b_fc.append(fc_i)
            ref_b_bc.append(bc_i)
        assert torch.allclose(forecast, ref_fc, atol=1e-5, rtol=1e-5)
        assert torch.allclose(backcast, residuals, atol=1e-5, rtol=1e-5)
        assert torch.allclose(b_fc, torch.stack(ref_b_fc, dim=-1), atol=1e-5, rtol=1e-5)
        assert torch.allclose(b_bc, torch.stack(ref_b_bc, dim=-1), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode", ["nearest", "linear", "cubic-8"])
def test_identity_basis_inference_mode_then_backward_and_identity_fast_path(mode):
    torch.manual_seed(3)
    # 1. First forward inside inference_mode must not break subsequent backward
    basis = IdentityBasis(backcast_size=24, forecast_size=32, interpolation_mode=mode)
    fc_in = torch.randn(4, 8)
    with torch.inference_mode():
        bc_inf, fc_inf = basis(torch.zeros(4, 24), fc_in, None, None)
    assert fc_inf.shape == (4, 32)

    bc = torch.randn(4, 24, requires_grad=True)
    fc = fc_in.clone().requires_grad_(True)
    bc_out, fc_out = basis(bc, fc, None, None)
    assert torch.equal(fc_out, fc_inf)
    fc_out.sum().backward()
    assert fc.grad is not None and torch.isfinite(fc.grad).all()

    # 2. Equal-length linear/nearest interpolation skips dense identity matrix
    if mode in ("linear", "nearest"):
        basis_id = IdentityBasis(
            backcast_size=64, forecast_size=64, interpolation_mode=mode
        )
        fc_same = torch.randn(4, 64, requires_grad=True)
        _, out_same = basis_id(torch.empty(4, 64), fc_same, None, None)
        assert len(basis_id._interp_cache) == 0
        assert torch.equal(out_same, fc_same)
        out_same.sum().backward()
        assert torch.allclose(fc_same.grad, torch.ones_like(fc_same))
