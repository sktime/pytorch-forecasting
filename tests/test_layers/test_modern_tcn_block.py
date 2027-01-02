"""Tests for ReparamLargeKernelConv FFT optimization and ModernTCNBlock."""

import pytest
import torch

from pytorch_forecasting.layers._blocks._modern_tcn_block import ModernTCNBlock
from pytorch_forecasting.layers._convolution._reparam_large_kernel_conv import (
    ReparamLargeKernelConv,
    _next_smooth_fft_len,
)


def _reference_reparam_conv(
    mod: ReparamLargeKernelConv, x: torch.Tensor
) -> torch.Tensor:
    return mod.lkb_origin(x) + mod.small_conv(x)


@pytest.mark.parametrize(
    "seq_len,kernel_size,small_k,n_channels",
    [
        (16, 15, 3, 8),
        (32, 31, 5, 16),
        (48, 51, 5, 32),
        (51, 51, 7, 16),  # N == K
        (9, 51, 5, 8),  # N < K
        (64, 17, 3, 12),
    ],
)
def test_reparam_large_kernel_conv_fft_parity_eval_and_train(
    seq_len, kernel_size, small_k, n_channels
):
    torch.manual_seed(0)
    total_c = n_channels * 4
    mod = ReparamLargeKernelConv(
        in_channels=total_c,
        out_channels=total_c,
        kernel_size=kernel_size,
        stride=1,
        groups=total_c,
        small_kernel_size=small_k,
    )
    x = torch.randn(4, total_c, seq_len, requires_grad=True)

    # Train mode (autograd + BN stats update) using independent copies and
    # nonuniform upstream gradients so BN gradients are genuinely tested.
    import copy

    ref_mod = copy.deepcopy(mod)
    x_ref = x.detach().clone().requires_grad_(True)
    mod.train()
    ref_mod.train()

    # Keep BatchNorm running stats identical before comparing outputs
    out = mod(x)
    ref = _reference_reparam_conv(ref_mod, x_ref)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    grad_w = torch.randn_like(out)
    (out * grad_w).sum().backward()
    gx_opt = x.grad.clone()
    gw_big_opt = mod.lkb_origin[0].weight.grad.clone()
    gw_sm_opt = mod.small_conv[0].weight.grad.clone()
    assert gw_big_opt.abs().max() > 0
    assert gw_sm_opt.abs().max() > 0

    (ref * grad_w).sum().backward()
    assert torch.allclose(gx_opt, x_ref.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(
        gw_big_opt, ref_mod.lkb_origin[0].weight.grad, atol=1e-4, rtol=1e-4
    )
    assert torch.allclose(
        gw_sm_opt, ref_mod.small_conv[0].weight.grad, atol=1e-4, rtol=1e-4
    )

    # Eval mode (no_grad in-place path + grad-enabled eval path + non-affine BN)
    mod.eval()
    with torch.no_grad():
        x_eval = torch.randn(3, total_c, seq_len)
        assert torch.allclose(
            mod(x_eval), _reference_reparam_conv(mod, x_eval), atol=1e-5, rtol=1e-5
        )
    x_eval_g = torch.randn(2, total_c, seq_len, requires_grad=True)
    assert torch.allclose(
        mod(x_eval_g), _reference_reparam_conv(mod, x_eval_g), atol=1e-5, rtol=1e-5
    )
    mod.lkb_origin[1].affine = False
    mod.small_conv[1].affine = False
    with torch.no_grad():
        assert torch.allclose(
            mod(x_eval), _reference_reparam_conv(mod, x_eval), atol=1e-5, rtol=1e-5
        )


def test_reparam_large_kernel_conv_fallbacks_and_float64():
    torch.manual_seed(1)
    # Small kernel below FFT threshold -> spatial path
    small_mod = ReparamLargeKernelConv(
        32, 32, kernel_size=7, stride=1, groups=32, small_kernel_size=3
    )
    x_s = torch.randn(2, 32, 20)
    assert torch.allclose(small_mod(x_s), _reference_reparam_conv(small_mod, x_s))

    # Float64 exact parity on FFT path
    mod64 = ReparamLargeKernelConv(
        64, 64, kernel_size=31, stride=1, groups=64, small_kernel_size=5
    ).double()
    x64 = torch.randn(2, 64, 40, dtype=torch.float64, requires_grad=True)
    out64 = mod64(x64)
    ref64 = _reference_reparam_conv(mod64, x64)
    assert out64.dtype == torch.float64
    assert torch.allclose(out64, ref64, atol=1e-12, rtol=1e-12)

    # Stride > 1 falls back cleanly to spatial path
    strided = ReparamLargeKernelConv(
        64, 64, kernel_size=31, stride=2, groups=64, small_kernel_size=5
    )
    x_st = torch.randn(2, 64, 40)
    assert torch.allclose(strided(x_st), _reference_reparam_conv(strided, x_st))

    # Even kernel_size falls back cleanly without error
    even_mod = ReparamLargeKernelConv(
        64, 64, kernel_size=16, stride=1, groups=64, small_kernel_size=4
    )
    x_ev = torch.randn(2, 64, 40)
    assert torch.allclose(even_mod(x_ev), _reference_reparam_conv(even_mod, x_ev))


def test_next_smooth_fft_len():
    assert _next_smooth_fft_len(1) == 1
    assert _next_smooth_fft_len(15) == 15
    assert _next_smooth_fft_len(17) == 18
    assert _next_smooth_fft_len(146) == 150
    for n in range(1, 300):
        s = _next_smooth_fft_len(n)
        assert s >= n
        rem = s
        for p in (2, 3, 5):
            while rem % p == 0:
                rem //= p
        assert rem == 1


def test_modern_tcn_block_forward_backward_and_state_dict():
    torch.manual_seed(2)
    block = ModernTCNBlock(
        d_model=16, kernel_size=31, small_kernel_size=5, d_ff=32, nvars=6, dropout=0.0
    )
    x = torch.randn(4, 6, 16, 32, requires_grad=True)
    out = block(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert block.dwconv.lkb_origin[0].weight.grad is not None
    assert x.grad is not None
    expected_keys = set(block.state_dict().keys())
    assert "dwconv.lkb_origin.0.weight" in expected_keys
    assert "dwconv.small_conv.0.weight" in expected_keys


def test_reparam_large_kernel_conv_tracing_hooks_bn_mode_and_small_gt_large(
    monkeypatch,
):
    import torch.nn.utils.prune as prune

    torch.manual_seed(3)
    # 1. Tracing / ONNX export must bypass FFT path cleanly for large kernels
    mod = ReparamLargeKernelConv(
        64, 64, kernel_size=51, stride=1, groups=64, small_kernel_size=5
    ).eval()
    x = torch.randn(2, 64, 48)
    trace_fn = getattr(torch.jit, "trace", None)
    if trace_fn is not None:
        traced = trace_fn(mod, x)
        with torch.no_grad():
            assert torch.allclose(traced(x), mod(x), atol=1e-5, rtol=1e-5)
    with monkeypatch.context() as mp:
        mp.setattr(torch.jit, "is_tracing", lambda: True)
        assert not mod._can_use_fft(x)
        with torch.no_grad():
            assert torch.allclose(mod(x), _reference_reparam_conv(mod, x), atol=1e-5)

    # 2. small_kernel_size > kernel_size falls back cleanly across short/long lengths
    mod_rev = ReparamLargeKernelConv(
        16, 16, kernel_size=15, stride=1, groups=16, small_kernel_size=51
    ).eval()
    with torch.no_grad():
        for seq_len in (9, 64, 200):
            xr = torch.randn(2, 16, seq_len)
            assert torch.allclose(
                mod_rev(xr), _reference_reparam_conv(mod_rev, xr), atol=1e-5, rtol=1e-5
            )

    # 3. Forward pre-hooks (e.g. PyTorch pruning) stay active via spatial fallback
    mod_prune = ReparamLargeKernelConv(
        16, 16, kernel_size=31, stride=1, groups=16, small_kernel_size=5
    )
    prune.l1_unstructured(mod_prune.lkb_origin[0], name="weight", amount=0.3)
    xp1 = torch.randn(2, 16, 40, requires_grad=True)
    yp1 = mod_prune(xp1)
    ref_p1 = _reference_reparam_conv(mod_prune, xp1)
    assert torch.allclose(yp1, ref_p1, atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        mod_prune.lkb_origin[0].weight_orig.mul_(2.0)
    xp2 = torch.randn(2, 16, 40, requires_grad=True)
    yp2 = mod_prune(xp2)
    yp2.sum().backward()
    assert mod_prune.lkb_origin[0].weight_orig.grad is not None

    # 4. Individually trained BatchNorm must not be folded into eval shortcut
    mod_mix = ReparamLargeKernelConv(
        16, 16, kernel_size=31, stride=1, groups=16, small_kernel_size=5
    )
    mod_mix.eval()
    mod_mix.lkb_origin[1].train()
    xm = torch.randn(4, 16, 48)
    out_mix = mod_mix(xm)
    assert mod_mix.lkb_origin[1].num_batches_tracked.item() == 1
    ref_mix_mod = ReparamLargeKernelConv(
        16, 16, kernel_size=31, stride=1, groups=16, small_kernel_size=5
    )
    ref_mix_mod.load_state_dict(mod_mix.state_dict())
    ref_mix_mod.eval()
    ref_mix_mod.lkb_origin[1].train()
    with torch.no_grad():
        ref_mix = ref_mix_mod.lkb_origin(xm) + ref_mix_mod.small_conv(xm)
    assert torch.allclose(out_mix, ref_mix, atol=1e-5, rtol=1e-5)
