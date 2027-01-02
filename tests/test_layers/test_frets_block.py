"""Tests for FreTSCore frequency-domain fusion optimization."""

import pytest
import torch
import torch.nn.functional as F

from pytorch_forecasting.layers._blocks._frets_block import FreTSCore


def _reference_frets_forward(mod: FreTSCore, x: torch.Tensor) -> torch.Tensor:
    B, _, N = x.shape
    tok = mod._token_emb(x)
    bias = tok

    if not mod.channel_independence:
        h = tok.permute(0, 2, 1, 3)
        h = torch.fft.rfft(h, dim=2, norm="ortho")
        o_re = F.relu(
            torch.einsum("bijd,dd->bijd", h.real, mod.r1)
            - torch.einsum("bijd,dd->bijd", h.imag, mod.i1)
            + mod.rb1
        )
        o_im = F.relu(
            torch.einsum("bijd,dd->bijd", h.imag, mod.r1)
            + torch.einsum("bijd,dd->bijd", h.real, mod.i1)
            + mod.ib1
        )
        y = F.softshrink(
            torch.stack([o_re, o_im], dim=-1), lambd=mod.sparsity_threshold
        )
        h = torch.fft.irfft(
            torch.view_as_complex(y), n=mod.n_channels, dim=2, norm="ortho"
        ).permute(0, 2, 1, 3)
    else:
        h = tok

    hf = torch.fft.rfft(h, dim=2, norm="ortho")
    o_re = F.relu(
        torch.einsum("bijd,dd->bijd", hf.real, mod.r2)
        - torch.einsum("bijd,dd->bijd", hf.imag, mod.i2)
        + mod.rb2
    )
    o_im = F.relu(
        torch.einsum("bijd,dd->bijd", hf.imag, mod.r2)
        + torch.einsum("bijd,dd->bijd", hf.real, mod.i2)
        + mod.ib2
    )
    y = F.softshrink(torch.stack([o_re, o_im], dim=-1), lambd=mod.sparsity_threshold)
    out = torch.fft.irfft(
        torch.view_as_complex(y), n=mod.context_length, dim=2, norm="ortho"
    )
    out = out + bias
    return mod.fc(out.reshape(B, N, -1)).permute(0, 2, 1)


@pytest.mark.parametrize(
    "context_length,prediction_length,n_channels,embed_size,hidden_size,ci,lambd",
    [
        (16, 4, 6, 16, 32, True, 0.01),
        (16, 4, 6, 16, 32, False, 0.01),
        (15, 5, 7, 12, 24, True, 0.01),  # odd T and odd N
        (15, 5, 7, 12, 24, False, 0.01),
        (12, 3, 5, 8, 16, True, 0.0),  # zero sparsity threshold
        (1, 3, 4, 8, 16, True, 0.01),  # T=1 edge case
    ],
)
def test_frets_core_forward_and_backward_parity(
    context_length, prediction_length, n_channels, embed_size, hidden_size, ci, lambd
):
    torch.manual_seed(42)
    mod = FreTSCore(
        context_length=context_length,
        prediction_length=prediction_length,
        n_channels=n_channels,
        embed_size=embed_size,
        hidden_size=hidden_size,
        channel_independence=ci,
        sparsity_threshold=lambd,
    )
    x = torch.randn(3, context_length, n_channels, requires_grad=True)

    out = mod(x)
    assert out.shape == (3, prediction_length, n_channels)
    ref = _reference_frets_forward(mod, x)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)

    # Check gradients across all parameters and input
    out.sum().backward()
    grads_opt = {
        name: p.grad.clone() for name, p in mod.named_parameters() if p.grad is not None
    }
    gx_opt = x.grad.clone()

    mod.zero_grad(set_to_none=True)
    x.grad = None
    ref.sum().backward()
    assert torch.allclose(gx_opt, x.grad, atol=1e-4, rtol=1e-4)
    for name, p in mod.named_parameters():
        if p.grad is not None:
            assert torch.allclose(grads_opt[name], p.grad, atol=1e-4, rtol=1e-4), name


def test_frets_core_float64_exact_parity():
    torch.manual_seed(7)
    mod = FreTSCore(
        context_length=24,
        prediction_length=6,
        n_channels=8,
        embed_size=16,
        hidden_size=32,
        channel_independence=True,
        sparsity_threshold=0.01,
    ).double()
    x = torch.randn(2, 24, 8, dtype=torch.float64, requires_grad=True)

    out = mod(x)
    assert out.dtype == torch.float64
    ref = _reference_frets_forward(mod, x)
    assert torch.allclose(out, ref, atol=1e-12, rtol=1e-12)

    out.sum().backward()
    gx_opt = x.grad.clone()
    gw_opt = mod.fc[0].weight.grad.clone()
    ge_opt = mod.embeddings.grad.clone()

    mod.zero_grad(set_to_none=True)
    x.grad = None
    ref.sum().backward()
    assert torch.allclose(gx_opt, x.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(gw_opt, mod.fc[0].weight.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(ge_opt, mod.embeddings.grad, atol=1e-11, rtol=1e-11)


def test_frets_core_state_dict_unchanged_and_eval_parity():
    torch.manual_seed(3)
    mod = FreTSCore(
        context_length=20,
        prediction_length=5,
        n_channels=6,
        embed_size=16,
        hidden_size=32,
        channel_independence=False,
    )
    expected_keys = {
        "embeddings",
        "r1",
        "i1",
        "rb1",
        "ib1",
        "r2",
        "i2",
        "rb2",
        "ib2",
        "fc.0.weight",
        "fc.0.bias",
        "fc.2.weight",
        "fc.2.bias",
    }
    assert set(mod.state_dict().keys()) == expected_keys
    mod.eval()
    x = torch.randn(4, 20, 6)
    with torch.no_grad():
        out = mod(x)
        ref = _reference_frets_forward(mod, x)
        y_direct = mod._fre_mlp(
            torch.fft.rfft(mod._token_emb(x), dim=2, norm="ortho"),
            mod.r2,
            mod.i2,
            mod.rb2,
            mod.ib2,
        )
        assert y_direct.is_complex()
        assert y_direct.shape == (4, 6, 11, 16)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("channel_independence", [True, False])
@pytest.mark.parametrize(
    "batch_size,n_channels,hidden_size",
    [
        (1, 1, 16),  # B * N < H (direct irfft head)
        (4, 4, 8),  # B * N >= H (Parseval fused head)
    ],
)
def test_frets_core_small_batch_autocast_and_low_precision_input(
    channel_independence, batch_size, n_channels, hidden_size
):
    torch.manual_seed(17)
    mod = FreTSCore(
        context_length=16,
        prediction_length=4,
        n_channels=n_channels,
        embed_size=8,
        hidden_size=hidden_size,
        channel_independence=channel_independence,
    )
    x = torch.randn(batch_size, 16, n_channels)

    # Autocast under both no_grad (validation/inference) and grad-enabled modes
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_eval = mod(x)
    assert out_eval.shape == (batch_size, 4, n_channels)
    assert torch.isfinite(out_eval).all()

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_train = mod(x)
    assert out_train.shape == (batch_size, 4, n_channels)
    assert torch.isfinite(out_train).all()

    # Low-precision input with FP32 parameters must promote before rfft
    for low_dtype in (torch.bfloat16, torch.float16):
        x_low = x.to(low_dtype)
        out_low = mod(x_low)
        ref_low = _reference_frets_forward(mod, x_low)
        assert out_low.shape == ref_low.shape
        assert torch.allclose(out_low, ref_low, atol=1e-2, rtol=1e-2)
