"""Tests for mLSTMCell and mLSTMLayer algorithmic optimization and parallel scan."""

import math
import sys

import pytest
import torch

from pytorch_forecasting.layers._recurrent._mlstm import (
    mLSTMCell,
    mLSTMLayer,
    mLSTMNetwork,
)


def _reference_cell_forward(cell: mLSTMCell, x, h_prev, c_prev, n_prev):
    x_d = cell.dropout(x)
    k = cell.Wk(x_d) / math.sqrt(cell.hidden_size)
    v = cell.Wv(x_d)
    if cell.layer_norm:
        k = cell.ln_k(k)
        v = cell.ln_v(v)
    i = torch.sigmoid(cell.ln_i(cell.Wi(x_d)) if cell.layer_norm else cell.Wi(x_d))
    f = torch.sigmoid(cell.ln_f(cell.Wf(x_d)) if cell.layer_norm else cell.Wf(x_d))
    o = torch.sigmoid(cell.ln_o(cell.Wo(x_d)) if cell.layer_norm else cell.Wo(x_d))
    kv_sum = (k.unsqueeze(-1) @ v.unsqueeze(-2)).sum(dim=1)
    c = f * c_prev + i * kv_sum
    n = f * n_prev + i * k
    norm_n = n / (torch.norm(n, dim=-1, keepdim=True) + 1e-8)
    h = o * torch.tanh(c * norm_n)
    return h, c, n


def _reference_layer_forward(layer: mLSTMLayer, x, h=None, c=None, n=None):
    x_t = x.transpose(0, 1)
    batch_size, seq_len, _ = x_t.size()
    if h is None or c is None or n is None:
        h, c, n = layer.init_hidden(batch_size, device=x.device, dtype=x.dtype)
    outputs = []
    for t in range(seq_len):
        layer_input = x_t[:, t, :]
        next_h, next_c, next_n = [], [], []
        for i, cell in enumerate(layer.cells):
            h_i, c_i, n_i = _reference_cell_forward(cell, layer_input, h[i], c[i], n[i])
            if layer.residual_conn and i > 0:
                h_i = h_i + layer_input
            layer_input = h_i
            next_h.append(h_i)
            next_c.append(c_i)
            next_n.append(n_i)
        h = torch.stack(next_h)
        c = torch.stack(next_c)
        n = torch.stack(next_n)
        outputs.append(h[-1])
    return torch.stack(outputs, dim=1).transpose(0, 1), (h, c, n)


@pytest.mark.parametrize("layer_norm", [True, False])
def test_mlstm_cell_matches_outer_product_reference(layer_norm):
    torch.manual_seed(0)
    cell = mLSTMCell(input_size=12, hidden_size=24, dropout=0.0, layer_norm=layer_norm)
    x = torch.randn(4, 12)
    h_prev = torch.randn(4, 24)
    c_prev = torch.randn(4, 24)
    n_prev = torch.randn(4, 24)

    h, c, n = cell(x, h_prev, c_prev, n_prev)
    ref_h, ref_c, ref_n = _reference_cell_forward(cell, x, h_prev, c_prev, n_prev)

    assert torch.allclose(h, ref_h, atol=1e-5, rtol=1e-5)
    assert torch.allclose(c, ref_c, atol=1e-5, rtol=1e-5)
    assert torch.allclose(n, ref_n, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "seq_len,num_layers,layer_norm,residual_conn",
    [
        (0, 2, True, True),
        (1, 2, True, True),
        (7, 2, True, False),
        (16, 1, False, True),
        (33, 3, True, True),
        (64, 2, True, True),
    ],
)
def test_mlstm_layer_matches_reference_forward_and_backward(
    seq_len, num_layers, layer_norm, residual_conn
):
    torch.manual_seed(42)
    layer = mLSTMLayer(
        input_size=10,
        hidden_size=16,
        num_layers=num_layers,
        dropout=0.0,
        layer_norm=layer_norm,
        residual_conn=residual_conn,
    )
    x = torch.randn(seq_len, 3, 10, requires_grad=True)
    init_state = layer.init_hidden(3)
    custom_init = tuple(torch.randn_like(t) * 0.1 for t in init_state)

    out, (h, c, n) = layer(x, h=custom_init[0], c=custom_init[1], n=custom_init[2])
    if seq_len == 0:
        assert out.shape == (0, 3, 16)
        assert torch.equal(h, custom_init[0])
        assert torch.equal(c, custom_init[1])
        assert torch.equal(n, custom_init[2])
        return

    ref_out, (ref_h, ref_c, ref_n) = _reference_layer_forward(
        layer, x, h=custom_init[0], c=custom_init[1], n=custom_init[2]
    )

    assert out.shape == (seq_len, 3, 16)
    assert torch.allclose(out, ref_out, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h, ref_h, atol=1e-5, rtol=1e-5)
    assert torch.allclose(c, ref_c, atol=1e-5, rtol=1e-5)
    assert torch.allclose(n, ref_n, atol=1e-5, rtol=1e-5)

    if seq_len > 0:
        out.sum().backward()
        grad_opt = x.grad.clone()
        x.grad = None
        ref_out.sum().backward()
        grad_ref = x.grad.clone()
        assert torch.allclose(grad_opt, grad_ref, atol=1e-4, rtol=1e-4)


def test_mlstm_layer_float64_exact_gradient_parity():
    torch.manual_seed(7)
    layer = mLSTMLayer(
        input_size=8, hidden_size=12, num_layers=2, dropout=0.0, layer_norm=True
    ).double()
    x = torch.randn(48, 2, 8, dtype=torch.float64, requires_grad=True)

    out, _ = layer(x)
    out.sum().backward()
    grad_x = x.grad.clone()
    grad_wk = layer.cells[0].Wk.weight.grad.clone()

    layer.zero_grad(set_to_none=True)
    x.grad = None
    ref_out, _ = _reference_layer_forward(layer, x)
    ref_out.sum().backward()

    assert torch.allclose(out, ref_out, atol=1e-11, rtol=1e-11)
    assert torch.allclose(grad_x, x.grad, atol=1e-11, rtol=1e-11)
    assert torch.allclose(
        grad_wk, layer.cells[0].Wk.weight.grad, atol=1e-11, rtol=1e-11
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_mlstm_network_dtype_preservation(dtype):
    if dtype == torch.bfloat16 and sys.platform == "win32":
        pytest.skip("CPU bfloat16 linear can raise SIGILL on Windows runners")
    torch.manual_seed(1)
    net = mLSTMNetwork(
        input_size=8, hidden_size=16, num_layers=2, output_size=4, dropout=0.0
    ).to(dtype=dtype)
    x = torch.randn(20, 2, 8, dtype=dtype)

    out, (h, c, n) = net(x)
    assert out.shape == (2, 4)
    assert out.dtype == dtype
    assert h.dtype == dtype
    assert c.dtype == dtype
    assert n.dtype == dtype
    out.sum().backward()
    assert net.fc.weight.grad is not None


def test_mlstm_no_grad_preserves_caller_state_and_fp16_zero_keys():
    torch.manual_seed(11)
    layer = mLSTMLayer(input_size=8, hidden_size=16, num_layers=1, dropout=0.0).eval()
    x_short = torch.randn(5, 2, 8)
    c0 = torch.randn(1, 2, 16)
    n0 = torch.randn(1, 2, 16)
    h0 = torch.zeros(1, 2, 16)
    c0_orig = c0.clone()
    n0_orig = n0.clone()
    with torch.no_grad():
        layer(x_short, h=h0, c=c0, n=n0)
    assert torch.equal(c0, c0_orig)
    assert torch.equal(n0, n0_orig)

    layer_fp16 = (
        mLSTMLayer(
            input_size=8, hidden_size=16, num_layers=1, dropout=0.0, layer_norm=False
        )
        .half()
        .eval()
    )
    with torch.no_grad():
        for p in layer_fp16.parameters():
            p.zero_()
        out_fp16, _ = layer_fp16(torch.zeros(6, 2, 8, dtype=torch.float16))
    assert torch.isfinite(out_fp16).all()
