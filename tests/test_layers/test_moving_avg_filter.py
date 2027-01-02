"""Tests for MovingAvg filter and DLinear v2 optimizations."""

import pytest
import torch
import torch.nn as nn

from pytorch_forecasting.layers._decomposition import SeriesDecomposition
from pytorch_forecasting.layers._filter._moving_avg_filter import MovingAvg
from pytorch_forecasting.metrics import MAE, QuantileLoss
from pytorch_forecasting.models.dlinear._dlinear_v2 import DLinear


def _reference_moving_avg(
    x: torch.Tensor, kernel_size: int, stride: int
) -> torch.Tensor:
    if kernel_size % 2 == 0:
        pl = kernel_size // 2 - 1
        pr = kernel_size // 2
    else:
        pl = pr = kernel_size // 2
    front = x[:, 0:1, :].repeat(1, pl, 1)
    end = x[:, -1:, :].repeat(1, pr, 1)
    x_padded = torch.cat([front, x, end], dim=1)
    avg = nn.AvgPool1d(kernel_size, stride=stride, padding=0)
    return avg(x_padded.permute(0, 2, 1)).permute(0, 2, 1)


@pytest.mark.parametrize("kernel_size", [1, 2, 3, 7, 25, 32, 33, 65, 97])
@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_moving_avg_parity_eval_and_train(kernel_size, stride, dtype):
    torch.manual_seed(0)
    ma = MovingAvg(kernel_size=kernel_size, stride=stride)
    x = torch.randn(4, 128, 6, dtype=dtype)

    with torch.no_grad():
        ref = _reference_moving_avg(x, kernel_size, stride)
        out = ma(x)

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=tol, rtol=tol)

    # Autograd parity
    x_ref = x.float().detach().clone().requires_grad_(True)
    x_opt = x.float().detach().clone().requires_grad_(True)
    grad_w = torch.randn_like(x_ref)
    ref_f = _reference_moving_avg(x_ref, kernel_size, stride)
    (
        ref_f * grad_w[: ref_f.shape[0], : ref_f.shape[1], : ref_f.shape[2]]
    ).sum().backward()

    opt_f = ma(x_opt)
    grad_o = grad_w[: opt_f.shape[0], : opt_f.shape[1], : opt_f.shape[2]]
    (opt_f * grad_o).sum().backward()

    assert torch.allclose(opt_f, ref_f, atol=1e-4, rtol=1e-4)
    assert torch.allclose(x_opt.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


def test_moving_avg_large_dc_offset_and_hooks_and_empty():
    torch.manual_seed(1)
    x_dc = torch.randn(2, 128, 4) + 1e5
    for k in (1, 7, 65, 97):
        ma = MovingAvg(k, stride=1).eval()
        with torch.no_grad():
            ref = _reference_moving_avg(x_dc, k, 1)
            out = ma(x_dc)
        assert torch.allclose(out, ref, atol=1e-2, rtol=1e-4)

    # Forward hook on self.avg must still fire
    ma_hook = MovingAvg(7, stride=1)
    called = []
    ma_hook.avg.register_forward_hook(lambda m, inp, out: called.append(out.shape))
    _ = ma_hook(torch.randn(2, 32, 4))
    assert len(called) == 1

    ma_big = MovingAvg(65, stride=1)
    called_big = []
    ma_big.avg.register_forward_hook(lambda m, inp, out: called_big.append(out.shape))
    _ = ma_big(torch.randn(2, 128, 4))
    assert len(called_big) == 1

    # Empty sequence
    x_empty = torch.empty(2, 0, 4)
    assert MovingAvg(5, stride=1)(x_empty).shape == (2, 0, 4)


@pytest.mark.parametrize("individual", [False, True])
@pytest.mark.parametrize("moving_avg", [5, 65])
@pytest.mark.parametrize("use_quantiles", [False, True])
def test_dlinear_v2_forward_and_backward_parity(individual, moving_avg, use_quantiles):
    torch.manual_seed(2)
    cont_dim = 6
    target_dim = 1 if use_quantiles else 2
    metadata = {
        "context_length": 64,
        "prediction_length": 16,
        "n_features": {"continuous": cont_dim, "target": target_dim},
    }
    loss = QuantileLoss() if use_quantiles else MAE()

    model = DLinear(
        loss=loss,
        moving_avg=moving_avg,
        individual=individual,
        metadata=metadata,
    )
    # Randomize weights away from constant initialization
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.2)

    batch = {
        "history_cont": torch.randn(4, 64, cont_dim),
        "history_target": torch.randn(4, 64, target_dim),
    }

    # Compare against explicit reference computation on all channels then slice
    def ref_forward(m: DLinear, x_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        input_data, target_indices = m._prepare_input_data(x_dict)
        seasonal_init, trend_init = SeriesDecomposition(moving_avg)(input_data)
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)
        if m.individual:
            out_dim = (
                m.prediction_length * m.n_quantiles
                if m.n_quantiles is not None
                else m.prediction_length
            )
            bsz, n_feat, _ = seasonal_init.shape
            s_out = torch.zeros(bsz, n_feat, out_dim, dtype=seasonal_init.dtype)
            t_out = torch.zeros(bsz, n_feat, out_dim, dtype=trend_init.dtype)
            for i in range(m.enc_in):
                s_out[:, i, :] = m.linear_seasonal[i](seasonal_init[:, i, :])
                t_out[:, i, :] = m.linear_trend[i](trend_init[:, i, :])
        else:
            s_out = m.linear_seasonal(seasonal_init)
            t_out = m.linear_trend(trend_init)
        out = s_out + t_out
        if target_indices is not None:
            out = out[:, target_indices, :]
        return m._reshape_output(out)

    model.eval()
    with torch.no_grad():
        expected = ref_forward(model, batch)
        actual = model(batch)["prediction"]
    tol = 1e-4 if moving_avg > 32 else 1e-5
    assert torch.allclose(actual, expected, atol=tol, rtol=tol)

    # Full autograd parity
    model.train()
    model.zero_grad(set_to_none=True)
    ref_out = ref_forward(model, batch)
    ref_out.square().mean().backward()
    ref_grads = {
        name: (p.grad.clone() if p.grad is not None else None)
        for name, p in model.named_parameters()
    }

    model.zero_grad(set_to_none=True)
    act_out = model(batch)["prediction"]
    act_out.square().mean().backward()
    act_grads = {
        name: (p.grad.clone() if p.grad is not None else None)
        for name, p in model.named_parameters()
    }

    assert ref_grads.keys() == act_grads.keys()
    for name in ref_grads:
        assert (act_grads[name] is None) == (
            ref_grads[name] is None
        ), f"Gradient presence mismatch on {name}"
        if ref_grads[name] is not None:
            assert torch.allclose(
                act_grads[name], ref_grads[name], atol=1e-4, rtol=1e-4
            ), f"Gradient mismatch on {name}"


def test_moving_avg_outlier_precision_nonfinite_locality_and_int_dtype():
    torch.manual_seed(4)
    # 1. First-timestep outlier must not corrupt later windows
    x_out = torch.ones(1, 128, 1)
    x_out[:, 0, :] = 1e6
    for k in (33, 65):
        ma = MovingAvg(k, stride=1).eval()
        with torch.no_grad():
            y = ma(x_out)
        assert torch.allclose(y[:, -32:, :], torch.ones(1, 32, 1), atol=1e-4)
        x_g = x_out.clone().requires_grad_(True)
        y_g = ma(x_g)
        assert torch.allclose(y_g[:, -32:, :], torch.ones(1, 32, 1), atol=1e-4)
        y_g[:, -32:, :].sum().backward()
        assert torch.isfinite(x_g.grad).all()

    # 2. Non-finite values must stay local to their windows
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        x_bad = torch.ones(1, 128, 1)
        x_bad[:, 40, :] = bad_val
        ma = MovingAvg(33, stride=1).eval()
        with torch.no_grad():
            ref_bad = _reference_moving_avg(x_bad, 33, 1)
            out_bad = ma(x_bad)
        assert torch.equal(torch.isfinite(out_bad), torch.isfinite(ref_bad))
        assert torch.isfinite(out_bad[:, :24, :]).all()
        assert torch.isfinite(out_bad[:, 57:, :]).all()

        x_g = x_bad.clone().requires_grad_(True)
        out_g = ma(x_g)
        assert torch.equal(torch.isfinite(out_g), torch.isfinite(ref_bad))
        assert torch.isfinite(out_g[:, 57:, :]).all()

    # 3. Integer dtypes stay on the pooling path
    x_int = torch.arange(128, dtype=torch.int64).reshape(1, 128, 1)
    ma = MovingAvg(33, stride=1).eval()
    with torch.no_grad():
        ref_int = _reference_moving_avg(x_int, 33, 1)
        out_int = ma(x_int)
    assert out_int.dtype == torch.int64
    assert torch.equal(out_int, ref_int)


def test_dlinear_v2_ddp_find_unused_parameters_false():
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    if dist.is_initialized():
        pytest.skip("Default process group already initialized")

    dist.init_process_group(
        backend="gloo",
        store=dist.HashStore(),
        rank=0,
        world_size=1,
    )
    try:
        torch.manual_seed(5)
        metadata = {
            "context_length": 32,
            "prediction_length": 8,
            "n_features": {"continuous": 5, "target": 1},
        }
        model = DLinear(loss=MAE(), moving_avg=65, individual=True, metadata=metadata)
        ddp = DDP(model, find_unused_parameters=False)

        def _noop_hook(state, bucket):
            fut = torch.futures.Future()
            fut.set_result(bucket.buffer())
            return fut

        ddp.register_comm_hook(state=None, hook=_noop_hook)
        batch = {
            "history_cont": torch.randn(4, 32, 5),
            "history_target": torch.randn(4, 32, 1),
        }
        for _ in range(2):
            ddp.zero_grad(set_to_none=True)
            out = ddp(batch)["prediction"]
            out.square().mean().backward()
            for name, p in model.named_parameters():
                assert p.grad is not None, f"Missing grad for {name}"
                assert torch.isfinite(p.grad).all()
            # Non-target channels (indices 1..4) must have zero (not None) grads
            assert torch.count_nonzero(model.linear_seasonal[1].weight.grad) == 0
            assert torch.count_nonzero(model.linear_trend[1].weight.grad) == 0
    finally:
        dist.destroy_process_group()


def test_dlinear_v2_process_individual_features_direct_and_noncontiguous():
    torch.manual_seed(3)
    metadata = {
        "context_length": 32,
        "prediction_length": 8,
        "n_features": {"continuous": 5, "target": 1},
    }
    model = DLinear(loss=MAE(), moving_avg=5, individual=True, metadata=metadata)
    s_in = torch.randn(3, 6, 32)
    t_in = torch.randn(3, 6, 32)

    # Direct call to _process_individual_features
    s_out, t_out = model._process_individual_features(s_in, t_in)
    assert s_out.shape == (3, 6, 8)
    assert t_out.shape == (3, 6, 8)
    for i in range(6):
        assert torch.allclose(
            s_out[:, i, :], model.linear_seasonal[i](s_in[:, i, :]), atol=1e-6
        )
        assert torch.allclose(
            t_out[:, i, :], model.linear_trend[i](t_in[:, i, :]), atol=1e-6
        )

    # Non-contiguous target_indices tensor
    non_contig_idx = torch.tensor([0, 2, 5], dtype=torch.long)
    enc_out = model._encoder(torch.randn(3, 32, 6), non_contig_idx)
    assert enc_out.shape == (3, 8, 3)
