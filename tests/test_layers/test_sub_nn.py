"""Tests for vectorized embedding_cat_variables and device/dtype handling."""

import pytest
import torch

import pytorch_forecasting.layers._embeddings._sub_nn as sub_nn_mod


def _reference_embedding_cat_variables(mod, x, device):
    if isinstance(x, int):
        B = x
        pos_seq = mod.get_pos_seq(B).to(device)
        pos_fut = mod.get_pos_fut(B).to(device)
        is_fut = mod.get_is_fut(B).to(device)
        cat_vars = torch.cat((pos_seq, pos_fut, is_fut), dim=2).long()
    else:
        B = x.shape[0]
        pos_seq = mod.get_pos_seq(B).to(device)
        pos_fut = mod.get_pos_fut(B).to(device)
        is_fut = mod.get_is_fut(B).to(device)
        cat_vars = torch.cat((x, pos_seq, pos_fut, is_fut), dim=2).long()

    out = torch.Tensor().to(cat_vars.device)
    for idx, layer in enumerate(mod.cat_n_embd):
        emb = layer(cat_vars[:, :, idx])
        out = torch.cat((out, emb.unsqueeze(2)), dim=2)
    return out


@pytest.mark.parametrize(
    "batch_size,seq_len,lag,d_model,emb_dims",
    [
        (4, 12, 4, 8, []),
        (4, 12, 4, 16, [5]),
        (3, 20, 6, 12, [5, 8, 3, 10]),
    ],
)
def test_forward_and_backward_parity(batch_size, seq_len, lag, d_model, emb_dims):
    torch.manual_seed(0)
    device = torch.device("cpu")
    mod = sub_nn_mod.embedding_cat_variables(seq_len, lag, d_model, emb_dims, device)
    x = torch.randint(0, 3, (batch_size, seq_len, len(emb_dims)))

    out = mod(x, device)
    ref = _reference_embedding_cat_variables(mod, x, device)
    assert out.shape == (batch_size, seq_len, len(emb_dims) + 3, d_model)
    assert torch.equal(out, ref)

    out.sum().backward()
    grad_opt = mod.cat_n_embd[0].weight.grad.clone()
    mod.zero_grad(set_to_none=True)
    ref.sum().backward()
    grad_ref = mod.cat_n_embd[0].weight.grad.clone()
    assert torch.equal(grad_opt, grad_ref)


def test_integer_input_with_empty_emb_dims():
    device = torch.device("cpu")
    mod = sub_nn_mod.embedding_cat_variables(
        seq_len=10, lag=3, d_model=8, emb_dims=[], device=device
    )
    out = mod(5, device)
    ref = _reference_embedding_cat_variables(mod, 5, device)
    assert out.shape == (5, 10, 3, 8)
    assert torch.equal(out, ref)


def test_integer_input_with_nonempty_emb_dims_raises():
    device = torch.device("cpu")
    mod = sub_nn_mod.embedding_cat_variables(
        seq_len=10, lag=3, d_model=8, emb_dims=[4, 6], device=device
    )
    with pytest.raises(ValueError, match="emb_dims is empty"):
        mod(5, device)


def test_state_dict_keys_unchanged():
    mod = sub_nn_mod.embedding_cat_variables(10, 3, 8, [5, 6], torch.device("cpu"))
    expected_keys = {f"cat_n_embd.{i}.weight" for i in range(5)}
    assert set(mod.state_dict().keys()) == expected_keys


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_dtype_preservation(dtype):
    device = torch.device("cpu")
    mod = sub_nn_mod.embedding_cat_variables(10, 3, 8, [5, 6], device).to(dtype=dtype)
    x = torch.randint(0, 5, (2, 10, 2))
    out = mod(x, device)
    assert out.dtype == dtype
    out.sum().backward()
    assert mod.cat_n_embd[0].weight.grad.dtype == dtype


def test_module_device_move_and_meta_materialization():
    torch.manual_seed(0)
    src = sub_nn_mod.embedding_cat_variables(10, 3, 8, [5], torch.device("cpu"))
    # Materialize from meta -> to_empty() -> load_state_dict() with no manual init
    with torch.device("meta"):
        mod = sub_nn_mod.embedding_cat_variables(10, 3, 8, [5], torch.device("meta"))
    assert mod.cat_n_embd[0].weight.is_meta
    mod.to_empty(device="cpu")
    mod.load_state_dict(src.state_dict())
    x = torch.randint(0, 5, (2, 10, 1))
    out = mod(x, torch.device("cpu"))
    ref = _reference_embedding_cat_variables(src, x, torch.device("cpu"))
    assert torch.equal(out, ref)
    assert mod.get_pos_seq(2).shape == (2, 10, 1)
    assert mod.get_pos_fut(2).shape == (2, 10, 1)
    assert mod.get_is_fut(2).shape == (2, 10, 1)


def test_out_of_range_categorical_index_raises_not_aliases():
    device = torch.device("cpu")
    mod = sub_nn_mod.embedding_cat_variables(10, 3, 8, [3, 5], device)
    # Column 0 has vocab size 3; index 3 would alias column 1 without bounds check.
    bad_col0 = torch.zeros(2, 10, 2, dtype=torch.long)
    bad_col0[0, 0, 0] = 3
    with pytest.raises(IndexError):
        mod(bad_col0, device)
    with pytest.raises(IndexError):
        mod.get_cat_n_embd(bad_col0)
    # Negative index must also raise instead of wrapping.
    bad_neg = torch.zeros(2, 10, 2, dtype=torch.long)
    bad_neg[0, 0, 1] = -1
    with pytest.raises(IndexError):
        mod(bad_neg, device)


def test_large_vocab_fallback_matches_reference(monkeypatch):
    monkeypatch.setattr(sub_nn_mod, "_MAX_FLAT_TABLE_NUMEL", 1)
    device = torch.device("cpu")
    mod = sub_nn_mod.embedding_cat_variables(10, 3, 8, [5, 6], device)
    x = torch.randint(0, 5, (2, 10, 2))
    out = mod(x, device)
    ref = _reference_embedding_cat_variables(mod, x, device)
    assert torch.equal(out, ref)

    # Partial categorical columns in forward and get_cat_n_embd (flat + fallback)
    x_partial = torch.randint(0, 5, (2, 10, 1))
    out_partial_fb = mod(x_partial, device)
    assert torch.equal(out_partial_fb[:, :, :1, :], mod.get_cat_n_embd(x_partial))
    monkeypatch.setattr(sub_nn_mod, "_MAX_FLAT_TABLE_NUMEL", 16_000_000)
    ref_partial = mod(x_partial, device)
    monkeypatch.setattr(sub_nn_mod, "_MAX_FLAT_TABLE_NUMEL", 1)
    assert torch.equal(out_partial_fb, ref_partial)
    assert torch.equal(mod.get_cat_n_embd(x_partial), ref_partial[:, :, :1, :])

    # Full augmented input (2 categorical + 3 positional columns) in get_cat_n_embd
    pos_seq = mod.get_pos_seq(2).to(device)
    pos_fut = mod.get_pos_fut(2).to(device)
    is_fut = mod.get_is_fut(2).to(device)
    aug = torch.cat((x, pos_seq, pos_fut, is_fut), dim=2).long()
    out_aug_fb = mod.get_cat_n_embd(aug)
    monkeypatch.setattr(sub_nn_mod, "_MAX_FLAT_TABLE_NUMEL", 16_000_000)
    ref_aug_flat = mod.get_cat_n_embd(aug)
    assert torch.equal(out_aug_fb, ref_aug_flat)
    assert torch.equal(out_aug_fb, ref)


def test_inference_mode_then_backward_on_same_instance():
    device = torch.device("cpu")
    mod = sub_nn_mod.embedding_cat_variables(10, 3, 8, [], device)
    with torch.inference_mode():
        out_inf = mod(4, device)
    assert out_inf.shape == (4, 10, 3, 8)

    # Subsequent grad-enabled call must not fail with inference-tensor error
    out_grad = mod(4, device)
    assert out_grad.shape == (4, 10, 3, 8)
    assert torch.equal(out_grad, out_inf)
    out_grad.sum().backward()
    assert mod.cat_n_embd[0].weight.grad is not None
