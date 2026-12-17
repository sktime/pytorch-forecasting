import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import RobustScaler, StandardScaler
import torch

from pytorch_forecasting.adapters.scaler_adapters import (
    ScalerAdapter,
    get_scaler_strategy,
)
from pytorch_forecasting.adapters.scaler_strategy import (
    EncoderNormalizerStrategy,
    GroupNormalizerStrategy,
    LabelEncoderStrategy,
    ScalerStrategy,
    SklearnStrategy,
)
from pytorch_forecasting.adapters.utils import (
    _is_sklearn_transformer,
    _series_from,
    _to_numpy,
    _to_tensor,
    _was_2d_singleton,
)
from pytorch_forecasting.data.encoders import (
    EncoderNormalizer,
    GroupNormalizer,
    MultiNormalizer,
    NaNLabelEncoder,
    TorchNormalizer,
)


def test_utils_conversions_and_checks():
    t = torch.tensor([1.0, 2.0, 3.0])
    arr = np.array([1.0, 2.0, 3.0])
    ser = pd.Series([1.0, 2.0, 3.0])

    for inp in (t, arr, ser):
        np_out = _to_numpy(inp)
        assert isinstance(np_out, np.ndarray)
        np.testing.assert_allclose(np_out, [1.0, 2.0, 3.0])

        tensor_out = _to_tensor(inp)
        assert isinstance(tensor_out, torch.Tensor)
        assert tensor_out.dtype == torch.float32
        assert torch.allclose(tensor_out, t)

    assert _to_tensor(arr, dtype=torch.float64).dtype == torch.float64

    assert _is_sklearn_transformer(StandardScaler()) is True
    assert _is_sklearn_transformer(RobustScaler()) is True
    assert _is_sklearn_transformer(TorchNormalizer()) is False
    assert _is_sklearn_transformer(EncoderNormalizer()) is False
    assert _is_sklearn_transformer(GroupNormalizer()) is False
    assert _is_sklearn_transformer(NaNLabelEncoder()) is False
    assert _is_sklearn_transformer(None) is False

    assert _series_from(ser) is ser
    assert isinstance(_series_from(arr), pd.Series)
    s_from_2d = _series_from(torch.tensor([[1.0], [2.0], [3.0]]))
    assert isinstance(s_from_2d, pd.Series)
    assert len(s_from_2d) == 3

    assert _was_2d_singleton(torch.zeros(4, 1)) is True
    assert _was_2d_singleton(torch.zeros(4)) is False
    assert _was_2d_singleton(torch.zeros(4, 2)) is False
    assert _was_2d_singleton(np.zeros((4, 1))) is False


@pytest.mark.parametrize(
    "scaler,expected_cls,expected_fit_per_seq,expected_label_enc",
    [
        (EncoderNormalizer(), EncoderNormalizerStrategy, True, False),
        (StandardScaler(), SklearnStrategy, False, False),
        (RobustScaler(), SklearnStrategy, False, False),
        (NaNLabelEncoder(), LabelEncoderStrategy, False, True),
        (GroupNormalizer(), GroupNormalizerStrategy, False, False),
        (TorchNormalizer(), ScalerStrategy, False, False),
    ],
)
def test_get_scaler_strategy_dispatch(
    scaler, expected_cls, expected_fit_per_seq, expected_label_enc
):
    strategy = get_scaler_strategy(scaler)
    assert isinstance(strategy, expected_cls)
    assert strategy.get_tag("fit_per_sequence") is expected_fit_per_seq
    assert strategy.get_tag("is_label_encoder") is expected_label_enc


def test_scaler_adapter_none_scaler():
    adapter = ScalerAdapter(None)
    assert adapter.is_multi is False
    assert adapter.is_label_encoder is False
    assert adapter.fit_per_sequence is False
    assert adapter.label_encoder_mask == [False]

    data = np.array([1.0, 2.0, 3.0])
    assert adapter.fit(data) is adapter
    out = adapter.transform(data)
    assert isinstance(out, torch.Tensor)
    assert torch.allclose(out, torch.tensor([1.0, 2.0, 3.0]))


@pytest.mark.parametrize(
    "scaler",
    [
        TorchNormalizer(),
        EncoderNormalizer(),
        StandardScaler(),
        RobustScaler(),
    ],
)
@pytest.mark.parametrize(
    "data",
    [
        torch.tensor([1.0, 2.0, 3.0, 4.0]),
        torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
        np.array([1.0, 2.0, 3.0, 4.0]),
        pd.Series([1.0, 2.0, 3.0, 4.0]),
    ],
)
def test_scaler_adapter_single_target_inputs(scaler, data):
    adapter = ScalerAdapter(scaler)
    out = adapter.fit_transform(data)
    assert isinstance(out, torch.Tensor)
    expected_shape = data.shape if isinstance(data, torch.Tensor) else (4,)
    assert out.shape == expected_shape
    assert torch.isfinite(out).all()


def test_scaler_adapter_label_encoder():
    adapter = ScalerAdapter(NaNLabelEncoder())
    assert adapter.is_label_encoder is True
    assert adapter.fit_per_sequence is False
    assert adapter.label_encoder_mask == [True]

    cats = pd.Series(["a", "b", "a", "c"])
    out_1d = adapter.fit_transform(cats)
    assert isinstance(out_1d, torch.Tensor)
    assert out_1d.shape == (4,)

    nums_2d = torch.tensor([[0.0], [1.0], [0.0], [2.0]])
    adapter_num = ScalerAdapter(NaNLabelEncoder())
    out_2d = adapter_num.fit_transform(nums_2d)
    assert isinstance(out_2d, torch.Tensor)
    assert out_2d.shape == (4, 1)


def test_scaler_adapter_group_normalizer():
    adapter = ScalerAdapter(GroupNormalizer(groups=["group"]))
    X = pd.DataFrame({"group": ["g1", "g1", "g2", "g2"]})
    y_1d = torch.tensor([1.0, 2.0, 10.0, 20.0])
    y_2d = y_1d.unsqueeze(-1)

    with pytest.raises(AssertionError):
        adapter.fit(y_1d)

    adapter.fit(y_1d, X)
    with pytest.raises(AssertionError):
        adapter.transform(y_1d)

    out_1d = adapter.transform(y_1d, X)
    assert isinstance(out_1d, torch.Tensor)
    assert out_1d.shape == (4,)

    out_2d = adapter.transform(y_2d, X)
    assert isinstance(out_2d, torch.Tensor)
    assert out_2d.shape == (4, 1)


def test_scaler_adapter_fit_transform_sequence_single():
    enc_adapter = ScalerAdapter(EncoderNormalizer())
    seq = torch.tensor([10.0, 20.0, 30.0, 40.0])
    out_enc = enc_adapter.fit_transform_sequence(seq)
    assert isinstance(out_enc, torch.Tensor)
    assert out_enc.shape == seq.shape
    assert torch.allclose(out_enc.mean(), torch.tensor(0.0), atol=1e-5)

    torch_adapter = ScalerAdapter(TorchNormalizer())
    torch_adapter.fit(seq)
    out_non_seq = torch_adapter.fit_transform_sequence(seq)
    assert isinstance(out_non_seq, torch.Tensor)
    assert torch.allclose(out_non_seq, seq)


def test_scaler_adapter_multi_normalizer():
    multi = MultiNormalizer([TorchNormalizer(), EncoderNormalizer()])
    adapter = ScalerAdapter(multi)
    assert adapter.is_multi is True
    assert adapter.is_label_encoder is False
    assert adapter.fit_per_sequence is True
    assert adapter.label_encoder_mask == [False, False]

    data = torch.tensor(
        [
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [4.0, 40.0],
        ]
    )
    out = adapter.fit_transform(data)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (4, 2)

    seq_out = adapter.fit_transform_sequence(data)
    assert isinstance(seq_out, torch.Tensor)
    assert seq_out.shape == (4, 2)
    # First column is not per-sequence, second column (EncoderNormalizer) is re-fit
    assert torch.allclose(seq_out[:, 0], data[:, 0])
    assert torch.allclose(seq_out[:, 1].mean(), torch.tensor(0.0), atol=1e-5)


def test_scaler_adapter_multi_normalizer_1d_and_labels():
    multi = MultiNormalizer([EncoderNormalizer()])
    adapter = ScalerAdapter(multi)
    seq_1d = torch.tensor([1.0, 2.0, 3.0, 4.0])
    out_seq = adapter.fit_transform_sequence(seq_1d)
    assert out_seq.shape == (4, 1)

    mixed = MultiNormalizer([TorchNormalizer(), NaNLabelEncoder()])
    mixed_adapter = ScalerAdapter(mixed)
    assert mixed_adapter.label_encoder_mask == [False, True]
