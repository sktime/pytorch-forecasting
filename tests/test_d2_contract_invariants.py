"""Contract and invariant tests for v2 DataModules and ScalerAdapter (#2649)."""

import pandas as pd
import pytest
import torch

from pytorch_forecasting.data.encoders import TorchNormalizer

from pytorch_forecasting.data.data_module._encoder_decoder_data_module import (
    EncoderDecoderTimeSeriesDataModule,
)
from pytorch_forecasting.data.timeseries._timeseries_v2 import TimeSeries


def _make_panel(n_series: int = 3, n_steps: int = 10) -> TimeSeries:
    rows = [
        {"group": g, "time_idx": t, "target": float(t + g * 10)}
        for g in range(n_series)
        for t in range(n_steps)
    ]
    return TimeSeries(
        data=pd.DataFrame(rows),
        time="time_idx",
        target="target",
        group=["group"],
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#2649: default (0.7, 0.15, 0.15) split yields empty val_indices " "on 3 series"
    ),
)
def test_default_split_has_no_empty_partition_on_small_panel():
    ts = _make_panel(n_series=3, n_steps=10)
    dm = EncoderDecoderTimeSeriesDataModule(
        time_series=ts,
        max_encoder_length=3,
        max_prediction_length=2,
    )
    dm._ensure_split()
    assert len(dm._train_indices) > 0
    assert len(dm._val_indices) > 0
    assert len(dm._test_indices) > 0


@pytest.mark.xfail(
    strict=True,
    reason="#2649: _ensure_split uses unseeded torch.randperm(total_series)",
)
def test_ensure_split_is_deterministic_without_global_seed():
    ts = _make_panel(n_series=10, n_steps=10)
    dm1 = EncoderDecoderTimeSeriesDataModule(
        time_series=ts, max_encoder_length=3, max_prediction_length=2
    )
    dm2 = EncoderDecoderTimeSeriesDataModule(
        time_series=ts, max_encoder_length=3, max_prediction_length=2
    )
    dm1._ensure_split()
    dm2._ensure_split()
    assert torch.equal(dm1._split_indices, dm2._split_indices)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#2649: empty windows raises IndexError on frames[0] in "
        "_inverse_transform_target"
    ),
)
def test_inverse_transform_target_empty_windows():
    ts = _make_panel(n_series=3, n_steps=10)
    dm = EncoderDecoderTimeSeriesDataModule(
        time_series=ts, max_encoder_length=3, max_prediction_length=2
    )
    dm.setup("fit")
    empty = torch.empty((0, 2))
    out = dm._inverse_transform_target(empty, windows=[])
    assert out.shape == empty.shape
    assert out.dtype == empty.dtype


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#2649: setup('predict') without prior fit silently returns "
        "un-inverted tensor"
    ),
)
def test_inverse_transform_target_unfitted_predict_warns_or_raises():
    ts = _make_panel(n_series=3, n_steps=10)
    dm = EncoderDecoderTimeSeriesDataModule(
        time_series=ts,
        max_encoder_length=3,
        max_prediction_length=2,
        target_normalizer=TorchNormalizer(),
    )
    dm.setup("predict")
    y_dummy = torch.tensor([[1.0, 2.0]])
    with pytest.raises((RuntimeError, ValueError)):
        dm._inverse_transform_target(y_dummy, windows=[(0, 0, 3, 5)])
