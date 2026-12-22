"""Tests for the time values in the windows of ``TslibDataModule``."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.data.data_module import TslibDataModule
from pytorch_forecasting.data.data_module._tslib_data_module import (
    _time_values_to_tensor,
)

START = pd.Timestamp("2024-01-01").value
DAY = 86_400 * 10**9
DAYS = [START + i * DAY for i in range(6)]


def _make_data_module(times):
    """Return a data module with one series that has the given six time values."""
    df = pd.DataFrame(
        {
            "time": times,
            "target": [1.0, 1.2, 1.5, 1.9, 2.0, 2.5],
            "feature": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        }
    )
    ts = TimeSeries(
        data=df,
        time="time",
        target="target",
        num=["feature"],
        known=["feature"],
        unknown=["target"],
    )
    return TslibDataModule(
        time_series=ts, context_length=3, prediction_length=2, batch_size=2
    )


@pytest.mark.parametrize(
    "times, expected",
    [
        ([10, 12, 15, 19, 20, 25], [10, 12, 15, 19, 20, 25]),
        (pd.date_range("2024-01-01", periods=6), DAYS),
        (pd.date_range("2024-01-01", periods=6).astype("datetime64[s]"), DAYS),
        (pd.date_range("2024-01-01", periods=6, tz="UTC"), DAYS),
        (pd.date_range("2024-01-01 05:30", periods=6, tz="Asia/Kolkata"), DAYS),
        # consecutive periods are 1 apart, although months differ in length
        (pd.period_range("1970-02", periods=6, freq="M"), [1, 2, 3, 4, 5, 6]),
    ],
    ids=["irregular_int", "datetime", "seconds", "utc", "timezone", "period"],
)
def test_windows_have_the_values_of_the_time_column(times, expected):
    """Windows contain real time values. Datetimes are int64 nanoseconds since the
    epoch (UTC), whatever their unit or time zone."""
    dm = _make_data_module(times)
    dm.setup(stage="fit")

    x, _ = dm.train_dataset[0]
    assert x["history_time_idx"].dtype == torch.int64
    assert x["history_time_idx"].tolist() == expected[:3]
    assert x["future_time_idx"].tolist() == expected[3:5]

    batch, _ = next(iter(dm.train_dataloader()))
    assert batch["history_time_idx"].shape == (2, 3)
    assert batch["future_time_idx"].shape == (2, 2)


@pytest.mark.parametrize(
    "values, expected, dtype",
    [
        (np.array([1, 2], dtype=np.int32), [1, 2], torch.int64),
        (np.array([1, 2], dtype=np.uint64), [1, 2], torch.int64),
        (np.array([1, 2], dtype=object), [1, 2], torch.int64),
        (np.array([10.5, 12.5]), [10.5, 12.5], torch.float64),
        (np.array([10.5, 12.5], dtype=object), [10.5, 12.5], torch.float64),
        (np.array([1, 2], dtype="timedelta64[s]"), [10**9, 2 * 10**9], torch.int64),
        (
            np.array(
                [
                    pd.Timestamp("2024-01-01 01:00+01:00"),
                    pd.Timestamp("2024-01-02 02:00+02:00"),
                ],
                dtype=object,
            ),
            DAYS[:2],
            torch.int64,
        ),
    ],
    ids=[
        "int32",
        "uint64",
        "object_int",
        "float",
        "object_float",
        "timedelta",
        "mixed_utc_offsets",
    ],
)
def test_time_values_to_tensor(values, expected, dtype):
    """Integers have the same dtype for all series, so that windows can be stacked."""
    result = _time_values_to_tensor(values)
    assert result.dtype == dtype
    assert result.tolist() == expected


@pytest.mark.parametrize(
    "times, message",
    [
        (pd.to_datetime(["2024-01-01", None, *["2024-01-03"] * 4]), "missing"),
        ([0.0, np.nan, 2.0, 3.0, 4.0, 5.0], "missing"),
        ([0.0, 1.0, 2.0, 3.0, 4.0, np.inf], "must be finite"),
        ([datetime(2300, 1, i) for i in range(1, 7)], "int64 nanoseconds"),
        ([2**63 + i for i in range(6)], "must fit int64"),
        ([10**30 + i for i in range(6)], "must fit int64"),
        (np.array([0.5, 1, 2, 3, 4, 2**63], dtype=object), "must fit int64"),
        ([f"2024-01-0{i}" for i in range(1, 7)], "got string values"),
        ([str(i) for i in range(6)], "got string values"),
    ],
    ids=[
        "nat",
        "nan",
        "inf",
        "datetime_range",
        "uint64",
        "huge_int",
        "huge_int_and_floats",
        "string",
        "numeric_string",
    ],
)
def test_setup_rejects_invalid_time_values(times, message):
    """Invalid time values raise at setup, before the first batch is loaded."""
    dm = _make_data_module(times)
    with pytest.raises(ValueError, match=message):
        dm.setup(stage="fit")
