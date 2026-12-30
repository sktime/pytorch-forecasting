"""Tests for the v2 forecaster base class."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.models.base._base_forecaster import _align_features_to_fitted


def _frame():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "series_id": np.repeat(["a", "b"], 10),
            "time_idx": np.tile(np.arange(10), 2),
        }
    )
    frame["a"] = rng.normal(size=len(frame))
    frame["b"] = rng.normal(size=len(frame))
    frame["y"] = 2.0 * frame["a"] - 3.0 * frame["b"]
    return frame


def _fitted(frame):
    """A stand-in for a fitted datamodule, which only exposes ``time_series``."""
    time_series = TimeSeries(
        frame,
        time="time_idx",
        target="y",
        group=["series_id"],
        num=["a", "b"],
        known=[],
        unknown=["a", "b"],
    )
    return SimpleNamespace(time_series=time_series)


def test_alignment_keeps_the_resolved_target():
    """An omitted ``target`` must not be re-inferred from the new column order."""
    frame = _frame()
    fitted = _fitted(frame)

    # no ``target``: TimeSeries resolves it from the last column, here ``y``
    data = TimeSeries(
        frame[["series_id", "time_idx", "b", "a", "y"]],
        time="time_idx",
        group=["series_id"],
        num=["a", "b"],
        known=[],
        unknown=["a", "b"],
    )
    assert data.target is None
    assert data._target == ["y"]

    aligned = _align_features_to_fitted(data, fitted)

    assert aligned._target == fitted.time_series._target
    assert aligned.feature_cols == fitted.time_series.feature_cols
    assert list(aligned.data.columns) == [
        "series_id",
        "time_idx",
        "y",
        "a",
        "b",
    ]


def test_alignment_keeps_missing_future_features_out():
    """A future frame may omit features; alignment must not add them back."""
    frame = _frame()
    fitted = _fitted(frame)

    future = frame[["series_id", "time_idx", "b", "y"]].copy()
    data = TimeSeries(
        frame[["series_id", "time_idx", "b", "a", "y"]],
        data_future=future,
        time="time_idx",
        target="y",
        group=["series_id"],
        num=["a", "b"],
        known=[],
        unknown=["a", "b"],
    )

    aligned = _align_features_to_fitted(data, fitted)

    assert list(aligned.data_future.columns) == ["series_id", "time_idx", "y", "b"]
    assert "a" not in aligned.data_future.columns


def test_alignment_raises_on_a_different_feature():
    """A feature the model was not fitted on raises instead of predicting."""
    frame = _frame()
    fitted = _fitted(frame)

    other = TimeSeries(
        frame.rename(columns={"b": "c"}),
        time="time_idx",
        target="y",
        group=["series_id"],
        num=["a", "c"],
        known=[],
        unknown=["a", "c"],
    )
    with pytest.raises(ValueError, match="do not match"):
        _align_features_to_fitted(other, fitted)
