"""Basic test suite for Naive v2 model."""

from lightning.pytorch import Trainer
import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.data.data_module import EncoderDecoderTimeSeriesDataModule
from pytorch_forecasting.data.encoders import EncoderNormalizer
from pytorch_forecasting.metrics import MAE, SMAPE
from pytorch_forecasting.models.naive import Naive, NaiveForecaster


@pytest.fixture
def basic_encoder_decoder_data_module():
    """Create a basic EncoderDecoderTimeSeriesDataModule for testing."""
    np.random.seed(42)
    series_len = 30
    df = pd.DataFrame(
        {
            "time_idx": np.tile(np.arange(series_len, dtype=np.int64), 2),
            "group_id": np.repeat(["group_0", "group_1"], series_len),
            "value": np.random.rand(series_len * 2).astype(np.float32),
        }
    )
    df["group_id"] = df["group_id"].astype("category")

    ts = TimeSeries(
        data=df,
        time="time_idx",
        target="value",
        group=["group_id"],
        num=["value"],
        cat=[],
    )

    dm = EncoderDecoderTimeSeriesDataModule(
        time_series=ts,
        batch_size=2,
        max_encoder_length=8,
        max_prediction_length=4,
    )
    dm.setup("fit")
    return dm


@pytest.fixture
def model(basic_encoder_decoder_data_module):
    """Initialize a Naive v2 model using real datamodule metadata."""
    return Naive(
        loss=MAE(),
        logging_metrics=[SMAPE()],
        metadata=basic_encoder_decoder_data_module.metadata,
    )


def test_basic_model_initialization(model, basic_encoder_decoder_data_module):
    """Verify metadata wiring and zero-parameter baseline invariants."""
    metadata = basic_encoder_decoder_data_module.metadata

    assert isinstance(model, Naive)
    assert model.prediction_length == metadata["max_prediction_length"]
    assert list(model.parameters()) == []
    assert model.configure_optimizers() is None


def test_last_value_repeat_exact(model):
    """Verify forward() repeats the exact last observed target value."""
    # Shape: (batch_size=2, encoder_length=4, n_targets=1)
    history = torch.tensor(
        [
            [[1.0], [2.0], [3.0], [10.0]],
            [[5.0], [6.0], [7.0], [20.0]],
        ]
    )

    model.eval()
    with torch.no_grad():
        pred = model({"target_past": history})["prediction"]

    expected = torch.tensor(
        [
            [[10.0]] * model.prediction_length,
            [[20.0]] * model.prediction_length,
        ]
    )

    assert pred.shape == (2, model.prediction_length, 1)
    assert torch.allclose(pred, expected)


def test_last_value_repeat_2d_target(model):
    """Verify forward() handles 2D univariate target_past tensors (B, L)."""
    history = torch.tensor(
        [
            [1.0, 2.0, 3.0, 10.0],
            [5.0, 6.0, 7.0, 20.0],
        ]
    )

    model.eval()
    with torch.no_grad():
        pred = model({"target_past": history})["prediction"]

    expected = torch.tensor(
        [
            [[10.0]] * model.prediction_length,
            [[20.0]] * model.prediction_length,
        ]
    )

    assert pred.shape == (2, model.prediction_length, 1)
    assert torch.allclose(pred, expected)


def test_invalid_target_past_raises(model):
    """Test that the model raises a ValueError
    when 'target_past' is missing or empty."""
    with pytest.raises(ValueError):
        model({})  # Missing 'target_past'

    with pytest.raises(ValueError):
        model({"target_past": torch.empty(2, 0, 1)})  # Empty target_past


def test_multivariate_raises(model, basic_encoder_decoder_data_module):
    """Verify multi-target metadata and inputs raise ValueError."""
    meta = dict(basic_encoder_decoder_data_module.metadata)
    meta["target"] = 3
    with pytest.raises(ValueError, match="single-target"):
        Naive(loss=MAE(), metadata=meta)

    with pytest.raises(ValueError, match="single-target"):
        model({"target_past": torch.randn(2, 8, 3)})


def test_encoder_normalizer_raises(basic_encoder_decoder_data_module):
    """Verify per-window EncoderNormalizer is rejected cleanly on fit()."""
    dm = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=6,
        max_prediction_length=3,
        target_normalizer=EncoderNormalizer(),
    )
    forecaster = NaiveForecaster(datamodule=dm)
    with pytest.raises(ValueError, match="per-window target normalizers"):
        forecaster.fit(basic_encoder_decoder_data_module.time_series, save_ckpt=False)


def test_auto_normalizer_global_succeeds(basic_encoder_decoder_data_module):
    """Verify target_normalizer='auto' works when resolved to a global normalizer."""
    dm = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=8,
        max_prediction_length=3,
        target_normalizer="auto",
    )
    trainer = Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    forecaster = NaiveForecaster(datamodule=dm, trainer=trainer)
    forecaster.fit(basic_encoder_decoder_data_module.time_series, save_ckpt=False)
    assert not forecaster.datamodule_._target_normalizer.fit_per_sequence


def test_auto_normalizer_per_window_raises():
    """Verify target_normalizer='auto' raises when resolved to EncoderNormalizer."""
    np.random.seed(42)
    series_len = 60
    df = pd.DataFrame(
        {
            "time_idx": np.tile(np.arange(series_len, dtype=np.int64), 2),
            "group_id": np.repeat(["group_0", "group_1"], series_len),
            "value": np.random.rand(series_len * 2).astype(np.float32),
        }
    )
    df["group_id"] = df["group_id"].astype("category")
    ts = TimeSeries(
        data=df,
        time="time_idx",
        target="value",
        group=["group_id"],
        num=["value"],
        cat=[],
    )

    dm = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=25,
        max_prediction_length=3,
        target_normalizer="auto",
    )
    trainer = Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    forecaster = NaiveForecaster(datamodule=dm, trainer=trainer)
    with pytest.raises(ValueError, match="per-window target normalizers"):
        forecaster.fit(ts, save_ckpt=False)
