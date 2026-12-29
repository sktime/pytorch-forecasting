"""Tests for NBEATSx with the v2 forecaster API."""

from lightning.pytorch import Trainer
import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.data.data_module import EncoderDecoderTimeSeriesDataModule
from pytorch_forecasting.layers._nbeats._nbeatsx import NBEATSxBlock
from pytorch_forecasting.metrics import MAE, MASE
from pytorch_forecasting.models import NBeatsXForecaster


@pytest.fixture
def data():
    time = np.tile(np.arange(12), 4)
    group = np.repeat(np.arange(4), 12)
    return TimeSeries(
        pd.DataFrame(
            {
                "time": time,
                "group": group,
                "observed": np.sin(time),
                "observed_category": time % 3,
                "known": np.cos(time),
                "known_category": time % 2,
                "static": group % 2,
                "value": 2.0 + np.sin(time) + time / 10,
            }
        ),
        time="time",
        group="group",
        target="value",
        known=["known", "known_category"],
        cat=["observed_category", "known_category", "static"],
        static=["static"],
    )


@pytest.mark.parametrize("loss", [None, torch.nn.L1Loss()])
def test_forecaster_exogenous_fit_predict(data, tmp_path, loss):
    model = NBeatsXForecaster(
        stack_types=["exogenous"],
        widths=[8],
        num_blocks=[1],
        num_block_layers=[1],
        loss=loss,
        logging_metrics=[MASE(), MAE(), torch.nn.MSELoss()],
        datamodule=EncoderDecoderTimeSeriesDataModule(
            max_encoder_length=4,
            max_prediction_length=2,
            train_val_test_split=(0.75, 0.25),
            batch_size=4,
        ),
        trainer=Trainer(
            max_epochs=1,
            limit_train_batches=1,
            limit_val_batches=1,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=True,
            enable_progress_bar=False,
        ),
    )
    checkpoint = model.fit(data, ckpt_dir=tmp_path)
    assert "train_MASE" in model.trainer_.callback_metrics
    assert "val_MASE" in model.trainer_.callback_metrics
    assert torch.isfinite(model.trainer_.callback_metrics["val_MSELoss"])
    assert model.model.forecaster is NBeatsXForecaster
    model_cls = type(model.model)
    if loss is None:
        direct = model_cls.load_from_checkpoint(
            checkpoint, metadata=model.model.metadata
        )
        assert isinstance(direct.loss, MASE)
    else:
        with pytest.raises(ValueError, match="Pass the original loss"):
            model_cls.load_from_checkpoint(checkpoint, metadata=model.model.metadata)
        direct = model_cls.load_from_checkpoint(
            checkpoint, metadata=model.model.metadata, loss=torch.nn.L1Loss()
        )
        assert isinstance(direct.loss, torch.nn.L1Loss)
    prediction = model.predict(data, return_info=["x"])
    assert isinstance(prediction, TimeSeries)
    assert prediction.metadata.is_prediction
    assert np.isfinite(prediction.to_pandas()["value"]).all()

    x = prediction.info["x"]
    restored = NBeatsXForecaster(ckpt_path=checkpoint)
    with torch.no_grad():
        torch.testing.assert_close(
            restored.model.eval()(x)["prediction"], model.model.eval()(x)["prediction"]
        )
    block = model.model.net_blocks[0]
    with torch.no_grad():
        block.theta_b_fc.weight.zero_()
        block.theta_b_fc.bias.copy_(torch.tensor([2.0, 3.0]))
        block.theta_f_fc.weight.zero_()
        block.theta_f_fc.bias.copy_(torch.tensor([4.0, 5.0]))
        out = model.model(x)
    torch.testing.assert_close(
        out["backcast"].squeeze(-1),
        2 * x["encoder_cont"][..., 1] + 3 * x["encoder_cat"][..., 1],
    )
    torch.testing.assert_close(
        out["prediction"].squeeze(-1),
        4 * x["decoder_cont"][..., 0] + 5 * x["decoder_cat"][..., 0],
    )


def test_one_step_seasonal_basis():
    block = NBEATSxBlock("seasonality", 4, 4, 1, 8, 1, 3, 0, 0.0)
    with torch.no_grad():
        block.theta_b_fc.weight.zero_()
        block.theta_b_fc.bias.fill_(2)
        block.theta_f_fc.weight.zero_()
        block.theta_f_fc.bias.fill_(3)
    backcast, forecast = block(torch.zeros(2, 4), torch.empty(2, 0), None, None)
    torch.testing.assert_close(backcast, torch.full((2, 4), 2.0))
    torch.testing.assert_close(forecast, torch.full((2, 1), 3.0))


def test_future_prediction_uses_only_observed_encoder(data):
    future_time = np.tile(np.arange(12, 18), 4)
    future = pd.DataFrame(
        {
            "time": future_time,
            "group": np.repeat(np.arange(4), 6),
            "known": np.cos(future_time),
            "known_category": future_time % 2,
        }
    )
    future_data = TimeSeries(
        data.data,
        data_future=future,
        time="time",
        group="group",
        target="value",
        known=["known", "known_category"],
        cat=["observed_category", "known_category", "static"],
        static=["static"],
    )
    model = NBeatsXForecaster(
        widths=[8],
        num_blocks=[1],
        num_block_layers=[1],
        datamodule=EncoderDecoderTimeSeriesDataModule(
            max_encoder_length=4,
            max_prediction_length=2,
            train_val_test_split=(0.75, 0.25),
            batch_size=4,
        ),
        trainer=Trainer(
            max_epochs=1,
            limit_train_batches=1,
            limit_val_batches=1,
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
        ),
    )
    model.fit(data, save_ckpt=False)
    result = model.predict(future_data, return_info=["x"])
    assert result.info["x"]["encoder_mask"].all()
    frame = result.to_pandas()
    assert np.isfinite(frame["value"]).all()
    assert (frame["time"] == 12).any()
    assert frame["time"].max() == 13

    reordered = TimeSeries(
        data.data[
            [
                "time",
                "group",
                "known",
                "known_category",
                "observed",
                "observed_category",
                "static",
                "value",
            ]
        ],
        data_future=future,
        time="time",
        group="group",
        known=["known", "known_category"],
        cat=["observed_category", "known_category", "static"],
        static=["static"],
    )
    aligned_result = model.predict(reordered, return_info=["x"])
    pd.testing.assert_frame_equal(frame, aligned_result.to_pandas())
    assert aligned_result.info["x"]["encoder_mask"].all()


@pytest.mark.parametrize(
    ("metadata_change", "match"),
    [
        ({"target": 2}, "single continuous target"),
        ({"min_encoder_length": 2}, "fixed encoder and prediction"),
    ],
)
def test_forecaster_validates_metadata(data, metadata_change, match):
    datamodule = EncoderDecoderTimeSeriesDataModule(time_series=data)
    metadata = dict(datamodule.metadata)
    metadata.update(metadata_change)
    with pytest.raises(ValueError, match=match):
        NBeatsXForecaster.get_cls()(metadata=metadata)


def test_forecaster_rejects_categorical_target(data):
    datamodule = EncoderDecoderTimeSeriesDataModule(time_series=data)
    schema = dict(datamodule.time_series_metadata)
    schema["col_type"] = {**schema["col_type"], "value": "C"}
    with pytest.raises(ValueError, match="single continuous target"):
        NBeatsXForecaster.get_cls()(metadata=datamodule.metadata, schema=schema)
