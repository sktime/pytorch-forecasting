from lightning.pytorch import Trainer
import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.data.data_module import TslibDataModule
from pytorch_forecasting.metrics import QuantileLoss
from pytorch_forecasting.models.msgnet import MSGNet, MSGNetForecaster


@pytest.mark.parametrize(
    ("target_dim", "quantiles"),
    [(1, [0.1, 0.4, 0.9]), (2, [0.1, 0.5, 0.9])],
)
def test_to_prediction_selects_median_quantile_for_single_and_multiple_targets(
    target_dim, quantiles
):
    metadata = {
        "context_length": 8,
        "prediction_length": 3,
        "n_features": {"target": target_dim},
    }
    model = MSGNet(
        loss=QuantileLoss(quantiles=quantiles),
        hidden_size=8,
        d_ff=8,
        n_heads=2,
        e_layers=1,
        top_k=1,
        conv_channel=2,
        skip_channel=2,
        gcn_depth=1,
        node_dim=4,
        metadata=metadata,
    )
    shape = (2, 3, 3) if target_dim == 1 else (2, 3, target_dim, 3)
    raw_prediction = torch.arange(np.prod(shape), dtype=torch.float32).reshape(shape)

    point_prediction = model.to_prediction({"prediction": raw_prediction})

    assert point_prediction.shape == raw_prediction.shape[:-1]
    assert torch.equal(point_prediction, raw_prediction[..., 1])


def _two_target_time_series():
    rows = []
    for series_id in range(3):
        for time_idx in range(32):
            rows.append(
                {
                    "series_id": series_id,
                    "time_idx": time_idx,
                    "target_a": np.sin(time_idx / 3) + series_id,
                    "target_b": np.cos(time_idx / 4) + series_id,
                }
            )

    return TimeSeries(
        pd.DataFrame(rows),
        time="time_idx",
        target=["target_a", "target_b"],
        group=["series_id"],
        num=["target_a", "target_b"],
        unknown=["target_a", "target_b"],
    )


def test_forecaster_prediction_preserves_multitarget_output():
    time_series = _two_target_time_series()
    forecaster = MSGNetForecaster(
        hidden_size=8,
        d_ff=8,
        n_heads=2,
        e_layers=1,
        top_k=1,
        conv_channel=2,
        skip_channel=2,
        gcn_depth=1,
        node_dim=4,
        dropout=0.0,
        loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
        datamodule=TslibDataModule(
            context_length=8,
            prediction_length=2,
            batch_size=2,
            train_val_test_split=(0.7, 0.15, 0.15),
        ),
    )
    datamodule = forecaster._build_datamodule(time_series)
    forecaster._build_model(datamodule.metadata)

    trainer = Trainer(
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=False,
        logger=False,
        accelerator="cpu",
    )

    raw = forecaster.predict(time_series, mode="raw", trainer=trainer)
    assert raw["prediction"].shape[2:] == (2, 3)

    prediction = forecaster.predict(time_series, trainer=trainer)
    prediction_columns = prediction.to_pandas().columns
    target_columns = [
        column for column in ("target_a", "target_b") if column in prediction_columns
    ]

    assert target_columns == ["target_a", "target_b"]
