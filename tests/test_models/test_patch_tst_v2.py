"""PatchTST v2 tests that the generic v2 test framework does not cover."""

import numpy as np
import pandas as pd
import torch

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.data.data_module import EncoderDecoderTimeSeriesDataModule
from pytorch_forecasting.metrics import MAE
from pytorch_forecasting.models.patch_tst._patch_tst_v2 import PatchTST_v2


def test_forecast_depends_on_target_history():
    """The forecast must change when only the past values of the target change.

    Failure case: the model read the target from a batch key which the data module
    does not provide, and silently used zeros instead of the target history.
    """
    n_series, n_samples = 3, 60
    time_idx = np.tile(np.arange(n_samples), n_series)
    data = pd.DataFrame(
        {
            "time_idx": time_idx,
            "series_id": np.repeat(np.arange(n_series), n_samples),
            "value": np.sin(time_idx / 5).astype("float32"),
            "feat": np.cos(time_idx / 5).astype("float32"),
        }
    )
    ts = TimeSeries(
        data,
        time="time_idx",
        target="value",
        group=["series_id"],
        num=["feat"],
        cat=[],
        known=["feat"],
        unknown=["value"],
    )
    dm = EncoderDecoderTimeSeriesDataModule(
        ts, max_encoder_length=16, max_prediction_length=4, batch_size=4
    )
    dm.setup("fit")
    x, _ = next(iter(dm.train_dataloader()))

    model = PatchTST_v2(loss=MAE(), metadata=dm.metadata, patch_len=4, stride=4)
    model.eval()

    x_changed = {**x, "target_past": torch.randn_like(x["target_past"])}
    with torch.no_grad():
        prediction = model(x)["prediction"]
        prediction_changed = model(x_changed)["prediction"]

    assert prediction.shape == (4, 4, 1)
    assert not torch.allclose(prediction, prediction_changed)
