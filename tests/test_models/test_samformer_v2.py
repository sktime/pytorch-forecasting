"""Tests for the Samformer v2 model."""

import torch

from pytorch_forecasting.metrics import MAE
from pytorch_forecasting.models.samformer._samformer_v2 import Samformer


def test_revin_forecast_follows_scale_of_target():
    """With RevIN, shifting and scaling the target does the same to the forecast."""
    metadata = {"max_encoder_length": 24, "max_prediction_length": 6, "encoder_cont": 0}
    model = Samformer(loss=MAE(), hidden_size=16, use_revin=True, metadata=metadata)
    x = {"encoder_cont": torch.empty(4, 24, 0), "target_past": torch.randn(4, 24, 1)}
    x_scaled = {**x, "target_past": 50 * x["target_past"] + 1000}

    expected = 50 * model(x)["prediction"] + 1000
    torch.testing.assert_close(
        model(x_scaled)["prediction"], expected, rtol=1e-3, atol=0
    )
