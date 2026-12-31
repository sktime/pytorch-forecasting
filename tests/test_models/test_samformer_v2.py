"""Tests for the Samformer v2 model."""

import pytest
import torch

from pytorch_forecasting.metrics import MAE, QuantileLoss
from pytorch_forecasting.models.samformer._samformer_v2 import Samformer


@pytest.mark.parametrize("loss", [MAE(), QuantileLoss(quantiles=[0.1, 0.5, 0.9])])
@pytest.mark.parametrize("n_cont", [0, 2])
def test_revin_forecast_follows_level_and_scale_of_target(loss, n_cont):
    """With RevIN, shifting and scaling the target does the same to the forecast."""
    torch.manual_seed(0)
    metadata = {
        "max_encoder_length": 24,
        "max_prediction_length": 6,
        "encoder_cont": n_cont,
    }
    model = Samformer(loss=loss, hidden_size=16, use_revin=True, metadata=metadata)
    model.eval()

    encoder_cont = torch.randn(4, 24, n_cont)
    target = torch.randn(4, 24, 1)

    with torch.no_grad():
        forecast = model({"encoder_cont": encoder_cont, "target_past": target})
        forecast_transformed = model(
            {"encoder_cont": encoder_cont, "target_past": 50 * target + 1000}
        )

    torch.testing.assert_close(
        forecast_transformed["prediction"],
        50 * forecast["prediction"] + 1000,
        rtol=1e-3,
        atol=0,
    )
