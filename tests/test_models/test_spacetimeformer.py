import torch

from pytorch_forecasting.metrics import MAE
from pytorch_forecasting.models.spacetimeformer import Spacetimeformer


def test_spacetimeformer_forward_shape():
    metadata = {
        "max_encoder_length": 6,
        "max_prediction_length": 2,
        "encoder_cont": 1,
        "decoder_cont": 1,
        "target": 1,
    }
    model = Spacetimeformer(metadata=metadata, loss=MAE(), d_model=16, n_heads=2)
    batch = {
        "target_past": torch.randn(4, 6, 1),
        "encoder_cont": torch.randn(4, 6, 1),
        "decoder_cont": torch.randn(4, 2, 1),
    }
    out = model(batch)
    assert out["prediction"].shape == (4, 2, 1)


def test_spacetimeformer_multivariate_forward_shape():
    metadata = {
        "max_encoder_length": 6,
        "max_prediction_length": 2,
        "encoder_cont": 2,
        "decoder_cont": 2,
        "target": 3,
    }
    model = Spacetimeformer(metadata=metadata, loss=MAE(), d_model=16, n_heads=2)
    batch = {
        "target_past": torch.randn(4, 6, 3),
        "encoder_cont": torch.randn(4, 6, 2),
        "decoder_cont": torch.randn(4, 2, 2),
    }
    out = model(batch)
    assert out["prediction"].shape == (4, 2, 3)
