import pytest
import torch

from pytorch_forecasting.metrics import MAE, QuantileLoss
from pytorch_forecasting.models.crossformer import Crossformer


def _make_metadata(context_length=10, prediction_length=5, target_dim=2, cont_dim=1):
    return {
        "context_length": context_length,
        "prediction_length": prediction_length,
        "n_features": {
            "target": target_dim,
            "continuous": cont_dim,
        },
    }


def test_crossformer_non_divisible_lengths():
    """Verify padding when lengths are not divisible by seg_len."""
    model = Crossformer(
        loss=MAE(),
        seg_len=6,
        win_size=2,
        factor=4,
        d_model=16,
        d_ff=32,
        n_heads=2,
        e_layers=2,
        metadata=_make_metadata(
            context_length=10, prediction_length=5, target_dim=2, cont_dim=1
        ),
    )
    batch = {
        "history_target": torch.randn(4, 10, 2),
        "history_cont": torch.randn(4, 10, 1),
    }
    out = model(batch)["prediction"]
    assert out.shape == (4, 5, 2)


def test_crossformer_quantile_loss():
    """Verify quantile forecasting output shape for single target."""
    quantiles = [0.1, 0.5, 0.9]
    model = Crossformer(
        loss=QuantileLoss(quantiles=quantiles),
        seg_len=4,
        win_size=2,
        factor=4,
        d_model=16,
        d_ff=32,
        n_heads=2,
        e_layers=2,
        metadata=_make_metadata(
            context_length=8, prediction_length=4, target_dim=1, cont_dim=2
        ),
    )
    batch = {
        "history_target": torch.randn(3, 8, 1),
        "history_cont": torch.randn(3, 8, 2),
    }
    out = model(batch)["prediction"]
    assert out.shape == (3, 4, len(quantiles))


def test_crossformer_quantile_multitarget_raises():
    """Verify QuantileLoss with multiple targets raises ValueError."""
    model = Crossformer(
        loss=QuantileLoss(quantiles=[0.1, 0.5, 0.9]),
        seg_len=4,
        d_model=16,
        d_ff=32,
        n_heads=2,
        e_layers=1,
        metadata=_make_metadata(
            context_length=8, prediction_length=4, target_dim=2, cont_dim=0
        ),
    )
    batch = {"history_target": torch.randn(2, 8, 2)}
    with pytest.raises(ValueError, match="single target"):
        model(batch)
