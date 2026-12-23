"""
Tests for MultiPatchFormer v2 model.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.data.data_module import TslibDataModule
from pytorch_forecasting.layers import FullAttention
from pytorch_forecasting.metrics import MAE, SMAPE, QuantileLoss
from pytorch_forecasting.models.multipatchformer import (
    MultiPatchFormer,
    MultiPatchFormerForecaster,
)


def _make_datamodule(
    context_length: int = 96,
    prediction_length: int = 24,
    batch_size: int = 4,
    n_samples: int = 160,
) -> TslibDataModule:
    """Build a TslibDataModule with synthetic multivariate data."""
    rng = np.random.default_rng(0)
    time_idx = np.arange(n_samples)

    series_data = []
    for series_id in range(3):
        trend = 0.1 * time_idx
        seasonality = 10.0 * np.sin(2 * np.pi * time_idx / 20)
        noise = rng.normal(0, 1, n_samples)
        series_data.append(
            pd.DataFrame(
                {
                    "time_idx": time_idx,
                    "series_id": series_id,
                    "value": trend + seasonality + noise,
                    "feat1": rng.normal(0, 1, n_samples),
                    "feat2": rng.normal(0, 1, n_samples),
                }
            )
        )

    data = pd.concat(series_data).reset_index(drop=True)
    ts = TimeSeries(
        data,
        time="time_idx",
        group=["series_id"],
        target=["value"],
        num=["feat1", "feat2"],
        cat=[],
        known=["time_idx"],
        unknown=["value", "feat1", "feat2"],
    )
    dm = TslibDataModule(
        ts,
        context_length=context_length,
        prediction_length=prediction_length,
        batch_size=batch_size,
    )
    dm.setup()
    return dm


@pytest.fixture
def sample_dataset():
    """Create a sample dataset for testing MultiPatchFormer v2."""
    dm = _make_datamodule(context_length=96, prediction_length=24, batch_size=4)
    return {"data_module": dm}


def test_multipatchformer_init(sample_dataset):
    """Test MultiPatchFormer initialization."""
    dm = sample_dataset["data_module"]
    model = MultiPatchFormer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        dropout=0.1,
        use_norm=True,
        metadata=dm.metadata,
    )

    assert model.d_model == 16
    assert model.n_heads == 2
    assert model.e_layers == 1
    assert model.d_ff == 32
    assert model.use_norm is True
    assert model.patch_num1 == 12
    assert model.n_quantiles is None


@pytest.mark.parametrize("prediction_length", [3, 8, 24])
def test_multipatchformer_forward_shapes(prediction_length):
    """Test forward pass output shapes for point loss across horizons."""
    dm = _make_datamodule(
        context_length=96,
        prediction_length=prediction_length,
        batch_size=4,
    )
    batch = next(iter(dm.train_dataloader()))[0]
    model = MultiPatchFormer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        dropout=0.0,
        metadata=dm.metadata,
    )

    with torch.no_grad():
        output = model(batch)

    assert "prediction" in output
    assert output["prediction"].shape == (
        dm.batch_size,
        prediction_length,
        dm.metadata["n_features"]["target"],
    )
    assert torch.isfinite(output["prediction"]).all()


@pytest.mark.parametrize("prediction_length", [3, 8, 24])
def test_multipatchformer_quantile_loss(prediction_length):
    """Test MultiPatchFormer output shape with QuantileLoss."""
    dm = _make_datamodule(
        context_length=96,
        prediction_length=prediction_length,
        batch_size=4,
    )
    batch = next(iter(dm.train_dataloader()))[0]
    quantiles = [0.1, 0.5, 0.9]

    model = MultiPatchFormer(
        loss=QuantileLoss(quantiles=quantiles),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        logging_metrics=[SMAPE(), MAE()],
        metadata=dm.metadata,
    )

    with torch.no_grad():
        output = model(batch)

    assert "prediction" in output
    assert output["prediction"].shape == (
        dm.batch_size,
        prediction_length,
        len(quantiles),
    )
    assert torch.isfinite(output["prediction"]).all()


def test_multipatchformer_forward_with_target_scale(sample_dataset):
    """Test that prediction uses target scaling when target_scale is provided."""
    dm = sample_dataset["data_module"]
    batch = next(iter(dm.train_dataloader()))[0]

    model = MultiPatchFormer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        metadata=dm.metadata,
    )

    batch["target_scale"] = {
        "scale": torch.ones(batch["history_target"].shape[0], 1),
        "center": torch.zeros(batch["history_target"].shape[0], 1),
    }

    captured = {}

    def mock_transform_output(prediction, target_scale):
        captured["prediction"] = prediction
        captured["target_scale"] = target_scale
        return prediction + 1

    model.transform_output = mock_transform_output

    prediction = model(batch)["prediction"]

    assert torch.equal(
        captured["target_scale"]["scale"], batch["target_scale"]["scale"].unsqueeze(1)
    )
    assert torch.allclose(prediction, captured["prediction"] + 1)


@pytest.mark.parametrize("quantiles", [None, [0.1, 0.5, 0.9]])
def test_multipatchformer_unmocked_target_scale(quantiles):
    """Transform per-sample target scales for point and quantile predictions."""
    prediction_length = 5
    dm = _make_datamodule(
        context_length=96,
        prediction_length=prediction_length,
        batch_size=3,
    )
    batch = next(iter(dm.train_dataloader()))[0]
    loss = MAE() if quantiles is None else QuantileLoss(quantiles=quantiles)
    model = MultiPatchFormer(
        loss=loss,
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        dropout=0.0,
        metadata=dm.metadata,
    )
    model.eval()

    with torch.no_grad():
        unscaled = model(batch)["prediction"]
        scale = torch.tensor([[2.0], [3.0], [4.0]])
        center = torch.tensor([[1.0], [2.0], [3.0]])
        batch["target_scale"] = {"scale": scale, "center": center}
        scaled = model(batch)["prediction"]

    expected = unscaled * scale.unsqueeze(1) + center.unsqueeze(1)
    assert unscaled.shape[0] != unscaled.shape[1]
    assert torch.allclose(scaled, expected)


def test_multipatchformer_default_datamodule_context_length():
    """Use a model-valid context while respecting explicit and saved configs."""
    data = MultiPatchFormerForecaster.get_test_dataset_from()["train"]

    default_forecaster = MultiPatchFormerForecaster()
    assert default_forecaster._build_datamodule(data).context_length == 96

    explicit_datamodule = TslibDataModule(context_length=68)
    explicit_forecaster = MultiPatchFormerForecaster(datamodule=explicit_datamodule)
    assert explicit_forecaster._build_datamodule(data).context_length == 68

    loaded_forecaster = MultiPatchFormerForecaster()
    loaded_forecaster._loaded_datamodule_cfg = {
        "context_length": 74,
        "prediction_length": 5,
    }
    assert loaded_forecaster._build_datamodule(data).context_length == 74


@pytest.mark.parametrize("loss", [MAE(), QuantileLoss()])
def test_multipatchformer_rejects_multi_target_loss(loss):
    """Reject multi-target losses that the training path cannot consume."""
    metadata = {
        "context_length": 96,
        "prediction_length": 8,
        "n_features": {"continuous": 0, "categorical": 0, "target": 2},
    }
    with pytest.raises(ValueError, match="Multi-target losses are not supported"):
        MultiPatchFormer(
            loss=loss,
            d_model=16,
            n_heads=2,
            metadata=metadata,
        )


def test_full_attention_preserves_causal_mask():
    """Masked future values must not affect earlier attention outputs."""
    attention = FullAttention(
        mask_flag=True,
        attention_dropout=0.0,
        output_attention=True,
    )
    queries = torch.ones(1, 3, 1, 1)
    keys = torch.ones(1, 3, 1, 1)
    values = torch.tensor([1.0, 2.0, 4.0]).reshape(1, 3, 1, 1)

    output, weights = attention(queries, keys, values, attn_mask=None)

    assert output[0, 0, 0, 0] == 1.0
    assert torch.equal(weights[0, 0, 0], torch.tensor([1.0, 0.0, 0.0]))


@pytest.mark.parametrize("use_norm", [True, False])
def test_multipatchformer_use_norm_toggle(sample_dataset, use_norm):
    """Test forward pass with use_norm enabled and disabled."""
    dm = sample_dataset["data_module"]
    batch = next(iter(dm.train_dataloader()))[0]
    model = MultiPatchFormer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        use_norm=use_norm,
        metadata=dm.metadata,
    )

    with torch.no_grad():
        output = model(batch)

    assert output["prediction"].shape == (dm.batch_size, 24, 1)
    assert torch.isfinite(output["prediction"]).all()


def test_multipatchformer_d_model_div4_error(sample_dataset):
    """Test ValueError when d_model is not divisible by 4."""
    dm = sample_dataset["data_module"]
    with pytest.raises(ValueError, match="multiple of 4"):
        MultiPatchFormer(
            loss=MAE(),
            d_model=18,
            n_heads=2,
            metadata=dm.metadata,
        )


def test_multipatchformer_n_heads_divisibility_error(sample_dataset):
    """Test ValueError when d_model is not divisible by n_heads."""
    dm = sample_dataset["data_module"]
    with pytest.raises(ValueError, match="must be divisible by n_heads"):
        MultiPatchFormer(
            loss=MAE(),
            d_model=16,
            n_heads=3,
            metadata=dm.metadata,
        )


@pytest.mark.parametrize("e_layers", [0, -1])
def test_multipatchformer_invalid_e_layers_error(e_layers):
    """Test ValueError for e_layers values below one."""
    metadata = {
        "context_length": 96,
        "prediction_length": 24,
        "n_features": {"continuous": 2, "categorical": 0, "target": 1},
    }
    with pytest.raises(ValueError, match="must be at least 1"):
        MultiPatchFormer(
            loss=MAE(),
            d_model=16,
            n_heads=2,
            e_layers=e_layers,
            metadata=metadata,
        )


@pytest.mark.parametrize("prediction_length", [0, -3])
def test_multipatchformer_invalid_prediction_length_error(prediction_length):
    """Test ValueError for non-positive prediction_length values."""
    metadata = {
        "context_length": 96,
        "prediction_length": prediction_length,
        "n_features": {"continuous": 2, "categorical": 0, "target": 1},
    }
    with pytest.raises(ValueError, match="must be positive"):
        MultiPatchFormer(
            loss=MAE(),
            d_model=16,
            n_heads=2,
            metadata=metadata,
        )


@pytest.mark.parametrize("bad_context_length", [16, 30, 336, 512, 720])
def test_multipatchformer_invalid_context_length_error(bad_context_length):
    """Test ValueError for context_length values with mismatched patch counts."""
    metadata = {
        "context_length": bad_context_length,
        "prediction_length": 24,
        "n_features": {"continuous": 2, "categorical": 0, "target": 1},
    }
    pattern = f"Invalid context_length \\({bad_context_length}\\)"
    with pytest.raises(ValueError, match=pattern):
        MultiPatchFormer(
            loss=MAE(),
            d_model=16,
            n_heads=2,
            metadata=metadata,
        )


def test_multipatchformer_context_length_mismatch_error(sample_dataset):
    """Test ValueError when input sequence length does not match context_length."""
    dm = sample_dataset["data_module"]
    model = MultiPatchFormer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        metadata=dm.metadata,
    )
    wrong_batch = {"history_target": torch.randn(2, 62, 1)}
    with pytest.raises(ValueError, match="does not match configured context_length"):
        model(wrong_batch)


def test_multipatchformer_no_features_raises(sample_dataset):
    """Test ValueError when no valid features are found in input dictionary."""
    dm = sample_dataset["data_module"]
    model = MultiPatchFormer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        metadata=dm.metadata,
    )
    with pytest.raises(
        ValueError, match="No valid input features found in the input dictionary"
    ):
        model._prepare_input_data({})


def test_multipatchformer_cont_only_no_target_indices():
    """Edge case: forward with use_norm=True and only history_cont."""
    metadata = {
        "context_length": 96,
        "prediction_length": 24,
        "n_features": {
            "continuous": 2,
            "categorical": 0,
            "target": 0,
        },
        "feature_names": {
            "continuous": ["feat1", "feat2"],
            "categorical": [],
            "target": [],
        },
    }
    model = MultiPatchFormer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        use_norm=True,
        metadata=metadata,
    )
    batch = {"history_cont": torch.randn(4, 96, 2)}
    output = model(batch)
    assert "prediction" in output
    assert output["prediction"].shape == (4, 24, 2)
    assert torch.isfinite(output["prediction"]).all()


def test_multipatchformer_gradient_step(sample_dataset):
    """Test one gradient step produces finite loss and non-zero gradients."""
    dm = sample_dataset["data_module"]
    batch_x, batch_y = next(iter(dm.train_dataloader()))

    model = MultiPatchFormer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        dropout=0.0,
        metadata=dm.metadata,
    )
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()

    output = model(batch_x)
    loss = model.loss(output["prediction"], batch_y)
    assert torch.isfinite(loss)

    loss.backward()
    grad_norms = [
        p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert any(g > 0 for g in grad_norms)
    optimizer.step()
