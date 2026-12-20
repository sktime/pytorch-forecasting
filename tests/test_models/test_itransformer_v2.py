"""
Basic test framework for iTransformer v2 model.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.data.data_module import TslibDataModule
from pytorch_forecasting.metrics import MAE, SMAPE, MultiLoss, QuantileLoss
from pytorch_forecasting.models.itransformer import ITransformer


@pytest.fixture
def sample_dataset():
    """Create a sample dataset for testing using v2."""
    n_samples = 100
    n_series = 3

    time_idx = np.arange(n_samples)

    series_data = []
    for i in range(n_series):
        trend = 0.1 * time_idx
        seasonality = 10 * np.sin(2 * np.pi * time_idx / 20)
        noise = np.random.normal(0, 1, n_samples)
        values = trend + seasonality + noise

        series = pd.DataFrame(
            {
                "time_idx": time_idx,
                "series_id": i,
                "value": values,
                "feat1": np.random.normal(0, 1, n_samples),
                "feat2": np.random.normal(0, 1, n_samples),
            }
        )
        series_data.append(series)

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

    dm = TslibDataModule(ts, context_length=16, prediction_length=4, batch_size=4)
    dm.setup()

    return {"data_module": dm, "time_series": ts}


def test_itransformer_init(sample_dataset):
    """Test ITransformer initialization."""
    dm = sample_dataset["data_module"]
    metadata = dm.metadata
    loss = MAE()
    model = ITransformer(
        loss=loss,
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        dropout=0.1,
        activation="gelu",
        use_norm=True,
        metadata=metadata,
    )

    assert model.d_model == 16
    assert model.n_heads == 2
    assert model.e_layers == 1
    assert model.d_ff == 32
    assert model.use_norm is True
    assert model.n_quantiles is None


def test_itransformer_forward(sample_dataset):
    """Test forward pass of ITransformer."""
    dm = sample_dataset["data_module"]
    train_dataloader = dm.train_dataloader()
    batch = next(iter(train_dataloader))[0]

    metadata = dm.metadata
    model = ITransformer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        metadata=metadata,
    )

    with torch.no_grad():
        output = model(batch)

    assert "prediction" in output
    assert output["prediction"].shape == (
        dm.batch_size,
        metadata["prediction_length"],
        metadata["n_features"]["target"],
    )


def test_itransformer_quantile_loss(sample_dataset):
    """Test ITransformer output shape with quantile loss."""
    dm = sample_dataset["data_module"]
    train_dataloader = dm.train_dataloader()
    batch = next(iter(train_dataloader))[0]

    metadata = dm.metadata
    quantiles = [0.1, 0.5, 0.9]

    model = ITransformer(
        loss=QuantileLoss(quantiles=quantiles),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        logging_metrics=[SMAPE(), MAE()],
        metadata=metadata,
    )

    with torch.no_grad():
        output = model(batch)

    assert "prediction" in output
    pred = output["prediction"]
    assert pred.shape == (
        dm.batch_size,
        metadata["prediction_length"],
        len(quantiles),
    )


def test_itransformer_forward_with_target_scale(sample_dataset):
    """Test per-sample target scaling across batch and horizon dimensions."""
    dm = sample_dataset["data_module"]
    batch = next(iter(dm.train_dataloader()))[0]

    model = ITransformer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        metadata=dm.metadata,
    )
    model.eval()

    batch_size = batch["history_target"].shape[0]
    scale = torch.arange(1, batch_size + 1, dtype=torch.float32).unsqueeze(1)
    center = torch.arange(10, 10 + batch_size, dtype=torch.float32).unsqueeze(1)
    target_scale = {"scale": scale, "center": center}

    batch_unscaled = {k: v for k, v in batch.items() if k != "target_scale"}
    batch_scaled = {**batch_unscaled, "target_scale": target_scale}

    with torch.no_grad():
        unscaled_prediction = model(batch_unscaled)["prediction"]
        scaled_prediction = model(batch_scaled)["prediction"]
        retransformed = model.transform_output(unscaled_prediction, target_scale)

    expected = unscaled_prediction * scale.unsqueeze(1) + center.unsqueeze(1)
    assert scaled_prediction.shape == unscaled_prediction.shape
    assert torch.allclose(scaled_prediction, expected)
    assert torch.allclose(retransformed, scaled_prediction)


def test_itransformer_multitarget_point_loss_converts_each_target(sample_dataset):
    """Plain point losses route multivariate outputs as per-target forecasts."""
    metadata = {
        **sample_dataset["data_module"].metadata,
        "n_features": {
            **sample_dataset["data_module"].metadata["n_features"],
            "target": 2,
        },
    }
    model = ITransformer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        metadata=metadata,
    )
    x = {
        "history_cont": torch.randn(3, 16, 2),
        "history_target": torch.randn(3, 16, 2),
    }

    output = model(x)
    prediction = output["prediction"]
    point_prediction = model.to_prediction(output)

    assert isinstance(prediction, list)
    assert isinstance(point_prediction, list)
    assert len(point_prediction) == 2
    assert all(value.shape == (3, 4) for value in point_prediction)


def test_itransformer_n_heads_divisibility_error(sample_dataset):
    """Test ValueError when d_model is not divisible by n_heads."""
    dm = sample_dataset["data_module"]
    with pytest.raises(ValueError, match="must be divisible by n_heads"):
        ITransformer(
            loss=MAE(),
            d_model=17,
            n_heads=2,
            metadata=dm.metadata,
        )


def test_itransformer_context_length_mismatch_error(sample_dataset):
    """Test ValueError when input sequence length does not match context_length."""
    dm = sample_dataset["data_module"]
    model = ITransformer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        metadata=dm.metadata,
    )
    # Provide input with sequence length 20 instead of configured 16
    wrong_batch = {"history_target": torch.randn(2, 20, 1)}
    with pytest.raises(ValueError, match="does not match configured context_length"):
        model(wrong_batch)


def test_itransformer_no_features_raises(sample_dataset):
    """Test ValueError when no valid features are found in input dictionary."""
    dm = sample_dataset["data_module"]
    model = ITransformer(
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


def test_itransformer_cont_only_no_target_indices():
    # Edge-case path: forward with use_norm=True and only history_cont
    metadata = {
        "context_length": 16,
        "prediction_length": 4,
        "n_features": {
            "continuous": 2,
            "categorical": 0,
            "target": 0,
        },
        "features": {
            "continuous": ["feat1", "feat2"],
            "categorical": [],
            "target": [],
        },
    }
    model = ITransformer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        use_norm=True,
        metadata=metadata,
    )
    batch = {"history_cont": torch.randn(4, 16, 2)}
    output = model(batch)
    assert "prediction" in output
    assert output["prediction"].shape == (4, 4, 2)
    assert torch.isfinite(output["prediction"]).all()


@pytest.mark.parametrize(
    ("loss_factory", "expected_last_dims"),
    [
        (lambda: MultiLoss([MAE(), SMAPE()]), [None, None]),
        (
            lambda: MultiLoss(
                [QuantileLoss([0.1, 0.5, 0.9]), QuantileLoss([0.1, 0.5, 0.9])]
            ),
            [3, 3],
        ),
        (lambda: MultiLoss([QuantileLoss([0.1, 0.5, 0.9]), MAE()]), [3, 1]),
        (
            lambda: MultiLoss(
                [QuantileLoss([0.1, 0.9]), QuantileLoss([0.1, 0.5, 0.9])]
            ),
            [2, 3],
        ),
    ],
)
def test_itransformer_multiloss_target_widths(loss_factory, expected_last_dims):
    """Test MultiLoss output splitting for homogeneous and heterogeneous children."""
    metadata = {
        "context_length": 16,
        "prediction_length": 4,
        "n_features": {"continuous": 1, "categorical": 0, "target": 2},
    }
    loss = loss_factory()
    model = ITransformer(
        loss=loss,
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        metadata=metadata,
    )
    batch = {
        "history_cont": torch.randn(3, 16, 1),
        "history_target": torch.randn(3, 16, 2),
    }
    y = [torch.randn(3, 4), torch.randn(3, 4)]

    pred = model(batch)["prediction"]
    assert isinstance(pred, list)
    assert len(pred) == 2
    for p, width in zip(pred, expected_last_dims):
        expected_shape = (3, 4) if width is None else (3, 4, width)
        assert p.shape == expected_shape

    loss_val = model._compute_target_wise_loss(pred, y, model._loss)
    assert torch.isfinite(loss_val)


def test_transform_output_preserves_two_dimensional_point_shape():
    """Per-target scales retain their batch axis for point predictions."""
    model = ITransformer(
        loss=MAE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        metadata={
            "context_length": 16,
            "prediction_length": 4,
            "n_features": {"continuous": 0, "categorical": 0, "target": 2},
        },
    )
    prediction = torch.randn(3, 4)
    scales = [
        torch.tensor([[1.0], [2.0], [3.0]]),
        torch.tensor([[4.0], [5.0], [6.0]]),
    ]
    centers = [
        torch.tensor([[10.0], [20.0], [30.0]]),
        torch.tensor([[40.0], [50.0], [60.0]]),
    ]

    transformed = model.transform_output(
        [prediction, prediction],
        {"scale": scales, "center": centers},
    )

    assert [value.shape for value in transformed] == [(3, 4), (3, 4)]
    assert torch.equal(transformed[0], prediction * scales[0] + centers[0])
    assert torch.equal(transformed[1], prediction * scales[1] + centers[1])

    quantile_prediction = torch.randn(3, 4, 3)
    transformed_quantiles = model.transform_output(
        quantile_prediction,
        {"scale": scales[0], "center": centers[0]},
    )
    assert transformed_quantiles.shape == quantile_prediction.shape
    assert torch.equal(
        transformed_quantiles,
        quantile_prediction * scales[0].unsqueeze(1) + centers[0].unsqueeze(1),
    )


def test_base_model_list_prediction_with_point_logging_metric():
    """List predictions from MultiLoss must evaluate element-wise for point metrics."""
    metadata = {
        "context_length": 16,
        "prediction_length": 4,
        "n_features": {"continuous": 1, "categorical": 0, "target": 2},
    }
    model = ITransformer(
        loss=MultiLoss([MAE(), SMAPE()]),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        logging_metrics=[MAE()],
        metadata=metadata,
    )
    x = {
        "history_cont": torch.randn(3, 16, 1),
        "history_target": torch.randn(3, 16, 2),
    }
    y = [torch.randn(3, 4), torch.randn(3, 4)]
    out = model.training_step((x, y), 0)
    assert torch.isfinite(out["loss"])


def test_itransformer_composite_point_loss_with_multiple_targets():
    """Composite point losses support per-target training and prediction."""
    metadata = {
        "context_length": 16,
        "prediction_length": 4,
        "n_features": {"continuous": 1, "categorical": 0, "target": 2},
    }
    model = ITransformer(
        loss=MAE() + SMAPE(),
        d_model=16,
        n_heads=2,
        e_layers=1,
        d_ff=32,
        metadata=metadata,
    )
    x = {
        "history_cont": torch.randn(3, 16, 1),
        "history_target": torch.randn(3, 16, 2),
    }
    y = [torch.randn(3, 4), torch.randn(3, 4)]

    prediction = model(x)["prediction"]
    point_prediction = model.to_prediction({"prediction": prediction})
    step_output = model.training_step((x, y), 0)

    assert isinstance(prediction, list)
    assert isinstance(point_prediction, list)
    assert all(value.shape == (3, 4) for value in point_prediction)
    assert torch.isfinite(step_output["loss"])
