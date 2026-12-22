from functools import wraps
import itertools
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
from skbase.utils.dependencies import _check_soft_dependencies
import torch
from torch import nn
from torch.nn.utils import rnn

from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import NaNLabelEncoder
from pytorch_forecasting.data.encoders import TorchNormalizer
from pytorch_forecasting.metrics import (
    MAE,
    MAPE,
    MASE,
    RMSE,
    SMAPE,
    BetaDistributionLoss,
    ImplicitQuantileNetworkDistributionLoss,
    LogNormalDistributionLoss,
    MultivariateNormalDistributionLoss,
    NegativeBinomialDistributionLoss,
    NNLossAdapter,
    NormalDistributionLoss,
    PoissonLoss,
    QuantileLoss,
    TweedieLoss,
)
from pytorch_forecasting.metrics.base_metrics import (
    AggregationMetric,
    CompositeMetric,
)


def test_composite_metric():
    metric1 = SMAPE()
    metric2 = MAE()
    combined_metric = 1.0 * (0.3 * metric1 + 2.0 * metric2 + metric1)
    assert isinstance(
        combined_metric, CompositeMetric
    ), "combined metric should be composite metric"

    # test repr()
    repr(combined_metric)

    # test results
    y = torch.normal(0, 1, (10, 20)).abs()
    y_pred = torch.normal(0, 1, (10, 20)).abs()

    res1 = metric1(y_pred, y)
    res2 = metric2(y_pred, y)
    combined_res = combined_metric(y_pred, y)

    assert torch.isclose(combined_res, res1 * 0.3 + res2 * 2.0 + res1)

    # test quantiles and prediction
    combined_metric.to_prediction(y_pred)
    combined_metric.to_quantiles(y_pred)


@pytest.mark.parametrize(
    "decoder_lengths,y",
    [
        (
            torch.tensor([1, 2], dtype=torch.long),
            torch.tensor([[0.0, 1.0], [5.0, 1.0]]),
        ),
        (2 * torch.ones(2, dtype=torch.long), torch.tensor([[0.0, 1.0], [5.0, 1.0]])),
        (
            2 * torch.ones(2, dtype=torch.long),
            torch.tensor([[[0.0, 1.0], [1.0, 1.0]], [[5.0, 1.0], [1.0, 2.0]]]),
        ),
    ],
)
def test_aggregation_metric(decoder_lengths, y):
    y_pred = torch.tensor([[0.0, 2.0], [4.0, 3.0]])
    if (decoder_lengths != y_pred.size(-1)).any():
        y_packed = rnn.pack_padded_sequence(
            y, lengths=decoder_lengths, batch_first=True, enforce_sorted=False
        )
    else:
        y_packed = y

    # metric
    metric = AggregationMetric(MAE())
    res = metric(y_pred, y_packed)
    if (decoder_lengths == y_pred.size(-1)).all() and y.ndim == 2:
        assert torch.isclose(res, (y.mean(0) - y_pred.mean(0)).abs().mean())


@pytest.mark.parametrize("weight_shape", [(4, 3), (4,)])
def test_aggregation_metric_weighted_with_quantiles(weight_shape):
    torch.manual_seed(0)
    y_pred = torch.randn(4, 3, 7)
    y = torch.randn(4, 3)
    weight = torch.rand(weight_shape)

    res = AggregationMetric(QuantileLoss())(y_pred, (y, weight))

    w = weight if weight.ndim == 2 else weight.unsqueeze(-1).expand(4, 3)
    y_mean = (y * w).sum(0) / w.sum(0)
    y_pred_mean = (y_pred * w.unsqueeze(-1)).sum(0) / w.sum(0).unsqueeze(-1)
    expected = QuantileLoss()(y_pred_mean.unsqueeze(0), y_mean.unsqueeze(0))
    torch.testing.assert_close(res, expected)


def test_none_reduction():
    pred = torch.rand(20, 10)
    target = torch.rand(20, 10)

    mae = MAE(reduction="none")(pred, target)
    assert mae.size() == pred.size(), "dimension should not change if reduction is none"


@pytest.mark.parametrize(
    ["center", "transformation"],
    itertools.product(
        [True, False], ["log", "log1p", "softplus", "relu", "logit", None]
    ),
)
def test_NormalDistributionLoss(center, transformation):
    mean = 1.0
    std = 0.1
    n = 100000
    target = NormalDistributionLoss.distribution_class(loc=mean, scale=std).sample((n,))
    normalizer = TorchNormalizer(center=center, transformation=transformation)
    if transformation in ["log", "log1p", "relu", "softplus"]:
        target = target.abs()
    target = normalizer.inverse_preprocess(target)

    normalized_target = normalizer.fit_transform(target).view(1, -1)
    target_scale = normalizer.get_parameters().unsqueeze(0)
    scale = torch.ones_like(normalized_target) * normalized_target.std()
    parameters = torch.stack(
        [normalized_target, scale],
        dim=-1,
    )
    loss = NormalDistributionLoss()
    rescaled_parameters = loss.rescale_parameters(
        parameters, target_scale=target_scale, encoder=normalizer
    )
    samples = loss.sample(rescaled_parameters, 1)
    assert torch.isclose(target.mean(), samples.mean(), atol=0.1, rtol=0.5)
    if center:  # if not centered, softplus distorts std too much for testing
        assert torch.isclose(target.std(), samples.std(), atol=0.1, rtol=0.7)


@pytest.mark.parametrize(
    ["center", "transformation"],
    itertools.product(
        [True, False], ["log", "log1p", "softplus", "relu", "logit", None]
    ),
)
def test_LogNormalDistributionLoss(center, transformation):
    mean = 2.0
    std = 0.2
    n = 100000
    target = LogNormalDistributionLoss.distribution_class(loc=mean, scale=std).sample(
        (n,)
    )
    normalizer = TorchNormalizer(center=center, transformation=transformation)
    normalized_target = normalizer.fit_transform(target).view(1, -1)
    target_scale = normalizer.get_parameters().unsqueeze(0)
    scale = torch.ones_like(normalized_target) * normalized_target.std()
    parameters = torch.stack(
        [normalized_target, scale],
        dim=-1,
    )
    loss = LogNormalDistributionLoss()

    if transformation not in ["log", "log1p"]:
        with pytest.raises(AssertionError):
            rescaled_parameters = loss.rescale_parameters(
                parameters, target_scale=target_scale, encoder=normalizer
            )
    else:
        rescaled_parameters = loss.rescale_parameters(
            parameters, target_scale=target_scale, encoder=normalizer
        )
        samples = loss.sample(rescaled_parameters, 1)
        assert torch.isclose(
            torch.as_tensor(mean), samples.log().mean(), atol=0.1, rtol=0.2
        )
        if center:  # if not centered, softplus distorts std too much for testing
            assert torch.isclose(
                torch.as_tensor(std), samples.log().std(), atol=0.1, rtol=0.7
            )


@pytest.mark.parametrize(
    ["center", "transformation"],
    itertools.product(
        [True, False], ["log", "log1p", "softplus", "relu", "logit", None]
    ),
)
def test_NegativeBinomialDistributionLoss(center, transformation):
    mean = 100.0
    shape = 1.0
    n = 100000
    target = (
        NegativeBinomialDistributionLoss()
        .map_x_to_distribution(torch.tensor([mean, shape]))
        .sample((n,))
    )
    normalizer = TorchNormalizer(center=center, transformation=transformation)
    normalized_target = normalizer.fit_transform(target).view(1, -1)
    target_scale = normalizer.get_parameters().unsqueeze(0)
    parameters = torch.stack(
        [normalized_target, 1.0 * torch.ones_like(normalized_target)], dim=-1
    )
    loss = NegativeBinomialDistributionLoss()

    if center or transformation in ["logit", "log"]:
        with pytest.raises(AssertionError):
            rescaled_parameters = loss.rescale_parameters(
                parameters, target_scale=target_scale, encoder=normalizer
            )
    else:
        rescaled_parameters = loss.rescale_parameters(
            parameters, target_scale=target_scale, encoder=normalizer
        )
        samples = loss.sample(rescaled_parameters, 1)
        assert torch.isclose(target.mean(), samples.mean(), atol=0.1, rtol=0.5)
        if transformation == "log1p" and not center:
            assert torch.isclose(target.std(), samples.std(), atol=0.1, rtol=0.8)
        else:
            assert torch.isclose(target.std(), samples.std(), atol=0.1, rtol=0.5)


@pytest.mark.parametrize(
    ["center", "transformation"],
    itertools.product(
        [True, False], ["log", "log1p", "softplus", "relu", "logit", None]
    ),
)
def test_BetaDistributionLoss(center, transformation):
    initial_mean = 0.1
    initial_shape = 10
    n = 100000
    target = (
        BetaDistributionLoss()
        .map_x_to_distribution(torch.tensor([initial_mean, initial_shape]))
        .sample((n,))
    )
    normalizer = TorchNormalizer(center=center, transformation=transformation)
    normalized_target = normalizer.fit_transform(target).view(1, -1)
    target_scale = normalizer.get_parameters().unsqueeze(0)
    parameters = torch.stack(
        [normalized_target, 1.0 * torch.ones_like(normalized_target)], dim=-1
    )
    loss = BetaDistributionLoss()

    if transformation not in ["logit"] or not center:
        with pytest.raises(AssertionError):
            loss.rescale_parameters(
                parameters, target_scale=target_scale, encoder=normalizer
            )
    else:
        rescaled_parameters = loss.rescale_parameters(
            parameters, target_scale=target_scale, encoder=normalizer
        )
        samples = loss.sample(rescaled_parameters, 1)
        assert torch.isclose(
            torch.as_tensor(initial_mean), samples.mean(), atol=0.01, rtol=0.01
        )  # mean=0.1
        assert torch.isclose(
            target.std(), samples.std(), atol=0.02, rtol=0.3
        )  # std=0.09


@pytest.mark.parametrize(
    ["center", "transformation"],
    itertools.product(
        [True, False], ["log", "log1p", "softplus", "relu", "logit", None]
    ),
)
def test_MultivariateNormalDistributionLoss(center, transformation):
    normalizer = TorchNormalizer(center=center, transformation=transformation)

    mean = torch.tensor([1.0, 1.0])
    std = torch.tensor([0.2, 0.1])
    cov_factor = torch.tensor([[0.0], [0.0]])
    n = 1000000

    loss = MultivariateNormalDistributionLoss()
    target = loss.distribution_class(
        loc=mean, cov_diag=std**2, cov_factor=cov_factor
    ).sample((n,))
    target = normalizer.inverse_preprocess(target)
    target = target[:, 0]
    normalized_target = normalizer.fit_transform(target).view(1, -1)
    target_scale = normalizer.get_parameters().unsqueeze(0)
    scale = torch.ones_like(normalized_target) * normalized_target.std()
    parameters = torch.concat(
        [
            normalized_target[..., None],
            scale[..., None],
            torch.zeros((1, normalized_target.size(1), loss.rank)),
        ],
        dim=-1,
    )

    rescaled_parameters = loss.rescale_parameters(
        parameters, target_scale=target_scale, encoder=normalizer
    )
    samples = loss.sample(rescaled_parameters, 1)
    assert torch.isclose(target.mean(), samples.mean(), atol=3.0, rtol=0.5)
    if center:  # if not centered, softplus distorts std too much for testing
        assert torch.isclose(target.std(), samples.std(), atol=0.1, rtol=0.7)


def test_ImplicitQuantileNetworkDistributionLoss():
    batch_size = 3
    n_timesteps = 2
    output_size = 5

    target = torch.rand((batch_size, n_timesteps))

    normalizer = TorchNormalizer(center=True, transformation="softplus")
    normalizer.fit(target.reshape(-1))

    loss = ImplicitQuantileNetworkDistributionLoss(input_size=output_size)
    x = torch.rand((batch_size, n_timesteps, output_size))
    target_scale = torch.rand((batch_size, 2))
    pred = loss.rescale_parameters(x, target_scale=target_scale, encoder=normalizer)
    assert loss.loss(pred, target).shape == target.shape
    quantiles = loss.to_quantiles(pred)
    assert quantiles.size(-1) == len(loss.quantiles)
    assert quantiles.size(0) == batch_size
    assert quantiles.size(1) == n_timesteps

    point_prediction = loss.to_prediction(pred, n_samples=None)
    assert point_prediction.ndim == loss.to_prediction(pred, n_samples=100).ndim


@pytest.fixture
def sample_dataset():
    """Fixture to create a sample TimeSeriesDataSet for testing."""
    import numpy as np
    import pandas as pd

    rows = 15
    df = pd.DataFrame(
        {
            "time": pd.date_range("2025-01-01", periods=rows, freq="h"),
            "label": ["test"] * rows,
            "var1": np.random.randn(rows).cumsum(),
            "var2": np.random.randn(rows).cumsum(),
        }
    )
    df = df.sort_values("time").reset_index(drop=True)
    df["past_var1"] = df["var1"].shift(-1)
    df.dropna(subset=["past_var1"], inplace=True)
    df["time_idx"] = range(len(df))
    return TimeSeriesDataSet(
        df,
        time_idx="time_idx",
        target="past_var1",
        group_ids=["label"],
        static_categoricals=["label"],
        time_varying_known_reals=["var1", "var2"],
        time_varying_unknown_reals=["past_var1"],
        max_encoder_length=5,
        max_prediction_length=2,
        categorical_encoders={"label": NaNLabelEncoder(add_nan=False)},
    )


@pytest.fixture(params=["cuda", "cpu"])
def mock_device(request):
    """Fixture to create a mock device for testing."""
    # Create a torch.device object
    device_str = f"{request.param}:0" if request.param == "cuda" else "cpu"
    mock_device = torch.device(device_str)

    orig_tensor = torch.tensor
    orig_empty = torch.empty

    @wraps(orig_tensor)
    def mock_tensor(data, *args, **kwargs):
        # Force device to CPU
        kwargs["device"] = "cpu"
        tensor = orig_tensor(data, *args, **kwargs)
        tensor.device = mock_device
        return tensor

    @wraps(orig_empty)
    def mock_empty(*args, **kwargs):
        kwargs["device"] = "cpu"
        tensor = orig_empty(*args, **kwargs)
        tensor.device = mock_device
        return tensor

    if request.param == "cuda":
        mock_properties = type(
            "CudaDeviceProperties",
            (),
            {
                "major": 8,
                "minor": 0,
                "name": "Mocked CUDA Device",
                "total_memory": 8 * 1024 * 1024 * 1024,
            },
        )()

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda._lazy_init", return_value=None),
            patch("torch.cuda.device_count", return_value=1),
            patch("torch.cuda.get_device_properties", return_value=mock_properties),
            patch("torch.cuda.get_device_capability", return_value=(8, 0)),
            patch("torch.cuda.set_device", return_value=None),
            patch("torch.empty", new=mock_empty),
            patch("torch.tensor", new=mock_tensor),
            patch(
                "torch.Tensor.to",
                new=lambda self, device, *args, **kwargs: self.clone()
                if isinstance(device, str | torch.device)
                and str(device).startswith("cuda")
                else self,
            ),
            patch(
                "torch.Tensor.device",
                new_callable=PropertyMock,
                return_value=mock_device,
            ),
            patch("torch.Tensor.cuda", new=lambda self, *args, **kwargs: self.clone()),
            patch("torch.nn.Module.cuda", new=lambda self, *args, **kwargs: self),
            patch("torch.nn.Module.to", new=lambda self, device, *args, **kwargs: self),
        ):
            yield "cuda"
    else:
        yield "cpu"


@pytest.mark.skipif(
    not _check_soft_dependencies("cpflows", severity="none"),
    reason="cpflows is not installed, skipping MQF2DistributionLoss tests",
)
def test_MQF2DistributionLoss_device_handling(mock_device):
    from pytorch_forecasting.metrics import MQF2DistributionLoss

    loss = MQF2DistributionLoss(prediction_length=2)

    assert next(loss.picnn.parameters()).device.type == mock_device

    if mock_device == "cuda":
        loss.cuda()
        assert next(loss.picnn.parameters()).device.type == "cuda"
    elif mock_device == "cpu":
        loss.cpu()
        assert next(loss.picnn.parameters()).device.type == "cpu"
    loss.to(mock_device)
    assert next(loss.picnn.parameters()).device.type == mock_device


device_params = [
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA is not available"
        ),
    ),
    "cpu",
]


@pytest.mark.skipif(
    not _check_soft_dependencies("cpflows", severity="none"),
    reason="cpflows is not installed, skipping MQF2DistributionLoss tests",
)
@pytest.mark.parametrize("device", device_params)
def test_MQF2DistributionLoss_full_workflow(sample_dataset, device):
    """
    Test the complete workflow from training to prediction with MQF2DistributionLoss.
    """
    import lightning.pytorch as pl

    from pytorch_forecasting.metrics import MQF2DistributionLoss

    model = TemporalFusionTransformer.from_dataset(
        sample_dataset, loss=MQF2DistributionLoss(prediction_length=2)
    )

    trainer = pl.Trainer(
        max_epochs=1,
        accelerator=device,
        devices="auto",
        gradient_clip_val=0.1,
        limit_train_batches=30,
        limit_val_batches=3,
    )
    dataloader = sample_dataset.to_dataloader(train=True, batch_size=4, num_workers=0)

    trainer.fit(model, dataloader)

    raw_predictions = model.predict(
        dataloader,
        mode="raw",
        return_x=True,
        trainer_kwargs=dict(accelerator=device, devices="auto", logger=False),
    )
    # Verify predictions are on correct device
    pred_device = raw_predictions.output["prediction"].device.type
    target_device = raw_predictions.x["encoder_target"].device.type
    assert pred_device == device
    assert target_device == device
    try:
        model.plot_prediction(raw_predictions.x, raw_predictions.output, idx=0)
        plot_success = True
    except RuntimeError as e:
        if "device" in str(e).lower() or "expected" in str(e).lower():
            plot_success = False
            pytest.fail(f"Device mismatch error during plotting: {e}")
        else:
            raise e
    assert plot_success, "Plotting failed due to device mismatch"


@pytest.mark.skipif(
    not _check_soft_dependencies("cpflows", severity="none"),
    reason="cpflows is not installed, skipping MQF2DistributionLoss tests",
)
def test_MQF2DistributionLoss_device_synchronization(mock_device, sample_dataset):
    """Test that MQF2DistributionLoss components are synchronized with the device."""
    from pytorch_forecasting.metrics import MQF2DistributionLoss

    model = TemporalFusionTransformer.from_dataset(
        sample_dataset, loss=MQF2DistributionLoss(prediction_length=2)
    )
    fake_prediction = torch.randn(4, 2, 8)

    if mock_device == "cuda":
        fake_prediction = fake_prediction.cuda()
        model.loss.map_x_to_distribution(fake_prediction)
        assert next(model.loss.picnn.parameters()).device.type == "cuda"
    if mock_device == "cpu":
        fake_prediction = fake_prediction.cpu()
        model.loss.map_x_to_distribution(fake_prediction)
        assert next(model.loss.picnn.parameters()).device.type == "cpu"


def test_CrossEntropyLoss():
    batch_size = 3
    n_timesteps = 5
    n_classes = 3

    target = torch.randint(0, n_classes, (batch_size, n_timesteps))

    y_pred = torch.rand((batch_size, n_timesteps, n_classes))

    from pytorch_forecasting.metrics import CrossEntropy

    loss = CrossEntropy()
    res = loss(y_pred, target)
    assert isinstance(res, torch.Tensor)
    assert res.ndim == 0

    point_prediction = loss.to_prediction(y_pred)
    assert point_prediction.shape == (batch_size, n_timesteps)
    assert point_prediction.dtype == torch.int64


def test_MASE():
    batch_size = 4
    encoder_length = 10
    decoder_length = 5

    encoder_target = torch.rand((batch_size, encoder_length))
    decoder_target = torch.rand((batch_size, decoder_length))

    y_pred = torch.rand((batch_size, decoder_length))

    # create encoder_lengths tensor with value `encoder_length` for each batch.
    encoder_lengths = torch.full((batch_size,), encoder_length, dtype=torch.long)

    from pytorch_forecasting.metrics import MASE

    metric = MASE()

    metric.update(y_pred, decoder_target, encoder_target, encoder_lengths)
    loss_val = metric.compute()
    assert isinstance(loss_val, torch.Tensor)
    assert loss_val.ndim == 0, "MASE should return a scalar value"

    scaling = MASE.calculate_scaling(
        decoder_target,
        torch.full((batch_size,), decoder_length, dtype=torch.long),
        encoder_target,
        encoder_lengths,
    )

    assert scaling.shape == (batch_size,)
    assert (scaling > 0).all(), "Scaling should be positive"


def test_QuantileLoss_to_prediction_fallback():
    """Test to_prediction selects median when present, nearest quantile otherwise."""

    loss_with_median = QuantileLoss(quantiles=[0.1, 0.5, 0.9])
    y_pred_3d = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])
    result = loss_with_median.to_prediction(y_pred_3d)
    expected = torch.tensor([[2.0, 5.0]])
    assert torch.equal(result, expected)

    loss_no_median = QuantileLoss(quantiles=[0.1, 0.4, 0.9])
    result_fallback = loss_no_median.to_prediction(y_pred_3d)
    expected_fallback = torch.tensor([[2.0, 5.0]])
    assert torch.equal(result_fallback, expected_fallback)

    y_pred_2d = torch.tensor([[10.0, 20.0]])
    result_2d = loss_no_median.to_prediction(y_pred_2d)
    assert torch.equal(result_2d, y_pred_2d)


def test_composite_metric_immutability():
    metric1 = SMAPE()
    metric2 = MAE()

    base = metric1 + metric2
    original_len = len(base._metrics)
    variant = base + SMAPE()

    assert base is not variant
    assert len(base._metrics) == original_len
    assert len(variant._metrics) == original_len + 1

    original_weights = list(base._weights)
    scaled = base * 2.0

    assert base is not scaled
    assert base._weights == original_weights
    assert scaled._weights == [w * 2.0 for w in original_weights]

    rscaled = 3.0 * base
    assert base is not rscaled
    assert base._weights == original_weights
    assert rscaled._weights == [w * 3.0 for w in original_weights]


@pytest.mark.parametrize(
    "metric_factory,extra_dim",
    [
        (MAE, None),
        (SMAPE, None),
        (MAPE, None),
        (RMSE, None),
        (PoissonLoss, None),
        (TweedieLoss, None),
        (lambda: QuantileLoss(quantiles=[0.1, 0.5, 0.9]), 3),
        (NormalDistributionLoss, 4),
        (lambda: NNLossAdapter(nn.L1Loss()), None),
    ],
)
def test_multihorizon_weighted_mean_invariants(metric_factory, extra_dim):
    """Black-box check: 0/1 masking and constant scaling match weighted mean."""
    torch.manual_seed(0)
    y = torch.rand(3, 4) + 0.5
    pred_shape = (3, 4, extra_dim) if extra_dim is not None else (3, 4)
    y_pred = torch.rand(pred_shape) + 0.5
    # 1. Constant scaling invariance (integer and fractional constants).
    metric = metric_factory()
    if isinstance(metric, NormalDistributionLoss):
        # NormalDistributionLoss requires rescale_parameters to bind _transformation.
        normalizer = TorchNormalizer().fit(y.flatten())
        target_scale = normalizer.get_parameters().unsqueeze(0).expand(3, -1)
        y_pred = metric.rescale_parameters(
            y_pred[..., :2], target_scale=target_scale, encoder=normalizer
        )
    unweighted = metric(y_pred, y)
    for scale in (2.0, 0.25):
        const_w = torch.full((3, 4), scale)
        torch.testing.assert_close(metric(y_pred, (y, const_w)), unweighted)

    # 2. Sample-level (B,) 0/1 masking matches unweighted metric on active rows.
    sample_mask = torch.tensor([1.0, 0.0, 1.0])
    active_rows = torch.tensor([0, 2])
    torch.testing.assert_close(
        metric(y_pred, (y, sample_mask)),
        metric(y_pred[active_rows], y[active_rows]),
    )

    # 3. Step-level (B, T) 0/1 masking matches unweighted metric on active steps.
    step_mask = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0],
        ]
    )
    active = step_mask.bool()
    expected_step = metric(y_pred[active].unsqueeze(0), y[active].unsqueeze(0))
    torch.testing.assert_close(metric(y_pred, (y, step_mask)), expected_step)


@pytest.mark.parametrize("weight_shape", [(3,), (3, 4), (3, 4, 3)])
def test_multihorizon_quantile_weighted_broadcast(weight_shape):
    """Check 3D QuantileLoss aligns denominator with dim_normalizer across shapes."""
    torch.manual_seed(1)
    y_pred = torch.randn(3, 4, 3)
    y = torch.randn(3, 4)
    weight = torch.rand(weight_shape) + 0.1

    metric = QuantileLoss(quantiles=[0.1, 0.5, 0.9])
    res = metric(y_pred, (y, weight))

    per_elem = metric.loss(y_pred, y)
    w = weight
    while w.ndim < per_elem.ndim:
        w = w.unsqueeze(-1)
    w = w.expand_as(per_elem)
    expected = (per_elem * w).sum() / w.sum()
    torch.testing.assert_close(res, expected)


def test_multihorizon_weighted_packed_sequence_masks_padded_weights():
    """Padded weights beyond sequence length must not affect weighted mean."""
    y_pred = torch.tensor([[1.0, 1.0, 2.0], [5.0, 100.0, 100.0]])
    y = torch.zeros(2, 3)
    lengths = torch.tensor([3, 1], dtype=torch.long)
    y_packed = rnn.pack_padded_sequence(
        y, lengths=lengths, batch_first=True, enforce_sorted=False
    )
    # Give huge weight to padded slots to ensure mask_losses zeroes them out.
    weights = torch.tensor([[1.0, 1.0, 1.0], [2.0, 999.0, 999.0]])

    res = MAE()(y_pred, (y_packed, weights))
    # Valid errors: sample 0 -> [1, 1, 2] w=[1, 1, 1]; sample 1 -> [5] w=[2].
    expected = torch.tensor(
        (1.0 * 1.0 + 1.0 * 1.0 + 2.0 * 1.0 + 5.0 * 2.0) / (1.0 + 1.0 + 1.0 + 2.0)
    )
    torch.testing.assert_close(res, expected)


def test_multihorizon_weighted_multibatch_state_and_gradients():
    """White-box state check across batches and gradient flow via forward()."""
    metric = MAE()
    y_pred_1 = torch.tensor([[1.0, 3.0]])
    y_1 = torch.zeros(1, 2)
    y_pred_2 = torch.tensor([[5.0, 7.0]])
    y_2 = torch.zeros(1, 2)
    w_2 = torch.tensor([[0.5, 0.0]])

    # Batch 1 unweighted (2 steps -> weight=2.0), Batch 2 weighted (weight=0.5).
    metric.update(y_pred_1, y_1)
    metric.update(y_pred_2, (y_2, w_2))

    assert metric.lengths.dtype == torch.long
    assert metric.lengths.item() == 4
    torch.testing.assert_close(metric.weights, torch.tensor(2.5))

    res = metric.compute()
    expected = torch.tensor((1.0 + 3.0 + 5.0 * 0.5) / 2.5)
    torch.testing.assert_close(res, expected)

    metric.reset()
    assert metric.losses.item() == 0.0
    assert metric.lengths.item() == 0
    assert metric.weights.item() == 0.0

    # Verify gradient propagation through weighted forward() for training losses.
    y_pred_grad = torch.tensor([[1.0, 5.0]], requires_grad=True)
    y_grad = torch.zeros(1, 2)
    w_grad = torch.tensor([[1.0, 0.0]])
    loss = MAE()(y_pred_grad, (y_grad, w_grad))
    loss.backward()
    torch.testing.assert_close(y_pred_grad.grad, torch.tensor([[1.0, 0.0]]))


@pytest.mark.parametrize("reduction", ["mean", "sqrt-mean"])
def test_multihorizon_weighted_none_reduction_and_zero_weight(reduction):
    """Verify reduction='none', differentiable zero-weight handling, and NaN guard."""
    y_pred = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    y = torch.zeros(2, 2)
    w = torch.tensor([1.0, 0.5])

    res_none = MAE(reduction="none")(y_pred, (y, w))
    torch.testing.assert_close(res_none, torch.tensor([[1.0, 2.0], [1.5, 2.0]]))

    zero_loss = MAE(reduction=reduction)(y_pred, (y, torch.zeros(2, 2)))
    torch.testing.assert_close(zero_loss, torch.tensor(0.0))
    assert zero_loss.requires_grad
    zero_loss.backward()
    torch.testing.assert_close(y_pred.grad, torch.zeros_like(y_pred))

    metric = MAE(reduction=reduction)
    with pytest.raises(AssertionError, match="Loss should not be nan"):
        metric.reduce_loss(
            torch.tensor(float("nan")),
            lengths=torch.tensor([2]),
            weights=torch.tensor(0.0),
        )


def test_multihorizon_float16_large_count_denominator():
    """Ensure float16 batches with >=65536 elements do not overflow denominator."""
    y_pred_fp16 = torch.full((1024, 64), 0.125, dtype=torch.float16)
    y_fp16 = torch.zeros((1024, 64), dtype=torch.float16)

    for weight in (
        None,
        torch.ones((1024, 64), dtype=torch.float16),
        torch.tensor(1.0, dtype=torch.float16),
    ):
        target = y_fp16 if weight is None else (y_fp16, weight)
        pred = y_pred_fp16.detach().clone().requires_grad_(True)
        loss = MAE()(pred, target)
        assert torch.isfinite(loss)
        torch.testing.assert_close(loss, torch.tensor(0.125))
        loss.backward()
        assert torch.isfinite(pred.grad).all()
        assert pred.grad.abs().sum() > 0


def test_multihorizon_sequence_level_loss_unit_weight_invariance():
    """Verify sequence-level (B, 1) losses match unweighted under unit weights."""

    class _SequenceLevelMetric(MAE):
        def loss(self, y_pred, target):
            return super().loss(y_pred, target).sum(dim=-1, keepdim=True)

    torch.manual_seed(42)
    y_pred = torch.randn(3, 4)
    y = torch.randn(3, 4)

    metric = _SequenceLevelMetric()
    unweighted = metric(y_pred, y)
    torch.testing.assert_close(metric(y_pred, (y, torch.ones(3))), unweighted)
    torch.testing.assert_close(metric(y_pred, (y, torch.full((3,), 2.5))), unweighted)

    active_rows = torch.tensor([0, 2])
    torch.testing.assert_close(
        metric(y_pred, (y, torch.tensor([1.0, 0.0, 1.0]))),
        metric(y_pred[active_rows], y[active_rows]),
    )


def test_mase_weighted_mean():
    """Verify MASE supports both (B,) and (B, T) weights via weighted mean."""
    encoder_target = torch.tensor([[0.0, 2.0, 4.0], [0.0, 1.0, 2.0]])
    decoder_target = torch.zeros(2, 2)
    y_pred = torch.tensor([[1.0, 1.0], [5.0, 5.0]])
    encoder_lengths = torch.tensor([3, 3], dtype=torch.long)

    metric = MASE()
    metric.update(
        y_pred,
        (decoder_target, torch.tensor([1.0, 0.0])),
        encoder_target,
        encoder_lengths,
    )
    res_sample = metric.compute()

    ref = MASE()
    ref.update(
        y_pred[:1],
        decoder_target[:1],
        encoder_target[:1],
        encoder_lengths[:1],
    )
    torch.testing.assert_close(res_sample, ref.compute())

    metric.reset()
    metric.update(
        y_pred,
        (decoder_target, torch.tensor([[2.0, 2.0], [2.0, 2.0]])),
        encoder_target,
        encoder_lengths,
    )
    ref_full = MASE()
    ref_full.update(y_pred, decoder_target, encoder_target, encoder_lengths)
    torch.testing.assert_close(metric.compute(), ref_full.compute())
