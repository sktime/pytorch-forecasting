"""Regression tests for losses inferred for multiple targets."""

import pandas as pd
import pytest
import torch

from pytorch_forecasting import (
    DeepAR,
    GroupNormalizer,
    MultiNormalizer,
    NormalDistributionLoss,
    TemporalFusionTransformer,
    TimeSeriesDataSet,
)


@pytest.mark.parametrize("model_cls", [DeepAR, TemporalFusionTransformer])
def test_distribution_loss_uses_each_target_transformation(model_cls):
    """A log-transformed target must not exponentiate another target's median."""
    data = pd.DataFrame(
        {
            "time": range(4),
            "group": 0,
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [1.0, 2.0, 8.0, 16.0],
        }
    )
    dataset = TimeSeriesDataSet(
        data,
        time_idx="time",
        group_ids=["group"],
        target=["a", "b"],
        time_varying_unknown_reals=["a", "b"],
        max_encoder_length=3,
        max_prediction_length=1,
        target_normalizer=MultiNormalizer(
            [GroupNormalizer(), GroupNormalizer(transformation="log")]
        ),
    )
    kwargs = {} if model_cls is DeepAR else {"loss": NormalDistributionLoss()}
    model = model_cls.from_dataset(dataset, **kwargs)

    # Zero location in normalized space predicts the arithmetic and geometric
    # means of a and b respectively.
    x, _ = next(iter(dataset.to_dataloader(train=False, batch_size=1)))
    parameters = [torch.zeros(1, 1, 2) for _ in dataset.target_names]
    prediction = model.transform_output(parameters, x["target_scale"])
    plain, logged = model.loss.to_quantiles(prediction, quantiles=[0.5])

    torch.testing.assert_close(plain, torch.tensor([[[2.5]]]))
    torch.testing.assert_close(logged, torch.tensor([[[4.0]]]))
