"""Tests for the number of outputs of TiDE for each target."""

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import MultiNormalizer, TorchNormalizer
from pytorch_forecasting.metrics import (
    MAE,
    MultiLoss,
    NormalDistributionLoss,
    QuantileLoss,
)
from pytorch_forecasting.models import TiDEModel

ENCODER_LENGTH = 6
PREDICTION_LENGTH = 3
BATCH_SIZE = 4
QUANTILES = [0.1, 0.5, 0.9]
TRAINER_KWARGS = dict(
    accelerator="cpu",
    logger=False,
    enable_checkpointing=False,
    enable_progress_bar=False,
    enable_model_summary=False,
)


def _make_dataset(target, with_covariates=False, **kwargs):
    n_groups, n_steps = 4, 20
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "group": np.repeat([f"g{i}" for i in range(n_groups)], n_steps),
            "time_idx": np.tile(np.arange(n_steps), n_groups),
            "first": rng.normal(5, 1, n_groups * n_steps),
            "second": rng.normal(50, 10, n_groups * n_steps),
            "known": rng.normal(size=n_groups * n_steps),
        }
    )
    covariates = (
        dict(time_varying_known_reals=["known"], static_categoricals=["group"])
        if with_covariates
        else {}
    )
    return TimeSeriesDataSet(
        data,
        time_idx="time_idx",
        target=target,
        group_ids=["group"],
        max_encoder_length=ENCODER_LENGTH,
        max_prediction_length=PREDICTION_LENGTH,
        time_varying_unknown_reals=[target] if isinstance(target, str) else target,
        **covariates,
        **kwargs,
    )


def _make_dataloader(dataset):
    return dataset.to_dataloader(train=False, batch_size=BATCH_SIZE, num_workers=0)


def _predict_raw(model, dataset):
    x, _ = next(iter(_make_dataloader(dataset)))
    model.eval()
    with torch.no_grad():
        return model(x)["prediction"]


@pytest.mark.parametrize("with_covariates", [False, True])
@pytest.mark.parametrize(
    "target, loss, expected_sizes",
    [
        ("first", MAE(), [1]),
        ("first", QuantileLoss(QUANTILES), [3]),
        (["first", "second"], MAE(), [1, 1]),
        (["first", "second"], QuantileLoss(QUANTILES), [3, 3]),
        (["first", "second"], MultiLoss([QuantileLoss(QUANTILES), MAE()]), [3, 1]),
    ],
)
def test_output_size_follows_loss(target, loss, expected_sizes, with_covariates):
    """Each target has as many outputs as its loss needs, also after training."""
    dataset = _make_dataset(target, with_covariates)
    model = TiDEModel.from_dataset(dataset, loss=loss, hidden_size=8)
    dataloader = _make_dataloader(dataset)

    trainer = pl.Trainer(
        max_epochs=1, limit_train_batches=2, limit_val_batches=1, **TRAINER_KWARGS
    )
    trainer.fit(model, dataloader, dataloader)

    raw = _predict_raw(model, dataset)
    quantiles = model.predict(
        dataloader, mode="quantiles", trainer_kwargs=dict(TRAINER_KWARGS)
    )
    if isinstance(target, str):
        raw, quantiles = [raw], [quantiles]

    assert [tuple(p.shape) for p in raw] == [
        (BATCH_SIZE, PREDICTION_LENGTH, size) for size in expected_sizes
    ]
    assert [p.shape[-1] for p in quantiles] == expected_sizes


def test_distribution_loss():
    """The model has one output for each argument of the distribution."""
    dataset = _make_dataset("first")
    loss = NormalDistributionLoss(quantiles=QUANTILES)
    model = TiDEModel.from_dataset(dataset, loss=loss, hidden_size=8)
    assert model.output_sizes == [len(loss.distribution_arguments)]

    prediction = model.predict(
        _make_dataloader(dataset),
        mode="quantiles",
        trainer_kwargs=dict(TRAINER_KWARGS),
    )
    assert prediction.shape == (len(dataset), PREDICTION_LENGTH, len(QUANTILES))


@pytest.mark.parametrize("loss", [MAE(), QuantileLoss(QUANTILES)])
def test_multiple_targets_are_trained(loss):
    """The loss of each target reaches the network and training updates it."""
    dataset = _make_dataset(["first", "second"])
    model = TiDEModel.from_dataset(dataset, loss=loss, hidden_size=8, dropout=0.0)
    dataloader = _make_dataloader(dataset)

    x, _ = next(iter(dataloader))
    for prediction in model(x)["prediction"]:
        model.zero_grad()
        prediction.sum().backward(retain_graph=True)
        gradients = [p.grad for p in model.model.parameters() if p.grad is not None]
        assert any(gradient.abs().sum() > 0 for gradient in gradients)

    before = {k: v.detach().clone() for k, v in model.model.named_parameters()}
    trainer = pl.Trainer(max_epochs=1, limit_train_batches=2, **TRAINER_KWARGS)
    trainer.fit(model, dataloader)
    assert any(
        not torch.equal(before[name], parameter.detach())
        for name, parameter in model.model.named_parameters()
    )


def test_distribution_loss_keeps_transformation_of_each_target():
    """An inferred loss predicts like losses passed separately for each target."""
    dataset = _make_dataset(
        ["first", "second"],
        target_normalizer=MultiNormalizer(
            [TorchNormalizer(transformation="log"), TorchNormalizer()]
        ),
    )
    x, _ = next(iter(_make_dataloader(dataset)))

    quantiles = []
    for loss in (
        NormalDistributionLoss(quantiles=QUANTILES),
        MultiLoss([NormalDistributionLoss(quantiles=QUANTILES) for _ in range(2)]),
    ):
        pl.seed_everything(0)
        model = TiDEModel.from_dataset(dataset, loss=loss, hidden_size=8).eval()
        with torch.no_grad():
            output = model(x)
            pl.seed_everything(0)
            quantiles.append(model.to_quantiles(output))

    for inferred, separate in zip(*quantiles):
        torch.testing.assert_close(inferred, separate)


def test_quantile_outputs_are_learned_separately():
    """Trained quantiles are spread out in the order of their levels."""
    pl.seed_everything(0)
    dataset = _make_dataset("first")
    model = TiDEModel.from_dataset(
        dataset, loss=QuantileLoss(QUANTILES), hidden_size=16, dropout=0.0
    )
    x, y = next(iter(dataset.to_dataloader(batch_size=32, num_workers=0)))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(150):
        optimizer.zero_grad()
        model.loss(model(x)["prediction"], y).backward()
        optimizer.step()

    low, median, high = _predict_raw(model, dataset).mean(dim=(0, 1))
    assert low < median < high


def test_untrained_outputs_share_lookback_of_their_target():
    """The skip connection adds the history of a target to its own outputs only."""
    targets = ["first", "second"]
    dataset = _make_dataset(targets)
    model = TiDEModel.from_dataset(
        dataset, loss=MultiLoss([QuantileLoss(QUANTILES), MAE()]), hidden_size=8
    )
    # only the skip connection contributes to the output
    for parameter in model.model.temporal_decoder.parameters():
        torch.nn.init.zeros_(parameter)

    x, _ = next(iter(_make_dataloader(dataset)))
    model.eval()
    with torch.no_grad():
        history = x["encoder_cont"][..., model.target_positions]
        output = model.model((history, None, None))
        skip = model.model.lookback_skip(history.transpose(1, 2)).transpose(1, 2)

    torch.testing.assert_close(output, skip[..., [0, 0, 0, 1]])
