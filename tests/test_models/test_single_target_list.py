"""Tests that a target passed as list with one element works like a string."""

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer, MultiNormalizer
from pytorch_forecasting.metrics import MAE, MultiLoss, QuantileLoss
from pytorch_forecasting.models import (
    DecoderMLP,
    DeepAR,
    NHiTS,
    RecurrentNetwork,
    TemporalFusionTransformer,
    TiDEModel,
)

QUANTILES = [0.1, 0.5, 0.9]
TFT_KWARGS = dict(hidden_size=4, attention_head_size=1, hidden_continuous_size=2)

MODEL_CASES = [
    pytest.param(TemporalFusionTransformer, TFT_KWARGS, None, id="tft_default"),
    pytest.param(TemporalFusionTransformer, TFT_KWARGS, MAE, id="tft_point"),
    pytest.param(
        TemporalFusionTransformer,
        TFT_KWARGS,
        lambda: QuantileLoss(QUANTILES),
        id="tft_quantiles",
    ),
    pytest.param(RecurrentNetwork, dict(hidden_size=4), None, id="rnn_default"),
    pytest.param(DeepAR, dict(hidden_size=4), None, id="deepar_default"),
    pytest.param(DecoderMLP, dict(hidden_size=4), None, id="mlp_default"),
    pytest.param(DecoderMLP, dict(hidden_size=4), MAE, id="mlp_point"),
    pytest.param(NHiTS, dict(hidden_size=8), None, id="nhits_default"),
    pytest.param(
        NHiTS,
        dict(hidden_size=8),
        lambda: QuantileLoss(QUANTILES),
        id="nhits_quantiles",
    ),
    pytest.param(TiDEModel, dict(hidden_size=4), None, id="tide_default"),
]


def _make_dataset(target):
    n_timesteps = 12
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        dict(
            group=np.repeat(["a", "b"], n_timesteps),
            time_idx=np.tile(np.arange(n_timesteps), 2),
            value=rng.normal(loc=5.0, size=2 * n_timesteps),
        )
    )
    normalizer = GroupNormalizer(groups=["group"])
    if not isinstance(target, str):
        normalizer = MultiNormalizer([normalizer])
    return TimeSeriesDataSet(
        data,
        time_idx="time_idx",
        target=target,
        group_ids=["group"],
        max_encoder_length=4,
        max_prediction_length=2,
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=["value"],
        target_normalizer=normalizer,
    )


def _make_model(model_class, dataset, model_kwargs, loss):
    kwargs = dict(model_kwargs)
    if loss is not None:
        kwargs["loss"] = loss
    pl.seed_everything(0)
    return model_class.from_dataset(dataset, **kwargs).eval()


@pytest.mark.parametrize("model_class, model_kwargs, make_loss", MODEL_CASES)
def test_single_target_list_matches_string(model_class, model_kwargs, make_loss):
    """Network output is the same for ``target="value"`` and ``target=["value"]``."""
    outputs = {}
    for name, target in [("string", "value"), ("list", ["value"])]:
        dataset = _make_dataset(target)
        loss = None if make_loss is None else make_loss()
        model = _make_model(model_class, dataset, model_kwargs, loss)
        x, _ = next(iter(dataset.to_dataloader(train=False, batch_size=4)))
        pl.seed_everything(1)
        with torch.no_grad():
            outputs[name] = model(x)["prediction"]

    assert isinstance(outputs["list"], list | tuple)
    assert len(outputs["list"]) == 1
    assert outputs["list"][0].shape == outputs["string"].shape
    torch.testing.assert_close(outputs["list"][0], outputs["string"])


@pytest.mark.parametrize("model_class, model_kwargs, make_loss", MODEL_CASES)
def test_single_target_list_fit(model_class, model_kwargs, make_loss):
    """Models are trained if the target is a list with one element."""
    dataset = _make_dataset(["value"])
    loss = None if make_loss is None else make_loss()
    model = _make_model(model_class, dataset, model_kwargs, loss)
    assert isinstance(model.loss, MultiLoss)
    before = [p.detach().clone() for p in model.parameters()]

    trainer = pl.Trainer(
        accelerator="cpu",
        fast_dev_run=True,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    dataloader = dataset.to_dataloader(batch_size=4)
    trainer.fit(model, dataloader, dataloader)

    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))


@pytest.mark.parametrize(
    "model_class, model_kwargs",
    [
        pytest.param(TemporalFusionTransformer, TFT_KWARGS, id="tft"),
        pytest.param(RecurrentNetwork, dict(hidden_size=4), id="rnn"),
        pytest.param(DecoderMLP, dict(hidden_size=4), id="mlp"),
        pytest.param(NHiTS, dict(hidden_size=8), id="nhits"),
        pytest.param(TiDEModel, dict(hidden_size=4), id="tide"),
    ],
)
@pytest.mark.parametrize("container", [list, tuple])
def test_single_target_list_with_list_of_losses(model_class, model_kwargs, container):
    """A list of losses is converted to a ``MultiLoss`` with the same metrics."""
    dataset = _make_dataset(["value"])
    model = _make_model(model_class, dataset, model_kwargs, container([MAE()]))
    assert isinstance(model.loss, MultiLoss)
    assert [type(metric) for metric in model.loss.metrics] == [MAE]

    x, y = next(iter(dataset.to_dataloader(train=False, batch_size=4)))
    prediction = model(x)["prediction"]
    assert [p.shape for p in prediction] == [(4, 2, 1)]
    assert torch.isfinite(model.loss(prediction, y))


@pytest.mark.parametrize(
    "make_loss, output_size",
    [
        pytest.param(MAE, 1, id="point"),
        pytest.param(lambda: QuantileLoss(QUANTILES), len(QUANTILES), id="quantiles"),
    ],
)
@pytest.mark.parametrize(
    "model_class, model_kwargs",
    [
        pytest.param(TemporalFusionTransformer, TFT_KWARGS, id="tft"),
        pytest.param(DecoderMLP, dict(hidden_size=4), id="mlp"),
    ],
)
def test_single_target_list_with_integer_output_size(
    model_class, model_kwargs, make_loss, output_size
):
    """An integer as output size gives the same model as for a string target."""
    outputs, parameters = {}, {}
    for target, loss in [
        ("value", make_loss()),
        (["value"], MultiLoss([make_loss()])),
    ]:
        dataset = _make_dataset(target)
        model = _make_model(
            model_class, dataset, dict(output_size=output_size, **model_kwargs), loss
        )
        x, _ = next(iter(dataset.to_dataloader(train=False, batch_size=4)))
        with torch.no_grad():
            outputs[type(target)] = model(x)["prediction"]
        parameters[type(target)] = [name for name, _ in model.named_parameters()]

    assert len(outputs[list]) == 1
    torch.testing.assert_close(outputs[list][0], outputs[str])
    # weights of existing checkpoints can be loaded
    assert parameters[list] == parameters[str]


def test_single_target_list_keeps_multi_loss():
    """An explicit ``MultiLoss`` is kept and determines the output size."""
    loss = MultiLoss([QuantileLoss(QUANTILES)])
    model = _make_model(
        TemporalFusionTransformer, _make_dataset(["value"]), TFT_KWARGS, loss
    )
    assert model.loss is loss
    assert model.hparams.output_size == [len(QUANTILES)]
