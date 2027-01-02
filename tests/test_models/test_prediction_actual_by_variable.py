"""Tests for plots of predictions vs actuals by variable without scalers."""

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import (
    EncoderNormalizer,
    GroupNormalizer,
    MultiNormalizer,
    TorchNormalizer,
)
from pytorch_forecasting.models import TemporalFusionTransformer

requires_matplotlib = pytest.mark.skipif(
    not _check_soft_dependencies("matplotlib", severity="none"),
    reason="skip test if required package matplotlib not installed",
)


def _make_data(constant=7.0):
    n_timesteps = 60
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        dict(
            group=np.repeat(["a", "b"], n_timesteps),
            time_idx=np.tile(np.arange(n_timesteps), 2),
            price=rng.normal(loc=5000.0, scale=1000.0, size=2 * n_timesteps),
            constant=constant,
            sales=rng.normal(loc=300.0, scale=20.0, size=2 * n_timesteps),
            returns=rng.normal(loc=30.0, scale=2.0, size=2 * n_timesteps),
        )
    )


def _make_model_and_batch(target="sales", constant=7.0, **kwargs):
    dataset = TimeSeriesDataSet(
        _make_data(constant),
        time_idx="time_idx",
        target=target,
        group_ids=["group"],
        max_encoder_length=4,
        max_prediction_length=2,
        time_varying_known_reals=["price", "constant"],
        time_varying_unknown_reals=[target] if isinstance(target, str) else target,
        **kwargs,
    )
    model = TemporalFusionTransformer.from_dataset(
        dataset, hidden_size=4, attention_head_size=1, hidden_continuous_size=2
    )
    x, _ = next(iter(dataset.to_dataloader(train=False, batch_size=len(dataset))))
    return model, x


def _get_plotted_x(model, averages, name):
    """Return positions on x-axis for which averages are plotted."""
    from matplotlib import pyplot as plt

    fig = model.plot_prediction_actual_by_variable(averages, name)
    x_values = fig.axes[0].lines[0].get_xdata()
    plt.close(fig)
    return x_values


@requires_matplotlib
@pytest.mark.parametrize(
    "name, kwargs",
    [
        ("price", dict(scalers={"price": None})),
        ("sales", dict(target_normalizer=None)),
    ],
    ids=["covariate", "target"],
)
def test_unscaled_real_is_plotted_in_original_units(name, kwargs):
    """Averages are plotted at the values which the variable has in the data."""
    model, x = _make_model_and_batch(**kwargs)
    averages = model.calculate_prediction_actual_by_variable(x, x["decoder_target"])
    x_values = _get_plotted_x(model, averages, name)

    values = x["decoder_cont"][..., model.hparams.x_reals.index(name)].numpy().ravel()
    limit = averages["std"] * values.std()
    values = values.clip(values.mean() - limit, values.mean() + limit)
    # each value belongs to a plotted bin and each plotted bin contains a value
    distances = np.abs(values[:, None] - x_values[None])
    bin_width = 2 * limit / 94
    assert distances.min(axis=1).max() <= 0.51 * bin_width
    assert distances.min(axis=0).max() <= 0.51 * bin_width


@requires_matplotlib
@pytest.mark.parametrize("constant", [7.0, 0.1])
def test_constant_unscaled_real_is_plotted_at_its_value(constant):
    """Constants are plotted at their value, even if their mean is rounded."""
    model, x = _make_model_and_batch(constant=constant, scalers={"constant": None})
    averages = model.calculate_prediction_actual_by_variable(x, x["decoder_target"])
    x_values = _get_plotted_x(model, averages, "constant")
    np.testing.assert_allclose(x_values, [constant])
    _, scale = averages["scaling"]["constant"]
    assert scale == 1.0


@requires_matplotlib
@pytest.mark.parametrize(
    "scalers",
    [
        dict(),
        dict(price=None),
        dict(price=GroupNormalizer(groups=["group"])),
        dict(price=EncoderNormalizer()),
    ],
    ids=["default", "none", "group", "encoder"],
)
def test_all_variables_can_be_plotted(scalers):
    from matplotlib import pyplot as plt

    model, x = _make_model_and_batch(scalers=scalers)
    averages = model.calculate_prediction_actual_by_variable(x, x["decoder_target"])
    assert set(averages["scaling"]) == {k for k, v in scalers.items() if v is None}

    figs = model.plot_prediction_actual_by_variable(averages)
    assert set(figs) == set(model.hparams.x_reals)
    for fig in figs.values():
        plt.close(fig)


def test_unscaled_target_in_multi_normalizer():
    """Only the target without normalization is scaled for the averages."""
    model, x = _make_model_and_batch(
        target=["sales", "returns"],
        target_normalizer=MultiNormalizer(
            [TorchNormalizer(method="identity"), TorchNormalizer()]
        ),
    )
    averages = model.calculate_prediction_actual_by_variable(
        {**x, "decoder_target": x["decoder_target"][0]}, x["decoder_target"][0]
    )
    assert set(averages["scaling"]) == {"sales"}
