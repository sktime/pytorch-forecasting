from copy import deepcopy
import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.validation import NotFittedError, check_is_fitted
import torch

from pytorch_forecasting.data import (
    EncoderNormalizer,
    GroupNormalizer,
    MultiNormalizer,
    NaNLabelEncoder,
    TorchNormalizer,
)


@pytest.mark.parametrize(
    "data,allow_nan",
    itertools.product(
        [
            (np.array([2, 3, 4]), np.array([1, 2, 3, 5, np.nan])),
            (np.array(["a", "b", "c"]), np.array(["q", "a", "nan"])),
        ],
        [True, False],
    ),
)
def test_NaNLabelEncoder(data, allow_nan):
    fit_data, transform_data = data
    encoder = NaNLabelEncoder(warn=False, add_nan=allow_nan)
    encoder.fit(fit_data)
    assert np.array_equal(
        encoder.inverse_transform(encoder.transform(fit_data)), fit_data
    ), "Inverse transform should reverse transform"
    if not allow_nan:
        with pytest.raises(KeyError):
            encoder.transform(transform_data)
    else:
        assert (
            encoder.transform(transform_data)[0] == 0
        ), "First value should be translated to 0 if nan"
        assert (
            encoder.transform(transform_data)[-1] == 0
        ), "Last value should be translated to 0 if nan"
        assert (
            encoder.transform(fit_data)[0] > 0
        ), "First value should not be 0 if not nan"


def test_NaNLabelEncoder_add():
    encoder = NaNLabelEncoder(add_nan=False)
    encoder.fit(np.array(["a", "b", "c"]))
    encoder2 = deepcopy(encoder)
    encoder2.fit(np.array(["d"]))
    assert encoder2.transform(np.array(["a"]))[0] == 0, "a must be encoded as 0"
    assert encoder2.transform(np.array(["d"]))[0] == 3, "d must be encoded as 3"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(method="robust"),
        dict(method="robust", method_kwargs=dict(upper=1.0, lower=0.0)),
        dict(method="robust"),
        dict(transformation="log"),
        dict(transformation="softplus"),
        dict(transformation="log1p"),
        dict(transformation="relu"),
        dict(method="identity"),
        dict(
            method="identity",
        ),
        dict(center=False),
        dict(max_length=5),
        dict(max_length=[1, 2]),
    ],
)
@pytest.mark.parametrize("data_type", ["torch", "numpy", "pandas"])
def test_EncoderNormalizer(kwargs, data_type):
    transformation = kwargs.get("transformation")

    if transformation in ["log", "log1p", "softplus", "relu"]:
        base_data = np.random.uniform(0.1, 10, size=100)  # strictly positive
    else:
        base_data = np.random.randn(100)

    if data_type == "torch":
        data = torch.tensor(base_data, dtype=torch.float32)
    elif data_type == "numpy":
        data = base_data.astype(np.float32)
    elif data_type == "pandas":
        data = pd.Series(base_data.astype(np.float32))
    kwargs.setdefault("method", "standard")
    kwargs.setdefault("center", True)

    normalizer = EncoderNormalizer(**kwargs)
    transformed = normalizer.fit_transform(data)
    inverse = normalizer.inverse_transform(torch.as_tensor(transformed))

    if kwargs.get("transformation") in ["relu", "softplus", "log1p"]:
        assert (
            inverse >= 0
        ).all(), "Inverse transform should yield only positive values"
    else:
        expected = torch.as_tensor(data)
        assert torch.isclose(
            inverse,
            expected,
            atol=1e-5,
        ).all(), "Inverse transform should reverse transform"


@pytest.mark.parametrize(
    "kwargs,groups",
    itertools.product(
        [
            dict(method="robust"),
            dict(transformation="log"),
            dict(transformation="relu"),
            dict(center=False),
            dict(transformation="log1p"),
            dict(transformation="softplus"),
            dict(scale_by_group=True),
        ],
        [[], ["a"]],
    ),
)
def test_GroupNormalizer(kwargs, groups):
    data = pd.DataFrame(dict(a=[1, 1, 2, 2, 3], b=[1.1, 1.1, 1.0, 0.0, 1.1]))
    defaults = dict(
        method="standard", transformation=None, center=True, scale_by_group=False
    )
    defaults.update(kwargs)
    kwargs = defaults
    kwargs["groups"] = groups
    kwargs["scale_by_group"] = kwargs["scale_by_group"] and len(kwargs["groups"]) > 0

    normalizer = GroupNormalizer(**kwargs)
    encoded = normalizer.fit_transform(data["b"], data)

    test_data = dict(
        prediction=torch.tensor([encoded[0]]),
        target_scale=torch.tensor(normalizer.get_parameters([1])).unsqueeze(0),
    )

    if kwargs.get("transformation") in ["relu", "softplus", "log1p", "log"]:
        assert (
            normalizer(test_data) >= 0
        ).all(), "Inverse transform should yield only positive values"
    else:
        assert torch.isclose(
            normalizer(test_data), torch.tensor(data.b.iloc[0]), atol=1e-5
        ).all(), "Inverse transform should reverse transform"


@pytest.mark.parametrize("scale_by_group", [False, True])
def test_GroupNormalizer_single_observation_group(scale_by_group):
    """A group with one observation has no standard deviation.

    ``transform`` falls back to the median scale of the other groups for it, and
    ``get_parameters`` (used for ``target_scale`` in ``TimeSeriesDataSet``) must
    return that same scale instead of NaN.
    """
    data = pd.DataFrame(dict(a=[1, 1, 2, 2, 3], b=[1.0, 2.0, 4.0, 7.0, 5.0]))
    normalizer = GroupNormalizer(groups=["a"], scale_by_group=scale_by_group)
    encoded = normalizer.fit_transform(data["b"], data)

    params = normalizer.get_parameters([3])
    assert np.isfinite(params).all(), "scale of a single-observation group is NaN"
    assert np.allclose(params, normalizer.get_norm(data)[-1])

    decoded = normalizer(
        dict(
            prediction=torch.tensor([encoded.iloc[-1]]),
            target_scale=torch.tensor(params).unsqueeze(0),
        )
    )
    assert torch.isclose(decoded, torch.tensor(data.b.iloc[-1]), atol=1e-5).all()


def test_EncoderNormalizer_with_limited_history():
    data = torch.rand(100)
    normalizer = EncoderNormalizer(max_length=[1, 2]).fit(data)
    assert normalizer.center_ == data[-1]


def test_MultiNormalizer_fitted():
    data = pd.DataFrame(
        dict(
            a=[1, 1, 2, 2, 3], b=[1.1, 1.1, 1.0, 5.0, 1.1], c=[1.1, 1.1, 1.0, 5.0, 1.1]
        )
    )

    normalizer = MultiNormalizer([GroupNormalizer(groups=["a"]), TorchNormalizer()])

    with pytest.raises(NotFittedError):
        check_is_fitted(normalizer)

    normalizer.fit(data, data)

    try:
        check_is_fitted(normalizer.normalizers[0])
        check_is_fitted(normalizer.normalizers[1])
        check_is_fitted(normalizer)
    except NotFittedError:
        pytest.fail(f"{NotFittedError}")


@pytest.mark.parametrize("data_type", ["numpy", "torch", "pandas"])
def test_MultiNormalizer_fit_transform(data_type):
    values = np.array([[1.0, 100.0], [2.0, 200.0], [4.0, 400.0], [8.0, 800.0]])
    if data_type == "torch":
        y = torch.tensor(values)
    elif data_type == "pandas":
        y = pd.DataFrame(values, columns=["a", "b"])
    else:
        y = values

    actual = MultiNormalizer([TorchNormalizer(), TorchNormalizer()]).fit_transform(y)

    assert len(actual) == 2
    for idx, result in enumerate(actual):
        # each target is scaled as a TorchNormalizer fitted on that target alone
        column = y[:, idx] if data_type == "torch" else values[:, idx]
        expected = TorchNormalizer().fit_transform(column)
        assert len(result) == len(values)
        np.testing.assert_allclose(np.asarray(result), expected)


def test_MultiNormalizer_fit_transform_passes_groups():
    data = pd.DataFrame(
        {"a": [1.0, 2.0, 10.0, 20.0], "b": [3.0, 4.0, 30.0, 40.0], "g": list("xxyy")}
    )
    normalizer = MultiNormalizer([GroupNormalizer(groups=["g"]), TorchNormalizer()])

    actual = normalizer.fit_transform(data[["a", "b"]], data)

    expected = GroupNormalizer(groups=["g"]).fit_transform(data["a"], data)
    np.testing.assert_allclose(np.asarray(actual[0]), expected)


def test_TorchNormalizer_dtype_consistency():
    """
    - Ensures that even for float64 `target_scale`, the transformation will not change the prediction dtype.
    - Ensure that target_scale will be of type float32 if method is 'identity'
    """  # noqa: E501
    parameters = torch.tensor([[[366.4587]]])
    target_scale = torch.tensor([[427875.7500, 80367.4766]], dtype=torch.float64)
    assert (
        TorchNormalizer()(dict(prediction=parameters, target_scale=target_scale)).dtype
        == torch.float32
    )
    assert (
        TorchNormalizer().transform(parameters, target_scale=target_scale).dtype
        == torch.float32
    )

    y = np.array([1, 2, 3], dtype=np.float32)
    assert (
        TorchNormalizer(method="identity").fit(y).get_parameters().dtype
        == torch.float32
    )
