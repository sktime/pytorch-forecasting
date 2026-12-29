"""Unit tests for V2 validation helpers."""

from fractions import Fraction

import numpy as np
import pytest

from pytorch_forecasting.utils._validation import (
    _check_fractions,
    _check_positive,
    _check_within,
)


@pytest.mark.parametrize(
    ("value", "allow_none"),
    [
        (1, False),
        (30, False),
        (np.int64(30), False),
        (np.int32(5), False),
        (None, True),
    ],
)
def test_check_positive_accepts_valid(value, allow_none):
    _check_positive(value, "context_length", allow_none=allow_none)


@pytest.mark.parametrize(
    ("value", "allow_none", "exc_type"),
    [
        (0, False, ValueError),
        (-1, False, ValueError),
        (np.int64(0), False, ValueError),
        (30.5, False, TypeError),
        (30.0, False, TypeError),
        (True, False, TypeError),
        (False, False, TypeError),
        (np.timedelta64(5, "D"), False, TypeError),
        (float("nan"), False, TypeError),
        (float("inf"), False, TypeError),
        ("30", False, TypeError),
        (None, False, TypeError),
    ],
)
def test_check_positive_rejects_invalid(value, allow_none, exc_type):
    with pytest.raises(exc_type, match="context_length"):
        _check_positive(value, "context_length", allow_none=allow_none)


@pytest.mark.parametrize("value", [1, 5, 10, np.int64(7), None])
def test_check_within_accepts_valid(value):
    _check_within(value, 10, "min_encoder_length", "max_encoder_length")


@pytest.mark.parametrize(
    ("value", "allow_none", "exc_type"),
    [
        (0, True, ValueError),
        (11, True, ValueError),
        (5.5, True, TypeError),
        (True, True, TypeError),
        (np.timedelta64(5, "D"), True, TypeError),
        (float("nan"), True, TypeError),
        (None, False, TypeError),
    ],
)
def test_check_within_rejects_invalid(value, allow_none, exc_type):
    with pytest.raises(exc_type, match="min_encoder_length"):
        _check_within(
            value,
            10,
            "min_encoder_length",
            "max_encoder_length",
            allow_none=allow_none,
        )


@pytest.mark.parametrize(
    "value",
    [
        (0.7, 0.15, 0.15),
        (0.8, 0.2),
        (1.0, 0.0),
        [0.6, 0.2, 0.2],
        (0.5, 0.2),
        (np.float64(0.8), np.float64(0.2)),
        (np.longdouble(0.8), np.longdouble(0.2)),
    ],
)
def test_check_fractions_accepts_valid(value):
    _check_fractions(value, "train_val_test_split")


@pytest.mark.parametrize(
    ("value", "exc_type"),
    [
        ((0.0, 0.5, 0.5), ValueError),
        ((0.0, 0.0, 0.0), ValueError),
        ((float("nan"), 0.1, 0.1), ValueError),
        ((float("inf"), 0.0), ValueError),
        ((10**400, 0.0), ValueError),
        ((Fraction(10**400, 1), 0.0), ValueError),
        ((-0.1, 0.6, 0.5), ValueError),
        ((0.5, 0.4, 0.2), ValueError),
        ((), ValueError),
        ((0.7,), ValueError),
        ((0.25, 0.25, 0.25, 0.25), ValueError),
        ((True, 0.0), TypeError),
        ((0.8, "0.2"), TypeError),
        ("abc", TypeError),
        (None, TypeError),
        (0.8, TypeError),
    ],
)
def test_check_fractions_rejects_invalid(value, exc_type):
    with pytest.raises(exc_type, match="train_val_test_split"):
        _check_fractions(value, "train_val_test_split")


def test_check_fractions_sum_error_includes_total():
    with pytest.raises(ValueError, match="summing to 1.1"):
        _check_fractions((0.5, 0.4, 0.2), "train_val_test_split")
