"""Regression tests for prediction metadata in estimator fixtures."""

from types import SimpleNamespace

from pytorch_forecasting.models.base._base_forecaster import BaseForecaster
from pytorch_forecasting.tests.test_all_estimators import (
    EstimatorFixtureGenerator,
)


class _TaggedV2Forecaster(BaseForecaster):
    """Minimal V2 forecaster advertising distributional predictions."""

    _tags = {
        "info:pred_type": ["distr"],
        "info:y_type": ["numeric"],
    }

    @classmethod
    def get_cls(cls):
        """Return a placeholder model class."""
        return object

    @classmethod
    def get_test_train_params(cls):
        """Return explicit V2 training configurations."""
        return [{}, {"example_param": 1}]


class _LegacyPackage:
    """Minimal legacy package supporting loss-specific test generation."""

    @classmethod
    def get_cls(cls):
        """Return a placeholder model class."""
        return object

    @classmethod
    def get_base_test_params(cls):
        """Return legacy base configurations."""
        return [{}]


def _unexpected(*args, **kwargs):
    raise AssertionError("Unexpected fixture generation path.")


def test_v2_prediction_metadata_preserves_explicit_configs():
    """Prediction metadata must not trigger legacy loss expansion for V2."""
    generator = SimpleNamespace(
        _get_compatible_losses_for_model=_unexpected,
        _generate_final_param_list=_unexpected,
        is_excluded=lambda *args: False,
    )

    for key in ("object_pkg", "object_forecaster"):
        params, names = EstimatorFixtureGenerator._generate_trainer_kwargs(
            generator,
            "test_integration",
            **{key: _TaggedV2Forecaster},
        )

        assert params == [{}, {"example_param": 1}]
        assert names == ["0", "1"]


def test_legacy_packages_preserve_loss_expansion():
    """Legacy packages must continue using loss-specific configurations."""
    compatible_losses = ["MAE"]

    def expand(losses, base_params):
        assert losses == compatible_losses
        assert base_params == [{}]
        return [{"loss": "MAE"}], ["0-MAE"]

    generator = SimpleNamespace(
        _get_compatible_losses_for_model=lambda meta: compatible_losses,
        _generate_final_param_list=expand,
        is_excluded=lambda *args: False,
    )

    for key in ("object_pkg", "object_forecaster"):
        params, names = EstimatorFixtureGenerator._generate_trainer_kwargs(
            generator,
            "test_integration",
            **{key: _LegacyPackage},
        )

        assert params == [{"loss": "MAE"}]
        assert names == ["0-MAE"]
