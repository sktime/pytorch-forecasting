"""Spacetimeformer package container."""

from pytorch_forecasting.models.base._base_object import _BasePtForecaster


class Spacetimeformer_pkg(_BasePtForecaster):
    """Package container for Spacetimeformer v2 model."""

    _tags = {
        "info:name": "Spacetimeformer",
        "info:compute": 3,
        "info:pred_type": ["point"],
        "info:y_type": ["numeric"],
        "authors": ["Ayushagrawal-cse"],
        "capability:exogenous": True,
        "capability:multivariate": True,
        "capability:pred_int": False,
        "capability:flexible_history_length": False,
        "capability:cold_start": False,
    }

    @classmethod
    def get_cls(cls):
        """Get forecaster class."""
        from pytorch_forecasting.models.spacetimeformer._stf_dsipts import (
            SpacetimeformerForecaster,
        )

        return SpacetimeformerForecaster
