"""Naive baseline model for PyTorch Forecasting v2."""

from pytorch_forecasting.models.naive._naive_forecaster_v2 import NaiveForecaster
from pytorch_forecasting.models.naive._naive_v2 import Naive

__all__ = ["Naive", "NaiveForecaster"]
