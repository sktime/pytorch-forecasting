"""
MultiPatchFormer model for time series forecasting.
"""

from pytorch_forecasting.models.multipatchformer._multipatchformer_forecaster_v2 import (  # noqa: E501
    MultiPatchFormerForecaster,
)
from pytorch_forecasting.models.multipatchformer._multipatchformer_v2 import (
    MultiPatchFormer,
)

__all__ = ["MultiPatchFormer", "MultiPatchFormerForecaster"]
