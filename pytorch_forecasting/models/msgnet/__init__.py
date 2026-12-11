"""MSGNet model for time series forecasting."""

from pytorch_forecasting.models.msgnet._msgnet_forecaster_v2 import MSGNetForecaster
from pytorch_forecasting.models.msgnet._msgnet_v2 import MSGNet

__all__ = ["MSGNet", "MSGNetForecaster"]
