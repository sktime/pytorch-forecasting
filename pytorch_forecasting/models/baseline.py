"""
Baseline model.
"""

from typing import Any

import torch

from pytorch_forecasting.models import BaseModel


class Baseline(BaseModel):
    """
    Baseline model that uses last known target value to make prediction.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from pytorch_forecasting import MAE, Baseline, TimeSeriesDataSet
    >>>
    >>> data = pd.DataFrame(
    ...     {
    ...         "time_idx": np.tile(np.arange(10), 2),
    ...         "series": np.repeat(["a", "b"], 10),
    ...         "value": np.concatenate([np.arange(10.0), 2 * np.arange(10.0)]),
    ...     }
    ... )
    >>> dataset = TimeSeriesDataSet(
    ...     data,
    ...     time_idx="time_idx",
    ...     target="value",
    ...     group_ids=["series"],
    ...     max_encoder_length=4,
    ...     max_prediction_length=2,
    ...     time_varying_unknown_reals=["value"],
    ... )
    >>> dataloader = dataset.to_dataloader(train=False, batch_size=4)
    >>>
    >>> # generating predictions: the last known target value, repeated
    >>> predictions = Baseline().predict(dataloader)
    >>> predictions[:2]
    tensor([[3., 3.],
            [4., 4.]])
    >>>
    >>> # calculate baseline performance in terms of mean absolute error (MAE)
    >>> metric = MAE()
    >>> model = Baseline()
    >>> for x, y in dataloader:
    ...     metric.update(model(x)["prediction"], y)
    >>> metric.compute()
    tensor(2.2500)
    """

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Network forward pass.

        Parameters
        ----------
        x : Dict[str, torch.Tensor]
            network input

        Returns
        -------
        Dict[str, torch.Tensor]
            network outputs
        """
        if isinstance(x["encoder_target"], tuple | list):  # multiple targets
            prediction = [
                self.forward_one_target(
                    encoder_lengths=x["encoder_lengths"],
                    decoder_lengths=x["decoder_lengths"],
                    encoder_target=encoder_target,
                )
                for encoder_target in x["encoder_target"]
            ]
        else:  # one target
            prediction = self.forward_one_target(
                encoder_lengths=x["encoder_lengths"],
                decoder_lengths=x["decoder_lengths"],
                encoder_target=x["encoder_target"],
            )
        return self.to_network_output(prediction=prediction)

    def forward_one_target(
        self,
        encoder_lengths: torch.Tensor,
        decoder_lengths: torch.Tensor,
        encoder_target: torch.Tensor,
    ):
        max_prediction_length = decoder_lengths.max()
        assert (
            encoder_lengths.min() > 0
        ), "Encoder lengths of at least 1 required to obtain last value"
        last_values = encoder_target[
            torch.arange(encoder_target.size(0)), encoder_lengths - 1
        ]
        prediction = last_values[:, None].expand(-1, max_prediction_length)
        return prediction

    def to_prediction(self, out: dict[str, Any], use_metric: bool = True, **kwargs):
        return out.prediction

    def to_quantiles(self, out: dict[str, Any], use_metric: bool = True, **kwargs):
        return out.prediction[..., None]
