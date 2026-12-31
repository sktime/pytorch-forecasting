from typing import Any, Optional
from warnings import warn

from lightning import Trainer
from lightning.pytorch import LightningModule
from lightning.pytorch.callbacks import BasePredictionWriter
import torch

from pytorch_forecasting.utils import detach, move_to_device
from pytorch_forecasting.utils._validation import (
    _check_choice,
    _check_choices,
    _check_type,
)

_VALID_MODES = ("prediction", "quantiles", "raw")
_VALID_RETURN_INFO = ("x", "y", "index", "decoder_lengths")


def _check_predict_args(mode: str, return_info: Any) -> list[str]:
    """Validate the ``mode`` and ``return_info`` arguments of ``predict``.

    Parameters
    ----------
    mode : str
        The prediction mode, one of ``"prediction"``, ``"quantiles"``, ``"raw"``.
    return_info : list of str, tuple of str, str or None
        The extra outputs to return. A single string is treated as a list with
        one entry.

    Returns
    -------
    list of str
        ``return_info`` as a new list, empty if it was ``None``.

    Raises
    ------
    ValueError
        If ``mode`` or an entry of ``return_info`` is not a valid option.
    TypeError
        If ``return_info`` is not a list, tuple, string or ``None``.
    """
    _check_choice(mode, _VALID_MODES, "mode")

    if isinstance(return_info, str):
        return_info = [return_info]
    _check_type(
        return_info,
        (list, tuple),
        "return_info",
        allow_none=True,
        hint="Pass a list of keys, e.g. `return_info=['index']`.",
    )
    return_info = list(return_info or [])
    _check_choices(return_info, _VALID_RETURN_INFO, "return_info")
    return list(dict.fromkeys(return_info))


class PredictCallback(BasePredictionWriter):
    """
    Callback to capture predictions and related information internally.

    This callback is used by ``BaseModel.predict()`` to process raw model outputs
    into the desired format (``prediction``, ``quantiles``, or ``raw``) and collect
    any additional requested info (``x``, ``y``, ``index``, etc.). The results are
    collated and stored in memory, accessible via the ``.result`` property.

    Parameters
    ----------
    mode : str
        The prediction mode ("prediction", "quantiles", or "raw").
    return_info : list[str], optional
        Additional information to return. Valid entries are ``"x"``, ``"y"``,
        ``"index"`` and ``"decoder_lengths"``. A single string is treated as a
        list with one entry.
    **kwargs :
        Additional keyword arguments for `to_prediction` or `to_quantiles`.

    Raises
    ------
    ValueError
        If ``mode`` or an entry of ``return_info`` is not one of the valid
        options. The check runs on construction, before any prediction.
    TypeError
        If ``return_info`` is not a list, tuple, string or ``None``.
    """

    def __init__(
        self,
        mode: str = "prediction",
        return_info: list[str] | str | None = None,
        mode_kwargs: dict[str, Any] = None,
    ):
        return_info = _check_predict_args(mode, return_info)
        super().__init__(write_interval="epoch")
        self.mode = mode
        self.return_info = return_info
        self.mode_kwargs = mode_kwargs or {}
        self._reset_data()

    def _reset_data(self, result: bool = True):
        """Clear collected data for a new prediction run."""
        self.predictions = []
        self.info = {key: [] for key in self.return_info}
        if result:
            self._result = None

    def on_predict_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        """Process and store predictions for a single batch."""
        x, y = batch

        if self.mode == "raw":
            processed_output = outputs
        elif self.mode == "prediction":
            processed_output = pl_module.to_prediction(outputs, **self.mode_kwargs)
        elif self.mode == "quantiles":
            processed_output = pl_module.to_quantiles(outputs, **self.mode_kwargs)
        else:
            raise ValueError(f"Invalid prediction mode: {self.mode}")

        self.predictions.append(move_to_device(detach(processed_output), "cpu"))

        # Only pay the detach+copy cost for keys that are derived from x
        needs_x = any(k in ("x", "index", "decoder_lengths") for k in self.return_info)
        x_cpu = move_to_device(detach(x), "cpu") if needs_x else None

        for key in self.return_info:
            if key == "x":
                self.info[key].append(x_cpu)
            elif key == "y":
                y_val = y[0] if isinstance(y, tuple) else y
                self.info[key].append(move_to_device(detach(y_val), "cpu"))
            elif key == "index":
                self.info[key].append(self._extract_index(x_cpu))
            elif key == "decoder_lengths":
                lengths = x_cpu.get("decoder_lengths")
                if lengths is None:
                    lengths = x_cpu["future_length"]
                self.info[key].append(lengths)
            else:
                warn(f"Unknown return_info key: {key}")

    @staticmethod
    def _extract_index(x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Build the per-sample index of the predictions in a batch.

        Parameters
        ----------
        x : dict[str, torch.Tensor]
            Model inputs of the batch, already detached and on cpu.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(batch_size, 2)``  whose columns are the group identifier
             of the series and the first position predicted by the window.
        """
        groups = x["groups"]
        if groups.ndim == 1:
            groups = groups.unsqueeze(-1)

        start_idx = x["prediction_start_idx"]
        if start_idx.ndim == 1:
            start_idx = start_idx.unsqueeze(-1)

        return torch.cat([groups.long(), start_idx[:, :1].long()], dim=-1)

    def on_predict_epoch_end(self, trainer: Trainer, pl_module: LightningModule):
        """Collate all batch results into final tensors."""
        if self.mode == "raw" and isinstance(self.predictions[0], dict):
            keys = self.predictions[0].keys()
            collated_preds = {
                key: torch.cat([p[key] for p in self.predictions]) for key in keys
            }
        else:
            collated_preds = {"prediction": torch.cat(self.predictions)}

        final_result = collated_preds

        for key, data_list in self.info.items():
            if isinstance(data_list[0], dict):
                collated_info = {
                    k: torch.cat([d[k] for d in data_list]) for k in data_list[0].keys()
                }
            else:
                collated_info = torch.cat(data_list)
            final_result[key] = collated_info

        self._result = final_result
        self._reset_data(result=False)

    @property
    def result(self) -> dict[str, torch.Tensor]:
        if self._result is None:
            raise RuntimeError("Prediction results are not yet available.")
        return self._result
