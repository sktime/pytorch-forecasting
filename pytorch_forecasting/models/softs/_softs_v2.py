"""
SOFTS Model Implementation for PyTorch Forecasting v2.
-------------------------------------------------------
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer

from pytorch_forecasting.layers._encoders._softs_encoder import SOFTSEncoderLayer
from pytorch_forecasting.layers._normalization import RevIN
from pytorch_forecasting.models.base._base_model_v2 import BaseModel


class SOFTS(BaseModel):
    """
    SOFTS: Efficient Multivariate Time Series Forecasting with Series-Core Fusion.

    GitHub Link: https://github.com/Secilia-Cxy/SOFTS/

    Research Paper: https://arxiv.org/abs/2404.14197

    Parameters
    ----------
    hidden_size: int
        Embedding size of individual time series channel, default = 512
    d_core: int
        Hidden dimension of the central core node, default = 512
    d_ff: int
        Dimension of the feed-forward network, default = 2048
    n_layers: int
        Number of encoder layers, default = 2
    dropout: float
        Dropout rate, default = 0.1
    use_revin: bool
        Whether to use RevIN, default = True
    optimizer: Optimizer | str
        Optimizer to use for training, default = "adam"
    optimizer_params: dict | None
        Parameters for the optimizer, default = None
    lr_scheduler: str | None
        Learning rate scheduler to use, default = None
    lr_scheduler_params: dict | None
        Parameters for the learning rate scheduler, default = None
    """

    @classmethod
    def _forecaster(cls):
        from pytorch_forecasting.models.softs._softs_forecaster_v2 import (
            SOFTSForecaster,
        )

        return SOFTSForecaster

    def __init__(
        self,
        loss: nn.Module,
        hidden_size: int = 512,
        d_core: int = 512,
        d_ff: int = 2048,
        n_layers: int = 2,
        dropout: float = 0.1,
        use_revin: bool = True,
        logging_metrics: list[nn.Module] | None = None,
        optimizer: Optimizer | str | None = "adam",
        optimizer_params: dict | None = None,
        lr_scheduler: str | None = None,
        lr_scheduler_params: dict | None = None,
        metadata: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            loss=loss,
            logging_metrics=logging_metrics,
            optimizer=optimizer,
            optimizer_params=optimizer_params,
            lr_scheduler=lr_scheduler,
            lr_scheduler_params=lr_scheduler_params,
        )
        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])

        self.metadata = metadata or {}
        self.context_length = self.metadata.get("max_encoder_length", 0)
        self.prediction_length = self.metadata.get("max_prediction_length", 0)

        self.cont_dim = self.metadata.get("encoder_cont", 0)
        self.target_dim = self.metadata.get("target", 1)

        self.use_revin = use_revin
        self.n_quantiles = self._resolve_n_quantiles(loss)

        self._init_network(hidden_size, d_core, d_ff, n_layers, dropout)

    @classmethod
    def _resolve_n_quantiles(cls, loss: nn.Module) -> int:
        """Infer the number of quantiles for single or composite losses."""
        metrics = getattr(loss, "metrics", None)
        if isinstance(metrics, (list, tuple, nn.ModuleList)):
            counts = [cls._resolve_n_quantiles(m) for m in metrics]
            unique = set(counts)
            if len(unique) != 1:
                raise ValueError(
                    "All losses in a composite loss must produce the same "
                    f"number of quantiles, got {counts}."
                )
            return counts[0]
        quantiles = getattr(loss, "quantiles", None)
        if quantiles is not None:
            return len(quantiles)
        return 1

    def _init_network(self, d_model, d_core, d_ff, n_layers, dropout):
        # Normalization
        if self.use_revin:
            self.revin = RevIN(num_features=self.cont_dim + self.target_dim)

        # Embedding Layer
        self.embedding = nn.Linear(1, d_model)

        # Encoder Blocks
        self.encoder = nn.ModuleList(
            [
                SOFTSEncoderLayer(
                    d_model=d_model, d_core=d_core, d_ff=d_ff, dropout=dropout
                )
                for _ in range(n_layers)
            ]
        )

        # Final Projection
        self.projection = nn.Linear(
            self.context_length * d_model, self.prediction_length * self.n_quantiles
        )

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Form Input: [Batch_Size, Context_Length, Features]
        available_features = []
        target_indices = []
        current_idx = 0

        if "encoder_cont" in x and x["encoder_cont"].size(-1) > 0:
            available_features.append(x["encoder_cont"])
            current_idx += x["encoder_cont"].size(-1)

        if "target_past" in x and x["target_past"].size(-1) > 0:
            target_data = x["target_past"]
            if target_data.ndim == 2:
                target_data = target_data.unsqueeze(-1)
            n_targets = target_data.size(-1)
            target_indices = list(range(current_idx, current_idx + n_targets))
            available_features.append(target_data)

        input_data = torch.cat(available_features, dim=-1)

        # RevIN
        if self.use_revin:
            input_data = self.revin(input_data, mode="norm")

        # Independent projection for channels: [B, C, L, d_model]
        x_enc = input_data.permute(0, 2, 1).unsqueeze(-1)
        x_enc = self.embedding(x_enc)

        # Process through SOFTS STAD Encoder
        for layer in self.encoder:
            x_enc = layer(x_enc)

        # Output projection
        B, C, L, D = x_enc.shape
        x_enc = x_enc.reshape(B, C, -1)
        out = self.projection(x_enc)

        # Reshape for predictions
        out = out.reshape(B, C, self.prediction_length, self.n_quantiles)
        out = out.permute(0, 2, 1, 3)

        if self.n_quantiles == 1:
            out = out.squeeze(-1)

        # De-normalize
        if self.use_revin:
            if out.ndim == 4:
                # temporarily reshape to 3D for RevIN [B, Pred_len * quantiles, C]
                out = out.permute(0, 1, 3, 2).reshape(B, -1, C)
                out = self.revin(out, mode="denorm")
                out = out.reshape(
                    B, self.prediction_length, self.n_quantiles, C
                ).permute(0, 1, 3, 2)
            else:
                out = self.revin(out, mode="denorm")

        # Extract only the target features from output instead of
        # passing all covariates to loss
        if target_indices:
            if out.ndim == 4:
                out = out[:, :, target_indices, :]
            else:
                out = out[:, :, target_indices]

        if "target_scale" in x and hasattr(self, "transform_output"):
            out = self.transform_output(out, x["target_scale"])

        return {"prediction": out}

    def transform_output(
        self,
        y_hat: torch.Tensor | list[torch.Tensor],
        target_scale: torch.Tensor
        | list[torch.Tensor]
        | dict[str, torch.Tensor]
        | None,
    ) -> torch.Tensor | list[torch.Tensor]:
        """
        Transform the output of the model back to the original scale.

        Supports:
        - ``None``: returns ``y_hat`` unchanged.
        - ``torch.Tensor``: univariate scalar/1D scale from
          ``EncoderDecoderTimeSeriesDataModule`` (or batched per-target tensor).
        - ``list[torch.Tensor]`` / ``tuple[torch.Tensor, ...]``: per-target scales
          emitted by ``EncoderDecoderTimeSeriesDataModule`` for multivariate targets.
        - ``dict[str, torch.Tensor]``: mapping containing ``"scale"`` and optional
          ``"center"``.
        """
        if target_scale is None:
            return y_hat

        if isinstance(target_scale, dict):
            if "scale" not in target_scale:
                raise ValueError(
                    "Cannot transform output without 'scale' in target_scale."
                )
            raw_scale = target_scale["scale"]
            scale = (
                [s.to(device=self.device) for s in raw_scale]
                if isinstance(raw_scale, (list, tuple))
                else raw_scale.to(device=self.device)
            )
            raw_center = target_scale.get("center")
            center = (
                None
                if raw_center is None
                else (
                    [c.to(device=self.device) for c in raw_center]
                    if isinstance(raw_center, (list, tuple))
                    else raw_center.to(device=self.device)
                )
            )
            return self._apply_scale(y_hat, scale, center)

        if isinstance(target_scale, torch.Tensor):
            return self._apply_scale(y_hat, target_scale.to(device=self.device))

        if isinstance(target_scale, (list, tuple)):
            scales = [s.to(device=self.device) for s in target_scale]
            if isinstance(y_hat, (list, tuple)):
                if len(scales) != len(y_hat):
                    raise ValueError(
                        f"Number of target scales ({len(scales)}) must match "
                        f"number of targets ({len(y_hat)})."
                    )
                return [
                    self._apply_scale(y, s) for y, s in zip(y_hat, scales, strict=True)
                ]
            if all(s.dim() == 0 for s in scales):
                scale = torch.stack(scales, dim=-1)
                return y_hat * self._align_param(scale, y_hat, per_target=True)
            if (
                y_hat.dim() >= 3
                and len(scales) == y_hat.shape[2]
                and all(s.dim() == 1 and s.shape[0] == 1 for s in scales)
            ):
                scale = torch.stack([s.squeeze(0) for s in scales], dim=-1)
                return y_hat * self._align_param(scale, y_hat, per_target=True)
            if (
                y_hat.dim() >= 3
                and len(scales) == y_hat.shape[2]
                and all(s.dim() == 1 and s.shape[0] == y_hat.shape[0] for s in scales)
            ):
                stacked = torch.stack(scales, dim=-1)
                return y_hat * self._align_param(stacked, y_hat, per_target=True)
            if len(scales) == y_hat.shape[0]:
                stacked = torch.stack(
                    [s if s.dim() > 0 else s.unsqueeze(0) for s in scales], dim=-1
                )
                if stacked.dim() == 2 and y_hat.dim() >= 3:
                    return y_hat * self._align_param(stacked, y_hat, per_target=True)
                return y_hat * stacked
            scale = torch.stack(scales, dim=-1)
            return y_hat * self._align_param(scale, y_hat, per_target=True)

        raise TypeError(
            f"Unsupported target_scale type: {type(target_scale).__name__}."
        )

    def _apply_scale(
        self,
        y_hat: torch.Tensor | list[torch.Tensor],
        scale: torch.Tensor | list[torch.Tensor],
        center: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> torch.Tensor | list[torch.Tensor]:
        if isinstance(y_hat, (list, tuple)):
            if isinstance(scale, (list, tuple)):
                if len(scale) != len(y_hat):
                    raise ValueError(
                        f"Number of target scales ({len(scale)}) must match "
                        f"number of targets ({len(y_hat)})."
                    )
                centers = (
                    center
                    if isinstance(center, (list, tuple))
                    else [center] * len(y_hat)
                )
                return [
                    self._apply_scale(
                        y,
                        s.to(device=self.device) if isinstance(s, torch.Tensor) else s,
                        c.to(device=self.device) if isinstance(c, torch.Tensor) else c,
                    )
                    for y, s, c in zip(y_hat, scale, centers, strict=True)
                ]
            scale_t = (
                scale.to(device=self.device)
                if isinstance(scale, torch.Tensor)
                else scale
            )
            center_t = (
                center.to(device=self.device)
                if isinstance(center, torch.Tensor)
                else center
            )
            return [self._apply_scale(y, scale_t, center_t) for y in y_hat]
        if isinstance(scale, (list, tuple)):
            scale = torch.stack([s.to(device=self.device) for s in scale], dim=-1)
        else:
            scale = scale.to(device=self.device)
        scale_aligned = self._align_param(scale, y_hat, per_target=False)
        out = y_hat * scale_aligned
        if center is not None:
            if isinstance(center, (list, tuple)):
                center = torch.stack([c.to(device=self.device) for c in center], dim=-1)
            else:
                center = center.to(device=self.device)
            center_aligned = self._align_param(center, y_hat, per_target=False)
            out = out + center_aligned
        return out

    @staticmethod
    def _align_param(
        param: torch.Tensor, target: torch.Tensor, *, per_target: bool = False
    ) -> torch.Tensor:
        """Align a scale/center tensor to ``target`` shape by semantic axis."""
        if param.dim() == 0:
            return param
        if param.dim() == 2 and target.dim() >= 3:
            if param.shape == (target.shape[0], target.shape[2]):
                p = param
                while p.dim() < target.dim() - 1:
                    p = p.unsqueeze(-1)
                return p.unsqueeze(1)
        if param.dim() == 1 and target.dim() >= 2:
            if (
                per_target
                and target.dim() in (3, 4)
                and param.shape[0] == target.shape[2]
            ):
                return param.view(1, 1, -1, *([1] * (target.dim() - 3)))
            if not per_target and param.shape[0] == target.shape[0]:
                return param.view(-1, *([1] * (target.dim() - 1)))
            if target.dim() in (3, 4) and param.shape[0] == target.shape[2]:
                return param.view(1, 1, -1, *([1] * (target.dim() - 3)))
        while param.dim() < target.dim():
            param = param.unsqueeze(-1)
        return param
