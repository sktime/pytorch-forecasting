"""Spacetimeformer v2 BaseModel with flattened (L * N) spatiotemporal tokens."""

import torch
import torch.nn as nn

from pytorch_forecasting.models.base._base_model_v2 import BaseModel


class Spacetimeformer(BaseModel):
    """Spacetimeformer v2 model using EncoderDecoderTimeSeriesDataModule metadata."""

    @classmethod
    def _forecaster(cls):
        from ._spacetimeformer_forecaster_v2 import SpacetimeformerForecaster

        return SpacetimeformerForecaster

    def __init__(
        self,
        metadata: dict,
        loss: nn.Module,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 1,
        dropout_rate: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(loss=loss, **kwargs)
        self.save_hyperparameters(ignore=["loss", "logging_metrics", "metadata"])

        self.past_steps = metadata["max_encoder_length"]
        self.future_steps = metadata["max_prediction_length"]
        self.past_channels = metadata["encoder_cont"]
        self.future_channels = metadata["decoder_cont"]
        self.output_channels = metadata["target"]
        if self.output_channels > 1:
            raise ValueError(
                "Spacetimeformer v2 currently supports single-target forecasting only "
                f"(got target={self.output_channels})."
            )

        # Spatiotemporal embeddings: value + time covariates + variable ID
        self.val_emb = nn.Linear(1, d_model)
        self.past_time_emb = (
            nn.Linear(self.past_channels, d_model) if self.past_channels > 0 else None
        )
        self.fut_time_emb = (
            nn.Linear(self.future_channels, d_model)
            if self.future_channels > 0
            else None
        )
        self.var_emb = nn.Embedding(self.output_channels, d_model)
        self.pos_emb = nn.Embedding(self.past_steps + self.future_steps, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dropout=dropout_rate, batch_first=True
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dropout=dropout_rate, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_layers)
        self.out_proj = nn.Linear(d_model, 1)

    def _build_tokens(
        self,
        y: torch.Tensor,
        x_cont: torch.Tensor | None,
        time_emb_layer: nn.Module | None,
        time_offset: int,
    ) -> torch.Tensor:
        # y: [B, L, N] -> flatten to [B, L * N, d_model]
        B, L, N = y.shape
        device = y.device
        tokens = self.val_emb(y.unsqueeze(-1))  # [B, L, N, d_model]

        if time_emb_layer is not None and x_cont is not None and x_cont.numel() > 0:
            t_emb = time_emb_layer(x_cont).unsqueeze(2)  # [B, L, 1, d_model]
            tokens = tokens + t_emb

        var_ids = torch.arange(N, device=device).view(1, 1, N)
        pos_ids = torch.arange(time_offset, time_offset + L, device=device).view(
            1, L, 1
        )
        tokens = tokens + self.var_emb(var_ids) + self.pos_emb(pos_ids)
        return tokens.reshape(B, L * N, -1)

    def forward(self, X: dict) -> dict:
        batch = X[0] if isinstance(X, tuple) else X
        y_past = batch["target_past"]  # [B, past_steps, N]
        B, _, N = y_past.shape

        enc_tokens = self._build_tokens(
            y_past, batch.get("encoder_cont"), self.past_time_emb, time_offset=0
        )
        y_fut_placeholder = torch.zeros(
            B, self.future_steps, N, device=y_past.device, dtype=y_past.dtype
        )
        dec_tokens = self._build_tokens(
            y_fut_placeholder,
            batch.get("decoder_cont"),
            self.fut_time_emb,
            time_offset=self.past_steps,
        )

        memory = self.encoder(enc_tokens)
        decoded = self.decoder(dec_tokens, memory)
        prediction = self.out_proj(decoded).view(B, self.future_steps, N)
        return {"prediction": prediction}
