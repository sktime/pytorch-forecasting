"""Metadata validation helpers for v2 forecaster integration tests."""

import torch

from pytorch_forecasting.data import (
    EncDecDataModuleMetadata,
    TimeSeries,
    TslibDataModuleMetadata,
)
from pytorch_forecasting.data.data_module import (
    EncoderDecoderTimeSeriesDataModule,
    TslibDataModule,
)
from pytorch_forecasting.models.base._base_forecaster import BaseForecaster


def _check_enc_dec_metadata(
    metadata: EncDecDataModuleMetadata,
    x_batch: dict[str, torch.Tensor],
    y_batch: torch.Tensor | list[torch.Tensor],
) -> None:
    """Validate ``EncDecDataModuleMetadata`` against a dataloader batch."""
    assert x_batch["encoder_cat"].shape[1] == metadata.max_encoder_length, (
        f"encoder_cat time dim {x_batch['encoder_cat'].shape[1]} != "
        f"max_encoder_length {metadata.max_encoder_length}"
    )
    assert x_batch["encoder_cat"].shape[-1] == metadata.encoder_cat, (
        f"encoder_cat feature dim {x_batch['encoder_cat'].shape[-1]} != "
        f"metadata.encoder_cat {metadata.encoder_cat}"
    )

    assert x_batch["encoder_cont"].shape[1] == metadata.max_encoder_length, (
        f"encoder_cont time dim {x_batch['encoder_cont'].shape[1]} != "
        f"max_encoder_length {metadata.max_encoder_length}"
    )
    assert x_batch["encoder_cont"].shape[-1] == metadata.encoder_cont, (
        f"encoder_cont feature dim {x_batch['encoder_cont'].shape[-1]} != "
        f"metadata.encoder_cont {metadata.encoder_cont}"
    )

    assert x_batch["decoder_cat"].shape[1] == metadata.max_prediction_length, (
        f"decoder_cat time dim {x_batch['decoder_cat'].shape[1]} != "
        f"max_prediction_length {metadata.max_prediction_length}"
    )
    assert x_batch["decoder_cat"].shape[-1] == metadata.decoder_cat, (
        f"decoder_cat feature dim {x_batch['decoder_cat'].shape[-1]} != "
        f"metadata.decoder_cat {metadata.decoder_cat}"
    )

    assert x_batch["decoder_cont"].shape[1] == metadata.max_prediction_length, (
        f"decoder_cont time dim {x_batch['decoder_cont'].shape[1]} != "
        f"max_prediction_length {metadata.max_prediction_length}"
    )
    assert x_batch["decoder_cont"].shape[-1] == metadata.decoder_cont, (
        f"decoder_cont feature dim {x_batch['decoder_cont'].shape[-1]} != "
        f"metadata.decoder_cont {metadata.decoder_cont}"
    )

    if isinstance(y_batch, list):
        assert len(y_batch) == metadata.target, (
            f"target count {len(y_batch)} != metadata.target {metadata.target}"
        )
        for idx, y_target in enumerate(y_batch):
            assert y_target.shape[1] == metadata.max_prediction_length, (
                f"y_batch[{idx}] time dim {y_target.shape[1]} != "
                f"max_prediction_length {metadata.max_prediction_length}"
            )
    else:
        assert metadata.target == 1, (
            f"Expected metadata.target == 1 for tensor y_batch, got {metadata.target}"
        )
        assert y_batch.shape[1] == metadata.max_prediction_length, (
            f"y_batch time dim {y_batch.shape[1]} != "
            f"max_prediction_length {metadata.max_prediction_length}"
        )

    if "static_categorical_features" in x_batch:
        assert (
            x_batch["static_categorical_features"].shape[-1]
            == metadata.static_categorical_features
        ), (
            f"static_categorical_features dim "
            f"{x_batch['static_categorical_features'].shape[-1]} != "
            f"metadata.static_categorical_features "
            f"{metadata.static_categorical_features}"
        )
    else:
        assert metadata.static_categorical_features == 0

    if "static_continuous_features" in x_batch:
        assert (
            x_batch["static_continuous_features"].shape[-1]
            == metadata.static_continuous_features
        ), (
            f"static_continuous_features dim "
            f"{x_batch['static_continuous_features'].shape[-1]} != "
            f"metadata.static_continuous_features "
            f"{metadata.static_continuous_features}"
        )
    else:
        assert metadata.static_continuous_features == 0


def _check_tslib_metadata(
    metadata: TslibDataModuleMetadata,
    x_batch: dict[str, torch.Tensor],
    y_batch: torch.Tensor | list[torch.Tensor],
) -> None:
    """Validate ``TslibDataModuleMetadata`` against a dataloader batch."""
    for key, names in metadata.feature_names.items():
        assert metadata.n_features[key] == len(names), (
            f"n_features['{key}'] ({metadata.n_features[key]}) != "
            f"len(feature_names['{key}']) ({len(names)})"
        )

    for key in ("categorical", "continuous", "known", "unknown", "target"):
        assert len(metadata.feature_indices[key]) == metadata.n_features[key], (
            f"len(feature_indices['{key}']) ({len(metadata.feature_indices[key])}) "
            f"!= n_features['{key}'] ({metadata.n_features[key]})"
        )

    assert x_batch["history_cont"].shape[1] == metadata.context_length, (
        f"history_cont time dim {x_batch['history_cont'].shape[1]} != "
        f"context_length {metadata.context_length}"
    )
    assert x_batch["history_cont"].shape[-1] == metadata.n_features["continuous"], (
        f"history_cont feature dim {x_batch['history_cont'].shape[-1]} != "
        f"n_features['continuous'] {metadata.n_features['continuous']}"
    )

    assert x_batch["history_cat"].shape[1] == metadata.context_length, (
        f"history_cat time dim {x_batch['history_cat'].shape[1]} != "
        f"context_length {metadata.context_length}"
    )
    assert x_batch["history_cat"].shape[-1] == metadata.n_features["categorical"], (
        f"history_cat feature dim {x_batch['history_cat'].shape[-1]} != "
        f"n_features['categorical'] {metadata.n_features['categorical']}"
    )

    known_features = set(metadata.feature_names["known"])
    expected_future_cont = sum(
        1 for col in metadata.feature_names["continuous"] if col in known_features
    )
    expected_future_cat = sum(
        1 for col in metadata.feature_names["categorical"] if col in known_features
    )

    assert x_batch["future_cont"].shape[1] == metadata.prediction_length, (
        f"future_cont time dim {x_batch['future_cont'].shape[1]} != "
        f"prediction_length {metadata.prediction_length}"
    )
    assert x_batch["future_cont"].shape[-1] == expected_future_cont, (
        f"future_cont feature dim {x_batch['future_cont'].shape[-1]} != "
        f"expected known continuous count {expected_future_cont}"
    )

    assert x_batch["future_cat"].shape[1] == metadata.prediction_length, (
        f"future_cat time dim {x_batch['future_cat'].shape[1]} != "
        f"prediction_length {metadata.prediction_length}"
    )
    assert x_batch["future_cat"].shape[-1] == expected_future_cat, (
        f"future_cat feature dim {x_batch['future_cat'].shape[-1]} != "
        f"expected known categorical count {expected_future_cat}"
    )

    if isinstance(y_batch, list):
        assert len(y_batch) == metadata.n_features["target"], (
            f"target count {len(y_batch)} != "
            f"n_features['target'] {metadata.n_features['target']}"
        )
        for idx, y_target in enumerate(y_batch):
            assert y_target.shape[1] == metadata.prediction_length, (
                f"y_batch[{idx}] time dim {y_target.shape[1]} != "
                f"prediction_length {metadata.prediction_length}"
            )
    else:
        assert metadata.n_features["target"] == 1, (
            f"Expected n_features['target'] == 1 for tensor y_batch, "
            f"got {metadata.n_features['target']}"
        )
        assert y_batch.shape[1] == metadata.prediction_length, (
            f"y_batch time dim {y_batch.shape[1]} != "
            f"prediction_length {metadata.prediction_length}"
        )

    if "static_categorical_features" in x_batch:
        assert (
            x_batch["static_categorical_features"].shape[-1]
            == metadata.n_features["static_categorical"]
        ), (
            f"static_categorical_features dim "
            f"{x_batch['static_categorical_features'].shape[-1]} != "
            f"n_features['static_categorical'] "
            f"{metadata.n_features['static_categorical']}"
        )
    else:
        assert metadata.n_features["static_categorical"] == 0

    if "static_continuous_features" in x_batch:
        assert (
            x_batch["static_continuous_features"].shape[-1]
            == metadata.n_features["static_continuous"]
        ), (
            f"static_continuous_features dim "
            f"{x_batch['static_continuous_features'].shape[-1]} != "
            f"n_features['static_continuous'] "
            f"{metadata.n_features['static_continuous']}"
        )
    else:
        assert metadata.n_features["static_continuous"] == 0


def _check_metadata(pkg: BaseForecaster, test_data: dict[str, TimeSeries]) -> None:
    """Validate datamodule metadata against a batch and model initialisation."""
    dm = pkg._build_datamodule(test_data["train"])
    metadata = dm.metadata

    dm.setup("fit")
    x_batch, y_batch = next(iter(dm.train_dataloader()))

    if isinstance(dm, EncoderDecoderTimeSeriesDataModule):
        assert isinstance(metadata, EncDecDataModuleMetadata), (
            f"Expected EncDecDataModuleMetadata for {type(dm).__name__}, "
            f"got {type(metadata).__name__}"
        )
        _check_enc_dec_metadata(metadata, x_batch, y_batch)
    elif isinstance(dm, TslibDataModule):
        assert isinstance(metadata, TslibDataModuleMetadata), (
            f"Expected TslibDataModuleMetadata for {type(dm).__name__}, "
            f"got {type(metadata).__name__}"
        )
        _check_tslib_metadata(metadata, x_batch, y_batch)
    else:
        raise AssertionError(
            f"Unsupported datamodule type for metadata validation: {type(dm).__name__}"
        )

    pkg._build_model(metadata)
    assert pkg.model is not None, "Model failed to initialize from metadata"
    if hasattr(pkg.model, "metadata"):
        assert pkg.model.metadata == metadata, (
            "Model metadata does not match datamodule metadata"
        )
