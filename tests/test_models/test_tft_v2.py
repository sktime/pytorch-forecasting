from pathlib import Path
import pickle
from types import SimpleNamespace

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import Callback
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from pytorch_forecasting.data.data_module import EncoderDecoderTimeSeriesDataModule
from pytorch_forecasting.data.timeseries import TimeSeries
from pytorch_forecasting.models.base._base_forecaster import _ArtifactModelCheckpoint
from pytorch_forecasting.models.temporal_fusion_transformer import TFTForecaster
from pytorch_forecasting.models.temporal_fusion_transformer._tft_v2 import TFT

BATCH_SIZE_TEST = 2
MAX_ENCODER_LENGTH_TEST = 10
MAX_PREDICTION_LENGTH_TEST = 5
HIDDEN_SIZE_TEST = 8
OUTPUT_SIZE_TEST = 1
ATTENTION_HEAD_SIZE_TEST = 2
NUM_LAYERS_TEST = 1
DROPOUT_TEST = 0.1


class _RaiseOnTrainStart(Callback):
    def __init__(self, exception=RuntimeError):
        self.exception = exception

    def on_train_start(self, trainer, pl_module):
        raise self.exception("intentional failure from on_train_start")


def get_default_test_metadata(
    enc_cont=2,
    enc_cat=1,
    dec_cont=1,
    dec_cat=1,
    static_cat=1,
    static_cont=1,
    output_size=OUTPUT_SIZE_TEST,
):
    """Return a dict representing default metadata for TFT model initialization."""
    return {
        "max_encoder_length": MAX_ENCODER_LENGTH_TEST,
        "max_prediction_length": MAX_PREDICTION_LENGTH_TEST,
        "encoder_cont": enc_cont,
        "encoder_cat": enc_cat,
        "decoder_cont": dec_cont,
        "decoder_cat": dec_cat,
        "static_categorical_features": static_cat,
        "static_continuous_features": static_cont,
        "target": output_size,
    }


def create_tft_input_batch_for_test(metadata, batch_size=BATCH_SIZE_TEST, device="cpu"):
    """Create a synthetic input batch dictionary for testing TFT forward passes."""

    def _get_dim_val(key):
        return metadata.get(key, 0)

    x = {
        "encoder_cont": torch.randn(
            batch_size,
            metadata["max_encoder_length"],
            _get_dim_val("encoder_cont"),
            device=device,
        ),
        "encoder_cat": torch.randn(
            batch_size,
            metadata["max_encoder_length"],
            _get_dim_val("encoder_cat"),
            device=device,
        ),
        "decoder_cont": torch.randn(
            batch_size,
            metadata["max_prediction_length"],
            _get_dim_val("decoder_cont"),
            device=device,
        ),
        "decoder_cat": torch.randn(
            batch_size,
            metadata["max_prediction_length"],
            _get_dim_val("decoder_cat"),
            device=device,
        ),
        "static_categorical_features": torch.randn(
            batch_size, 1, _get_dim_val("static_categorical_features"), device=device
        ),
        "static_continuous_features": torch.randn(
            batch_size, 1, _get_dim_val("static_continuous_features"), device=device
        ),
        "encoder_lengths": torch.full(
            (batch_size,),
            metadata["max_encoder_length"],
            dtype=torch.long,
            device=device,
        ),
        "decoder_lengths": torch.full(
            (batch_size,),
            metadata["max_prediction_length"],
            dtype=torch.long,
            device=device,
        ),
        "groups": torch.arange(batch_size, device=device).unsqueeze(1),
        "encoder_time_idx": torch.stack(
            [torch.arange(metadata["max_encoder_length"], device=device)] * batch_size
        ),
        "decoder_time_idx": torch.stack(
            [
                torch.arange(
                    metadata["max_encoder_length"],
                    metadata["max_encoder_length"] + metadata["max_prediction_length"],
                    device=device,
                )
            ]
            * batch_size
        ),
        "target_scale": torch.ones((batch_size, 1), device=device),
    }
    return x


dummy_loss_for_test = nn.MSELoss()


@pytest.fixture(scope="module")
def tft_model_params_fixture_func():
    """Create a default set of model parameters for TFT."""
    return {
        "loss": dummy_loss_for_test,
        "hidden_size": HIDDEN_SIZE_TEST,
        "num_layers": NUM_LAYERS_TEST,
        "attention_head_size": ATTENTION_HEAD_SIZE_TEST,
        "dropout": DROPOUT_TEST,
        "output_size": OUTPUT_SIZE_TEST,
    }


def test_basic_initialization(tft_model_params_fixture_func):
    """Test basic initialization of the TFT model with default metadata.

    Verifies:
    - Model attributes match the provided metadata (e.g., hidden_size, num_layers).
    - Proper construction of key model components (LSTM, attention, etc.).
    - Correct dimensionality of input layers based on metadata.
    - Model retains metadata and hyperparameters as expected.
    """
    metadata = get_default_test_metadata(output_size=OUTPUT_SIZE_TEST)
    model = TFT(**tft_model_params_fixture_func, metadata=metadata)
    assert model.hidden_size == HIDDEN_SIZE_TEST
    assert model.num_layers == NUM_LAYERS_TEST
    assert hasattr(model, "metadata") and model.metadata == metadata
    assert model.encoder_input_dim == metadata["encoder_cont"] + metadata["encoder_cat"]
    assert (
        model.static_input_dim
        == metadata["static_categorical_features"]
        + metadata["static_continuous_features"]
    )
    assert isinstance(model.lstm_encoder, nn.LSTM)
    assert model.lstm_encoder.input_size == max(1, model.encoder_input_dim)
    assert isinstance(model.self_attention, nn.MultiheadAttention)
    if hasattr(model, "hparams") and model.hparams:
        assert model.hparams.get("hidden_size") == HIDDEN_SIZE_TEST
    assert model.output_size == OUTPUT_SIZE_TEST


def test_initialization_no_time_varying_features(tft_model_params_fixture_func):
    """Test TFT initialization with no time-varying (encoder/decoder) features.

    Verifies:
    - Model handles zero encoder/decoder input dimensions correctly.
    - Skips creation of encoder/decoder variable selection networks.
    - Defaults to input size 1 for LSTMs when no time-varying features exist.
    """
    metadata = get_default_test_metadata(
        enc_cont=0, enc_cat=0, dec_cont=0, dec_cat=0, output_size=OUTPUT_SIZE_TEST
    )
    model = TFT(**tft_model_params_fixture_func, metadata=metadata)
    assert model.encoder_input_dim == 0
    assert model.encoder_var_selection is None
    assert model.lstm_encoder.input_size == 1
    assert model.decoder_input_dim == 0
    assert model.decoder_var_selection is None
    assert model.lstm_decoder.input_size == 1


def test_initialization_no_static_features(tft_model_params_fixture_func):
    """Test TFT initialization with no static features.

    Verifies:
    - Model static input dim is 0.
    - Static context linear layer is not created.
    """
    metadata = get_default_test_metadata(
        static_cat=0, static_cont=0, output_size=OUTPUT_SIZE_TEST
    )
    model = TFT(**tft_model_params_fixture_func, metadata=metadata)
    assert model.static_input_dim == 0
    assert model.static_context_linear is None


@pytest.mark.parametrize(
    "enc_c, enc_k, dec_c, dec_k, stat_c, stat_k",
    [
        (2, 1, 1, 1, 1, 1),
        (2, 0, 1, 0, 0, 0),
        (0, 0, 0, 0, 1, 1),
        (0, 0, 0, 0, 0, 0),
        (1, 0, 1, 0, 1, 0),
        (1, 0, 1, 0, 0, 1),
    ],
)
def test_forward_pass_configs(
    tft_model_params_fixture_func, enc_c, enc_k, dec_c, dec_k, stat_c, stat_k
):
    """Test TFT forward pass across multiple feature configurations.

    Verifies:
    - Model can forward pass without errors for varying combinations of input types.
    - Output prediction tensor has expected shape.
    - Output contains no NaNs or infinities.
    """
    current_tft_actual_output_size = tft_model_params_fixture_func["output_size"]
    metadata = get_default_test_metadata(
        enc_cont=enc_c,
        enc_cat=enc_k,
        dec_cont=dec_c,
        dec_cat=dec_k,
        static_cat=stat_c,
        static_cont=stat_k,
        output_size=current_tft_actual_output_size,
    )
    model_params = tft_model_params_fixture_func.copy()
    model_params["output_size"] = current_tft_actual_output_size
    model = TFT(**model_params, metadata=metadata)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    x = create_tft_input_batch_for_test(
        metadata, batch_size=BATCH_SIZE_TEST, device=device
    )
    output_dict = model(x)
    predictions = output_dict["prediction"]
    assert predictions.shape == (
        BATCH_SIZE_TEST,
        MAX_PREDICTION_LENGTH_TEST,
        current_tft_actual_output_size,
    )
    assert not torch.isnan(predictions).any(), "NaNs in prediction"
    assert not torch.isinf(predictions).any(), "Infs in prediction"


@pytest.fixture
def sample_pandas_data_for_test():
    """Create synthetic multivariate time series data as a pandas DataFrame."""
    series_len = MAX_ENCODER_LENGTH_TEST + MAX_PREDICTION_LENGTH_TEST + 5
    num_groups = 6
    data = []

    for i in range(num_groups):
        static_cont_val = np.float32(i * 10.0)
        static_cat_code = np.float32(i % 2)

        df_group = pd.DataFrame(
            {
                "time_idx": np.arange(series_len, dtype=np.int64),
                "group_id_str": np.repeat(f"g{i}", series_len),
                "target": np.random.rand(series_len).astype(np.float32) + i,
                "enc_cont1": np.random.rand(series_len).astype(np.float32),
                "enc_cat1_codes": np.random.randint(0, 3, series_len).astype(
                    np.float32
                ),
                "dec_known_cont": np.sin(np.arange(series_len) / 5.0).astype(
                    np.float32
                ),
                "dec_known_cat_codes": np.random.randint(0, 2, series_len).astype(
                    np.float32
                ),
                "static_cat_feat_codes": np.full(
                    series_len, static_cat_code, dtype=np.float32
                ),
                "static_cont_feat": np.full(
                    series_len, static_cont_val, dtype=np.float32
                ),
            }
        )
        data.append(df_group)

    df = pd.concat(data, ignore_index=True)

    df["group_id"] = df["group_id_str"].astype("category")
    df.drop(columns=["group_id_str"], inplace=True)

    return df


@pytest.fixture
def timeseries_obj_for_test(sample_pandas_data_for_test):
    """Convert sample DataFrame into a TimeSeries object."""
    df = sample_pandas_data_for_test

    return TimeSeries(
        data=df,
        time="time_idx",
        target="target",
        group=["group_id"],
        num=[
            "enc_cont1",
            "enc_cat1_codes",
            "dec_known_cont",
            "dec_known_cat_codes",
            "static_cat_feat_codes",
            "static_cont_feat",
        ],
        cat=[],
        known=["dec_known_cont", "dec_known_cat_codes", "time_idx"],
        static=["static_cat_feat_codes", "static_cont_feat"],
    )


@pytest.fixture
def data_module_for_test(timeseries_obj_for_test):
    """Initialize and sets up an EncoderDecoderTimeSeriesDataModule."""
    dm = EncoderDecoderTimeSeriesDataModule(
        time_series=timeseries_obj_for_test,
        batch_size=BATCH_SIZE_TEST,
        max_encoder_length=MAX_ENCODER_LENGTH_TEST,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        train_val_test_split=(0.5, 0.25, 0.25),
    )
    dm.setup("fit")
    dm.setup("test")
    return dm


def test_model_with_datamodule_integration(
    tft_model_params_fixture_func, data_module_for_test
):
    """Integration test to ensure TFT works correctly with data module.

    Verifies:
    - Metadata inferred from data module matches expected input dimensions.
    - Model processes real dataloader batches correctly.
    - Output and target tensors from model and data module align in shape.
    - No NaNs in predictions.
    """
    dm = data_module_for_test
    model_metadata_from_dm = dm.metadata

    assert (
        model_metadata_from_dm["encoder_cont"] == 6
    ), f"Actual encoder_cont: {model_metadata_from_dm['encoder_cont']}"
    assert (
        model_metadata_from_dm["encoder_cat"] == 0
    ), f"Actual encoder_cat: {model_metadata_from_dm['encoder_cat']}"
    assert (
        model_metadata_from_dm["decoder_cont"] == 2
    ), f"Actual decoder_cont: {model_metadata_from_dm['decoder_cont']}"
    assert (
        model_metadata_from_dm["decoder_cat"] == 0
    ), f"Actual decoder_cat: {model_metadata_from_dm['decoder_cat']}"
    assert (
        model_metadata_from_dm["static_categorical_features"] == 0
    ), f"Actual static_cat: {model_metadata_from_dm['static_categorical_features']}"
    assert (
        model_metadata_from_dm["static_continuous_features"] == 2
    ), f"Actual static_cont: {model_metadata_from_dm['static_continuous_features']}"
    assert model_metadata_from_dm["target"] == 1

    tft_init_args = tft_model_params_fixture_func.copy()
    tft_init_args["output_size"] = model_metadata_from_dm["target"]
    model = TFT(**tft_init_args, metadata=model_metadata_from_dm)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    train_loader = dm.train_dataloader()
    batch_x, batch_y = next(iter(train_loader))

    actual_batch_size = batch_x["encoder_cont"].shape[0]
    batch_x = {k: v.to(device) for k, v in batch_x.items()}
    batch_y = batch_y.to(device)

    assert batch_x["encoder_cont"].shape[2] == model_metadata_from_dm["encoder_cont"]
    assert batch_x["encoder_cat"].shape[2] == model_metadata_from_dm["encoder_cat"]
    assert batch_x["decoder_cont"].shape[2] == model_metadata_from_dm["decoder_cont"]
    assert batch_x["decoder_cat"].shape[2] == model_metadata_from_dm["decoder_cat"]
    assert (
        batch_x["static_categorical_features"].shape[2]
        == model_metadata_from_dm["static_categorical_features"]
    )
    assert (
        batch_x["static_continuous_features"].shape[2]
        == model_metadata_from_dm["static_continuous_features"]
    )

    output_dict = model(batch_x)
    predictions = output_dict["prediction"]
    assert predictions.shape == (
        actual_batch_size,
        MAX_PREDICTION_LENGTH_TEST,
        model_metadata_from_dm["target"],
    )
    assert not torch.isnan(predictions).any()
    assert batch_y.shape == (
        actual_batch_size,
        MAX_PREDICTION_LENGTH_TEST,
    )


TRAINER_KWARGS_TEST = {
    "accelerator": "cpu",
    "logger": False,
    "enable_progress_bar": False,
    "enable_model_summary": False,
}


def _make_forecaster_data(df, offset=0.0, num=("enc_cont1", "dec_known_cont")):
    """Wrap the sample frame, with the target shifted and only ``num`` features."""
    df = df[["time_idx", "group_id", *num, "target"]].copy()
    df["target"] += offset
    return TimeSeries(
        data=df,
        time="time_idx",
        target="target",
        group=["group_id"],
        num=list(num),
        known=["dec_known_cont"],
    )


def _fit_forecaster(forecaster, data):
    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_checkpointing=False,
        **TRAINER_KWARGS_TEST,
    )
    forecaster.fit(data, trainer=trainer, save_ckpt=False)


def _fit_checkpoint_forecaster(forecaster, data, ckpt_dir, filename="best"):
    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_checkpointing=True,
        **TRAINER_KWARGS_TEST,
    )
    return forecaster.fit(
        data,
        trainer=trainer,
        save_ckpt=True,
        ckpt_dir=ckpt_dir,
        ckpt_kwargs={"filename": filename, "monitor": "train_loss_epoch"},
    )


def _remove_checkpoint_transforms(ckpt_path):
    paths = (
        ckpt_path.with_name(f"{ckpt_path.stem}_transforms.pkl"),
        ckpt_path.parent / "transforms.pkl",
    )
    for path in paths:
        if path.exists():
            path.unlink()


def _failing_trainer(exception=RuntimeError):
    return Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_checkpointing=False,
        callbacks=[_RaiseOnTrainStart(exception)],
        **TRAINER_KWARGS_TEST,
    )


@pytest.fixture
def forecaster_for_test():
    """TFTForecaster with a data-less datamodule that normalises the target."""
    datamodule = EncoderDecoderTimeSeriesDataModule(
        batch_size=BATCH_SIZE_TEST,
        max_encoder_length=MAX_ENCODER_LENGTH_TEST,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        train_val_test_split=(0.5, 0.25, 0.25),
        target_normalizer="auto",
    )
    return TFTForecaster(
        hidden_size=HIDDEN_SIZE_TEST,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST,
        datamodule=datamodule,
    )


def test_refit_refits_transforms(forecaster_for_test, sample_pandas_data_for_test):
    """A second ``fit`` must scale its data with its own statistics."""
    df = sample_pandas_data_for_test
    _fit_forecaster(forecaster_for_test, _make_forecaster_data(df))
    _fit_forecaster(forecaster_for_test, _make_forecaster_data(df, offset=1000.0))

    x, _ = next(iter(forecaster_for_test.datamodule_.train_dataloader()))
    scaled = float(x["target_past"].mean())

    assert abs(scaled) < 5, (
        f"target_past mean {scaled:.1f}: expected near 0; in the hundreds means "
        "the statistics of the first fit were reused"
    )


def test_refit_new_schema(forecaster_for_test, sample_pandas_data_for_test):
    """A second ``fit`` on data with other columns must build a model for them."""
    df = sample_pandas_data_for_test
    narrow = _make_forecaster_data(df, num=("dec_known_cont",))
    _fit_forecaster(forecaster_for_test, _make_forecaster_data(df))
    _fit_forecaster(forecaster_for_test, narrow)

    out = forecaster_for_test.predict(narrow, mode="prediction")

    assert out.metadata.is_prediction
    assert len(out.to_pandas()) % MAX_PREDICTION_LENGTH_TEST == 0


def test_failed_refit_preserves_previous_fitted_state(
    forecaster_for_test, sample_pandas_data_for_test
):
    data = _make_forecaster_data(sample_pandas_data_for_test)
    _fit_forecaster(forecaster_for_test, data)
    fitted_model = forecaster_for_test.model
    fitted_state = {
        key: value.clone() for key, value in fitted_model.state_dict().items()
    }
    fitted_datamodule = forecaster_for_test.datamodule_
    fitted_trainer = forecaster_for_test.trainer_

    with pytest.raises(RuntimeError, match="intentional failure from on_train_start"):
        forecaster_for_test.fit(data, trainer=_failing_trainer(), save_ckpt=False)

    assert forecaster_for_test._is_fitted
    assert forecaster_for_test.model is fitted_model
    assert forecaster_for_test.datamodule_ is fitted_datamodule
    assert forecaster_for_test.trainer_ is fitted_trainer
    assert all(
        torch.equal(value, fitted_state[key])
        for key, value in forecaster_for_test.model.state_dict().items()
    )

    predictions = forecaster_for_test.predict(data)
    assert predictions.metadata.is_prediction


def test_failed_checkpoint_refit_does_not_mutate_previous_loss(
    forecaster_for_test, sample_pandas_data_for_test, monkeypatch
):
    data = _make_forecaster_data(sample_pandas_data_for_test)
    _fit_forecaster(forecaster_for_test, data)
    fitted_model = forecaster_for_test.model
    fitted_loss = nn.Linear(1, 1)
    fitted_model.loss = fitted_loss
    fitted_state = fitted_loss.weight.detach().clone()
    forecaster_for_test.ckpt_path = "checkpoint.ckpt"
    forecaster_for_test._loaded_model_cfg = {
        **forecaster_for_test.model_cfg,
        "loss": fitted_loss,
    }

    model_cls = forecaster_for_test.get_cls()
    monkeypatch.setattr(
        model_cls,
        "load_from_checkpoint",
        classmethod(lambda cls, checkpoint_path, **kwargs: cls(**kwargs)),
    )

    class _MutatingTrainer(Trainer):
        def fit(self, model, *args, **kwargs):
            with torch.no_grad():
                model.loss.weight.add_(1)
            raise RuntimeError("intentional failure from trainer.fit")

    with pytest.raises(RuntimeError, match="intentional failure from trainer.fit"):
        forecaster_for_test.fit(
            data,
            trainer=_MutatingTrainer(**TRAINER_KWARGS_TEST),
            save_ckpt=False,
        )

    assert forecaster_for_test.model is fitted_model
    assert torch.equal(fitted_loss.weight, fitted_state)


def test_predict_after_failed_initial_fit_raises(
    forecaster_for_test, sample_pandas_data_for_test
):
    data = _make_forecaster_data(sample_pandas_data_for_test)

    with pytest.raises(RuntimeError, match="intentional failure from on_train_start"):
        forecaster_for_test.fit(data, trainer=_failing_trainer(), save_ckpt=False)

    with pytest.raises(RuntimeError, match="not fitted yet"):
        forecaster_for_test.predict(data)


def test_failed_refit_early_with_data_failure_preserves_state(
    forecaster_for_test, sample_pandas_data_for_test
):
    """Keep the fitted state when attaching incompatible data fails."""
    data = _make_forecaster_data(sample_pandas_data_for_test)
    forecaster_for_test.datamodule = forecaster_for_test.datamodule.with_data(data)
    _fit_forecaster(forecaster_for_test, data)
    fitted_model = forecaster_for_test.model
    fitted_datamodule = forecaster_for_test.datamodule_
    fitted_trainer = forecaster_for_test.trainer_
    different_schema = _make_forecaster_data(
        sample_pandas_data_for_test, num=("dec_known_cont",)
    )

    with pytest.raises(ValueError, match="same schema"):
        forecaster_for_test.fit(different_schema, save_ckpt=False)

    assert forecaster_for_test._is_fitted
    assert forecaster_for_test.model is fitted_model
    assert forecaster_for_test.datamodule_ is fitted_datamodule
    assert forecaster_for_test.trainer_ is fitted_trainer
    assert forecaster_for_test.predict(data).metadata.is_prediction


def test_interrupted_refit_preserves_state(
    forecaster_for_test, sample_pandas_data_for_test
):
    """Keep the fitted state when a refit is interrupted."""
    data = _make_forecaster_data(sample_pandas_data_for_test)
    _fit_forecaster(forecaster_for_test, data)
    fitted_model = forecaster_for_test.model
    fitted_state = {
        key: value.clone() for key, value in fitted_model.state_dict().items()
    }
    fitted_datamodule = forecaster_for_test.datamodule_
    fitted_trainer = forecaster_for_test.trainer_

    with pytest.raises((KeyboardInterrupt, SystemExit, RuntimeError)) as exc_info:
        forecaster_for_test.fit(
            data,
            trainer=_failing_trainer(KeyboardInterrupt),
            save_ckpt=False,
        )
    if isinstance(exc_info.value, RuntimeError):
        assert "interrupted" in str(exc_info.value)

    assert forecaster_for_test._is_fitted
    assert forecaster_for_test.model is fitted_model
    assert forecaster_for_test.datamodule_ is fitted_datamodule
    assert forecaster_for_test.trainer_ is fitted_trainer
    assert all(
        torch.equal(value, fitted_state[key])
        for key, value in forecaster_for_test.model.state_dict().items()
    )
    assert forecaster_for_test.predict(data).metadata.is_prediction


def test_refit_builds_independent_loss_instance(
    forecaster_for_test, sample_pandas_data_for_test
):
    from pytorch_forecasting.metrics import MAE

    loss = MAE()
    forecaster = TFTForecaster(loss=loss, datamodule=forecaster_for_test.datamodule)
    data = _make_forecaster_data(sample_pandas_data_for_test)

    _fit_forecaster(forecaster, data)
    first_model = forecaster.model
    _fit_forecaster(forecaster, data)

    assert first_model.loss is not loss
    assert forecaster.model.loss is not first_model.loss


def test_interrupt_swallowed_by_lightning_keeps_previous_state(
    forecaster_for_test, sample_pandas_data_for_test
):
    from lightning.pytorch.trainer.states import TrainerStatus

    class _SwallowingTrainer(Trainer):
        def fit(self, *args, **kwargs):
            self.state.status = TrainerStatus.INTERRUPTED

    data = _make_forecaster_data(sample_pandas_data_for_test)
    _fit_forecaster(forecaster_for_test, data)
    previous_state = (
        forecaster_for_test.model,
        forecaster_for_test.datamodule_,
        forecaster_for_test.trainer_,
    )
    trainer = _SwallowingTrainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_checkpointing=False,
        **TRAINER_KWARGS_TEST,
    )

    with pytest.raises(RuntimeError, match="interrupted"):
        forecaster_for_test.fit(data, trainer=trainer, save_ckpt=False)

    assert forecaster_for_test._is_fitted
    assert forecaster_for_test.model is previous_state[0]
    assert forecaster_for_test.datamodule_ is previous_state[1]
    assert forecaster_for_test.trainer_ is previous_state[2]


def test_refit_artifacts_describe_new_datamodule(forecaster_for_test, tmp_path):
    """Save metadata for the datamodule used by the latest fit."""

    def make_data(n_series, num=("enc_cont1", "dec_known_cont")):
        rows = []
        for series_id in range(n_series):
            for time_idx in range(40):
                rows.append(
                    {
                        "time_idx": time_idx,
                        "group_id": f"group_{series_id}",
                        "enc_cont1": float(series_id + time_idx / 10),
                        "dec_known_cont": float(time_idx),
                        "target": float(10 + series_id + time_idx / 5),
                    }
                )
        return _make_forecaster_data(pd.DataFrame(rows), num=num)

    data_a = make_data(n_series=2)
    data_b = make_data(n_series=3, num=("dec_known_cont",))

    def fit_with_artifacts(data, ckpt_dir):
        trainer = Trainer(
            max_epochs=1,
            limit_train_batches=1,
            limit_val_batches=1,
            enable_checkpointing=True,
            **TRAINER_KWARGS_TEST,
        )
        return forecaster_for_test.fit(
            data,
            trainer=trainer,
            save_ckpt=True,
            ckpt_dir=ckpt_dir,
            ckpt_kwargs={"monitor": "train_loss_epoch"},
        )

    first_checkpoint = fit_with_artifacts(data_a, tmp_path / "first")
    assert first_checkpoint is not None
    second_checkpoint = fit_with_artifacts(data_b, tmp_path / "second")
    assert second_checkpoint is not None

    # These pickle files were created by the forecaster in this test.
    with open(tmp_path / "first" / "metadata.pkl", "rb") as file:
        first_metadata = pickle.load(file)  # noqa: S301
    with open(tmp_path / "second" / "metadata.pkl", "rb") as file:
        second_metadata = pickle.load(file)  # noqa: S301
    with open(tmp_path / "second" / "datamodule_cfg.pkl", "rb") as file:
        second_datamodule_cfg = pickle.load(file)  # noqa: S301

    assert second_datamodule_cfg is not None
    assert second_metadata == forecaster_for_test.datamodule_.metadata
    assert second_metadata != first_metadata
    checkpoint_cb = next(
        callback
        for callback in forecaster_for_test.trainer_.callbacks
        if isinstance(callback, _ArtifactModelCheckpoint)
    )
    assert checkpoint_cb._save_fn.datamodule is forecaster_for_test.datamodule_
    pickle.dumps(checkpoint_cb)


def test_checkpoint_refit_saves_effective_model_config(
    forecaster_for_test, sample_pandas_data_for_test, tmp_path
):
    """A checkpoint-backed refit saves the config used to build its model."""
    data = _make_forecaster_data(sample_pandas_data_for_test)
    first_checkpoint = _fit_checkpoint_forecaster(
        forecaster_for_test, data, tmp_path / "first"
    )
    loaded = TFTForecaster(
        ckpt_path=first_checkpoint,
        hidden_size=HIDDEN_SIZE_TEST + 1,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST + 1,
    )
    assert loaded.model_cfg["hidden_size"] != loaded._loaded_model_cfg["hidden_size"]

    second_checkpoint = _fit_checkpoint_forecaster(loaded, data, tmp_path / "second")

    with open(
        second_checkpoint.with_name(f"{second_checkpoint.stem}_model_cfg.pkl"), "rb"
    ) as file:
        saved_model_cfg = pickle.load(file)  # noqa: S301
    reloaded = TFTForecaster(ckpt_path=second_checkpoint)

    assert saved_model_cfg["hidden_size"] == loaded._loaded_model_cfg["hidden_size"]
    assert (
        saved_model_cfg["attention_head_size"]
        == loaded._loaded_model_cfg["attention_head_size"]
    )
    assert reloaded.model.hidden_size == loaded._loaded_model_cfg["hidden_size"]


def test_artifact_save_failure_publishes_successful_fit(
    forecaster_for_test, sample_pandas_data_for_test, tmp_path, monkeypatch
):
    """A sidecar error is raised after the successful candidate is published."""
    data = _make_forecaster_data(sample_pandas_data_for_test)
    _fit_forecaster(forecaster_for_test, data)
    previous_model = forecaster_for_test.model

    def fail_to_save_artifacts(*args, **kwargs):
        raise OSError("intentional artifact write failure")

    monkeypatch.setattr(
        "pytorch_forecasting.models.base._base_forecaster._save_artifact_files",
        fail_to_save_artifacts,
    )

    with pytest.raises(OSError, match="intentional artifact write failure"):
        _fit_checkpoint_forecaster(forecaster_for_test, data, tmp_path / "failed")

    assert forecaster_for_test._is_fitted
    assert forecaster_for_test.model is not previous_model


def test_missing_checkpoint_sidecar_is_reported_after_fit_publishes_model(
    forecaster_for_test, sample_pandas_data_for_test, tmp_path
):
    """Missing sidecars are detected even when callback errors are not shared."""
    data = _make_forecaster_data(sample_pandas_data_for_test)
    _fit_forecaster(forecaster_for_test, data)
    previous_model = forecaster_for_test.model

    class _SpawnLikeTrainer(Trainer):
        def fit(self, model, *args, **kwargs):
            result = super().fit(model, *args, **kwargs)
            checkpoint_cb = next(
                callback
                for callback in self.callbacks
                if isinstance(callback, _ArtifactModelCheckpoint)
            )
            checkpoint_path = Path(checkpoint_cb.best_model_path)
            checkpoint_path.with_name(f"{checkpoint_path.stem}_model_cfg.pkl").unlink()
            checkpoint_cb._artifact_error = None
            return result

    trainer = _SpawnLikeTrainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_checkpointing=True,
        **TRAINER_KWARGS_TEST,
    )
    with pytest.raises(FileNotFoundError, match="model_cfg.pkl"):
        forecaster_for_test.fit(
            data,
            trainer=trainer,
            save_ckpt=True,
            ckpt_dir=tmp_path / "spawn",
            ckpt_kwargs={"monitor": "train_loss_epoch"},
        )

    assert forecaster_for_test._is_fitted
    assert forecaster_for_test.model is not previous_model


def test_checkpoint_pruning_removes_only_matching_sidecars(tmp_path):
    checkpoint = tmp_path / "pruned.ckpt"
    retained_checkpoint = tmp_path / "retained.ckpt"
    suffixes = (
        "datamodule_cfg.pkl",
        "model_cfg.pkl",
        "metadata.pkl",
        "transforms.pkl",
    )
    checkpoint.touch()
    retained_checkpoint.touch()
    for suffix in suffixes:
        checkpoint.with_name(f"{checkpoint.stem}_{suffix}").touch()
        retained_checkpoint.with_name(f"{retained_checkpoint.stem}_{suffix}").touch()
        (tmp_path / suffix).touch()

    class _Strategy:
        @staticmethod
        def remove_checkpoint(filepath):
            Path(filepath).unlink()

    callback = _ArtifactModelCheckpoint(save_fn=None, dirpath=tmp_path)
    callback._remove_checkpoint(SimpleNamespace(strategy=_Strategy()), str(checkpoint))

    assert not checkpoint.exists()
    assert all(
        not checkpoint.with_name(f"{checkpoint.stem}_{suffix}").exists()
        for suffix in suffixes
    )
    assert retained_checkpoint.exists()
    assert all(
        retained_checkpoint.with_name(f"{retained_checkpoint.stem}_{suffix}").exists()
        for suffix in suffixes
    )
    assert all((tmp_path / suffix).exists() for suffix in suffixes)


def test_checkpoint_transforms_are_saved_per_checkpoint(
    forecaster_for_test, sample_pandas_data_for_test, tmp_path
):
    data = _make_forecaster_data(sample_pandas_data_for_test)
    first_checkpoint = _fit_checkpoint_forecaster(
        forecaster_for_test, data, tmp_path / "shared", filename="first"
    )
    first_predictions = forecaster_for_test.predict(
        data, mode="raw", trainer=Trainer(**TRAINER_KWARGS_TEST)
    )
    shifted_data = _make_forecaster_data(sample_pandas_data_for_test, offset=1000.0)
    _fit_checkpoint_forecaster(
        forecaster_for_test, shifted_data, tmp_path / "shared", filename="second"
    )

    first_transforms = first_checkpoint.with_name(
        f"{first_checkpoint.stem}_transforms.pkl"
    )
    assert first_transforms.exists()

    loaded_first = TFTForecaster(ckpt_path=first_checkpoint)
    loaded_predictions = loaded_first.predict(
        data, mode="raw", trainer=Trainer(**TRAINER_KWARGS_TEST)
    )
    assert torch.allclose(
        loaded_predictions["prediction"], first_predictions["prediction"]
    )


def test_checkpoint_transforms_fall_back_to_legacy_file(
    forecaster_for_test, sample_pandas_data_for_test, tmp_path
):
    data = _make_forecaster_data(sample_pandas_data_for_test)
    ckpt_path = _fit_checkpoint_forecaster(forecaster_for_test, data, tmp_path / "ckpt")
    transforms_path = ckpt_path.with_name(f"{ckpt_path.stem}_transforms.pkl")
    legacy_path = ckpt_path.parent / "transforms.pkl"
    if transforms_path.exists():
        legacy_path.write_bytes(transforms_path.read_bytes())
        transforms_path.unlink()
    else:
        assert legacy_path.exists()

    loaded = TFTForecaster(ckpt_path=ckpt_path)
    predictions = loaded.predict(
        data, mode="raw", trainer=Trainer(**TRAINER_KWARGS_TEST)
    )
    expected = forecaster_for_test.predict(
        data, mode="raw", trainer=Trainer(**TRAINER_KWARGS_TEST)
    )

    assert torch.allclose(predictions["prediction"], expected["prediction"])


def test_checkpoint_predict_restores_fitted_transforms(
    sample_pandas_data_for_test, tmp_path
):
    """Checkpoint-only predict must restore fitted normalizer and feature scalers."""
    from sklearn.preprocessing import StandardScaler

    data = _make_forecaster_data(sample_pandas_data_for_test)
    dm = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=MAX_ENCODER_LENGTH_TEST,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        batch_size=BATCH_SIZE_TEST,
        target_normalizer="auto",
        scalers={"enc_cont1": StandardScaler()},
        train_val_test_split=(0.7, 0.3),
    )
    forecaster = TFTForecaster(
        hidden_size=HIDDEN_SIZE_TEST,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST,
        dropout=DROPOUT_TEST,
        datamodule=dm,
    )
    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_checkpointing=True,
        **TRAINER_KWARGS_TEST,
    )
    ckpt_path = forecaster.fit(
        data,
        trainer=trainer,
        save_ckpt=True,
        ckpt_dir=tmp_path / "ckpt",
        ckpt_kwargs={"monitor": "train_loss_epoch"},
    )
    assert ckpt_path is not None
    transforms_path = ckpt_path.with_name(f"{ckpt_path.stem}_transforms.pkl")
    assert transforms_path.exists()

    loaded = TFTForecaster(ckpt_path=ckpt_path)
    restored_dm = loaded._restore_checkpoint_datamodule(data)
    assert restored_dm._target_normalizer_fitted is True
    assert restored_dm._feature_scalers_fitted is True

    preds_fitted = forecaster.predict(
        data, mode="raw", trainer=Trainer(**TRAINER_KWARGS_TEST)
    )
    preds_loaded = loaded.predict(
        data, mode="raw", trainer=Trainer(**TRAINER_KWARGS_TEST)
    )
    assert torch.allclose(preds_loaded["prediction"], preds_fitted["prediction"])


def test_checkpoint_predict_without_learned_transforms_needs_no_artifact(
    sample_pandas_data_for_test, tmp_path
):
    data = _make_forecaster_data(sample_pandas_data_for_test)
    dm = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=MAX_ENCODER_LENGTH_TEST,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        batch_size=BATCH_SIZE_TEST,
        target_normalizer=None,
        train_val_test_split=(0.7, 0.3),
    )
    forecaster = TFTForecaster(
        hidden_size=HIDDEN_SIZE_TEST,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST,
        dropout=DROPOUT_TEST,
        datamodule=dm,
    )
    ckpt_path = _fit_checkpoint_forecaster(forecaster, data, tmp_path / "ckpt")
    _remove_checkpoint_transforms(ckpt_path)

    loaded = TFTForecaster(ckpt_path=ckpt_path)
    predictions = loaded.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))

    assert predictions.metadata.is_prediction
    loaded_with_datamodule = TFTForecaster(
        ckpt_path=ckpt_path,
        datamodule=EncoderDecoderTimeSeriesDataModule(
            max_encoder_length=MAX_ENCODER_LENGTH_TEST,
            max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
            batch_size=BATCH_SIZE_TEST,
            target_normalizer=None,
        ),
    )
    supplied_predictions = loaded_with_datamodule.predict(
        data, trainer=Trainer(**TRAINER_KWARGS_TEST)
    )
    assert supplied_predictions.metadata.is_prediction


def test_checkpoint_predict_with_per_window_normalizer(
    sample_pandas_data_for_test, tmp_path
):
    from pytorch_forecasting.data import EncoderNormalizer

    data = _make_forecaster_data(sample_pandas_data_for_test)
    dm = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=MAX_ENCODER_LENGTH_TEST,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        batch_size=BATCH_SIZE_TEST,
        target_normalizer=EncoderNormalizer(),
        train_val_test_split=(0.7, 0.3),
    )
    forecaster = TFTForecaster(
        hidden_size=HIDDEN_SIZE_TEST,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST,
        dropout=DROPOUT_TEST,
        datamodule=dm,
    )
    ckpt_path = _fit_checkpoint_forecaster(forecaster, data, tmp_path / "ckpt")
    loaded = TFTForecaster(ckpt_path=ckpt_path)

    restored_dm = loaded._load_datamodule(data)
    assert restored_dm._target_normalizer_fitted is False
    predictions = loaded.predict(
        data, mode="raw", trainer=Trainer(**TRAINER_KWARGS_TEST)
    )
    expected = forecaster.predict(
        data, mode="raw", trainer=Trainer(**TRAINER_KWARGS_TEST)
    )
    loaded_with_datamodule = TFTForecaster(
        ckpt_path=ckpt_path,
        datamodule=EncoderDecoderTimeSeriesDataModule(
            max_encoder_length=MAX_ENCODER_LENGTH_TEST,
            max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
            batch_size=BATCH_SIZE_TEST,
            target_normalizer=EncoderNormalizer(),
        ),
    )
    supplied_predictions = loaded_with_datamodule.predict(
        data, trainer=Trainer(**TRAINER_KWARGS_TEST)
    )

    assert torch.allclose(predictions["prediction"], expected["prediction"])
    assert supplied_predictions.metadata.is_prediction


def test_checkpoint_predict_with_auto_per_window_normalizer(
    sample_pandas_data_for_test, tmp_path
):
    from pytorch_forecasting.data import EncoderNormalizer

    frames = [
        sample_pandas_data_for_test.assign(
            time_idx=sample_pandas_data_for_test["time_idx"] + offset
        )
        for offset in (0, 20, 40)
    ]
    data = _make_forecaster_data(pd.concat(frames, ignore_index=True))
    dm = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=30,
        min_encoder_length=2,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        batch_size=BATCH_SIZE_TEST,
        target_normalizer="auto",
        train_val_test_split=(0.7, 0.3),
    )
    forecaster = TFTForecaster(
        hidden_size=HIDDEN_SIZE_TEST,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST,
        dropout=DROPOUT_TEST,
        datamodule=dm,
    )
    ckpt_path = _fit_checkpoint_forecaster(forecaster, data, tmp_path / "ckpt")
    normalizer = forecaster.datamodule_._target_normalizer
    assert isinstance(normalizer._scaler, EncoderNormalizer)
    assert normalizer.fit_per_sequence is True
    assert forecaster.datamodule_._target_normalizer_fitted is False

    loaded = TFTForecaster(ckpt_path=ckpt_path)
    predictions = loaded.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))

    assert predictions.metadata.is_prediction


def test_checkpoint_predict_rejects_different_schema(
    sample_pandas_data_for_test, tmp_path
):
    data = _make_forecaster_data(sample_pandas_data_for_test)
    forecaster = TFTForecaster(
        hidden_size=HIDDEN_SIZE_TEST,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST,
        dropout=DROPOUT_TEST,
        datamodule=EncoderDecoderTimeSeriesDataModule(
            max_encoder_length=MAX_ENCODER_LENGTH_TEST,
            max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
            batch_size=BATCH_SIZE_TEST,
            target_normalizer="auto",
            train_val_test_split=(0.7, 0.3),
        ),
    )
    ckpt_path = _fit_checkpoint_forecaster(forecaster, data, tmp_path / "ckpt")
    different_schema = _make_forecaster_data(
        sample_pandas_data_for_test, num=("dec_known_cont",)
    )

    loaded = TFTForecaster(ckpt_path=ckpt_path)
    with pytest.raises(ValueError, match="same schema"):
        loaded.predict(different_schema, trainer=Trainer(**TRAINER_KWARGS_TEST))


def test_checkpoint_predict_rejects_unfitted_supplied_global_transforms(
    sample_pandas_data_for_test, tmp_path
):
    from sklearn.preprocessing import StandardScaler

    data = _make_forecaster_data(sample_pandas_data_for_test)
    dm_kwargs = {
        "max_encoder_length": MAX_ENCODER_LENGTH_TEST,
        "max_prediction_length": MAX_PREDICTION_LENGTH_TEST,
        "batch_size": BATCH_SIZE_TEST,
        "target_normalizer": "auto",
        "scalers": {"enc_cont1": StandardScaler()},
        "train_val_test_split": (0.7, 0.3),
    }
    forecaster = TFTForecaster(
        hidden_size=HIDDEN_SIZE_TEST,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST,
        dropout=DROPOUT_TEST,
        datamodule=EncoderDecoderTimeSeriesDataModule(**dm_kwargs),
    )
    ckpt_path = _fit_checkpoint_forecaster(forecaster, data, tmp_path / "ckpt")
    supplied_datamodule = EncoderDecoderTimeSeriesDataModule(**dm_kwargs)
    loaded = TFTForecaster(ckpt_path=ckpt_path, datamodule=supplied_datamodule)

    with pytest.raises(RuntimeError, match="target normalizer is not fitted"):
        loaded.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))

    supplied_datamodule._target_normalizer = forecaster.datamodule_._target_normalizer
    supplied_datamodule._target_normalizer_fitted = True
    with pytest.raises(RuntimeError, match="feature scalers are not fitted"):
        loaded.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))


def test_checkpoint_predict_missing_or_incomplete_transforms_raises(
    sample_pandas_data_for_test, tmp_path
):
    """Checkpoint-only predict must fail if fitted transform state is missing."""
    data = _make_forecaster_data(sample_pandas_data_for_test)
    dm = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=MAX_ENCODER_LENGTH_TEST,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        batch_size=BATCH_SIZE_TEST,
        target_normalizer="auto",
        train_val_test_split=(0.7, 0.3),
    )
    forecaster = TFTForecaster(
        hidden_size=HIDDEN_SIZE_TEST,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST,
        dropout=DROPOUT_TEST,
        datamodule=dm,
    )
    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_checkpointing=True,
        **TRAINER_KWARGS_TEST,
    )
    ckpt_path = forecaster.fit(
        data,
        trainer=trainer,
        save_ckpt=True,
        ckpt_dir=tmp_path / "ckpt",
        ckpt_kwargs={"monitor": "train_loss_epoch"},
    )
    _remove_checkpoint_transforms(ckpt_path)
    transforms_path = ckpt_path.with_name(f"{ckpt_path.stem}_transforms.pkl")

    loaded_missing = TFTForecaster(ckpt_path=ckpt_path)
    with pytest.raises(RuntimeError, match="transforms.pkl"):
        loaded_missing.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))

    with open(transforms_path, "wb") as f:
        pickle.dump({"_target_normalizer_fitted": False}, f)

    loaded_incomplete = TFTForecaster(ckpt_path=ckpt_path)
    with pytest.raises(RuntimeError, match="missing fitted transform state"):
        loaded_incomplete.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))

    # Passing an already-fitted datamodule still works without transforms.pkl.
    transforms_path.unlink()
    loaded_with_dm = TFTForecaster(
        ckpt_path=ckpt_path, datamodule=forecaster.datamodule_
    )
    preds = loaded_with_dm.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))
    assert preds.metadata.is_prediction


def test_checkpoint_saves_transforms_for_last_and_best_k_models(
    sample_pandas_data_for_test, tmp_path
):
    """Every retained checkpoint (last and best_k) must receive its own transforms."""
    data = _make_forecaster_data(sample_pandas_data_for_test)
    dm = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=MAX_ENCODER_LENGTH_TEST,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        batch_size=BATCH_SIZE_TEST,
        target_normalizer="auto",
        train_val_test_split=(0.7, 0.3),
    )
    forecaster = TFTForecaster(
        hidden_size=HIDDEN_SIZE_TEST,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST,
        dropout=DROPOUT_TEST,
        datamodule=dm,
    )
    trainer = Trainer(
        max_epochs=2,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_checkpointing=True,
        **TRAINER_KWARGS_TEST,
    )
    best_path = forecaster.fit(
        data,
        trainer=trainer,
        save_ckpt=True,
        ckpt_dir=tmp_path / "ckpt",
        ckpt_kwargs={
            "monitor": "train_loss_epoch",
            "save_top_k": 2,
            "save_last": True,
        },
    )
    assert best_path is not None

    ckpt_files = list((tmp_path / "ckpt").glob("*.ckpt"))
    assert len(ckpt_files) >= 2
    assert any(p.name == "last.ckpt" for p in ckpt_files)

    for ckpt in ckpt_files:
        transforms_file = ckpt.with_name(f"{ckpt.stem}_transforms.pkl")
        assert transforms_file.exists()
        loaded = TFTForecaster(ckpt_path=ckpt)
        preds = loaded.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))
        assert preds.metadata.is_prediction


def test_checkpoint_save_top_k_all_saves_transforms_per_epoch(
    sample_pandas_data_for_test, tmp_path
):
    """With monitor=None and save_top_k=-1, every epoch checkpoint gets transforms."""
    data = _make_forecaster_data(sample_pandas_data_for_test)
    dm = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=MAX_ENCODER_LENGTH_TEST,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        batch_size=BATCH_SIZE_TEST,
        target_normalizer="auto",
        train_val_test_split=(0.7, 0.3),
    )
    forecaster = TFTForecaster(
        hidden_size=HIDDEN_SIZE_TEST,
        attention_head_size=ATTENTION_HEAD_SIZE_TEST,
        dropout=DROPOUT_TEST,
        datamodule=dm,
    )
    trainer = Trainer(
        max_epochs=2,
        limit_train_batches=1,
        limit_val_batches=1,
        enable_checkpointing=True,
        **TRAINER_KWARGS_TEST,
    )
    forecaster.fit(
        data,
        trainer=trainer,
        save_ckpt=True,
        ckpt_dir=tmp_path / "ckpt",
        ckpt_kwargs={"monitor": None, "save_top_k": -1},
    )

    ckpt_files = sorted((tmp_path / "ckpt").glob("*.ckpt"))
    assert len(ckpt_files) == 2

    for ckpt in ckpt_files:
        assert ckpt.with_name(f"{ckpt.stem}_transforms.pkl").exists()
        assert ckpt.with_name(f"{ckpt.stem}_model_cfg.pkl").exists()
        assert ckpt.with_name(f"{ckpt.stem}_datamodule_cfg.pkl").exists()
        assert ckpt.with_name(f"{ckpt.stem}_metadata.pkl").exists()

    # Load the earlier epoch checkpoint and verify fitted transforms are restored.
    earlier_ckpt = ckpt_files[0]
    loaded_earlier = TFTForecaster(ckpt_path=earlier_ckpt)
    restored_dm = loaded_earlier._restore_checkpoint_datamodule(data)
    assert restored_dm._target_normalizer_fitted is True
    preds = loaded_earlier.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))
    assert preds.metadata.is_prediction


def test_checkpoint_does_not_load_stale_legacy_transforms_when_sidecars_exist(
    forecaster_for_test, sample_pandas_data_for_test, tmp_path
):
    """A stale legacy transforms.pkl must not be used if sidecars exist in dir."""
    data = _make_forecaster_data(sample_pandas_data_for_test)
    ckpt_dir = tmp_path / "shared"
    first_ckpt = _fit_checkpoint_forecaster(
        forecaster_for_test, data, ckpt_dir, filename="first"
    )
    shifted_data = _make_forecaster_data(sample_pandas_data_for_test, offset=1000.0)
    second_ckpt = _fit_checkpoint_forecaster(
        forecaster_for_test, shifted_data, ckpt_dir, filename="second"
    )

    # Simulate a stale legacy transforms.pkl alongside checkpoint-specific sidecars,
    # while first_ckpt's own transforms sidecar is missing.
    second_transforms = second_ckpt.with_name(f"{second_ckpt.stem}_transforms.pkl")
    (ckpt_dir / "transforms.pkl").write_bytes(second_transforms.read_bytes())
    first_ckpt.with_name(f"{first_ckpt.stem}_transforms.pkl").unlink()

    loaded_first = TFTForecaster(ckpt_path=first_ckpt)
    with pytest.raises(RuntimeError, match="transforms.pkl"):
        loaded_first.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))


def test_shared_ckpt_dir_preserves_per_checkpoint_configs_and_metadata(
    sample_pandas_data_for_test, tmp_path
):
    """Two fits in the same ckpt_dir must keep separate config and metadata files."""
    ckpt_dir = tmp_path / "shared"

    data_a = _make_forecaster_data(
        sample_pandas_data_for_test,
        num=("enc_cont1", "dec_known_cont", "static_cont_feat"),
    )
    dm_a = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=MAX_ENCODER_LENGTH_TEST,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        batch_size=BATCH_SIZE_TEST,
        target_normalizer="auto",
        train_val_test_split=(0.7, 0.3),
    )
    forecaster_a = TFTForecaster(
        hidden_size=4,
        attention_head_size=1,
        dropout=DROPOUT_TEST,
        datamodule=dm_a,
    )
    ckpt_a = _fit_checkpoint_forecaster(
        forecaster_a, data_a, ckpt_dir, filename="fit_a"
    )

    data_b = _make_forecaster_data(
        sample_pandas_data_for_test, num=("enc_cont1", "dec_known_cont")
    )
    dm_b = EncoderDecoderTimeSeriesDataModule(
        max_encoder_length=MAX_ENCODER_LENGTH_TEST,
        max_prediction_length=MAX_PREDICTION_LENGTH_TEST,
        batch_size=BATCH_SIZE_TEST,
        target_normalizer="auto",
        train_val_test_split=(0.7, 0.3),
    )
    forecaster_b = TFTForecaster(
        hidden_size=8,
        attention_head_size=2,
        dropout=DROPOUT_TEST,
        datamodule=dm_b,
    )
    ckpt_b = _fit_checkpoint_forecaster(
        forecaster_b, data_b, ckpt_dir, filename="fit_b"
    )

    with open(ckpt_a.with_name(f"{ckpt_a.stem}_model_cfg.pkl"), "rb") as f:
        cfg_a = pickle.load(f)  # noqa: S301
    with open(ckpt_b.with_name(f"{ckpt_b.stem}_model_cfg.pkl"), "rb") as f:
        cfg_b = pickle.load(f)  # noqa: S301
    assert cfg_a["hidden_size"] == 4
    assert cfg_b["hidden_size"] == 8

    loaded_a = TFTForecaster(ckpt_path=ckpt_a)
    assert loaded_a.model.hidden_size == 4
    assert loaded_a.predict(
        data_a, trainer=Trainer(**TRAINER_KWARGS_TEST)
    ).metadata.is_prediction

    loaded_b = TFTForecaster(ckpt_path=ckpt_b)
    assert loaded_b.model.hidden_size == 8
    assert loaded_b.predict(
        data_b, trainer=Trainer(**TRAINER_KWARGS_TEST)
    ).metadata.is_prediction


def test_legacy_checkpoint_config_fallback(
    forecaster_for_test, sample_pandas_data_for_test, tmp_path
):
    """Legacy checkpoints without per-checkpoint configs still load via fallback."""
    data = _make_forecaster_data(sample_pandas_data_for_test)
    ckpt_path = _fit_checkpoint_forecaster(
        forecaster_for_test, data, tmp_path / "legacy"
    )
    for suffix in ("model_cfg.pkl", "datamodule_cfg.pkl", "metadata.pkl"):
        ckpt_path.with_name(f"{ckpt_path.stem}_{suffix}").unlink()

    loaded = TFTForecaster(ckpt_path=ckpt_path)
    preds = loaded.predict(data, trainer=Trainer(**TRAINER_KWARGS_TEST))
    assert preds.metadata.is_prediction
