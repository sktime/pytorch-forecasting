import shutil

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
import pytest
import torch

from pytorch_forecasting.metrics import MAE, SMAPE, QuantileLoss
from pytorch_forecasting.models.xlstm import xLSTMTime, xLSTMTime_v2


def _integration(
    dataloaders_fixed_window_without_covariates, tmp_path, xlstm_type="slstm", **kwargs
):
    train_dataloader = dataloaders_fixed_window_without_covariates["train"]
    val_dataloader = dataloaders_fixed_window_without_covariates["val"]
    test_dataloader = dataloaders_fixed_window_without_covariates["test"]

    early_stop_callback = EarlyStopping(
        monitor="val_loss", min_delta=1e-4, patience=1, verbose=False, mode="min"
    )

    logger = TensorBoardLogger(tmp_path)
    trainer = pl.Trainer(
        max_epochs=3,
        gradient_clip_val=0.1,
        callbacks=[early_stop_callback],
        enable_checkpointing=True,
        default_root_dir=tmp_path,
        limit_train_batches=2,
        limit_val_batches=2,
        limit_test_batches=2,
        logger=logger,
    )

    model_kwargs = {
        "input_size": 1,
        "output_size": 1,
        "hidden_size": 32,
        "xlstm_type": xlstm_type,
        "learning_rate": 0.01,
        "loss": SMAPE(),
    }

    model_kwargs.update(kwargs)

    net = xLSTMTime.from_dataset(train_dataloader.dataset, **model_kwargs)

    try:
        trainer.fit(
            net,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
        )

        test_outputs = trainer.test(net, dataloaders=test_dataloader)
        assert len(test_outputs) > 0

        net = xLSTMTime.load_from_checkpoint(
            trainer.checkpoint_callback.best_model_path
        )

        net.predict(
            val_dataloader,
            fast_dev_run=True,
            return_index=True,
            return_decoder_lengths=True,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)

    net.predict(
        val_dataloader,
        fast_dev_run=True,
        return_index=True,
        return_decoder_lengths=True,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"xlstm_type": "mlstm"},
        {"num_layers": 2},
        {"xlstm_type": "slstm", "input_projection_size": 32},
        {
            "xlstm_type": "mlstm",
            "decomposition_kernel": 13,
            "dropout": 0.2,
        },
    ],
)
def test_integration(dataloaders_fixed_window_without_covariates, tmp_path, kwargs):
    _integration(dataloaders_fixed_window_without_covariates, tmp_path, **kwargs)


@torch.no_grad()
def test_prediction_is_batch_independent(
    model, dataloaders_fixed_window_without_covariates
):
    model.eval()
    x, _ = next(iter(dataloaders_fixed_window_without_covariates["val"]))
    batched = model(x).prediction
    single = model({key: value[:1] for key, value in x.items()}).prediction

    torch.testing.assert_close(single, batched[:1])


@pytest.mark.parametrize("xlstm_type", ["slstm", "mlstm"])
@pytest.mark.parametrize(
    "loss, n_outputs", [(MAE(), 1), (QuantileLoss(quantiles=[0.1, 0.5, 0.9]), 3)]
)
@torch.no_grad()
def test_v2_prediction_is_batch_independent(xlstm_type, loss, n_outputs):
    model = xLSTMTime_v2(
        loss=loss,
        xlstm_type=xlstm_type,
        hidden_size=8,
        metadata={
            "max_encoder_length": 4,
            "max_prediction_length": 2,
            "encoder_cont": 0,
        },
    ).eval()

    def predict(history):
        x = {
            "target_past": history,
            "encoder_cont": history.new_empty((*history.shape, 0)),
        }
        return model(x)["prediction"]

    windows = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    batched = predict(windows)
    assert batched.shape == (3, 2, n_outputs)
    windows[1:] += 100
    torch.testing.assert_close(predict(windows)[:1], batched[:1])
    torch.testing.assert_close(predict(windows[:1]), batched[:1])


@pytest.fixture(scope="session")
def model(dataloaders_fixed_window_without_covariates):
    dataset = dataloaders_fixed_window_without_covariates["train"].dataset
    net = xLSTMTime.from_dataset(
        dataset,
        input_size=1,
        hidden_size=32,
        output_size=1,
        xlstm_type="slstm",
        learning_rate=0.01,
        loss=SMAPE(),
    )
    return net
