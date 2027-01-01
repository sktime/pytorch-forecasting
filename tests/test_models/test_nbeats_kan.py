import shutil

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
import pytest
import torch

from pytorch_forecasting.layers._kan._utils import curve2coef
from pytorch_forecasting.models.nbeats._nbeatskan import NBeatsKAN


def test_curve2coef_propagates_lstsq_error(monkeypatch):
    error = torch.linalg.LinAlgError("boom")

    def raise_lstsq_error(*args, **kwargs):
        raise error

    monkeypatch.setattr(torch.linalg, "lstsq", raise_lstsq_error)
    x_eval = torch.tensor([[-0.5], [0.0], [0.5]])
    y_eval = torch.zeros(3, 1, 1)
    grid = torch.tensor([[-1.5, -0.9, -0.3, 0.3, 0.9, 1.5]])

    with pytest.raises(torch.linalg.LinAlgError, match="boom") as exc_info:
        curve2coef(x_eval, y_eval, grid, k=1)

    assert exc_info.value is error


def test_curve2coef_returns_finite_coefficients():
    in_dim = 2
    out_dim = 3
    k = 1
    grid = torch.tensor([[-1.5, -0.9, -0.3, 0.3, 0.9, 1.5]]).expand(in_dim, -1)
    x_eval = torch.linspace(-0.8, 0.8, steps=8).unsqueeze(1).expand(-1, in_dim)
    y_eval = torch.arange(8 * in_dim * out_dim, dtype=torch.float32).reshape(
        8, in_dim, out_dim
    )

    coef = curve2coef(x_eval, y_eval, grid, k)

    G = grid.shape[1] - 2 * k - 1
    assert coef.shape == (in_dim, out_dim, G + k)
    assert torch.isfinite(coef).all()


def test_nbeats_kan_integration(dataloaders_fixed_window_without_covariates, tmp_path):
    train_dataloader = dataloaders_fixed_window_without_covariates["train"]
    val_dataloader = dataloaders_fixed_window_without_covariates["val"]
    test_dataloader = dataloaders_fixed_window_without_covariates["test"]

    early_stop_callback = EarlyStopping(
        monitor="val_loss", min_delta=1e-4, patience=1, verbose=False, mode="min"
    )

    logger = TensorBoardLogger(tmp_path)
    trainer = pl.Trainer(
        max_epochs=2,
        gradient_clip_val=0.1,
        callbacks=[early_stop_callback],
        enable_checkpointing=True,
        default_root_dir=tmp_path,
        limit_train_batches=2,
        limit_val_batches=2,
        limit_test_batches=2,
        logger=logger,
    )

    test_kan_num = 10

    net = NBeatsKAN.from_dataset(
        train_dataloader.dataset,
        learning_rate=0.15,
        log_gradient_flow=True,
        widths=[4, 4, 4],
        log_interval=1000,
        backcast_loss_ratio=1.0,
        num=test_kan_num,
        k=3,
    )
    net.size()
    try:
        trainer.fit(
            net,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
        )
        test_outputs = trainer.test(net, dataloaders=test_dataloader)
        assert len(test_outputs) > 0

        # check loading
        net = NBeatsKAN.load_from_checkpoint(
            trainer.checkpoint_callback.best_model_path
        )

        # check prediction
        net.predict(
            val_dataloader,
            fast_dev_run=True,
            return_index=True,
            return_decoder_lengths=True,
        )
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)
