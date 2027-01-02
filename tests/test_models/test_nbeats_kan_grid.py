"""Tests for NBeatsKAN grid updates and activation caching during training vs eval."""

import lightning.pytorch as pl
import torch

from pytorch_forecasting.layers._kan._kan_layer import KANLayer
from pytorch_forecasting.metrics import MAE
from pytorch_forecasting.models.nbeats import GridUpdateCallback, NBeatsKAN
from pytorch_forecasting.tests._data_scenarios import (
    dataloaders_fixed_window_without_covariates,
)


def test_nbeats_kan_update_grid_with_default_dropout():
    """update_kan_grid succeeds with default dropout > 0 and updates KAN layers."""
    model = NBeatsKAN(
        prediction_length=2,
        context_length=4,
        widths=[4, 4],
        num_blocks=[1, 1],
        num_block_layers=[3, 2],
        dropout=0.1,
        loss=MAE(),
    )
    model.train()
    x = torch.randn(6, 4)
    for block in model.net_blocks:
        # block.fc interleaves KANLayer and Dropout when dropout > 0
        assert any(not isinstance(layer, KANLayer) for layer in block.fc)
        assert len(block.outputs) == 0
        block(x)
        # len(outputs) must be len(fc) + 1 (no redundant duplicate)
        assert len(block.outputs) == len(block.fc) + 1

    grids_before = [
        layer.grid.detach().clone()
        for block in model.net_blocks
        for layer in [*block.fc, block.theta_b_fc]
        if isinstance(layer, KANLayer)
    ]

    model.update_kan_grid()

    for block in model.net_blocks:
        kan_layers = [
            layer
            for layer in [*block.fc, block.theta_b_fc]
            if isinstance(layer, KANLayer)
        ]
        assert len(kan_layers) == len(block.fc) // 2 + 2
        for layer in kan_layers:
            assert torch.isfinite(layer.grid).all()
            assert torch.isfinite(layer.coef).all()

    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            grids_before,
            [
                layer.grid.detach().clone()
                for block in model.net_blocks
                for layer in [*block.fc, block.theta_b_fc]
                if isinstance(layer, KANLayer)
            ],
            strict=True,
        )
    )


def test_nbeats_kan_eval_does_not_retain_outputs():
    """Eval forward pass must not clone/retain intermediate activations."""
    block = NBeatsKAN(
        prediction_length=2,
        context_length=4,
        widths=[4],
        num_blocks=[1],
        num_block_layers=[3],
        stack_types=["trend"],
        loss=MAE(),
    ).net_blocks[0]

    x = torch.randn(5, 4)
    block.train()
    block(x)
    assert len(block.outputs) == len(block.fc) + 1

    block.eval()
    with torch.no_grad():
        block(x)
    assert block.outputs == []

    # Calling update_kan_grid before any forward pass is also a safe no-op
    model = NBeatsKAN(
        prediction_length=2,
        context_length=4,
        widths=[4, 4],
        num_blocks=[1, 1],
        num_block_layers=[2, 2],
        loss=MAE(),
    )
    model.train()
    model.update_kan_grid()


def test_nbeats_kan_grid_update_callback_trainer_fit(tmp_path):
    """GridUpdateCallback works end-to-end with default NBeatsKAN (dropout=0.1)."""
    dataloaders = dataloaders_fixed_window_without_covariates()
    train_dl = dataloaders["train"]

    net = NBeatsKAN.from_dataset(
        train_dl.dataset,
        learning_rate=1e-2,
        widths=[4, 4],
        num_blocks=[1, 1],
        num_block_layers=[2, 2],
        num=5,
        k=3,
    )
    callback = GridUpdateCallback(update_interval=1)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        callbacks=[callback],
        limit_train_batches=2,
        limit_val_batches=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        default_root_dir=str(tmp_path),
    )
    trainer.fit(net, train_dataloaders=train_dl)
