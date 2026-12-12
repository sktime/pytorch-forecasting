"""Tests for the v1 ``BaseModel``."""

import lightning.pytorch as pl
from lightning.pytorch.callbacks import LambdaCallback

from pytorch_forecasting import TemporalFusionTransformer


def test_training_step_outputs_are_detached(dataloaders_with_covariates):
    """Logs kept in ``training_step_outputs`` must not retain the autograd graph.

    Regression test for the memory leak in #1884, fixed in #1924.
    """
    train_dataloader = dataloaders_with_covariates["train"]
    model = TemporalFusionTransformer.from_dataset(
        train_dataloader.dataset, hidden_size=4, hidden_continuous_size=2
    )
    grad_fns = []

    def record_grad_fns(trainer, pl_module, outputs, batch, batch_idx):
        # the list is cleared at the end of the epoch, so look at it after each batch.
        logs = pl_module.training_step_outputs
        grad_fns.append([log["loss"].grad_fn for log in logs])

    trainer = pl.Trainer(
        max_epochs=1,
        limit_train_batches=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        callbacks=[LambdaCallback(on_train_batch_end=record_grad_fns)],
    )
    trainer.fit(model, train_dataloaders=train_dataloader)

    assert grad_fns == [[None], [None, None]]
