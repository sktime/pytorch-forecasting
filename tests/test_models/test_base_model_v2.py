from unittest.mock import patch
import warnings

from lightning import Trainer
import pytest
import torch
from torch.utils.data import DataLoader

from pytorch_forecasting._registry import all_objects
from pytorch_forecasting.metrics import MAE
from pytorch_forecasting.models.base._base_model_v2 import BaseModel


class DummyModel(BaseModel):
    """Minimal concrete subclass for testing optimizer/scheduler wiring."""

    def __init__(self, **kwargs):
        kwargs.setdefault("loss", MAE())
        super().__init__(**kwargs)
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, x):
        return {"prediction": self.linear(x["x"])}


def _make_model(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return DummyModel(**kwargs)


class _DictDataset(torch.utils.data.Dataset):
    """Minimal dataset yielding ``({"x": tensor}, target)`` batches."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return {"x": self.x[idx]}, self.y[idx]


def _make_trainer(tmp_path, **kwargs) -> Trainer:
    defaults = {
        "max_epochs": 1,
        "limit_train_batches": 1,
        "accelerator": "cpu",
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "enable_checkpointing": False,
        "logger": False,
        "default_root_dir": str(tmp_path),
    }
    defaults.update(kwargs)
    return Trainer(**defaults)


def _large_grad_loader() -> DataLoader:
    x = torch.full((2, 1), 100.0)
    y = torch.full((2, 1), -100.0)
    return DataLoader(_DictDataset(x, y), batch_size=2)


# --- optimizer tests ---


def test_optimizer_generic_torch_optim_lookup():
    """Optimizer names not in the registry fall back to torch.optim by class name."""
    model = _make_model(optimizer="RMSprop", optimizer_params={"lr": 1e-3})
    cfg = model.configure_optimizers()
    assert isinstance(cfg["optimizer"], torch.optim.RMSprop)


def test_optimizer_callable():
    """Passing an optimizer class directly bypasses the registry lookup."""
    model = _make_model(optimizer=torch.optim.AdamW, optimizer_params={"lr": 1e-3})
    cfg = model.configure_optimizers()
    assert isinstance(cfg["optimizer"], torch.optim.AdamW)


@pytest.mark.parametrize(
    "bad_optimizer,match",
    [
        ("not_a_real_optimizer", "not supported"),
        (12345, "must be a string"),
    ],
)
def test_optimizer_invalid_input(bad_optimizer, match):
    """Invalid optimizer values raise ValueError with a descriptive message."""
    model = _make_model(optimizer=bad_optimizer)
    with pytest.raises(ValueError, match=match):
        model.configure_optimizers()


# --- scheduler tests ---


@pytest.mark.parametrize(
    "name,expected_cls",
    [
        ("reduce_lr_on_plateau", torch.optim.lr_scheduler.ReduceLROnPlateau),
        ("step_lr", torch.optim.lr_scheduler.StepLR),
        ("cosine_annealing", torch.optim.lr_scheduler.CosineAnnealingLR),
        (
            "cosine_annealing_warm_restarts",
            torch.optim.lr_scheduler.CosineAnnealingWarmRestarts,
        ),
    ],
)
def test_scheduler_registry_strings(name, expected_cls):
    """Each scheduler registry key resolves to the expected scheduler class."""
    sched_params = {"step_size": 10} if name == "step_lr" else {}
    if name == "cosine_annealing":
        sched_params["T_max"] = 50
    elif name == "cosine_annealing_warm_restarts":
        sched_params["T_0"] = 10
    model = _make_model(
        optimizer="adam",
        optimizer_params={"lr": 1e-3},
        lr_scheduler=name,
        lr_scheduler_params=sched_params,
    )
    cfg = model.configure_optimizers()
    if isinstance(cfg.get("lr_scheduler"), dict):
        sched = cfg["lr_scheduler"]["scheduler"]
    else:
        sched = cfg["lr_scheduler"]
    assert isinstance(sched, expected_cls)


def test_scheduler_invalid_string():
    """An unrecognised scheduler string raises ValueError."""
    model = _make_model(
        optimizer="adam",
        optimizer_params={"lr": 1e-3},
        lr_scheduler="bogus_scheduler",
    )
    with pytest.raises(ValueError, match="not supported"):
        model.configure_optimizers()


def test_reduce_lr_on_plateau_returns_monitor():
    """ReduceLROnPlateau config includes the monitor key required by Lightning."""
    model = _make_model(
        optimizer="adam",
        optimizer_params={"lr": 1e-3},
        lr_scheduler="reduce_lr_on_plateau",
    )
    cfg = model.configure_optimizers()
    assert "lr_scheduler" in cfg
    assert cfg["lr_scheduler"]["monitor"] == "val_loss"


def test_optimizer_instance():
    """A pre-built optimizer instance is passed through without modification."""
    model = _make_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    model.optimizer = opt
    cfg = model.configure_optimizers()
    assert cfg["optimizer"] is opt


def test_forecaster_linkage_all_v2_models():
    """Every v2 model resolves ``forecaster`` and drops v1 ``pkg``."""
    forecasters = all_objects(object_types="forecaster_pytorch_v2")
    assert len(forecasters) > 0
    for _, forecaster_cls in forecasters:
        model_cls = forecaster_cls.get_cls()
        assert model_cls.forecaster is forecaster_cls
        assert not hasattr(model_cls, "pkg")


# --- gradient clipping tests ---


def test_gradient_clip_defaults():
    """Default gradient clipping leaves clipping disabled with norm algorithm."""
    model = _make_model()
    assert model.gradient_clip_val is None
    assert model.gradient_clip_algorithm == "norm"


@pytest.mark.parametrize(
    "bad_val",
    [-0.1, -1, True, False, float("nan"), float("inf"), float("-inf"), "1.0"],
)
def test_gradient_clip_val_validation(bad_val):
    """Invalid gradient_clip_val raises ValueError."""
    with pytest.raises(ValueError, match="gradient_clip_val"):
        _make_model(gradient_clip_val=bad_val)


@pytest.mark.parametrize("zero_val", [0, 0.0])
def test_gradient_clip_val_zero_allowed(zero_val):
    """Zero gradient_clip_val is accepted to disable clipping."""
    model = _make_model(gradient_clip_val=zero_val)
    assert model.gradient_clip_val == zero_val


@pytest.mark.parametrize("bad_algo", ["invalid", "l2", "NORM", None])
def test_gradient_clip_algorithm_validation(bad_algo):
    """Invalid gradient_clip_algorithm raises ValueError."""
    with pytest.raises(ValueError, match="gradient_clip_algorithm"):
        _make_model(gradient_clip_algorithm=bad_algo)


def _capture_post_clip_grads(model: BaseModel, tmp_path, **trainer_kwargs):
    """Run one training step and return gradient tensors after clipping."""
    captured = []
    orig_step = torch.optim.SGD.step

    def spy_step(self_opt, closure=None):
        loss = closure() if closure is not None else None
        captured.append(
            [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
        )
        orig_step(self_opt)
        return loss

    trainer = _make_trainer(tmp_path, **trainer_kwargs)
    with patch.object(torch.optim.SGD, "step", spy_step):
        trainer.fit(model, train_dataloaders=_large_grad_loader())
    assert len(captured) == 1
    return captured[0]


def test_gradient_clip_default_leaves_gradients_unclipped(tmp_path):
    """With gradient_clip_val=None, gradients are not clipped."""
    model = _make_model(optimizer="sgd", optimizer_params={"lr": 0.0})
    grads = _capture_post_clip_grads(model, tmp_path)
    total_norm = torch.norm(torch.stack([g.norm(2) for g in grads]), 2).item()
    assert total_norm > 50.0


def test_gradient_clip_norm_clips_during_fit(tmp_path):
    """Model gradient_clip_val with 'norm' clips gradient L2 norm during fit."""
    clip_val = 0.5
    model = _make_model(
        optimizer="sgd",
        optimizer_params={"lr": 0.0},
        gradient_clip_val=clip_val,
        gradient_clip_algorithm="norm",
    )
    grads = _capture_post_clip_grads(model, tmp_path)
    total_norm = torch.norm(torch.stack([g.norm(2) for g in grads]), 2).item()
    assert total_norm <= clip_val + 1e-5


def test_gradient_clip_value_clips_during_fit(tmp_path):
    """Model gradient_clip_val with 'value' clips gradient elements during fit."""
    clip_val = 0.25
    model = _make_model(
        optimizer="sgd",
        optimizer_params={"lr": 0.0},
        gradient_clip_val=clip_val,
        gradient_clip_algorithm="value",
    )
    grads = _capture_post_clip_grads(model, tmp_path)
    max_abs = max(g.abs().max().item() for g in grads)
    assert max_abs <= clip_val + 1e-5


def test_trainer_gradient_clip_overrides_model_without_double_clipping(tmp_path):
    """Trainer gradient_clip_val overrides model value and clips only once."""
    model = _make_model(
        optimizer="sgd",
        optimizer_params={"lr": 0.0},
        gradient_clip_val=5.0,
        gradient_clip_algorithm="value",
    )
    calls = []
    orig_clip = model.clip_gradients

    def spy_clip(optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        calls.append((gradient_clip_val, gradient_clip_algorithm))
        return orig_clip(
            optimizer,
            gradient_clip_val=gradient_clip_val,
            gradient_clip_algorithm=gradient_clip_algorithm,
        )

    trainer = _make_trainer(
        tmp_path, gradient_clip_val=0.2, gradient_clip_algorithm="norm"
    )
    with patch.object(model, "clip_gradients", side_effect=spy_clip):
        trainer.fit(model, train_dataloaders=_large_grad_loader())

    assert calls == [(0.2, "norm")]


def test_trainer_zero_gradient_clip_overrides_model(tmp_path):
    """Trainer(gradient_clip_val=0) takes precedence and calls clip_gradients once."""
    model = _make_model(
        optimizer="sgd",
        optimizer_params={"lr": 0.0},
        gradient_clip_val=0.5,
        gradient_clip_algorithm="norm",
    )
    calls = []
    orig_clip = model.clip_gradients

    def spy_clip(optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        calls.append((gradient_clip_val, gradient_clip_algorithm))
        return orig_clip(
            optimizer,
            gradient_clip_val=gradient_clip_val,
            gradient_clip_algorithm=gradient_clip_algorithm,
        )

    trainer = _make_trainer(tmp_path, gradient_clip_val=0)
    with patch.object(model, "clip_gradients", side_effect=spy_clip):
        trainer.fit(model, train_dataloaders=_large_grad_loader())

    assert calls == [(0, None)]


def test_model_gradient_clip_rejected_under_deepspeed():
    """Model-level positive gradient_clip_val fails loudly under DeepSpeed."""
    from types import SimpleNamespace

    from lightning.pytorch.plugins.precision.deepspeed import DeepSpeedPrecision

    model = _make_model(gradient_clip_val=0.5, gradient_clip_algorithm="norm")
    plugin = DeepSpeedPrecision.__new__(DeepSpeedPrecision)
    fake_trainer = SimpleNamespace(
        precision_plugin=plugin,
        gradient_clip_val=None,
        gradient_clip_algorithm=None,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    with patch.object(type(model), "trainer", new=property(lambda self: fake_trainer)):
        model._trainer = fake_trainer
        with pytest.raises(ValueError, match="DeepSpeed"):
            model.configure_gradient_clipping(optimizer)

        # gradient_clip_val=0 disables clipping, matching DeepSpeed's default.
        model.gradient_clip_val = 0
        model.configure_gradient_clipping(optimizer)


def test_trainer_gradient_clip_algorithm_overrides_model_without_error(tmp_path):
    """Trainer(gradient_clip_algorithm=...) overrides model algo when val is None."""
    model = _make_model(
        optimizer="sgd",
        optimizer_params={"lr": 0.0},
        gradient_clip_val=0.4,
        gradient_clip_algorithm="value",
    )
    calls = []
    orig_clip = model.clip_gradients

    def spy_clip(optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        calls.append((gradient_clip_val, gradient_clip_algorithm))
        return orig_clip(
            optimizer,
            gradient_clip_val=gradient_clip_val,
            gradient_clip_algorithm=gradient_clip_algorithm,
        )

    trainer = _make_trainer(tmp_path, gradient_clip_algorithm="norm")
    with patch.object(model, "clip_gradients", side_effect=spy_clip):
        trainer.fit(model, train_dataloaders=_large_grad_loader())

    assert calls == [(0.4, "norm")]


def test_gradient_clip_checkpoint_roundtrip(tmp_path):
    """Checkpoint save/load preserves gradient clipping config and allows override."""
    ckpt_path = tmp_path / "model.ckpt"
    model = _make_model(
        optimizer="sgd",
        optimizer_params={"lr": 0.01},
        gradient_clip_val=0.75,
        gradient_clip_algorithm="value",
    )
    trainer = _make_trainer(tmp_path)
    trainer.fit(model, train_dataloaders=_large_grad_loader())
    trainer.save_checkpoint(ckpt_path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        reloaded = DummyModel.load_from_checkpoint(ckpt_path)
    assert reloaded.gradient_clip_val == 0.75
    assert reloaded.gradient_clip_algorithm == "value"
    assert reloaded.hparams["gradient_clip_val"] == 0.75
    assert reloaded.hparams["gradient_clip_algorithm"] == "value"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        overridden = DummyModel.load_from_checkpoint(
            ckpt_path, gradient_clip_val=0.1, gradient_clip_algorithm="norm"
        )
    assert overridden.gradient_clip_val == 0.1
    assert overridden.gradient_clip_algorithm == "norm"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        disabled = DummyModel.load_from_checkpoint(ckpt_path, gradient_clip_val=None)
    assert disabled.gradient_clip_val is None
    assert disabled.gradient_clip_algorithm == "value"


def test_dlinear_checkpoint_roundtrip_preserves_gradient_clip(tmp_path):
    """Subclasses that drop ``**kwargs`` still restore gradient clipping config."""
    from pytorch_forecasting.models.dlinear._dlinear_v2 import DLinear

    metadata = {
        "context_length": 4,
        "prediction_length": 2,
        "feature_indices": {
            "continuous": [0],
            "categorical": [],
            "known": [],
            "unknown": [0],
            "target": [0],
        },
        "n_features": {
            "continuous": 1,
            "categorical": 0,
            "static_categorical": 0,
            "static_continuous": 0,
            "target": 1,
        },
        "feature_names": {},
        "features": "S",
    }
    ckpt_path = tmp_path / "dlinear.ckpt"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = DLinear(loss=MAE(), moving_avg=3, individual=False, metadata=metadata)
    model.gradient_clip_val = 0.4
    model.gradient_clip_algorithm = "value"

    x = {
        "history_cont": torch.ones(2, 4, 1),
        "target": torch.zeros(2, 2, 1),
    }
    y = torch.zeros(2, 2, 1)

    class _DLinearDictDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return {"history_cont": x["history_cont"][idx]}, y[idx]

    trainer = _make_trainer(tmp_path)
    loader = DataLoader(_DLinearDictDataset(), batch_size=2)
    trainer.fit(model, train_dataloaders=loader)
    trainer.save_checkpoint(ckpt_path)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        reloaded = DLinear.load_from_checkpoint(
            ckpt_path, loss=MAE(), metadata=metadata
        )
    assert reloaded.gradient_clip_val == 0.4
    assert reloaded.gradient_clip_algorithm == "value"
    assert reloaded.hparams["gradient_clip_val"] == 0.4
    assert reloaded.hparams["gradient_clip_algorithm"] == "value"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="gradient_clip_val"):
            DLinear.load_from_checkpoint(
                ckpt_path, loss=MAE(), metadata=metadata, gradient_clip_val=-1
            )
