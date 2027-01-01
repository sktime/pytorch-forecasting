import copy
import inspect
from pathlib import Path
import pickle
from typing import Any

from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, ModelSummary
from lightning.pytorch.core.datamodule import LightningDataModule
from lightning.pytorch.trainer.states import TrainerStatus
import torch
import yaml

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.models.base._base_object import _BasePtObject_v2

_TRANSFORM_ARTIFACT_ATTRIBUTES = (
    "_target_normalizer",
    "_target_normalizer_fitted",
    "_scalers",
    "_feature_scalers_fitted",
    "time_series_metadata",
)


def _save_artifact_files(
    output_dir: Path,
    checkpoint_path: Path | None,
    model_cfg: dict[str, Any],
    datamodule: LightningDataModule | None,
    datamodule_cfg: dict[str, Any],
) -> None:
    """Save shared and checkpoint-specific configuration artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if datamodule is not None:
        if hasattr(datamodule, "_init_kwargs"):
            dm_cfg = datamodule._init_kwargs
        else:
            dm_cfg = dict(getattr(datamodule, "hparams", {}))
    else:
        dm_cfg = datamodule_cfg

    prefix = (
        f"{checkpoint_path.stem}_"
        if checkpoint_path is not None and checkpoint_path.name
        else ""
    )

    for filename, payload in (
        ("datamodule_cfg.pkl", dm_cfg),
        ("model_cfg.pkl", model_cfg),
    ):
        if prefix:
            with open(output_dir / f"{prefix}{filename}", "wb") as f:
                pickle.dump(payload, f)
        with open(output_dir / filename, "wb") as f:
            pickle.dump(payload, f)

    if datamodule is not None and hasattr(datamodule, "metadata"):
        if prefix:
            with open(output_dir / f"{prefix}metadata.pkl", "wb") as f:
                pickle.dump(datamodule.metadata, f)
        with open(output_dir / "metadata.pkl", "wb") as f:
            pickle.dump(datamodule.metadata, f)

    if datamodule is not None:
        transforms = {}
        for attr in _TRANSFORM_ARTIFACT_ATTRIBUTES:
            if hasattr(datamodule, attr):
                transforms[attr] = getattr(datamodule, attr)
        if transforms:
            transforms_path = (
                output_dir / f"{prefix}transforms.pkl"
                if prefix
                else output_dir / "transforms.pkl"
            )
            with open(transforms_path, "wb") as f:
                pickle.dump(transforms, f)


class _ArtifactWriter:
    """Picklable checkpoint artifact writer bound to a candidate datamodule."""

    def __init__(self, model_cfg: dict[str, Any], datamodule: LightningDataModule):
        self.model_cfg = model_cfg
        self.datamodule = datamodule

    def __call__(self, checkpoint_path: Path) -> None:
        _save_artifact_files(
            checkpoint_path.parent,
            checkpoint_path,
            self.model_cfg,
            self.datamodule,
            {},
        )


class _ArtifactModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that writes per-checkpoint forecaster artifacts on save."""

    def __init__(self, save_fn, **kwargs):
        super().__init__(**kwargs)
        self._save_fn = save_fn
        self._artifact_error: Exception | None = None

    def _save_checkpoint(self, trainer: Trainer, filepath: str) -> None:
        super()._save_checkpoint(trainer, filepath)
        if trainer.is_global_zero:
            try:
                self._save_fn(Path(filepath))
            except Exception as exc:
                if self._artifact_error is None:
                    self._artifact_error = exc

    def _remove_checkpoint(self, trainer: Trainer, filepath: str) -> None:
        super()._remove_checkpoint(trainer, filepath)
        checkpoint = Path(filepath)
        for suffix in (
            "datamodule_cfg.pkl",
            "model_cfg.pkl",
            "metadata.pkl",
            "transforms.pkl",
        ):
            checkpoint.with_name(f"{checkpoint.stem}_{suffix}").unlink(missing_ok=True)


def _clone_trainer(trainer: Trainer) -> Trainer:
    """Return a new ``Trainer`` configured like ``trainer``."""
    kwargs = {
        name: getattr(trainer, name)
        for name in inspect.signature(Trainer.__init__).parameters
        if name != "self" and hasattr(trainer, name)
    }
    kwargs.pop("accelerator")  # set through the strategy instance
    kwargs["logger"] = trainer.loggers or False
    callbacks = trainer.callbacks
    kwargs["enable_checkpointing"] = any(
        isinstance(c, ModelCheckpoint) for c in callbacks
    )
    kwargs["enable_progress_bar"] = trainer.progress_bar_callback is not None
    kwargs["enable_model_summary"] = any(isinstance(c, ModelSummary) for c in callbacks)
    return Trainer(**kwargs)


class BaseForecaster(_BasePtObject_v2):
    """
    Base forecaster class acting as a high-level wrapper for the ptf workflow.

    Parameters
    ----------
    trainer : lightning.Trainer, optional
        Each ``fit`` trains on a new trainer with this configuration. Defaults
        to ``Trainer()``.
    datamodule : LightningDataModule, optional
        A configured but data-less datamodule; ``fit`` attaches the data with
        ``with_data``. Defaults to ``get_datamodule_cls()()``, or to the
        ``datamodule_cfg.pkl`` saved next to ``ckpt_path`` if loading.
    ckpt_path : Union[str, Path], optional
        Path to the checkpoint from which to load the model. Defaults to None.
    """

    def __init__(
        self,
        trainer: Trainer | None = None,
        datamodule: Any = None,
        ckpt_path: str | Path | None = None,
    ):
        self.trainer = trainer
        self.datamodule = datamodule
        self.ckpt_path = ckpt_path
        super().__init__()

        self._loaded_datamodule_cfg = self._load_config(
            None, ckpt_path=self.ckpt_path, auto_file_name="datamodule_cfg.pkl"
        )
        self.metadata = self._load_config(
            None, ckpt_path=self.ckpt_path, auto_file_name="metadata.pkl"
        )
        self._loaded_model_cfg = self._load_config(
            None, ckpt_path=self.ckpt_path, auto_file_name="model_cfg.pkl"
        )
        self._loaded_transforms = self._load_checkpoint_transforms(self.ckpt_path)

        self.model = None
        self.trainer_ = None
        self.datamodule_ = None
        self._is_fitted = False
        if self.ckpt_path:
            self.model = self._build_model(metadata=self.metadata)

    @staticmethod
    def _load_config(
        config: dict | str | Path | None,
        ckpt_path: str | Path | None = None,
        auto_file_name: str | None = None,
    ) -> dict:
        """
        Loads configuration from a dictionary, YAML file, or Pickle file.
        """
        if config is None:
            if ckpt_path and auto_file_name:
                checkpoint = Path(ckpt_path)
                if checkpoint.name:
                    checkpoint_specific = checkpoint.with_name(
                        f"{checkpoint.stem}_{auto_file_name}"
                    )
                    if checkpoint_specific.exists():
                        with open(checkpoint_specific, "rb") as f:
                            return pickle.load(f)  # noqa : S301
                path = checkpoint.parent / auto_file_name
                if path.exists():
                    with open(path, "rb") as f:
                        return pickle.load(f)  # noqa : S301
            return {}

        if isinstance(config, dict):
            return config

        path = Path(config)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        suffix = path.suffix.lower()

        if suffix in [".yaml", ".yml"]:
            with open(path) as f:
                return yaml.safe_load(f) or {}

        elif suffix == ".pkl":
            with open(path, "rb") as f:
                return pickle.load(f)  # noqa: S301
        else:
            raise ValueError(
                f"Unsupported config format: {suffix}. Use .yaml, .yml, or .pkl"
            )

    @staticmethod
    def _load_checkpoint_transforms(ckpt_path: str | Path | None) -> dict:
        """Load checkpoint-specific transforms, falling back to legacy if safe."""
        if ckpt_path is None:
            return {}

        checkpoint = Path(ckpt_path)
        if checkpoint.name:
            checkpoint_transforms = checkpoint.with_name(
                f"{checkpoint.stem}_transforms.pkl"
            )
            if checkpoint_transforms.exists():
                return BaseForecaster._load_config(checkpoint_transforms)

        # Do not silently fall back to a shared legacy transforms.pkl if
        # checkpoint-specific artifacts exist in the directory (another fit's
        # stale transforms.pkl could belong to a different fit).
        has_sidecars = any(checkpoint.parent.glob("*_transforms.pkl"))
        if has_sidecars:
            return {}

        legacy_path = checkpoint.parent / "transforms.pkl"
        if not legacy_path.exists():
            return {}
        return BaseForecaster._load_config(legacy_path)

    @classmethod
    def get_cls(cls):
        """Get the underlying model class."""
        raise NotImplementedError("Subclasses must implement `get_cls`.")

    @classmethod
    def get_datamodule_cls(cls):
        """Get the underlying DataModule class."""
        raise NotImplementedError("Subclasses must implement `get_datamodule_cls`.")

    def get_model_params(self) -> dict[str, Any]:
        """Return the kwargs for ``get_cls()``, excluding ``metadata``."""
        raise NotImplementedError("Subclasses must implement `get_model_params`.")

    @property
    def model_cfg(self) -> dict[str, Any]:
        """Model kwargs, as passed to ``get_cls()``."""
        return self.get_model_params()

    @property
    def datamodule_cfg(self) -> dict[str, Any]:
        """Constructor kwargs of the datamodule, fitted one preferred."""
        dm = self.datamodule_ if self.datamodule_ is not None else self.datamodule
        if dm is None:
            return self._loaded_datamodule_cfg
        if hasattr(dm, "_init_kwargs"):
            return dm._init_kwargs
        return dict(getattr(dm, "hparams", {}))

    @classmethod
    def get_test_dataset_from(cls, **kwargs):
        """
        Creates and returns D1 TimeSeries dataSet objects for testing.
        """
        from pytorch_forecasting.tests._data_scenarios import (
            data_with_covariates_v2,
            make_datasets_v2,
        )

        raw_data = data_with_covariates_v2()

        datasets_info = make_datasets_v2(raw_data, **kwargs)

        return {
            "train": datasets_info["training_dataset"],
            "predict": datasets_info["validation_dataset"],
        }

    def _check_is_fitted(self, method_name: str | None = None):
        """Raise ``RuntimeError`` if ``fit`` has not been called."""
        if not self._is_fitted:
            caller = f"`{method_name}` " if method_name else ""
            raise RuntimeError(
                f"{type(self).__name__} is not fitted yet; {caller}requires "
                "`fit` to be called first."
            )

    def _build_model(self, metadata: dict, model_cfg: dict[str, Any] | None = None):
        """Instantiates the model, either from a checkpoint or from config."""
        model_cls = self.get_cls()
        if model_cfg is None:
            model_cfg = self._loaded_model_cfg if self.ckpt_path else self.model_cfg
        if self.ckpt_path:
            return model_cls.load_from_checkpoint(
                self.ckpt_path,
                metadata=metadata,
                **copy.deepcopy(model_cfg),
            )
        return model_cls(**copy.deepcopy(model_cfg), metadata=metadata)

    def _build_datamodule(self, data: TimeSeries) -> LightningDataModule:
        """Attach ``data`` to the configured datamodule, with no fitted transforms."""
        dm = self.datamodule
        if dm is None:
            dm = self.get_datamodule_cls()(**self._loaded_datamodule_cfg)
        return dm.with_data(data)

    @staticmethod
    def _required_transform_state(dm: LightningDataModule) -> list[str]:
        """Return fitted-state attributes needed by this datamodule's transforms."""
        required = []
        target_normalizer = getattr(dm, "_target_normalizer", None)
        target_scaler = getattr(target_normalizer, "_scaler", target_normalizer)
        target_config = getattr(dm, "target_normalizer", None)
        target_is_auto = (
            target_normalizer is None
            and isinstance(target_config, str)
            and target_config.lower() == "auto"
        )
        if hasattr(dm, "_target_normalizer_fitted") and (
            target_is_auto
            or (
                target_normalizer is not None
                and target_scaler is not None
                and (
                    getattr(target_normalizer, "is_multi", False)
                    or not getattr(target_normalizer, "fit_per_sequence", False)
                )
            )
        ):
            required.extend(("_target_normalizer", "_target_normalizer_fitted"))

        if hasattr(dm, "_feature_scalers_fitted") and any(
            getattr(scaler, "_scaler", scaler) is not None
            and not getattr(scaler, "fit_per_sequence", False)
            for scaler in getattr(dm, "_scalers", {}).values()
        ):
            required.extend(("_scalers", "_feature_scalers_fitted"))
        return required

    @staticmethod
    def _validate_checkpoint_datamodule(dm: LightningDataModule) -> None:
        """Ensure any global transforms needed for checkpoint prediction are fitted."""
        required = BaseForecaster._required_transform_state(dm)
        if "_target_normalizer_fitted" in required and not getattr(
            dm, "_target_normalizer_fitted", False
        ):
            raise RuntimeError(
                "Cannot predict from checkpoint: target normalizer is not fitted."
            )
        if "_feature_scalers_fitted" in required and not getattr(
            dm, "_feature_scalers_fitted", False
        ):
            raise RuntimeError(
                "Cannot predict from checkpoint: feature scalers are not fitted."
            )

    def _resolve_trainer(self, trainer: Trainer | None) -> Trainer:
        if trainer is not None:
            return trainer
        if self.trainer is None:
            return Trainer()
        return _clone_trainer(self.trainer)

    def _restore_checkpoint_datamodule(self, data: TimeSeries) -> LightningDataModule:
        """Build a datamodule from checkpoint config and restore fitted transforms."""
        dm = self.get_datamodule_cls()(**self._loaded_datamodule_cfg)
        required = self._required_transform_state(dm)
        if required and not self._loaded_transforms:
            raise RuntimeError(
                "Cannot predict from checkpoint without fitted transforms: "
                "'transforms.pkl' was not found next to the checkpoint. Pass a "
                "fitted `datamodule` or re-save the checkpoint with "
                "`fit(..., save_ckpt=True)`."
            )

        missing = [name for name in required if name not in self._loaded_transforms]
        if missing:
            raise RuntimeError(
                "Cannot predict from checkpoint: missing fitted transform "
                f"state {missing} in 'transforms.pkl'."
            )

        for attr, value in self._loaded_transforms.items():
            if hasattr(dm, attr):
                setattr(dm, attr, value)

        self._validate_checkpoint_datamodule(dm)

        return dm.with_data(data)

    def _load_datamodule(self, data: TimeSeries) -> LightningDataModule:
        """Build the prediction datamodule, with the transforms fitted in ``fit``."""
        if self._is_fitted:
            dm = self.datamodule_.with_data(data)
        elif self.ckpt_path and self.datamodule is None:
            dm = self._restore_checkpoint_datamodule(data)
        else:
            dm = self._build_datamodule(data)
        if self.ckpt_path and not self._is_fitted:
            self._validate_checkpoint_datamodule(dm)
        dm.setup(stage="predict")
        return dm

    def _save_artifact(
        self,
        output_dir: Path,
        checkpoint_path: Path | None = None,
        datamodule: LightningDataModule | None = None,
    ):
        """Save all configuration artifacts."""
        dm = datamodule if datamodule is not None else self.datamodule_
        _save_artifact_files(
            output_dir,
            checkpoint_path,
            self._loaded_model_cfg if self.ckpt_path else self.model_cfg,
            dm,
            self.datamodule_cfg,
        )

    def fit(
        self,
        data: TimeSeries,
        trainer: Trainer | None = None,
        save_ckpt: bool = True,
        ckpt_dir: str | Path = "checkpoints",
        ckpt_kwargs: dict[str, Any] | None = None,
        **trainer_fit_kwargs,
    ):
        """
        Fit the model to the training data.

        Parameters
        ----------
        data : TimeSeries
            The data to fit on. The datamodule splits it into training and
            validation data.
        trainer : lightning.Trainer, optional
            Used as-is for this call instead of a copy of the one given to
            ``__init__``. A trainer whose fit loop has already finished will
            not train again.
        save_ckpt : bool, default=True
            If True, save the best model checkpoint and the `datamodule_cfg`.
        ckpt_dir : Union[str, Path], default="checkpoints"
            Directory to save artifacts.
        ckpt_kwargs : dict, optional
            Keyword arguments passed to ``ModelCheckpoint``.
        **trainer_fit_kwargs :
            Additional keyword arguments passed to `trainer.fit()`.

        Returns
        -------
        Optional[Path]
            The path to the best model checkpoint if `save_ckpt=True`, else None.

        Notes
        -----
        If ``trainer.fit()`` raises during a refit, the previous fitted state is
        retained. If the first fit fails, the forecaster remains unfitted. If
        saving the artifacts fails after training succeeds, ``fit`` raises but
        the trained model remains published and marked as fitted.
        """
        datamodule = self._build_datamodule(data)

        # the model is built only here, because only now are its input
        # shapes known - they come from the metadata of the data module
        metadata = datamodule.metadata
        candidate_model_cfg = (
            self._loaded_model_cfg if self.ckpt_path else self.model_cfg
        )
        model = self._build_model(metadata, model_cfg=candidate_model_cfg)

        trainer_ = self._resolve_trainer(trainer)
        checkpoint_cb = None
        if save_ckpt:
            ckpt_dir = Path(ckpt_dir)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            default_ckpt_kwargs = {
                "dirpath": ckpt_dir,
                "filename": "best-{epoch}-{step}",
                "save_top_k": 1,
                "monitor": "val_loss",
                "mode": "min",
            }
            if ckpt_kwargs:
                default_ckpt_kwargs.update(ckpt_kwargs)
            checkpoint_cb = _ArtifactModelCheckpoint(
                save_fn=_ArtifactWriter(candidate_model_cfg, datamodule),
                **default_ckpt_kwargs,
            )
            trainer_.callbacks.append(checkpoint_cb)

        trainer_.fit(model, datamodule=datamodule, **trainer_fit_kwargs)
        if trainer_.state.status == TrainerStatus.INTERRUPTED:
            raise RuntimeError("fit was interrupted before training finished")
        self.datamodule_ = datamodule
        self.model = model
        self.trainer_ = trainer_
        self._is_fitted = True
        if checkpoint_cb and checkpoint_cb._artifact_error is not None:
            raise checkpoint_cb._artifact_error
        if save_ckpt and checkpoint_cb:
            best_model_path = Path(checkpoint_cb.best_model_path)
            if checkpoint_cb.best_model_path:
                expected_artifacts = [
                    best_model_path.with_name(f"{best_model_path.stem}_{suffix}")
                    for suffix in (
                        "datamodule_cfg.pkl",
                        "model_cfg.pkl",
                        "metadata.pkl",
                    )
                ]
                if any(
                    hasattr(datamodule, attr) for attr in _TRANSFORM_ARTIFACT_ATTRIBUTES
                ):
                    expected_artifacts.append(
                        best_model_path.with_name(
                            f"{best_model_path.stem}_transforms.pkl"
                        )
                    )
                missing_artifacts = [
                    path for path in expected_artifacts if not path.exists()
                ]
                if missing_artifacts:
                    missing_names = ", ".join(path.name for path in missing_artifacts)
                    raise FileNotFoundError(
                        f"Checkpoint artifacts are missing for {best_model_path}: "
                        f"{missing_names}"
                    )
            print(f"Artifacts saved in: {best_model_path.parent}")
            return best_model_path
        return None

    def predict(
        self,
        data: TimeSeries,
        mode: str = "prediction",
        return_info: list[str] | None = None,
        output_dir: str | Path | None = None,
        trainer: Trainer | None = None,
        **kwargs,
    ) -> TimeSeries | dict[str, torch.Tensor]:
        """
        Generate predictions by wrapping the model's predict method.


        Parameters
        ----------
        data : TimeSeries
            The data to predict on. If the datamodule has a target normalizer
            or scalers, the data is scaled with the ones fitted in ``fit``.
        mode : str
            The prediction mode ("prediction", "quantiles", or "raw").
        return_info : list of str, optional
            Extra model outputs to return with the prediction, e.g. ``"x"``,
            ``"y"``, ``"index"``. Stored in the ``info`` dict of the returned
            :class:`TimeSeries`, or as keys of the dict for ``mode="raw"``.
        output_dir : str or Path, optional
            If given, the result is also pickled to ``predictions.pkl`` there.
        trainer : lightning.Trainer, optional
            Trainer to predict with. Defaults to the trainer used in ``fit``.
        **kwargs :
            Passed on to the model's ``.predict()``, e.g. ``mode_kwargs``.

        Returns
        -------
        TimeSeries or dict of str to torch.Tensor or None
            For ``mode="prediction"`` and ``"quantiles"``, a :class:`TimeSeries`
            with one row per forecast step and values in the units of the
            original target. Its columns are

            * the group columns and the time column of ``data``.
            * the predictions, named after the targets when there is one
              column per target, else ``y0, y1, ...``.
            * ``<time>_origin``, the last time the model saw before forecasting
              the step. A step appears once per origin when windows overlap.
            * one ``<target>_actual`` column per target with the observed value,
              if ``return_info`` holds ``"y"``.

            The other ``return_info`` outputs are in its ``info`` dict, in the
            scaled space the model works in. For ``mode="raw"``, the model's
            output dict, also not rescaled.
        """
        if not self.ckpt_path:
            self._check_is_fitted("predict")

        if self.model is None:
            raise RuntimeError(
                "Model is not initialized. Call `fit` or pass `ckpt_path`."
            )

        dm = self._load_datamodule(data)
        predictions = self.model.predict(
            dm.predict_dataloader(),
            mode=mode,
            return_info=return_info,
            trainer=trainer if trainer is not None else self.trainer_,
            **kwargs,
        )
        if mode != "raw":
            cols = dm.prediction_columns(predictions["prediction"])
            info = {k: v for k, v in predictions.items() if k != "prediction"}
            extra = cols["extra"]
            if info.pop("y", None) is not None:
                extra.update(cols["actuals"])
            predictions = TimeSeries.from_tensors(
                {"y": cols["y"], "t": cols["t"]},
                time=cols["time"],
                metadata=data.get_metadata(),
                groups=cols["groups"],
                info=info,
                extra=extra,
            )

        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            output_file = output_path / "predictions.pkl"
            with open(output_file, "wb") as f:
                pickle.dump(predictions, f)
            print(f"Predictions saved to {output_file}")

        return predictions
