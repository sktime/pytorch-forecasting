import inspect
from pathlib import Path
import pickle
from typing import Any

from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, ModelSummary
from lightning.pytorch.core.datamodule import LightningDataModule
import torch
import yaml

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.models.base._base_object import _BasePtObject_v2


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


def _align_features_to_fitted(
    data: TimeSeries, fitted_datamodule: LightningDataModule
) -> TimeSeries:
    """Put ``data`` features in the column order the model was fitted with.

    ``TimeSeries.feature_cols`` follows the column order of the frame it was
    built from, so a prediction frame whose feature columns are permuted - same
    names, same values, different order - would otherwise feed the model its
    input channels in a different order than the one its weights were fitted
    with, silently changing every prediction.

    Parameters
    ----------
    data : TimeSeries
        The data to predict on.
    fitted_datamodule : LightningDataModule
        The datamodule fitted in ``fit``, holding the training data.

    Returns
    -------
    TimeSeries
        ``data`` itself when the order already matches, otherwise a copy whose
        frame has the fitted feature order.

    Raises
    ------
    ValueError
        If the feature columns of ``data`` are not the ones the model was
        fitted on.
    """
    fitted_data = getattr(fitted_datamodule, "time_series", None)
    if fitted_data is None:
        return data

    expected = list(fitted_data.feature_cols)
    present = list(data.feature_cols)
    if present == expected:
        return data

    missing = [col for col in expected if col not in present]
    unexpected = [col for col in present if col not in expected]
    if missing or unexpected:
        raise ValueError(
            "The feature columns of the prediction data do not match the ones "
            "the model was fitted on. "
            f"Missing: {missing}. Unexpected: {unexpected}. "
            f"Expected: {expected}. Got: {present}."
        )

    others = [col for col in data.data.columns if col not in present]
    frame = data.data[others + expected]

    future = data.data_future
    if future is not None:
        # a future frame may leave out unknown features, so only the fitted
        # features that it actually carries are moved into the fitted order
        future_features = [col for col in expected if col in future.columns]
        future_others = [col for col in future.columns if col not in future_features]
        future = future[future_others + future_features]

    # pass the resolved roles, not the arguments: when the caller omitted
    # ``target`` (or any other role), the rebuilt frame would otherwise infer
    # it again, from the new column order, and could resolve a different one
    return TimeSeries(
        frame,
        data_future=future,
        time=data._time,
        target=data._target,
        group=data._group,
        weight=data.weight,
        num=data._num,
        cat=data._cat,
        known=data._known,
        unknown=data._unknown,
        static=data._static,
    )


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

        self.model = None
        self.trainer_ = None
        self.datamodule_ = None
        self._is_fitted = False
        if self.ckpt_path:
            self._build_model(metadata=self.metadata)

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
                path = Path(ckpt_path).parent / auto_file_name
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

    def _build_model(self, metadata: dict):
        """Instantiates the model, either from a checkpoint or from config."""
        model_cls = self.get_cls()
        if self.ckpt_path:
            self.model = model_cls.load_from_checkpoint(
                self.ckpt_path, metadata=metadata, **self._loaded_model_cfg
            )
        else:
            self.model = model_cls(**self.model_cfg, metadata=metadata)

    def _build_datamodule(self, data: TimeSeries) -> LightningDataModule:
        """Attach ``data`` to the configured datamodule, with no fitted transforms."""
        dm = self.datamodule
        if dm is None:
            dm = self.get_datamodule_cls()(**self._loaded_datamodule_cfg)
        return dm.with_data(data)

    def _resolve_trainer(self, trainer: Trainer | None) -> Trainer:
        if trainer is not None:
            return trainer
        if self.trainer is None:
            return Trainer()
        return _clone_trainer(self.trainer)

    def _load_datamodule(self, data: TimeSeries) -> LightningDataModule:
        """Build the prediction datamodule, with the transforms fitted in ``fit``."""
        if self._is_fitted:
            data = _align_features_to_fitted(data, self.datamodule_)
            dm = self.datamodule_.with_data(data)
        else:
            dm = self._build_datamodule(data)
        dm.setup(stage="predict")
        return dm

    def _save_artifact(self, output_dir: Path):
        """Save all configuration artifacts."""
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(output_dir / "datamodule_cfg.pkl", "wb") as f:
            pickle.dump(self.datamodule_cfg, f)

        with open(output_dir / "model_cfg.pkl", "wb") as f:
            pickle.dump(self.model_cfg, f)

        if self.datamodule_ is not None and hasattr(self.datamodule_, "metadata"):
            with open(output_dir / "metadata.pkl", "wb") as f:
                pickle.dump(self.datamodule_.metadata, f)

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
        """
        self.datamodule_ = self._build_datamodule(data)

        # the model is built only here, because only now are its input
        # shapes known - they come from the metadata of the data module
        metadata = self.datamodule_.metadata
        self._build_model(metadata)

        self.trainer_ = self._resolve_trainer(trainer)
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
            checkpoint_cb = ModelCheckpoint(**default_ckpt_kwargs)
            self.trainer_.callbacks.append(checkpoint_cb)

        self.trainer_.fit(self.model, datamodule=self.datamodule_, **trainer_fit_kwargs)
        self._is_fitted = True
        if save_ckpt and checkpoint_cb:
            best_model_path = Path(checkpoint_cb.best_model_path)
            self._save_artifact(best_model_path.parent)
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
