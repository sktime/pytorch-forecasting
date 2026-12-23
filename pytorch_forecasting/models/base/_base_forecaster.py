import copy
import inspect
from pathlib import Path
import pickle
from typing import Any

from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, ModelSummary
from lightning.pytorch.core.datamodule import LightningDataModule
import numpy as np
import torch
from torch.utils.data import DataLoader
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
        self._loaded_transforms = self._load_config(
            None, ckpt_path=self.ckpt_path, auto_file_name="transforms.pkl"
        )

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
            return model_cls.load_from_checkpoint(
                self.ckpt_path,
                metadata=metadata,
                **copy.deepcopy(self._loaded_model_cfg),
            )
        return model_cls(**copy.deepcopy(self.model_cfg), metadata=metadata)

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

    def _restore_checkpoint_datamodule(self, data: TimeSeries) -> LightningDataModule:
        """Build a datamodule from checkpoint config and restore fitted transforms."""
        if not self._loaded_transforms:
            raise RuntimeError(
                "Cannot predict from checkpoint without fitted transforms: "
                "'transforms.pkl' was not found next to the checkpoint. Pass a "
                "fitted `datamodule` or re-save the checkpoint with "
                "`fit(..., save_ckpt=True)`."
            )

        dm = self.get_datamodule_cls()(**self._loaded_datamodule_cfg)
        if hasattr(dm, "_target_normalizer_fitted"):
            required = (
                "_target_normalizer",
                "_target_normalizer_fitted",
                "_scalers",
                "_feature_scalers_fitted",
            )
            missing = [k for k in required if k not in self._loaded_transforms]
            if missing:
                raise RuntimeError(
                    "Cannot predict from checkpoint: missing fitted transform "
                    f"state {missing} in 'transforms.pkl'."
                )

        for attr, value in self._loaded_transforms.items():
            if hasattr(dm, attr):
                setattr(dm, attr, value)

        if (
            hasattr(dm, "_target_normalizer_fitted")
            and not dm._target_normalizer_fitted
        ):
            raise RuntimeError(
                "Cannot predict from checkpoint: loaded target normalizer is not "
                "fitted."
            )
        if (
            hasattr(dm, "_feature_scalers_fitted")
            and getattr(dm, "_scalers", None)
            and not dm._feature_scalers_fitted
        ):
            raise RuntimeError(
                "Cannot predict from checkpoint: loaded feature scalers are not "
                "fitted."
            )

        return dm.with_data(data)

    def _load_dataloader(self, data: TimeSeries) -> DataLoader:
        """Build the prediction dataloader, with the transforms fitted in ``fit``."""
        if self._is_fitted:
            dm = self.datamodule_.with_data(data)
        elif self.ckpt_path and self.datamodule is None:
            dm = self._restore_checkpoint_datamodule(data)
        else:
            dm = self._build_datamodule(data)
        dm.setup(stage="predict")
        return dm.predict_dataloader()

    @staticmethod
    def _to_timeseries(
        y: torch.Tensor | list[torch.Tensor],
        windows: list | None,
        metadata: Any | None,
        info: dict | None = None,
        label_targets: bool = True,
    ) -> TimeSeries:
        """Move the pred tensors to ``TimeSeries``.

        Parameters
        ----------
        y : torch.Tensor or list of torch.Tensor
            Model output tensor.
        windows : list of tuple, optional
            One entry per window, ``(series_idx, start_idx, encoder_length,
            prediction_length)``, as recorded by the prediction dataset. Used
            to label each row with its source series and time position. If
            ``None`` or its length differs from ``n_windows``, each window is
            labelled as its own series with a horizon-local time index.
        metadata : TimeSeriesMetadata or dict, optional
            Schema of the input data. Only ``metadata["cols"]["y"]`` is read,
            to name the output columns and the actual-value columns.
        info : dict, optional
            Extra per-window outputs. like ``y``, ``x`` etc.
        label_targets : bool, default=True
            Whether the last axis of ``y`` holds the targets, so the output
            columns take their names. Pass ``False`` when it does not, e.g. in
            quantile mode, so they fall back to ``y0, y1, ...``.

        Returns
        -------
        TimeSeries
            ``n_windows * prediction_length`` rows, one per forecast step, with
            ``metadata.is_prediction=True`` and columns:

            * ``_series`` : index of the source series (``series_idx`` of the
              window), also the ``group`` of the ``TimeSeries``.
            * ``_time_idx`` : position in that series,
            * one column per output, the targets of the ``TimeSeries``. Named
              after the targets in point mode when ``metadata`` is given, else
              ``y0, y1, ...``. With several targets and quantile outputs the
              columns are target-major, i.e. all quantiles of target 0, then
              all quantiles of target 1.
            * one ``<target>_actual`` column per target if ``info`` holds
              ``"y"``. These are not part of the schema, only of the frame.

            Values are in the space of the fitted target normalizer.
        """
        if isinstance(y, (list, tuple)):
            y = torch.stack(list(y), dim=2)
        n_windows, pred_len = y.shape[:2]

        if windows is None or len(windows) != n_windows:
            series = np.repeat(np.arange(n_windows), pred_len)
            t = np.tile(np.arange(pred_len), n_windows)
        else:
            series = np.repeat([w[0] for w in windows], pred_len)
            t = np.concatenate(
                [np.arange(s + enc, s + enc + pred_len) for _, s, enc, _ in windows]
            )

        info = dict(info or {})
        y_true = info.pop("y", None)
        ts = TimeSeries.from_tensors(
            {"y": y.reshape(n_windows * pred_len, -1), "t": torch.as_tensor(t)},
            metadata=metadata if label_targets else None,
            groups=series,
            info=info,
        )
        if y_true is not None and metadata is not None:
            if isinstance(y_true, (list, tuple)):
                y_true = torch.stack(list(y_true), dim=-1)
            y_true = y_true.reshape(n_windows * pred_len, -1).numpy()
            for i, col in enumerate(metadata["cols"]["y"]):
                ts.data[f"{col}_actual"] = y_true[:, i]
        return ts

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

        if self.datamodule_ is not None:
            transforms = {}
            for attr in (
                "_target_normalizer",
                "_target_normalizer_fitted",
                "_scalers",
                "_feature_scalers_fitted",
                "time_series_metadata",
            ):
                if hasattr(self.datamodule_, attr):
                    transforms[attr] = getattr(self.datamodule_, attr)
            if transforms:
                with open(output_dir / "transforms.pkl", "wb") as f:
                    pickle.dump(transforms, f)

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
        model = self._build_model(metadata)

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
            checkpoint_cb = ModelCheckpoint(**default_ckpt_kwargs)
            trainer_.callbacks.append(checkpoint_cb)

        trainer_.fit(model, datamodule=datamodule, **trainer_fit_kwargs)
        if trainer_.interrupted:
            raise KeyboardInterrupt("fit was interrupted before training finished")
        self.datamodule_ = datamodule
        self.model = model
        self.trainer_ = trainer_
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
            with ``metadata.is_prediction=True``, one row per forecast step and
            the ``return_info`` outputs in its ``info`` dict, except ``"y"``,
            which becomes one ``<target>_actual`` column per target in the
            frame. For ``mode="raw"``, the model's dict.

            Values are in the space of the fitted target normalizer; no inverse
            transform is applied yet.
        """
        if not self.ckpt_path:
            self._check_is_fitted("predict")

        if self.model is None:
            raise RuntimeError(
                "Model is not initialized. Call `fit` or pass `ckpt_path`."
            )

        dataloader = self._load_dataloader(data)
        predictions = self.model.predict(
            dataloader,
            mode=mode,
            return_info=return_info,
            trainer=trainer if trainer is not None else self.trainer_,
            **kwargs,
        )
        if mode != "raw":
            predictions = self._to_timeseries(
                predictions["prediction"],
                windows=getattr(dataloader.dataset, "windows", None),
                metadata=data.get_metadata(),
                info={k: v for k, v in predictions.items() if k != "prediction"},
                label_targets=mode == "prediction",
            )

        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            output_file = output_path / "predictions.pkl"
            with open(output_file, "wb") as f:
                pickle.dump(predictions, f)
            print(f"Predictions saved to {output_file}")

        return predictions
