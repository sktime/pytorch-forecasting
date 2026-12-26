"""Base D2 data module for v2 time series pipelines."""


#######################################################################################
# Disclaimer: This data-module is still work in progress and experimental, please
# use with care. This data-module is a basic skeleton of how the data-handling pipeline
# may look like in the future.
# This is D2 layer that will handle the preprocessing and data loaders.
# For now, this pipeline handles the simplest situation: The whole data can be loaded
# into the memory.
#######################################################################################

from abc import abstractmethod
import inspect
from typing import Any
from warnings import warn

from lightning.pytorch import LightningDataModule
import numpy as np
from sklearn.preprocessing import RobustScaler
import torch
from torch.utils.data import DataLoader, Dataset

from pytorch_forecasting.data._metadata import TimeSeriesMetadata
from pytorch_forecasting.data.encoders import (
    EncoderNormalizer,
    NaNLabelEncoder,
    TorchNormalizer,
)
from pytorch_forecasting.data.timeseries import TimeSeries
from pytorch_forecasting.utils._validation import _check_fractions, _check_type

NORMALIZER = TorchNormalizer | EncoderNormalizer | NaNLabelEncoder


def _series_split_sizes(n_series: int, fractions: tuple[float, ...]) -> list[int]:
    """Series counts for train, validation and test.

    A series is counted once. ``int(fraction * n_series)`` is zero when only
    a few series are available, which used to leave validation empty or copy
    one series into a later split. A positive fraction gets a series first
    if any remain. With three fractions, series still left over stay in test.
    """
    sizes = [int(fraction * n_series) for fraction in fractions]
    left = n_series - sum(sizes)
    for idx, fraction in enumerate(fractions):
        if left <= 0:
            break
        if fraction > 0 and sizes[idx] == 0:
            sizes[idx] = 1
            left -= 1
    if len(fractions) >= 3:
        sizes[-1] += left
        return sizes
    train = sizes[0] if sizes else 0
    validation = sizes[1] if len(sizes) > 1 else 0
    return [train, validation, left]


_WRAP_HINT = "Wrap the data frame first, e.g. TimeSeries(df, time=..., target=...)."

_EXPERIMENTAL_WARNING = (
    "{module_name} is part of an experimental rework of the "
    "pytorch-forecasting data layer, scheduled for release with v2.0.0. "
    "The API is not stable and may change without prior warning. "
    "For beta testing, but not for stable production use. "
    "Feedback and suggestions are very welcome in pytorch-forecasting issue 1736, "
    "https://github.com/sktime/pytorch-forecasting/issues/1736"
)


class BaseTimeSeriesDataModule(LightningDataModule):
    """Base Lightning datamodule for v2 time series pipelines (D2 layer).

    Parameters
    ----------
    time_series : TimeSeries, optional, default=None
        The input data. If ``None``, the module is a configuration only: it carries
        its parameters, and data is attached later with :meth:`with_data`.
    target_normalizer : normalizer, str, list, tuple, or None, default="auto"
        Target scaling. ``"auto"`` resolves to ``RobustScaler()``; subclasses may
        override :meth:`_coerce_target_normalizer` to change this.
    batch_size : int, default=32
        Batch size for all dataloaders.
    num_workers : int, default=0
        Worker count for all dataloaders.
    train_val_test_split : tuple of float, default=(0.7, 0.15, 0.15)
        Fractions of series for the train, validation and test split.
        Each series goes to one split. A split is left empty when there
        are not enough series for its fraction.
    add_relative_time_idx : bool, default=False
        Whether to add a relative time index feature.
    """

    def __init__(
        self,
        time_series: TimeSeries | None = None,
        target_normalizer: NORMALIZER
        | str
        | list[NORMALIZER]
        | tuple[NORMALIZER]
        | None = "auto",
        batch_size: int = 32,
        num_workers: int = 0,
        train_val_test_split: tuple[float, float, float] = (0.7, 0.15, 0.15),
        add_relative_time_idx: bool = False,
    ):
        super().__init__()

        self.time_series = time_series
        self.target_normalizer = target_normalizer
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_val_test_split = train_val_test_split
        self.add_relative_time_idx = add_relative_time_idx

        self._validate_init_params()

        self._init_kwargs = {
            name: getattr(self, name)
            for name in inspect.signature(type(self).__init__).parameters
            if name not in ("self", "time_series", "kwargs")
        }

        warn(
            _EXPERIMENTAL_WARNING.format(module_name=type(self).__name__),
            UserWarning,
            stacklevel=3,
        )

        self._target_normalizer = self._coerce_target_normalizer(target_normalizer)
        self._metadata = None

        self.train_windows = None
        self.val_windows = None
        self.test_windows = None
        self.predict_windows = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.predict_dataset = None

        # without data there is no schema, so column positions and target count
        # cannot be derived yet
        self.time_series_metadata = None
        self.n_targets = None
        self.categorical_indices = []
        self.continuous_indices = []
        if time_series is not None:
            self._bind_time_series()

    def _validate_init_params(self):
        """Check the constructor arguments.

        Raises
        ------
        TypeError
            If ``time_series`` is not a :class:`TimeSeries`.
        ValueError
            If ``train_val_test_split`` is not three non-negative fractions
            summing to at most 1.
        """
        _check_type(
            self.time_series,
            TimeSeries,
            "time_series",
            allow_none=True,
            hint=_WRAP_HINT,
        )
        _check_fractions(self.train_val_test_split, "train_val_test_split")

    def _coerce_target_normalizer(
        self,
        target_normalizer: NORMALIZER
        | str
        | list[NORMALIZER]
        | tuple[NORMALIZER]
        | None,
    ):
        """Resolve the ``target_normalizer`` argument to the object actually used."""
        if isinstance(target_normalizer, str) and target_normalizer.lower() == "auto":
            return RobustScaler()
        return target_normalizer

    def _bind_time_series(self):
        """Derive the schema-dependent state from the attached data.

        Subclasses extend via ``super()`` for checks that need the schema.
        """
        self.time_series_metadata = self.time_series.get_metadata()
        self.n_targets = len(self.time_series_metadata["cols"]["y"])
        self.categorical_indices, self.continuous_indices = (
            self._extract_feature_type_indices(self.time_series_metadata)
        )

    @staticmethod
    def _extract_feature_type_indices(time_series_metadata: TimeSeriesMetadata):
        """Positions of categorical and continuous columns within ``cols["x"]``."""
        categorical_indices = []
        continuous_indices = []
        for idx, col in enumerate(time_series_metadata["cols"]["x"]):
            if time_series_metadata["col_type"].get(col) == "C":
                categorical_indices.append(idx)
            else:
                continuous_indices.append(idx)
        return categorical_indices, continuous_indices

    def _check_has_data(self, action: str):
        """Raise if an operation needs data and none is attached.

        Parameters
        ----------
        action : str
            What was attempted, named in the error message.

        Raises
        ------
        RuntimeError
            If the module was constructed without data.
        """
        if self.time_series is None:
            raise RuntimeError(
                f"{type(self).__name__} was constructed without data, so "
                f"{action} is not available. Attach data with "
                "`.with_data(time_series)`, which returns a new module, or "
                "pass `time_series` to the constructor."
            )

    def with_data(self, data: TimeSeries) -> "BaseTimeSeriesDataModule":
        """Return a copy of this module holding ``data``.

        Parameters
        ----------
        data : TimeSeries
            The data to attach.

        Returns
        -------
        BaseTimeSeriesDataModule
            A new module of the same class, configured identically.

        Raises
        ------
        TypeError
            If ``data`` is not a :class:`TimeSeries`.
        """
        _check_type(data, TimeSeries, "data", hint=_WRAP_HINT)
        return type(self)(time_series=data, **self._init_kwargs)

    @property
    def metadata(self):
        """Shapes and key information the model needs, computed once.

        See the subclass's ``_prepare_metadata`` for the keys.
        """
        self._check_has_data("`metadata`")
        if self._metadata is None:
            self._metadata = self._prepare_metadata()
        return self._metadata

    @abstractmethod
    def _prepare_metadata(self):
        """Prepare metadata for model initialisation."""

    @abstractmethod
    def _inverse_transform_target(
        self,
        y: torch.Tensor | list[torch.Tensor],
        windows: list[tuple[int, int, int, int]],
    ) -> torch.Tensor | list[torch.Tensor]:
        """Map model outputs back to the units of the original target.

        ``prediction_columns`` calls this on the predict windows. A datamodule
        that normalizes the target undoes that normalization here. One that
        does not normalize the target returns ``y`` unchanged.

        Parameters
        ----------
        y : torch.Tensor or list of torch.Tensor
            Model outputs of shape ``(n_windows, prediction_length, ...)``, or a
            list with one such tensor per target.
        windows : list of tuple
            The windows ``y`` was predicted on, in the same order, as
            ``(series_idx, start_idx, enc_length, pred_length)``. Use them to
            look up per-series parameters, e.g. the group of each window for a
            ``GroupNormalizer``.

        Returns
        -------
        torch.Tensor or list of torch.Tensor
            ``y`` in the units of the original target, with the same shape and
            type as the input.
        """

    def prediction_columns(self, prediction: torch.Tensor | list[torch.Tensor]) -> dict:
        """Turn model outputs on the predict windows into labelled columns.

        Call it after ``setup("predict")`` and a model run over
        ``predict_dataloader()``. Each forecast step gets the group and time it
        belongs to, and the target normalizer fitted in ``fit`` is undone, so
        the values are in the units of the original target. Normalizers fitted
        per window, such as ``EncoderNormalizer``, are not undone.
        ``BaseForecaster.predict`` builds its result from these columns. Use the
        method directly when you run the model outside a forecaster.

        Parameters
        ----------
        prediction : torch.Tensor or list of torch.Tensor
            Model output for every predict window, in the order of
            ``predict_dataloader()``. Shape ``(n_windows, prediction_length)``
            for point forecasts, ``(n_windows, prediction_length, n_quantiles)``
            for quantiles. For several targets, a list with one tensor per
            target.

        Returns
        -------
        dict
            Columns with one entry per forecast step, i.e.
            ``n_windows * prediction_length`` entries.

            * ``"y"`` : the predictions, a tensor of shape
              ``(n_steps, n_outputs)``. With several targets or quantiles, all
              columns of the first target come first.
            * ``"time"`` : name of the time column of the data.
            * ``"t"`` : time of each step, with the type of the time column.
            * ``"groups"`` : dict from each group column of the data to its
              values.
            * ``"extra"`` : dict with ``"<time>_origin"``, the last time the
              model saw before forecasting the step. A step appears once per
              origin when windows overlap.
            * ``"actuals"`` : dict with one ``"<target>_actual"`` column per
              target, the observed target value of the step.

        Raises
        ------
        ValueError
            If ``prediction`` does not have one entry per predict window.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> import torch
        >>> from pytorch_forecasting.data import TimeSeries
        >>> from pytorch_forecasting.data.data_module import (
        ...     EncoderDecoderTimeSeriesDataModule,
        ... )
        >>> df = pd.DataFrame(
        ...     {
        ...         "store": np.repeat(["A", "B"], 20),
        ...         "time": np.tile(np.arange(20), 2),
        ...         "sales": np.arange(40, dtype=float),
        ...         "price": np.ones(40),
        ...     }
        ... )
        >>> ts = TimeSeries(
        ...     df, time="time", target="sales", group=["store"], num=["price"]
        ... )
        >>> dm = EncoderDecoderTimeSeriesDataModule(
        ...     time_series=ts, max_encoder_length=5, max_prediction_length=2
        ... )
        >>> dm.setup("predict")

        In practice ``prediction`` is the model output. Zeros stand in for it.

        >>> prediction = torch.zeros(len(dm.predict_windows), 2)
        >>> cols = dm.prediction_columns(prediction)
        >>> frame = pd.DataFrame(
        ...     {
        ...         **cols["groups"],
        ...         cols["time"]: cols["t"],
        ...         **cols["extra"],
        ...         **cols["actuals"],
        ...     }
        ... )
        >>> frame["forecast"] = cols["y"][:, 0].numpy()
        """
        windows = self.predict_windows
        first = prediction[0] if isinstance(prediction, (list, tuple)) else prediction
        if len(first) != len(windows):
            raise ValueError(
                f"`prediction` has {len(first)} windows, expected "
                f"{len(windows)}, one per predict window."
            )

        y = self._inverse_transform_target(prediction, windows)
        if isinstance(y, (list, tuple)):
            y = torch.stack(list(y), dim=2)
        y = y.reshape(y.shape[0] * y.shape[1], -1)

        data = self.time_series
        time = data._time
        groups, times, origins, y_true = self._window_rows(windows)
        targets = data.get_metadata()["cols"]["y"]
        return {
            "y": y,
            "time": time,
            "t": times,
            "groups": groups,
            "extra": {f"{time}_origin": origins},
            "actuals": {f"{c}_actual": y_true[:, i] for i, c in enumerate(targets)},
        }

    def _window_rows(self, windows: list) -> tuple:
        """Group values, time, origin and raw target of each forecast step.

        Parameters
        ----------
        windows : list of tuple
            One entry per window, ``(series_idx, start_idx, enc_length,
            pred_length)``.

        Returns
        -------
        tuple
            ``(groups, times, origins, y)``, one entry per forecast step.
            ``groups`` maps each group column to its values, ``origins`` holds
            the last encoder time of the window, and ``y`` has shape
            ``(n_steps, n_targets)``.
        """
        data = self.time_series
        series = {s: data[s] for s in {w[0] for w in windows}}

        w = np.asarray(windows, dtype=np.int64).reshape(-1, 4)
        rows = np.repeat(w[:, 0], w[:, 3])
        keys = [k if isinstance(k, tuple) else (k,) for k in data._group_ids]
        groups = {
            col: np.asarray([k[i] for k in keys])[rows]
            for i, col in enumerate(data._group)
        }

        steps = [(series[s], st + enc, pred) for s, st, enc, pred in windows]
        times = np.concatenate([x["t"][f : f + p] for x, f, p in steps])
        origins = np.repeat([x["t"][f - 1] for x, f, _ in steps], w[:, 3])
        y = torch.cat([x["y"][f : f + p] for x, f, p in steps]).numpy()
        return groups, times, origins, y.reshape(len(times), -1)

    @abstractmethod
    def _preprocess_data(self, series_idx) -> dict[str, Any]:
        """Preprocess one series into a cache dict.

        Parameters
        ----------
        series_idx : int or torch.Tensor
            The index of the time series data to be processed.

        Returns
        -------
        dict of features of series item.
            Suggested keys: ``features`` (categorical/continuous), ``target``,
            ``static``, ``group``, ``length``, ``time_mask``, ``cutoff_time``,
            ``times``, ``timestep``.
        """

    @abstractmethod
    def _build_dataset(self, indices: torch.Tensor) -> Dataset:
        """Wrap the windows over indices in a format-specific ``Dataset``.

        Parameters
        ----------
        indices : torch.Tensor
            Series indices for this split (train, val, test, or predict).
        """

    @staticmethod
    @abstractmethod
    def collate_fn(batch):
        """Stack samples from dataset into a model-ready batch.

        Parameters
        ----------
        batch : list of tuple[dict, target]
            Samples as returned by the processed dataset.

        Returns
        -------
        tuple[dict, target]
            Collated ``x`` dict and ``y`` (tensor or list of tensors for multivariate).
        """

    @abstractmethod
    def _create_windows(self, indices: torch.Tensor) -> list[tuple[int, int, int, int]]:
        """Generate sliding windows for training, validation, and testing.

        Parameters
        ----------
        indices : torch.Tensor
            The indices of the time series data to be processed.

        Returns
        -------
        list of tuple[int, int, int, int]
            Each tuple is ``(series_idx, start_idx, context_length, prediction_length)``
            Series shorter than context + prediction are skipped.
        """

    def _ensure_split(self):
        """Compute train/val/test series indices once and cache them.

        The order of series is fixed, so building another module on the same
        data produces the same split.
        """
        if hasattr(self, "_split_indices"):
            return

        total_series = len(self.time_series)
        generator = torch.Generator()
        generator.manual_seed(0)
        self._split_indices = torch.randperm(total_series, generator=generator)

        fractions = tuple(self.train_val_test_split)
        sizes = _series_split_sizes(total_series, fractions)
        train_end = sizes[0]
        val_end = train_end + sizes[1]
        self._train_indices = self._split_indices[:train_end]
        self._val_indices = self._split_indices[train_end:val_end]
        self._test_indices = self._split_indices[val_end : val_end + sizes[2]]

        missing = []
        split_names = ("train", "validation", "test")
        for name, fraction, size in zip(split_names, fractions, sizes):
            if fraction > 0 and size == 0:
                missing.append(name)
        if missing:
            warn(
                f"{total_series} series cannot fill {', '.join(missing)} "
                "without reusing a series, so those splits are left empty.",
                UserWarning,
                stacklevel=2,
            )

    def setup(self, stage: str | None = None):
        """Prepare the datasets for training, validation, testing, or prediction.

        Parameters
        ----------
        stage : Optional[str], default=None
            Specifies the stage of setup. Can be one of:
            - ``"fit"`` : Prepares training and validation datasets.
            - ``"test"`` : Prepares the test dataset.
            - ``"predict"`` : Prepares the dataset for inference.
            - ``None`` : Prepares ``fit`` datasets.
        """
        self._check_has_data("`setup`")
        if len(self.time_series) == 0:
            raise ValueError(
                "The time series dataset is empty. "
                "Please provide a non-empty dataset."
            )

        self._ensure_split()

        if stage is None or stage == "fit":
            if self.train_dataset is None:
                self.train_dataset = self._build_dataset(self._train_indices)
                self.val_dataset = self._build_dataset(self._val_indices)
                self.train_windows = self.train_dataset.windows
                self.val_windows = self.val_dataset.windows
        elif stage == "test":
            if self.test_dataset is None:
                self.test_dataset = self._build_dataset(self._test_indices)
                self.test_windows = self.test_dataset.windows
        elif stage == "predict":
            predict_indices = torch.arange(len(self.time_series))
            self.predict_dataset = self._build_dataset(predict_indices)
            self.predict_windows = self.predict_dataset.windows

    @property
    def train_shuffle(self) -> bool:
        """Whether the training dataloader shuffles."""
        return True

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=self.train_shuffle,
            collate_fn=self.collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )
