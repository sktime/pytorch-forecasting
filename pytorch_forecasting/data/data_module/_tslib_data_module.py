"""
Experimental data module for integrating `tslib` time series deep learning library.
"""

from collections.abc import Callable
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler
import torch
from torch.utils.data import Dataset

from pytorch_forecasting.adapters import ScalerAdapter
from pytorch_forecasting.data._metadata import TslibDataModuleMetadata
from pytorch_forecasting.data.data_module.base_data_module import (
    NORMALIZER,
    BaseTimeSeriesDataModule,
)
from pytorch_forecasting.data.encoders import (
    EncoderNormalizer,
    MultiNormalizer,
    NaNLabelEncoder,
    TorchNormalizer,
)
from pytorch_forecasting.data.timeseries._timeseries_v2 import TimeSeries
from pytorch_forecasting.utils._coerce import _coerce_to_dict
from pytorch_forecasting.utils._validation import _check_positive


class _TslibDataset(Dataset):
    """
    Dataset class for `tslib` time series dataset.

    Parameters
    ----------
    dataset : TimeSeries
        The time series dataset to be used for training and validation.
    data_module : TslibDataModule
        The data module that contains the metadata and other configurations for the
        dataset.
    windows: list[tuple[int, int, int, int]]
        A list of tuples where each tuple contains:
            - series_idx: Index of time series in the dataset
            - start_idx: Start index of the window
            - context_length: Length of the context/encoder window
            - prediction_length: Length of the prediction/decoder window
    add_relative_time_idx: bool
        Whether to add relative time index to the dataset.
    """

    def __init__(
        self,
        dataset: TimeSeries,
        data_module: "TslibDataModule",
        windows: list[tuple[int, int, int, int]],
        add_relative_time_idx: bool = False,
    ):
        self.dataset = dataset
        self.data_module = data_module
        self.windows = windows
        self.add_relative_time_idx = add_relative_time_idx

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """
        Get the processed dataset item at the given index.

        Parameters
        ----------
        idx : int
            The index of the dataset item to be retrieved.

        Returns
        -------
        x : dict[str, torch.Tensor]
            Dict containing processed inputs for the model, with the following keys:

            * ``history_cont`` : torch.Tensor of shape
                                    (context_length, n_history_cont_features)
                Continuous features for the encoder (historical data).
            * ``history_cat`` : torch.Tensor of shape
                                    (context_length, n_history_cat_features)
                Categorical features for the encoder (historical data).
            * ``future_cont`` : torch.Tensor of shape
                                    (prediction_length, n_future_cont_features)
                Known continuous features for the decoder (future data).
            * ``future_cat`` : torch.Tensor of shape
                                    (prediction_length, n_future_cat_features)
                Known categorical features for the decoder (future data).
            * ``history_length`` : torch.Tensor of shape (1,)
                Length of the encoder sequence.
            * ``future_length`` : torch.Tensor of shape (1,)
                Length of the decoder sequence.
            * ``history_mask`` : torch.Tensor of shape (context_length,)
                Boolean mask indicating valid encoder time points.
            * ``future_mask`` : torch.Tensor of shape (prediction_length,)
                Boolean mask indicating valid decoder time points.
            * ``groups`` : torch.Tensor of shape (1,)
                Group identifier for the time series instance.
            * ``history_time_idx`` : torch.Tensor of shape (context_length,)
                Time indices for the encoder sequence.
            * ``future_time_idx`` : torch.Tensor of shape (prediction_length,)
                Time indices for the decoder sequence.
            * ``prediction_start_idx`` : torch.Tensor of shape (1,)
                First position within the series that the future window predicts.
            * ``history_target`` : torch.Tensor of shape (context_length,)
                Historical target values for the encoder sequence.
            * ``future_target`` : torch.Tensor of shape (prediction_length,)
                Target values for the decoder sequence.
            * ``future_target_len`` : torch.Tensor of shape (1,)
                Length of the decoder target sequence.

            Optional fields, depending on dataset configuration:

            * ``history_relative_time_idx`` : torch.Tensor of shape (context_length,),
                                                optional
                Relative time indices for the encoder sequence, present if
                `add_relative_time_idx` is True.
            * ``future_relative_time_idx`` : torch.Tensor of shape (prediction_length,),
                                                optional
                Relative time indices for the decoder sequence, present if
                `add_relative_time_idx` is True.
            * ``static_categorical_features`` : torch.Tensor of shape
                                                (1, n_static_features), optional
                Static categorical features if available.
            * ``static_continuous_features`` : torch.Tensor of shape
                                                (1, n_static_features), optional
                Static continuous features if available.
            * ``target_scale`` : torch.Tensor of shape (1,), optional
                Scaling factor for the target values if provided by the dataset.

        y : torch.Tensor or list of torch.Tensor
            Target values for the decoder sequence.
            If ``n_targets`` > 1, a list of tensors each of shape (prediction_length,)
            is returned. Otherwise, a tensor of shape (prediction_length,) is returned.
        """

        series_idx, start_idx, context_length, prediction_length = self.windows[idx]

        processed_data = self.data_module._preprocess_data(series_idx)

        continuous_features = processed_data["features"]["continuous"]
        categorical_features = processed_data["features"]["categorical"]

        end_idx = start_idx + context_length + prediction_length
        history_indices = slice(start_idx, start_idx + context_length)
        future_indices = slice(start_idx + context_length, end_idx)

        positions = torch.arange(processed_data["target"].shape[0])

        metadata = self.data_module.metadata

        history_cont = continuous_features[history_indices]
        history_cat = categorical_features[history_indices]

        # EncoderNormalizer is fitted per history window; clone keeps the write local
        cont_scalers = self.data_module._cont_scalers
        if any(adapter.fit_per_sequence for _, adapter in cont_scalers):
            history_cont = history_cont.clone()
            for pos, adapter in cont_scalers:
                if adapter.fit_per_sequence:
                    history_cont[:, pos] = adapter.fit_transform_sequence(
                        history_cont[:, pos]
                    )

        future_cont = continuous_features[future_indices]
        future_cat = categorical_features[future_indices]

        known_features = set(metadata["feature_names"]["known"])
        continuous_feature_names = metadata["feature_names"]["continuous"]
        categorical_feature_names = metadata["feature_names"]["categorical"]

        # use masking to filter out known and unknown features.
        cont_known_mask = torch.tensor(
            [feat in known_features for feat in continuous_feature_names],
            dtype=torch.bool,
        )

        cat_known_mask = torch.tensor(
            [feat in known_features for feat in categorical_feature_names],
            dtype=torch.bool,
        )

        future_cont = (
            future_cont[:, cont_known_mask]
            if len(cont_known_mask) > 0
            else torch.zeros((future_cont.shape[0], 0))
        )  # noqa: E501
        future_cat = (
            future_cat[:, cat_known_mask]
            if len(cat_known_mask) > 0
            else torch.zeros((future_cat.shape[0], 0))
        )  # noqa: E501

        history_mask = (
            processed_data["time_mask"][history_indices]
            if "time_mask" in processed_data
            else torch.ones(context_length, dtype=torch.bool)
        )

        future_mask = (
            processed_data["time_mask"][future_indices]
            if "time_mask" in processed_data
            else torch.ones(prediction_length, dtype=torch.bool)
        )

        history_target = processed_data["target"][history_indices]
        future_target = processed_data["target"][future_indices]

        target_normalizer = self.data_module._target_normalizer
        if target_normalizer is not None and target_normalizer.fit_per_sequence:
            history_target = target_normalizer.fit_transform_sequence(history_target)

        x = {
            "history_cont": history_cont,
            "history_cat": history_cat,
            "future_cont": future_cont,
            "future_cat": future_cat,
            "history_length": torch.tensor(context_length),
            "future_length": torch.tensor(prediction_length),
            "history_mask": history_mask,
            "future_mask": future_mask,
            "groups": processed_data["group"],
            "history_time_idx": torch.arange(context_length),
            "future_time_idx": torch.arange(
                context_length, context_length + prediction_length
            ),
            "prediction_start_idx": positions[future_indices][:1],
            "history_target": history_target,
            "future_target": future_target,
            "future_target_len": torch.tensor(prediction_length),
        }

        if self.add_relative_time_idx:
            x["history_relative_time_idx"] = torch.arange(-context_length, 0)
            x["future_relative_time_idx"] = torch.arange(0, prediction_length)

        if processed_data["static"] is not None:
            static_features = processed_data["static"]
            if not isinstance(static_features, torch.Tensor):
                static_features = torch.tensor(static_features, dtype=torch.float32)
            static_features = static_features.flatten()

            static_feature_names = metadata["feature_names"]["static"]
            static_categorical_names = set(
                metadata["feature_names"]["static_categorical"]
            )

            static_categorical_indices = [
                idx
                for idx, name in enumerate(static_feature_names)
                if name in static_categorical_names
            ]
            static_continuous_indices = [
                idx
                for idx, name in enumerate(static_feature_names)
                if name not in static_categorical_names
            ]

            x["static_categorical_features"] = (
                static_features[static_categorical_indices].unsqueeze(0)
                if len(static_categorical_indices) > 0
                else torch.zeros((1, 0), dtype=static_features.dtype)
            )
            x["static_continuous_features"] = (
                static_features[static_continuous_indices].unsqueeze(0)
                if len(static_continuous_indices) > 0
                else torch.zeros((1, 0), dtype=static_features.dtype)
            )

        if "target_scale" in processed_data:
            x["target_scale"] = processed_data["target_scale"]

        y = processed_data["target"][future_indices]
        if self.data_module.n_targets > 1:
            y = [t.squeeze(-1) for t in torch.split(y, 1, dim=1)]
        else:
            y = y.squeeze(-1)

        return x, y


class TslibDataModule(BaseTimeSeriesDataModule):
    """
    Experimental data module for integrating `tslib` time series into
    PyTorch Forecasting.

    This module serves as the D2 layer for `tslib` models including transformer-based
    architectures like Informer, AutoFormer, TimeXer and other model deep learning model
    architectures.

    Parameters
    ----------
    time_series: TimeSeries, optional, default=None
        The input data. If ``None``, the module is a configuration only: it carries
        its parameters, and data is attached later with
        :meth:`with_data`, which reuses any transforms already fitted here.
    context_length: int
        The length of the context window for the model. This is the number of time steps
        used as input to the model.
    prediction_length: int
        The length of the prediction window for the model. This is the number of time
        steps to be predicted by the model.
    freq: str, default = "h"
        The frequency of the time series data. This is used to determine the time steps
        for the model.
    features: str = "MS"
        Feature combination mode:
          - "S": Single variable forecasting (target only)
          - "M": Multivariate forecasting, using all variables
          - "MS": Multivariate to single, using all variables to predict target
    add_relative_time_idx: bool =  False
        Whether to allow the relative time index to be used with the model.
    add_target_scales: bool = False
        Whether to add target scaling info.
    target_normalizer :
        Union[NORMALIZER, str, list[NORMALIZER], tuple[NORMALIZER], None],
         default="auto"
        Normalizer for the target variable. If "auto", uses `RobustScaler`.
    scalers : Optional[dict[str, Union[StandardScaler, RobustScaler, TorchNormalizer]]], default=None #noqa: E501
        Dictionary of feature scalers.
    shuffle : bool, default=True
        Whether to shuffle the data at every epoch.
    window_stride : int, default=1
        The stride for the sliding window. This is used to create overlapping windows
        for the data.
    batch_size : int, default=32
        Batch size for dataloader.
    num_workers : int, default=0
        Number of workers for dataloader.
    train_val_test_split : tuple, default=(0.7, 0.15, 0.15)
        Proportions for train, validation, and test dataset splits.
    collate_fn : Optional[callable], default=None
        Custom collate function for the dataloader.
    """  # noqa: E501

    def __init__(
        self,
        time_series: TimeSeries | None = None,
        context_length: int = 30,
        prediction_length: int = 1,
        freq: str = "h",
        add_relative_time_idx: bool = False,
        add_target_scales: bool = False,
        target_normalizer: NORMALIZER
        | str
        | list[NORMALIZER]
        | tuple[NORMALIZER]
        | None = None,
        scalers: dict[
            str, StandardScaler | RobustScaler | TorchNormalizer | EncoderNormalizer
        ]
        | None = None,  # noqa: E501
        shuffle: bool = True,
        window_stride: int = 1,
        batch_size: int = 32,
        num_workers: int = 0,
        train_val_test_split: tuple[float, float, float] = (0.7, 0.15, 0.15),
        collate_fn: Callable | None = None,
        **kwargs,
    ) -> None:
        self.time_series = time_series
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.freq = freq
        self.add_relative_time_idx = add_relative_time_idx
        self.add_target_scales = add_target_scales
        self.target_normalizer = target_normalizer
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_val_test_split = train_val_test_split
        self.scalers = scalers
        self.shuffle = shuffle
        self.window_stride = window_stride
        if collate_fn is not None:
            self.collate_fn = collate_fn
        self.kwargs = kwargs

        self._scalers = {
            k: ScalerAdapter(v) for k, v in _coerce_to_dict(scalers).items()
        }
        self._cont_scalers = []
        self._target_normalizer_fitted = False
        self._feature_scalers_fitted = False
        # "auto" and an explicit None both coerce to None, so remember which
        # one the user asked for: only "auto" gets resolved against the data.
        self._auto_normalizer = (
            isinstance(target_normalizer, str) and target_normalizer.lower() == "auto"
        )

        super().__init__(
            time_series=self.time_series,
            target_normalizer=self.target_normalizer,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            train_val_test_split=self.train_val_test_split,
            add_relative_time_idx=self.add_relative_time_idx,
        )
        self._init_kwargs.update(self.kwargs)

    def _coerce_target_normalizer(self, target_normalizer):
        """Wrap in a ``ScalerAdapter``.

        ``"auto"`` stays ``None`` until ``setup`` picks a normalizer from the
        training data, see :meth:`_resolve_target_normalizer`.
        """
        if isinstance(target_normalizer, str) and target_normalizer.lower() == "auto":
            return None
        if target_normalizer is None:
            return None
        if isinstance(target_normalizer, (tuple, list)):
            return ScalerAdapter(MultiNormalizer(list(target_normalizer)))
        return ScalerAdapter(target_normalizer)

    def _validate_init_params(self):
        """Check the constructor arguments.

        Raises
        ------
        TypeError
            If ``time_series`` is not a :class:`TimeSeries`.
        ValueError
            If a window length is not positive, ``window_stride`` is not
            positive, or ``train_val_test_split`` is not three non-negative
            fractions summing to 1.
        """
        super()._validate_init_params()
        _check_positive(self.context_length, "context_length")
        _check_positive(self.prediction_length, "prediction_length")
        _check_positive(self.window_stride, "window_stride")

    def _bind_time_series(self):
        """Derive the schema-dependent state from the attached data."""
        super()._bind_time_series()
        self._validate_indices()
        self._build_cont_scalers()

    @property
    def train_shuffle(self) -> bool:
        return self.shuffle

    def _validate_indices(self):
        """
        Validate that we have meaningful features for training.
        Raises warnings for missing features or indices.
        """

        has_continuous = self.continuous_indices and len(self.continuous_indices) > 0
        has_categorical = self.categorical_indices and len(self.categorical_indices) > 0
        has_targets = len(self.time_series_metadata.get("cols", {}).get("y", [])) > 0
        if not has_targets:
            raise ValueError(
                "No target variables found in the dataset. "
                "Cannot proceed with model training."
            )

        if not has_continuous and not has_categorical and has_targets:
            warnings.warn(
                "No continuous or categorical features found. "
                "Proceeding with pure univariate forecasting "
                "using target history only.",
                UserWarning,
            )
            return

        if not has_continuous:
            warnings.warn(
                "No continuous features found in the dataset. "
                "Some models (TimeXer) requires continuous features. "
                "Consider adding continuous featuresinto the dataset.",
                UserWarning,
            )

        if not has_categorical:
            warnings.warn(
                "No categorical features found in the dataset. "
                "This may limit the model capabilities and and restrict "
                "the usage to continuous features only.",
                UserWarning,
            )

    def _build_cont_scalers(self):
        """Pre-resolve continuous feature scalers to (position, adapter) pairs.

        The position is the column index inside the continuous feature block,
        i.e. the position within ``self.continuous_indices``, which is how the
        continuous tensor is laid out in ``_preprocess_data``.
        """
        names = self.time_series_metadata["cols"]["x"]
        self._cont_scalers = [
            (pos, self._scalers[names[orig_idx]])
            for pos, orig_idx in enumerate(self.continuous_indices)
            if names[orig_idx] in self._scalers
        ]

    def _get_group_dataframe(
        self, series_idx: int, n_timesteps: int
    ) -> pd.DataFrame | None:
        """Build a DataFrame with group columns for a given series.

        ``GroupNormalizer`` needs the group ids alongside the values it scales.

        Parameters
        ----------
        series_idx : int
            Index of the time series in the dataset.
        n_timesteps : int
            Number of timesteps to repeat the group values for.

        Returns
        -------
        pd.DataFrame or None
            DataFrame with group columns repeated for each timestep, or None if
            the dataset defines no group columns.
        """
        ts = self.time_series
        if not ts._group:
            return None

        group_id = ts._group_ids[series_idx]
        if not isinstance(group_id, tuple):
            group_id = (group_id,)

        group_data = {
            col: np.repeat(val, n_timesteps) for col, val in zip(ts._group, group_id)
        }
        return pd.DataFrame(group_data)

    def _prepare_metadata(self) -> TslibDataModuleMetadata:
        """
        Prepare metadata for `tslib` time series data module.

        Returns
        -------
        dict containing the following as keys:
            - feature_names: dict[str, list[str]]
                Dictionary of feature names for each feature type.
            - feature_indices: dict[str, list[int]]
                Dictionary of feature indices for each feature type.
            - n_features: dict[str, int]
                Dictionary of number of features for each feature type.
            - context_length: int
                Length of the context window for the model, as set in the data module.
            - prediction_length: int
                Length of the prediction window for the model, as set in the data
                module.
            - freq: str or None
            - features: str
                Feature combination mode.
        """
        ds_metadata = self.time_series_metadata

        feature_names = {
            "categorical": [],
            "continuous": [],
            "static": [],
            "known": [],
            "unknown": [],
            "target": [],
            "all": [],
        }

        feature_indices = {
            "categorical": [],
            "continuous": [],
            "static": [],
            "known": [],
            "unknown": [],
            "target": [],
        }

        cols = ds_metadata.get("cols", {})
        col_type = ds_metadata.get("col_type", {})
        col_known = ds_metadata.get("col_known", {})

        all_features = cols.get("x", [])
        static_features = cols.get("st", [])
        target_features = cols.get("y", [])

        if len(target_features) == 0:
            raise ValueError(
                "The time series dataset must have at least one target variable. "
                "Please provide a dataset with a target variable."
            )

        feature_names["all"] = list(all_features)
        feature_names["static"] = list(static_features)
        feature_names["target"] = list(target_features)

        for idx, col in enumerate(all_features):
            if col_type.get(col, "F") == "C":
                feature_names["categorical"].append(col)
                feature_indices["categorical"].append(idx)
            else:
                feature_names["continuous"].append(col)
                feature_indices["continuous"].append(idx)

            if col_known.get(col, "U") == "K":
                feature_names["known"].append(col)
                feature_indices["known"].append(idx)
            else:
                feature_names["unknown"].append(col)
                feature_indices["unknown"].append(idx)

        static_cat_names, static_cont_names = [], []
        for col in static_features:
            if col_type.get(col, "F") == "C":
                static_cat_names.append(col)
            else:
                static_cont_names.append(col)

        feature_indices["target"] = list(range(len(target_features)))

        feature_names["static_categorical"] = static_cat_names
        feature_names["static_continuous"] = static_cont_names

        n_features = {k: len(v) for k, v in feature_names.items()}

        # detect the feature mode - S/MS/M

        n_targets = n_features["target"]
        n_cont = n_features["continuous"]
        n_cat = n_features["categorical"]

        if n_targets == 1 and (n_cont + n_cat) == 0:
            self.features = "S"
        elif n_targets == 1 and (n_cont + n_cat) >= 1:
            self.features = "MS"
        elif n_targets > 1 and (n_cont + n_cat) > 0:
            self.features = "M"
        else:
            self.features = "M"

        return TslibDataModuleMetadata(
            feature_names=feature_names,
            feature_indices=feature_indices,
            n_features=n_features,
            context_length=self.context_length,
            prediction_length=self.prediction_length,
            freq=self.freq,
            features=self.features,
        )

    def _preprocess_data(self, series_idx: int) -> dict[str, Any]:
        """
        Process the the time series data at the given index, before feeding it
        to the `_TslibDataset` class.

        Parameters
        ----------
        series_idx : int
            The index of the time series data to be processed.

        Returns
        -------
        dict[str, torch.Tensor]
            A dictionary containing the processed data.

        Notes
        -----
        - The target data `y` and features `x` are converted to torch.float32 tensors.
        - The timepoints before the cutoff time are masked off.
        - Splits data into categorical and continuous features, which are grouped based on the indices.
        - Configured scalers are applied here; they are a no-op until fitted.
        """  # noqa: E501

        series = self.time_series[series_idx]
        if series is None:
            raise ValueError(
                f"series at index {series_idx} is None. Check the dataset."
            )
        target = series["y"]
        features = series["x"]
        timestep = series["t"]
        cutoff_time = series["cutoff_time"]

        mask_timestep = torch.tensor(timestep <= cutoff_time, dtype=torch.bool)

        if isinstance(target, torch.Tensor):
            target = target.detach().clone().float()
        else:
            target = torch.tensor(target, dtype=torch.float32)

        if isinstance(features, torch.Tensor):
            features = features.detach().clone().float()
        else:
            features = torch.tensor(features, dtype=torch.float32)

        categorical_features = (
            features[:, self.categorical_indices]
            if self.categorical_indices
            else torch.zeros((features.shape[0], 0))
        )

        continuous_features = (
            features[:, self.continuous_indices]
            if self.continuous_indices
            else torch.zeros((features.shape[0], 0))
        )

        # a no-op until setup("fit") has run
        continuous_features = self._normalize_features(continuous_features, series_idx)
        target = self._normalize_target(target, series_idx)

        res = {
            "features": {
                "categorical": categorical_features,
                "continuous": continuous_features,
            },
            "target": target,
            "static": series["st"],
            "group": series.get("group", torch.tensor([0])),
            "length": len(series),
            "time_mask": mask_timestep,
            "cutoff_time": cutoff_time,
            "timestep": timestep,
        }

        return res

    def _create_windows(self, indices: torch.Tensor) -> list[tuple[int, int, int, int]]:
        """
        Create windows for the data in the given indices, for training, testing
        and validation.

        Parameters
        ----------
        indices : torch.Tensor
            The indices of the time series data to be processed.

        Returns
        -------
        list[tuple[int, int, int, int]]
            A list of tuples where each tuple contains:
            - series_idx: Index of time series in the dataset
            - start_idx: Start index of the window
            - context_length: Length of the context/encoder window
            - prediction_length: Length of the prediction/decoder window
        """

        windows = []

        min_seq_length = self.context_length + self.prediction_length

        for idx in indices:
            series_idx = idx.item() if isinstance(idx, torch.Tensor) else idx
            sample = self.time_series[series_idx]
            sequence_length = len(sample["t"])

            if sequence_length < min_seq_length:
                continue

            effective_min_prediction_idx = self.context_length

            max_prediction_idx = sequence_length - self.prediction_length + 1

            if max_prediction_idx <= effective_min_prediction_idx:
                continue

            stride = self.window_stride

            for start_idx in range(
                0, max_prediction_idx - effective_min_prediction_idx, stride
            ):  # noqa: E501
                if start_idx + self.context_length + self.prediction_length <= (
                    sequence_length
                ):
                    windows.append(
                        (
                            series_idx,
                            start_idx,
                            self.context_length,
                            self.prediction_length,
                        )
                    )

        return windows

    def _compute_data_properties(self, train_indices: torch.Tensor) -> dict:
        """Scan training targets to determine per-target type, positivity, skewness.

        Returns
        -------
        dict with keys:
            - ``target_type``: dict[str, str]
                ``"categorical"`` or ``"real"`` per target.
            - ``target_positive``: dict[str, bool]
                True if all values are strictly positive.
            - ``target_skew``: dict[str, float]
                Pearson moment skewness.
        """
        target_names = self.time_series_metadata["cols"]["y"]
        col_type = self.time_series_metadata["col_type"]
        per_target = {name: [] for name in target_names}

        for idx in train_indices:
            sample = self.time_series[idx.item()]
            target = sample["y"]
            for i, name in enumerate(target_names):
                per_target[name].append(target[..., i] if target.ndim > 1 else target)

        target_type, target_positive, target_skew = {}, {}, {}

        for name in target_names:
            target_type[name] = "categorical" if col_type.get(name) == "C" else "real"

            valid_vals = torch.cat(per_target[name]).float()
            valid_vals = valid_vals[~torch.isnan(valid_vals)]

            if target_type[name] == "categorical" or valid_vals.numel() == 0:
                target_positive[name] = False
                target_skew[name] = 0.0
                continue

            target_positive[name] = bool((valid_vals > 0).all())
            mean = valid_vals.mean()
            std = valid_vals.std()
            target_skew[name] = (
                0.0 if std == 0 else float(((valid_vals - mean) ** 3).mean() / (std**3))
            )

        return {
            "target_type": target_type,
            "target_positive": target_positive,
            "target_skew": target_skew,
        }

    def _get_auto_normalizer(self, data_properties: dict) -> NORMALIZER:
        """Select a normalizer based on data properties and the current config.

        Mirrors ``EncoderDecoderTimeSeriesDataModule._get_auto_normalizer``, with
        ``context_length`` standing in for the encoder length, since ``tslib``
        windows have a fixed context length.
        """
        target_names = self.time_series_metadata["cols"]["y"]
        has_groups = bool(self.time_series._group)
        use_encoder_normalizer = self.context_length > 20

        normalizers = []
        for target in target_names:
            if data_properties["target_type"][target] == "categorical":
                if self.add_target_scales:
                    warnings.warn(
                        "Target scales will be only added for continuous targets",
                        UserWarning,
                    )
                normalizers.append(NaNLabelEncoder())
                continue

            if data_properties["target_positive"][target]:
                transformer = (
                    "log" if data_properties["target_skew"][target] > 2.5 else "relu"
                )
            else:
                transformer = None

            if use_encoder_normalizer:
                normalizers.append(EncoderNormalizer(transformation=transformer))
            elif has_groups:
                from pytorch_forecasting.data.encoders import GroupNormalizer

                normalizers.append(GroupNormalizer(transformation=transformer))
            else:
                normalizers.append(TorchNormalizer(transformation=transformer))

        return MultiNormalizer(normalizers) if self.n_targets > 1 else normalizers[0]

    def _resolve_target_normalizer(self, train_indices: torch.Tensor) -> None:
        """Resolve ``target_normalizer="auto"`` against the training data."""
        if not self._auto_normalizer or self._target_normalizer is not None:
            return
        data_properties = self._compute_data_properties(train_indices)
        self._target_normalizer = ScalerAdapter(
            self._get_auto_normalizer(data_properties)
        )

    def _fit_target_normalizer(self, train_indices):
        """Fit the target normalizer on the training targets only."""
        if self._target_normalizer is None or self._target_normalizer_fitted:
            return

        # a per-sequence normalizer has no global state to fit
        if (
            not self._target_normalizer.is_multi
            and self._target_normalizer.fit_per_sequence
        ):
            return

        targets = []
        groups = []
        for idx in train_indices:
            series_idx = idx.item()
            target = self.time_series[series_idx]["y"]
            targets.append(target)
            groups.append(self._get_group_dataframe(series_idx, len(target)))

        if not targets:
            return

        X = pd.concat(groups, ignore_index=True) if groups[0] is not None else None
        self._target_normalizer.fit(torch.cat(targets, dim=0), X)
        self._target_normalizer_fitted = True

    def _fit_scalers(self, train_indices):
        """Fit each named continuous-feature scaler on the training data only."""
        if not self._scalers or not self.continuous_indices:
            return
        names = self.time_series_metadata["cols"]["x"]
        for orig_idx in self.continuous_indices:
            name = names[orig_idx]
            if name not in self._scalers:
                continue
            adapter = self._scalers[name]
            if adapter.fit_per_sequence:
                # fit on each history window in ``__getitem__`` instead
                continue
            column = []
            groups = []
            for idx in train_indices:
                series_idx = idx.item()
                feature = self.time_series[series_idx]["x"][:, orig_idx]
                column.append(feature)
                groups.append(self._get_group_dataframe(series_idx, len(feature)))
            if not column:
                continue
            X = pd.concat(groups, ignore_index=True) if groups[0] is not None else None
            adapter.fit(torch.cat(column, dim=0), X)
        self._feature_scalers_fitted = True

    def _normalize_target(self, target, series_idx):
        """Apply the fitted target normalizer (no-op until fitted)."""
        if self._target_normalizer is None or not self._target_normalizer_fitted:
            return target
        if self._target_normalizer.fit_per_sequence:
            # handled per history window in ``_TslibDataset.__getitem__``
            return target
        X = self._get_group_dataframe(series_idx, target.shape[0])
        return self._target_normalizer.transform(target, X)

    def _normalize_features(self, continuous, series_idx):
        """Apply fitted continuous-feature scalers (no-op until fitted).

        Columns follow ``continuous_indices``; per-sequence scalers are skipped
        here and applied to the history window in ``_TslibDataset.__getitem__``.
        """
        if not self._feature_scalers_fitted or not self.continuous_indices:
            return continuous
        X = self._get_group_dataframe(series_idx, continuous.shape[0])
        out = continuous.clone()
        for pos, adapter in self._cont_scalers:
            if adapter.fit_per_sequence:
                continue
            out[:, pos] = adapter.transform(continuous[:, pos], X)
        return out

    def setup(self, stage: str | None = None) -> None:
        """Fit the target normalizer and feature scalers, then build datasets.

        See :meth:`BaseTimeSeriesDataModule.setup` for the stages. Deriving
        scaler parameters is a training-time step, so it only runs for ``fit``.
        """
        if stage is None or stage == "fit":
            self._check_has_data("`setup`")
            self._ensure_split()
            self._resolve_target_normalizer(self._train_indices)
            if not self._target_normalizer_fitted:
                self._fit_target_normalizer(self._train_indices)
            if not self._feature_scalers_fitted:
                self._fit_scalers(self._train_indices)
        super().setup(stage)

    def _build_dataset(self, indices: torch.Tensor) -> Dataset:
        return _TslibDataset(
            dataset=self.time_series,
            data_module=self,
            windows=self._create_windows(indices),
            add_relative_time_idx=self.add_relative_time_idx,
        )

    @staticmethod
    def collate_fn(batch):
        """
        Custom collate function for the dataloader.

        Parameters
        ----------
        batch: list[tuple[dict[str, Any]]]
            The batch of data to be collated.

        Returns
        -------
        tuple[dict[str, torch.Tensor], torch.Tensor or list of torch.Tensor]
            A tuple containing the collated data and the target variable.
            If the dataset has multiple targets, a list of tensors each of shape
            (batch_size, prediction_length,). Otherwise, a single tensor of shape
            (batch_size, prediction_length).
        """

        x_batch = {
            "history_cont": torch.stack([x["history_cont"] for x, _ in batch]),
            "history_cat": torch.stack([x["history_cat"] for x, _ in batch]),
            "future_cont": torch.stack([x["future_cont"] for x, _ in batch]),
            "future_cat": torch.stack([x["future_cat"] for x, _ in batch]),
            "history_length": torch.stack([x["history_length"] for x, _ in batch]),
            "future_length": torch.stack([x["future_length"] for x, _ in batch]),
            "history_mask": torch.stack([x["history_mask"] for x, _ in batch]),
            "future_mask": torch.stack([x["future_mask"] for x, _ in batch]),
            "groups": torch.stack([x["groups"] for x, _ in batch]),
            "history_time_idx": torch.stack([x["history_time_idx"] for x, _ in batch]),
            "future_time_idx": torch.stack([x["future_time_idx"] for x, _ in batch]),
            "prediction_start_idx": torch.stack(
                [x["prediction_start_idx"] for x, _ in batch]
            ),
            "history_target": torch.stack([x["history_target"] for x, _ in batch]),
            "future_target": torch.stack([x["future_target"] for x, _ in batch]),
            "future_target_len": torch.stack(
                [x["future_target_len"] for x, _ in batch]
            ),
        }

        if "target_scale" in batch[0][0]:
            x_batch["target_scale"] = torch.stack([x["target_scale"] for x, _ in batch])

        if "history_relative_time_idx" in batch[0][0]:
            x_batch["history_relative_time_idx"] = torch.stack(
                [x["history_relative_time_idx"] for x, _ in batch]
            )
            x_batch["future_relative_time_idx"] = torch.stack(
                [x["future_relative_time_idx"] for x, _ in batch]
            )

        if "static_categorical_features" in batch[0][0]:
            x_batch["static_categorical_features"] = torch.stack(
                [x["static_categorical_features"] for x, _ in batch]
            )
            x_batch["static_continuous_features"] = torch.stack(
                [x["static_continuous_features"] for x, _ in batch]
            )

        if isinstance(batch[0][1], list | tuple):
            num_targets = len(batch[0][1])
            y_batch = []
            for i in range(num_targets):
                target_tensors = [sample_y[i] for _, sample_y in batch]
                stacked_target = torch.stack(target_tensors)
                y_batch.append(stacked_target)
        else:
            y_batch = torch.stack([y for _, y in batch])
        return x_batch, y_batch
