"""Dataframe backend abstraction for the v2 data layer.

``TimeSeries`` accepts either a pandas or a polars DataFrame. Every
backend-specific operation is funnelled through a small
:class:`DataFrameBackend` interface so the rest of the pipeline only ever
sees numpy arrays and torch tensors. The user-supplied frame is never
converted - the backend only knows which functions to call.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd

try:
    import polars as pl
except ImportError:  # polars is an optional dependency
    pl = None


class DataFrameBackend(Protocol):
    """Operations ``TimeSeries`` needs from a dataframe.

    All row selection is *positional* (0-based row numbers), never by
    index label, because polars dataframes have no index.
    """

    def columns(self, df) -> list[str]:
        """Column names."""
        raise NotImplementedError

    def height(self, df) -> int:
        """Number of rows."""
        raise NotImplementedError

    def has_col(self, df, col: str) -> bool:
        """Whether ``col`` exists."""
        raise NotImplementedError

    def dtype_kind(self, df, col: str) -> str:
        """
        Pandas-style dtype kind:
            ``"f"``, ``"i"``, ``"u"``, ``"O"``, ``"b"``, ``"M"``.
        """
        raise NotImplementedError

    def group_positions(self, df, by) -> dict[Any, np.ndarray]:
        """Map each group key to the positional row indices of its rows.

        Keys are scalars for a single ``by`` column and tuples for
        multiple columns, matching ``pandas.DataFrame.groupby().groups``.
        """
        raise NotImplementedError

    def take(self, df, positions) -> Any:
        """Return the rows at ``positions`` (positional, same order)."""
        raise NotImplementedError

    def col_max(self, df, col: str):
        """Maximum value of column ``col``."""
        raise NotImplementedError

    def to_numpy(self, df, cols) -> np.ndarray:
        """Column values as numpy.

        ``cols`` may be a single column name (1-D result) or a list of
        names (2-D result, ``(n_rows, n_cols)``).
        """
        raise NotImplementedError

    def to_pandas(self, df) -> pd.DataFrame:
        """Convert to pandas. Identity for the pandas backend."""
        raise NotImplementedError


class PandasBackend:
    """pandas implementation, mirroring the original ``TimeSeries`` behaviour."""

    def columns(self, df) -> list[str]:
        return list(df.columns)

    def height(self, df) -> int:
        return len(df)

    def has_col(self, df, col: str) -> bool:
        return col in df.columns

    def dtype_kind(self, df, col: str) -> str:
        return df[col].dtype.kind

    def group_positions(self, df, by) -> dict[Any, np.ndarray]:
        # ``.indices`` yields positional indices, unlike ``.groups`` which
        # yields index labels. Keys match ``.groups`` exactly.
        return {key: np.asarray(idx) for key, idx in df.groupby(by).indices.items()}

    def take(self, df, positions) -> pd.DataFrame:
        return df.iloc[positions]

    def col_max(self, df, col: str):
        return df[col].max()

    def to_numpy(self, df, cols) -> np.ndarray:
        # str -> Series -> 1-D, list -> DataFrame -> 2-D
        return df[cols].to_numpy(copy=True)

    def to_pandas(self, df) -> pd.DataFrame:
        return df


class PolarsBackend:
    """polars implementation. Row selection is positional throughout."""

    _ROW_INDEX = "__ptf_row_index__"

    def columns(self, df) -> list[str]:
        return df.columns

    def height(self, df) -> int:
        return df.height

    def has_col(self, df, col: str) -> bool:
        return col in df.columns

    def dtype_kind(self, df, col: str) -> str:
        dtype = df.schema[col]
        if dtype.is_float():
            return "f"
        if dtype.is_integer():
            # pandas kind for unsigned ints is "u", which is not treated
            # as numeric by the "fi" inference - keep the same behaviour
            return "u" if str(dtype).startswith("UInt") else "i"
        if dtype == pl.Boolean:
            return "b"
        if dtype.is_temporal():
            return "M"
        # String, Categorical, Enum, nested, Decimal, ...
        return "O"

    def group_positions(self, df, by) -> dict[Any, np.ndarray]:
        by = [by] if isinstance(by, str) else list(by)
        keyed = (
            df.with_row_index(self._ROW_INDEX)
            .group_by(by)
            .agg(pl.col(self._ROW_INDEX))
            # pandas groupby sorts keys; match that ordering
            .sort(by)
        )
        groups = {}
        for row in keyed.iter_rows(named=True):
            key = row[by[0]] if len(by) == 1 else tuple(row[b] for b in by)
            groups[key] = np.asarray(row[self._ROW_INDEX], dtype=np.int64)
        return groups

    def take(self, df, positions):
        return df[np.asarray(positions, dtype=np.int64)]

    def col_max(self, df, col: str):
        return df[col].max()

    def to_numpy(self, df, cols) -> np.ndarray:
        if isinstance(cols, str):
            return df[cols].to_numpy()
        if len(cols) == 0:
            # ``select([])`` drops the row count; pandas keeps (n, 0)
            return np.empty((self.height(df), 0))
        return df.select(cols).to_numpy()

    def to_pandas(self, df) -> pd.DataFrame:
        return df.to_pandas()


def get_backend(df) -> DataFrameBackend:
    """Return the backend for ``df`` based on its type."""
    if isinstance(df, pd.DataFrame):
        return PandasBackend()
    if pl is not None and isinstance(df, pl.DataFrame):
        return PolarsBackend()
    raise TypeError(f"Expected a pandas or polars DataFrame, got {type(df).__name__}.")


def accepted_frame_types() -> tuple[type, ...]:
    """Frame types accepted by ``TimeSeries``, for ``_check_type``."""
    types: list[type] = [pd.DataFrame]
    if pl is not None:
        types.append(pl.DataFrame)
    return tuple(types)
