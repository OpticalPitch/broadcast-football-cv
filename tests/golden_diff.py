"""Locate the first divergence between two detection tables."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _equal(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Element-wise exact equality, NaN equal to NaN."""
    x, y = a.to_numpy(), b.to_numpy()
    same = x == y
    if np.issubdtype(x.dtype, np.floating) and np.issubdtype(y.dtype, np.floating):
        same |= np.isnan(x) & np.isnan(y)
    return np.asarray(same, dtype=bool)


def _py(value: object) -> object:
    """NumPy scalars as Python values, so reprs read ``11.5`` not ``np.float64(11.5)``."""
    return value.item() if isinstance(value, np.generic) else value


def first_divergence(clip_id: str, expected: pd.DataFrame, actual: pd.DataFrame) -> str | None:
    """Describe the first difference, or return None if the tables are identical.

    Checks, in order: column names, dtypes, row count per frame_idx, then values
    row by row in the expected column order. No tolerance.
    """
    if list(actual.columns) != list(expected.columns):
        return f"{clip_id}: columns {list(actual.columns)} != expected {list(expected.columns)}"
    for col in expected.columns:
        if actual[col].dtype != expected[col].dtype:
            return f"{clip_id}: column {col} dtype {actual[col].dtype} != {expected[col].dtype}"

    exp_counts = expected.groupby("frame_idx").size()
    act_counts = actual.groupby("frame_idx").size()
    for frame in sorted(set(exp_counts.index) | set(act_counts.index)):
        n_exp, n_act = int(exp_counts.get(frame, 0)), int(act_counts.get(frame, 0))
        if n_exp != n_act:
            return f"{clip_id}: frame {frame} has {n_act} rows, expected {n_exp}"

    expected = expected.reset_index(drop=True)
    actual = actual.reset_index(drop=True)
    first: tuple[int, int] | None = None  # (row, column position)
    for pos, col in enumerate(expected.columns):
        bad = np.flatnonzero(~_equal(actual[col], expected[col]))
        if len(bad) and (first is None or bad[0] < first[0]):
            first = (int(bad[0]), pos)
    if first is None:
        return None
    row, pos = first
    col = expected.columns[pos]
    frame = _py(expected.at[row, "frame_idx"])
    return (
        f"{clip_id}: frame {frame}, column {col}, row {row} "
        f"(track_id {_py(expected.at[row, 'track_id'])}): "
        f"actual {_py(actual.at[row, col])!r} != expected {_py(expected.at[row, col])!r}"
    )
