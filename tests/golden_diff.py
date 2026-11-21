"""Locate the first divergence between two tables (detections, ball, pitch control)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def _equal(a: pd.Series, b: pd.Series, atol: float | None = None) -> np.ndarray:
    """Element-wise equality, NaN equal to NaN.

    Exact unless ``atol`` is given and both columns are float; then ``|a - b| <= atol``.
    A NaN against a number is never equal.
    """
    x, y = a.to_numpy(), b.to_numpy()
    floats = np.issubdtype(x.dtype, np.floating) and np.issubdtype(y.dtype, np.floating)
    if floats and atol is not None:
        with np.errstate(invalid="ignore"):
            same = np.abs(x - y) <= atol
    else:
        same = x == y
    if floats:
        same |= np.isnan(x) & np.isnan(y)
    return np.asarray(same, dtype=bool)


def _py(value: object) -> object:
    """NumPy scalars as Python values, so reprs read ``11.5`` not ``np.float64(11.5)``."""
    return value.item() if isinstance(value, np.generic) else value


def first_divergence(
    clip_id: str,
    expected: pd.DataFrame,
    actual: pd.DataFrame,
    atol: Mapping[str, float] | None = None,
) -> str | None:
    """Describe the first difference, or return None if the tables match.

    Checks, in order: column names, dtypes, row count per ``frame_idx`` (when the
    table has one), then values row by row in the expected column order.

    Args:
        clip_id: label for the message.
        expected: golden table.
        actual: table of the run.
        atol: absolute tolerance per float column. A column not named here, and every
            non-float column, is compared exactly. None compares everything exactly.
    """
    atol = atol or {}
    if list(actual.columns) != list(expected.columns):
        return f"{clip_id}: columns {list(actual.columns)} != expected {list(expected.columns)}"
    for col in expected.columns:
        if actual[col].dtype != expected[col].dtype:
            return f"{clip_id}: column {col} dtype {actual[col].dtype} != {expected[col].dtype}"

    if "frame_idx" in expected.columns:
        exp_counts = expected.groupby("frame_idx").size()
        act_counts = actual.groupby("frame_idx").size()
        for frame in sorted(set(exp_counts.index) | set(act_counts.index)):
            n_exp, n_act = int(exp_counts.get(frame, 0)), int(act_counts.get(frame, 0))
            if n_exp != n_act:
                return f"{clip_id}: frame {frame} has {n_act} rows, expected {n_exp}"
    elif len(actual) != len(expected):
        return f"{clip_id}: {len(actual)} rows, expected {len(expected)}"

    expected = expected.reset_index(drop=True)
    actual = actual.reset_index(drop=True)
    first: tuple[int, int] | None = None  # (row, column position)
    for pos, col in enumerate(expected.columns):
        bad = np.flatnonzero(~_equal(actual[col], expected[col], atol.get(col)))
        if len(bad) and (first is None or bad[0] < first[0]):
            first = (int(bad[0]), pos)
    if first is None:
        return None
    row, pos = first
    col = expected.columns[pos]
    where = []
    if "frame_idx" in expected.columns:
        where.append(f"frame {_py(expected.at[row, 'frame_idx'])}")
    where.append(f"column {col}")
    where.append(f"row {row}")
    if "track_id" in expected.columns:
        where[-1] += f" (track_id {_py(expected.at[row, 'track_id'])})"
    tol = f" (atol {atol[col]:g})" if col in atol else ""
    return (
        f"{clip_id}: {', '.join(where)}: "
        f"actual {_py(actual.at[row, col])!r} != expected {_py(expected.at[row, col])!r}{tol}"
    )


def max_abs_drift(expected: pd.DataFrame, actual: pd.DataFrame) -> dict[str, float]:
    """Largest absolute difference per float column, NaN pairs ignored.

    Only meaningful once ``first_divergence`` has passed (same columns and rows).
    """
    drift: dict[str, float] = {}
    for col in expected.columns:
        x, y = actual[col].to_numpy(), expected[col].to_numpy()
        if not (np.issubdtype(x.dtype, np.floating) and np.issubdtype(y.dtype, np.floating)):
            continue
        d = np.abs(x - y)
        d = d[~np.isnan(d)]
        drift[col] = float(d.max()) if len(d) else 0.0
    return drift


def rows_over(
    expected: pd.DataFrame, actual: pd.DataFrame, atol: Mapping[str, float]
) -> np.ndarray:
    """Rows where some column named in ``atol`` differs by more than its tolerance.

    Only meaningful once ``first_divergence`` has passed (same columns and rows).
    """
    over = np.zeros(len(expected), dtype=bool)
    for col, tol in atol.items():
        over |= ~_equal(
            actual[col].reset_index(drop=True), expected[col].reset_index(drop=True), tol
        )
    return over
