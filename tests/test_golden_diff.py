import numpy as np
import pandas as pd
from golden_diff import first_divergence, max_abs_drift, rows_over


def _table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frame_idx": [1, 1, 2, 3],
            "track_id": [4, 5, 4, -2],
            "x_m": [1.0, 2.0, 3.0, 4.0],
            "hsv_h": [10.0, 11.0, 12.0, np.nan],
        }
    )


def test_identical_tables_with_nan() -> None:
    assert first_divergence("c", _table(), _table()) is None


def test_reports_earliest_row_then_column_order() -> None:
    actual = _table()
    actual.loc[2, "x_m"] = 3.0000000000000004
    actual.loc[1, "hsv_h"] = 11.5
    assert first_divergence("c", _table(), actual) == (
        "c: frame 1, column hsv_h, row 1 (track_id 5): actual 11.5 != expected 11.0"
    )


def test_reports_row_count_per_frame() -> None:
    actual = _table().drop(index=1)
    assert first_divergence("c", _table(), actual) == "c: frame 1 has 1 rows, expected 2"


def test_reports_dtype() -> None:
    actual = _table().astype({"track_id": "int32"})
    assert first_divergence("c", _table(), actual) == ("c: column track_id dtype int32 != int64")


ATOL = {"x_m": 1e-4}


def test_drift_within_tolerance_passes() -> None:
    actual = _table()
    actual.loc[2, "x_m"] += 9e-5
    assert first_divergence("c", _table(), actual, ATOL) is None


def test_drift_above_tolerance_is_reported() -> None:
    actual = _table()
    actual.loc[2, "x_m"] = 3.0002
    assert first_divergence("c", _table(), actual, ATOL) == (
        "c: frame 2, column x_m, row 2 (track_id 4): actual 3.0002 != expected 3.0 (atol 0.0001)"
    )


def test_float_column_not_in_the_map_stays_exact() -> None:
    actual = _table()
    actual.loc[0, "hsv_h"] = 10.000000000000002
    assert first_divergence("c", _table(), actual, ATOL) is not None


def test_nan_against_a_number_fails_with_tolerance() -> None:
    expected = _table()
    actual = _table()
    actual.loc[0, "x_m"] = np.nan
    assert first_divergence("c", expected, actual, ATOL) is not None
    assert first_divergence("c", actual, actual.copy(), ATOL) is None


def test_integer_columns_ignore_the_map() -> None:
    actual = _table()
    actual.loc[1, "track_id"] = 6
    assert first_divergence("c", _table(), actual, {"track_id": 10.0}) is not None


def test_table_without_frame_or_track_column() -> None:
    expected = pd.DataFrame({"x_pitch": [24.0], "n_raw_detections": [3]})
    actual = expected.copy()
    actual.loc[0, "x_pitch"] = 24.01
    assert first_divergence("c", expected, actual, {"x_pitch": 1e-4}) == (
        "c: column x_pitch, row 0: actual 24.01 != expected 24.0 (atol 0.0001)"
    )
    assert first_divergence("c", expected, actual.iloc[:0], {}) == "c: 0 rows, expected 1"


def test_max_abs_drift_per_float_column() -> None:
    actual = _table()
    actual.loc[2, "x_m"] += 0.5
    drift = max_abs_drift(_table(), actual)
    assert drift == {"x_m": 0.5, "hsv_h": 0.0}


def test_rows_over_marks_rows_past_any_tolerance() -> None:
    actual = _table()
    actual.loc[1, "x_m"] += 2e-4
    actual.loc[3, "x_m"] += 5e-5
    assert list(rows_over(_table(), actual, ATOL)) == [False, True, False, False]
