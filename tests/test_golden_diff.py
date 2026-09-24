import numpy as np
import pandas as pd
from golden_diff import first_divergence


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
