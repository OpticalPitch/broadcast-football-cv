"""Ball coverage: autonomous and fallback ball positions over the cohort."""

import pandas as pd
import pytest

from bfcv.eval.coverage import ball_coverage


def _cohort(n: int) -> pd.DataFrame:
    return pd.DataFrame({"split": ["train"] * n, "clip_id": [f"c{i}" for i in range(n)]})


def test_thesis_schema_counts_every_ball_row_as_autonomous() -> None:
    balls = pd.DataFrame({"split": ["train"] * 2, "clip_id": ["c0", "c3"]})
    cov = ball_coverage(_cohort(4), balls)
    assert cov == {
        "n_cohort": 4,
        "n_autonomous": 2,
        "autonomous_coverage": 0.5,
        "n_fallback": 0,
        "fallback_rate": 0.0,
    }


def test_fallback_rows_are_counted_separately() -> None:
    balls = pd.DataFrame(
        {"split": ["train"] * 3, "clip_id": ["c0", "c1", "c2"], "autonomous": [True, False, True]}
    )
    cov = ball_coverage(_cohort(4), balls)
    assert cov["n_autonomous"] == 2
    assert cov["n_fallback"] == 1
    assert cov["fallback_rate"] == pytest.approx(0.25)


def test_ball_rows_outside_the_cohort_are_ignored() -> None:
    balls = pd.DataFrame({"split": ["train", "test"], "clip_id": ["c0", "c0"]})
    cov = ball_coverage(_cohort(2), balls)
    assert cov["n_autonomous"] == 1


def test_cohort_is_counted_by_unique_clip() -> None:
    cohort = pd.concat([_cohort(2), _cohort(2)])  # e.g. one row per action
    cov = ball_coverage(cohort, pd.DataFrame({"split": ["train"], "clip_id": ["c1"]}))
    assert cov["n_cohort"] == 2
    assert cov["autonomous_coverage"] == pytest.approx(0.5)


def test_empty_ball_table_gives_zero_coverage() -> None:
    cov = ball_coverage(_cohort(3), pd.DataFrame())
    assert (cov["n_autonomous"], cov["n_fallback"]) == (0, 0)
    assert cov["autonomous_coverage"] == 0.0
