"""Eval regression: the clip-level checks on the golden pipeline output must reproduce
the thesis ``clip_level_validation.parquet``.

Compared exactly: the columns eval shares with the thesis table (``metric, n_clips,
mean_pipe, mean_gt, bias, spearman``). Left out on purpose: ``bias_ci_lo``,
``bias_ci_hi``, ``ci_excludes_zero``, ``wilcoxon_p`` and ``pearson``, thesis-grade
statistics that per-run eval does not compute. ``mae`` is new and has no thesis value.
"""

from pathlib import Path

import pandas as pd
import pytest

from bfcv.eval.clip_level import clip_level_table
from bfcv.eval.coverage import ball_coverage

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO_ROOT / "data" / "golden"
REFERENCE_DIR = REPO_ROOT / "data" / "reference"
COHORT_COLUMNS = ["split", "clip_id"]
SHARED_COLUMNS = ["metric", "n_clips", "mean_pipe", "mean_gt", "bias", "spearman"]

pytestmark = pytest.mark.golden


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    pipe = pd.read_parquet(GOLDEN_DIR / "pitch_control_soccana_tvcalib.parquet")
    gt = pd.read_parquet(REFERENCE_DIR / "pitch_control_gt_full.parquet")
    return clip_level_table(pipe, gt)


def test_clip_level_table_reproduces_thesis(table: pd.DataFrame) -> None:
    thesis = pd.read_parquet(GOLDEN_DIR / "clip_level_validation.parquet")
    pd.testing.assert_frame_equal(table[SHARED_COLUMNS], thesis[SHARED_COLUMNS], check_exact=True)


def test_thesis_cohort_pairs_21_clips(table: pd.DataFrame) -> None:
    assert set(table["n_clips"]) == {21}


def test_ball_coverage_is_21_of_33() -> None:
    # The homography cache has a row for every frame of the 33 discovered clips; GT
    # detections cover only 32 (SNGS-125 has no GT in frames 1 to 31).
    cohort = pd.read_parquet(GOLDEN_DIR / "homographies_tvcalib.parquet", columns=COHORT_COLUMNS)
    balls = pd.read_parquet(GOLDEN_DIR / "ball_positions.parquet")
    cov = ball_coverage(cohort, balls)
    assert (cov["n_autonomous"], cov["n_cohort"], cov["n_fallback"]) == (21, 33, 0)
