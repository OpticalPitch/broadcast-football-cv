"""Eval regression: the clip-level checks on the golden pipeline output must reproduce
the thesis ``clip_level_validation.parquet``.

Compared exactly: the columns eval shares with the thesis table (``metric, n_clips,
mean_pipe, mean_gt, bias, spearman``). Left out on purpose: ``bias_ci_lo``,
``bias_ci_hi``, ``ci_excludes_zero``, ``wilcoxon_p`` and ``pearson``, thesis-grade
statistics that per-run eval does not compute. ``mae`` is new and has no thesis value.
"""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from bfcv.eval.clip_level import clip_level_table
from bfcv.eval.config import load_eval_config
from bfcv.eval.coverage import ball_accuracy, ball_coverage
from bfcv.eval.matching import match_players
from bfcv.eval.substitution import (
    with_gt_homography,
    with_gt_positions,
    with_gt_teams,
    with_pipeline_ball,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO_ROOT / "data" / "golden"
REFERENCE_DIR = REPO_ROOT / "data" / "references"
COHORT_COLUMNS = ["split", "clip_id"]
CONFIG = load_eval_config(REPO_ROOT / "configs" / "thesis_baseline.yaml")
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


def test_thesis_ball_is_off_in_5_of_21_clips() -> None:
    # SNGS-199, 050, 193, 075 and 040 are 20 to 44 m off (A2 diagnosis).
    cohort = pd.read_parquet(GOLDEN_DIR / "homographies_tvcalib.parquet", columns=COHORT_COLUMNS)
    balls = pd.read_parquet(GOLDEN_DIR / "ball_positions.parquet")
    gt_ball = pd.read_parquet(REFERENCE_DIR / "gt_ball_positions.parquet")
    acc = ball_accuracy(cohort, balls, gt_ball, CONFIG.ball, CONFIG.ball_off_m)
    assert (acc["n_paired"], acc["n_off_5m"]) == (21, 5)


@pytest.fixture(scope="module")
def detections() -> pd.DataFrame:
    return pd.read_parquet(GOLDEN_DIR / "detections_soccana_tvcalib.parquet")


@pytest.fixture(scope="module")
def balls() -> pd.DataFrame:
    return pd.read_parquet(GOLDEN_DIR / "ball_positions.parquet")


def test_pipeline_ball_rerun_reproduces_golden_pitch_control(
    detections: pd.DataFrame, balls: pd.DataFrame, tmp_path: Path
) -> None:
    """Substituted runs differ from the pipeline only by the substituted input."""
    pc = with_pipeline_ball(detections, balls, CONFIG.pitch_control_model)
    # Round trip through parquet, as the golden was written and read back.
    path = tmp_path / "pc.parquet"
    pc.to_parquet(path, engine="pyarrow", index=False)
    golden = pd.read_parquet(GOLDEN_DIR / "pitch_control_soccana_tvcalib.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(path), golden, check_exact=True)


@pytest.mark.parametrize("substitute", [with_gt_teams, with_gt_positions])
def test_player_rungs_pair_21_clips(
    substitute: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame],
    detections: pd.DataFrame,
    balls: pd.DataFrame,
) -> None:
    gt_det = pd.read_parquet(REFERENCE_DIR / "detections_gt_full.parquet")
    matches = match_players(detections, gt_det, CONFIG.match_gate_m)
    pc = with_pipeline_ball(substitute(detections, matches), balls, CONFIG.pitch_control_model)
    gt = pd.read_parquet(REFERENCE_DIR / "pitch_control_gt_full.parquet")
    pipe_clips = pd.read_parquet(GOLDEN_DIR / "pitch_control_soccana_tvcalib.parquet")
    pc = pc.merge(pipe_clips[COHORT_COLUMNS].drop_duplicates(), on=COHORT_COLUMNS)
    assert set(clip_level_table(pc, gt)["n_clips"]) == {21}


def test_gt_homography_rung_pairs_21_clips(detections: pd.DataFrame, balls: pd.DataFrame) -> None:
    path = REPO_ROOT / CONFIG.gt_homographies
    if not path.is_file():
        pytest.skip(f"{path.relative_to(REPO_ROOT)} is not built yet (first bfcv eval builds it)")
    det = with_gt_homography(detections, pd.read_parquet(path))
    pc = with_pipeline_ball(det, balls, CONFIG.pitch_control_model)
    gt = pd.read_parquet(REFERENCE_DIR / "pitch_control_gt_full.parquet")
    pipe_clips = pd.read_parquet(GOLDEN_DIR / "pitch_control_soccana_tvcalib.parquet")
    pc = pc.merge(pipe_clips[COHORT_COLUMNS].drop_duplicates(), on=COHORT_COLUMNS)
    assert set(clip_level_table(pc, gt)["n_clips"]) == {21}
