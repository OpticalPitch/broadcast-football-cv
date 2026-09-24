"""Cut point 4 regression: pitch control on the golden detections and ball positions
must equal the thesis pitch control golden, column by column.

No video and no model: this isolates the pitch control stage and runs in seconds.
``test_pipeline_golden.py`` checks the same table end to end from raw frames.
"""

from pathlib import Path

import pandas as pd
import pytest
from thesis_ref.run_pc_soccana_tvcalib import pitch_control_table

from bfcv.pipeline import load_config
from bfcv.pitch_control import pitch_control_rows

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = REPO_ROOT / "data" / "golden"
CONFIG = REPO_ROOT / "configs" / "thesis_baseline.yaml"

pytestmark = pytest.mark.golden


def _golden_clip_ids() -> list[str]:
    path = GOLDEN_DIR / "detections_soccana_tvcalib.parquet"
    if not path.is_file():
        return ["<no-golden>"]
    return list(dict.fromkeys(pd.read_parquet(path, columns=["clip_id"])["clip_id"]))


@pytest.fixture(scope="module")
def detections() -> pd.DataFrame:
    return pd.read_parquet(GOLDEN_DIR / "detections_soccana_tvcalib.parquet")


@pytest.fixture(scope="module")
def balls() -> pd.DataFrame:
    return pd.read_parquet(GOLDEN_DIR / "ball_positions.parquet")


@pytest.fixture(scope="module")
def golden() -> pd.DataFrame:
    return pd.read_parquet(GOLDEN_DIR / "pitch_control_soccana_tvcalib.parquet")


def test_golden_is_thesis_output_of_golden_inputs(
    detections: pd.DataFrame, balls: pd.DataFrame, golden: pd.DataFrame
) -> None:
    """The oracle reproduces the golden, so the goldens are one consistent run."""
    expected = pitch_control_table(detections, balls)
    pd.testing.assert_frame_equal(expected, golden, check_exact=True)


@pytest.mark.parametrize("clip_id", _golden_clip_ids())
def test_clip_matches_golden(
    clip_id: str,
    detections: pd.DataFrame,
    balls: pd.DataFrame,
    golden: pd.DataFrame,
    tmp_path: Path,
) -> None:
    cfg = load_config(CONFIG)
    det = detections[detections["clip_id"] == clip_id].reset_index(drop=True)
    ball = balls[balls["clip_id"] == clip_id]
    assert len(ball) <= 1
    ball_xy = None if ball.empty else (ball["x_pitch"].item(), ball["y_pitch"].item())

    actual = pitch_control_rows(det, ball_xy, cfg.pitch_control)
    expected = golden[golden["clip_id"] == clip_id].reset_index(drop=True)
    if expected.empty:
        assert actual.empty, f"{clip_id}: pitch control rows, thesis has none"
        return

    # Round trip through parquet, as the thesis wrote the golden and it was read back.
    path = tmp_path / "pitch_control.parquet"
    actual.to_parquet(path, engine="pyarrow", index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(path), expected, check_exact=True)
