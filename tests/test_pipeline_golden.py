"""Cut points 2 to 4 regression: detections, the ball position and pitch control must
equal the thesis goldens, column by column. One pipeline run per clip checks all three.

Needs raw SoccerNet GSR frames (``SOCCERNET_LOCAL_DIR`` in ``.env``) and the Soccana
weights in the Hugging Face cache; skips otherwise. Never downloads anything.
Runs YOLO with TTA at 1280 plus the ball pass on CPU, 250 frames per clip, so it
is slow: start with two clips via ``-k``.
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv
from golden_diff import first_divergence

from bfcv.determinism import set_deterministic
from bfcv.io import ClipInfo, discover_setpiece_clips, gsr_root
from bfcv.pipeline import Stages, build_stages, load_config, run_clip

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PARQUET = REPO_ROOT / "data" / "golden" / "detections_soccana_tvcalib.parquet"
GOLDEN_BALL_PARQUET = REPO_ROOT / "data" / "golden" / "ball_positions.parquet"
GOLDEN_PC_PARQUET = REPO_ROOT / "data" / "golden" / "pitch_control_soccana_tvcalib.parquet"
CONFIG = REPO_ROOT / "configs" / "thesis_baseline.yaml"
ENV_FILE = REPO_ROOT / ".env"
COHORT_SIZE = 33

pytestmark = [pytest.mark.golden, pytest.mark.slow]


def _golden_clip_ids() -> list[str]:
    """Golden clip ids in file order (the thesis discovery order)."""
    if not GOLDEN_PARQUET.is_file():
        return ["<no-golden>"]
    ids = pd.read_parquet(GOLDEN_PARQUET, columns=["clip_id"])["clip_id"]
    return list(dict.fromkeys(ids))


@pytest.fixture(scope="module")
def clips() -> dict[str, ClipInfo]:
    load_dotenv(ENV_FILE)
    if not os.environ.get("SOCCERNET_LOCAL_DIR"):
        pytest.skip("SOCCERNET_LOCAL_DIR is not set")
    cfg = load_config(CONFIG)
    found = discover_setpiece_clips(gsr_root(ENV_FILE), cfg.splits, cfg.actions)
    return {c.clip_id: c for c in found}


@pytest.fixture(scope="module")
def stages(clips: dict[str, ClipInfo]) -> Stages:
    from huggingface_hub.errors import LocalEntryNotFoundError

    cfg = load_config(CONFIG)
    set_deterministic(cfg.seed)
    try:
        return build_stages(cfg, REPO_ROOT, local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip(f"Soccana weights @ {cfg.weights.revision} are not in the HF cache")


@pytest.fixture(scope="module")
def golden() -> pd.DataFrame:
    return pd.read_parquet(GOLDEN_PARQUET)


@pytest.fixture(scope="module")
def golden_ball() -> pd.DataFrame:
    return pd.read_parquet(GOLDEN_BALL_PARQUET)


@pytest.fixture(scope="module")
def golden_pc() -> pd.DataFrame:
    return pd.read_parquet(GOLDEN_PC_PARQUET)


def test_cohort_matches_golden(clips: dict[str, ClipInfo]) -> None:
    assert len(clips) == COHORT_SIZE
    missing = sorted(set(_golden_clip_ids()) - set(clips))
    assert not missing, f"golden clips not found under SOCCERNET_LOCAL_DIR: {missing}"


@pytest.mark.parametrize("clip_id", _golden_clip_ids())
def test_clip_matches_golden(
    clip_id: str,
    clips: dict[str, ClipInfo],
    stages: Stages,
    golden: pd.DataFrame,
    golden_ball: pd.DataFrame,
    golden_pc: pd.DataFrame,
    tmp_path: Path,
) -> None:
    cfg = load_config(CONFIG)
    start = time.perf_counter()
    run = run_clip(clips[clip_id], stages, cfg)
    elapsed = time.perf_counter() - start
    print(
        f"\n{clip_id}: {len(run.detections)} rows, {len(run.ball)} ball, "
        f"{len(run.pitch_control)} pc in {elapsed:.0f} s"
    )
    assert run.skip_reason is None, f"{clip_id} skipped: {run.skip_reason}"

    # Ball first: its diff is small and readable. Round trip through parquet, as
    # the thesis wrote the goldens and they were read back.
    expected_ball = golden_ball[golden_ball["clip_id"] == clip_id].reset_index(drop=True)
    if expected_ball.empty:
        assert run.ball.empty, f"{clip_id}: ball found, thesis found none: {run.ball}"
    else:
        path = tmp_path / "ball_positions.parquet"
        run.ball.to_parquet(path, engine="pyarrow", index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(path), expected_ball, check_exact=True)

    path = tmp_path / "detections.parquet"
    run.detections.to_parquet(path, engine="pyarrow", index=False)
    actual = pd.read_parquet(path)
    expected = golden[golden["clip_id"] == clip_id].reset_index(drop=True)

    diff = first_divergence(clip_id, expected, actual)
    assert diff is None, diff
    assert len(actual) == len(expected) and np.array_equal(
        actual.columns.to_numpy(), expected.columns.to_numpy()
    )

    expected_pc = golden_pc[golden_pc["clip_id"] == clip_id].reset_index(drop=True)
    if expected_pc.empty:
        assert run.pitch_control.empty, f"{clip_id}: pitch control rows, thesis has none"
    else:
        path = tmp_path / "pitch_control.parquet"
        run.pitch_control.to_parquet(path, engine="pyarrow", index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(path), expected_pc, check_exact=True)
