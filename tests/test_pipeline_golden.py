"""Cut points 2 to 4 regression: detections, the ball position and pitch control must
match the thesis goldens, column by column. One pipeline run per clip checks all three.

Needs raw SoccerNet GSR frames (``SOCCERNET_LOCAL_DIR`` in ``.env``) and the Soccana
weights in the Hugging Face cache; skips otherwise. Never downloads anything.
Runs YOLO with TTA at 1280 plus the ball pass on CPU, 250 frames per clip, so it
is slow: start with two clips via ``-k``.

Tolerances (owner decision of 2026-11-21, Project 1 plan, Step 0). The goldens were
written on an Apple M3, where this test passed with exact equality up to 2026-11-16.
On an M5 Pro exact parity cannot be reached: the YOLO forward pass changes in the last
bits with the thread count and the hardware (7 threads on the M5 does not give the
M3's numbers either), and the projection differs by about 4e-13 m at any thread count.
So float columns that carry detector or projection output are compared within the
absolute tolerances below. Each one is set well above the drift measured on SNGS-066
and SNGS-067 at 8 threads, and far below anything that matters on a pitch.
Everything else is exact: row counts per frame, column names and dtypes, frame, track
id, team, referee flag, the raw-detection and interpolation counts, the attacker and
defender counts, ball presence and pitch-control presence. The HSV features are exact
in the strict stage.

Second stage (owner decision of 2026-11-22, after the full cohort on the M5). A near-tie
in the detector can go the other way, and ByteTrack's Kalman filter then carries the
shifted box while it decays: on SNGS-100, track 12 moved by up to 0.93 px and 7.6 cm
in frame 8, over 1e-4 m until frame 16 and over 1e-3 px until frame 31 (24 detection
rows, two of them with jersey HSV means up to 1.34 off). That moved ``pc_in_box`` by
1.4e-4 (10 pitch control rows). On SNGS-040, ``pc_at_ball`` drifted by 1.4e-6 in 2
rows. So per clip, a bounded number of rows may lie over the strict tolerances, each
within a loose bound;
the structure and every discrete column stay exact, and the rows are printed. The ball
table (one row per clip) gets no budget. Never loosen a tolerance or a budget without
another written decision in the plan.
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from dotenv import load_dotenv
from golden_diff import first_divergence, max_abs_drift, rows_over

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

# Box corners in pixels. Measured drift up to 1.83e-4 px (5.5x headroom); a thousandth
# of a pixel at 1920 px wide.
BOX_PX_ATOL = 1e-3
# Detector score. Measured up to 1.01e-6 (10x headroom); float32 resolution near 0.8
# is 6e-8.
CONF_ATOL = 1e-5
# Pitch positions in metres: players, the resting ball, the ball in the pitch-control
# table. Measured up to 1.71e-5 m for players (5.8x headroom) and 4.3e-13 m for the
# ball at 8 threads (6.6e-6 m at 7); 0.1 mm.
PITCH_M_ATOL = 1e-4
# Pitch-control metrics, shares in [0, 1]. Measured up to 1.56e-7 (``pc_in_box``, 6.4x
# headroom).
PC_ATOL = 1e-6

# Jersey HSV means (OpenCV units, H 0 to 180, S and V 0 to 255): exact in the strict
# stage, since they did not drift on any clip that passed; listed so that a row whose
# box tipped counts towards the budget below.
HSV_ATOL = 0.0

DETECTION_ATOL = {
    **dict.fromkeys(["x1_px", "y1_px", "x2_px", "y2_px"], BOX_PX_ATOL),
    "conf": CONF_ATOL,
    **dict.fromkeys(["x_m", "y_m"], PITCH_M_ATOL),
    **dict.fromkeys(["hsv_h", "hsv_s", "hsv_v"], HSV_ATOL),
}
BALL_ATOL = dict.fromkeys(["x_pitch", "y_pitch"], PITCH_M_ATOL)
PC_TABLE_ATOL = {
    **dict.fromkeys(["ball_x_m", "ball_y_m"], PITCH_M_ATOL),
    **dict.fromkeys(
        ["pc_mean", "pc_at_ball", "pc_in_box", "pc_in_third", "pc_area_gt_0p5"], PC_ATOL
    ),
}

# Second stage: loose bounds and the most rows per clip that may use them.
DETECTION_LOOSE = {
    **dict.fromkeys(["x1_px", "y1_px", "x2_px", "y2_px"], 2.0),
    "conf": 1e-4,
    **dict.fromkeys(["x_m", "y_m"], 0.2),
    # SNGS-100: 2 rows, up to 1.34, where the crop band moved with the box.
    **dict.fromkeys(["hsv_h", "hsv_s", "hsv_v"], 3.0),
}
DETECTION_MAX_LOOSE_ROWS = 30
PC_TABLE_LOOSE = {
    **dict.fromkeys(["ball_x_m", "ball_y_m"], 0.2),
    **dict.fromkeys(["pc_mean", "pc_at_ball", "pc_in_box", "pc_in_third", "pc_area_gt_0p5"], 1e-3),
}
PC_TABLE_MAX_LOOSE_ROWS = 15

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
        f"{len(run.pitch_control)} pc in {elapsed:.0f} s at {torch.get_num_threads()} threads"
    )
    assert run.skip_reason is None, f"{clip_id} skipped: {run.skip_reason}"
    # build_stages pins the config's count; Ultralytics must not have reset it.
    assert torch.get_num_threads() == cfg.num_threads

    # Ball first: its diff is small and readable. Round trip through parquet, as
    # the thesis wrote the goldens and they were read back.
    expected_ball = golden_ball[golden_ball["clip_id"] == clip_id].reset_index(drop=True)
    if expected_ball.empty:
        assert run.ball.empty, f"{clip_id}: ball found, thesis found none: {run.ball}"
    else:
        actual_ball = _round_trip(run.ball, tmp_path / "ball_positions.parquet")
        diff = first_divergence(clip_id, expected_ball, actual_ball, BALL_ATOL)
        assert diff is None, f"ball: {diff}"
        _print_drift("ball", expected_ball, actual_ball)

    actual = _round_trip(run.detections, tmp_path / "detections.parquet")
    expected = golden[golden["clip_id"] == clip_id].reset_index(drop=True)
    _check_two_stage(
        "detections",
        clip_id,
        expected,
        actual,
        DETECTION_ATOL,
        DETECTION_LOOSE,
        DETECTION_MAX_LOOSE_ROWS,
    )
    assert len(actual) == len(expected) and np.array_equal(
        actual.columns.to_numpy(), expected.columns.to_numpy()
    )
    _print_drift("detections", expected, actual)

    expected_pc = golden_pc[golden_pc["clip_id"] == clip_id].reset_index(drop=True)
    if expected_pc.empty:
        assert run.pitch_control.empty, f"{clip_id}: pitch control rows, thesis has none"
    else:
        actual_pc = _round_trip(run.pitch_control, tmp_path / "pitch_control.parquet")
        _check_two_stage(
            "pitch control",
            clip_id,
            expected_pc,
            actual_pc,
            PC_TABLE_ATOL,
            PC_TABLE_LOOSE,
            PC_TABLE_MAX_LOOSE_ROWS,
        )
        _print_drift("pitch control", expected_pc, actual_pc)


def _check_two_stage(
    name: str,
    clip_id: str,
    expected: pd.DataFrame,
    actual: pd.DataFrame,
    strict: dict[str, float],
    loose: dict[str, float],
    max_loose_rows: int,
) -> None:
    """Every row within ``loose`` (structure and discrete columns exact), and at most
    ``max_loose_rows`` rows over ``strict``; those rows are printed."""
    diff = first_divergence(clip_id, expected, actual, loose)
    assert diff is None, f"{name}, loose bound: {diff}"
    over = rows_over(expected, actual, strict)
    if not over.any():
        return
    where = expected.loc[over]
    keys = [c for c in ("frame_idx", "track_id") if c in where.columns]
    spots = ", ".join(
        "/".join(f"{k} {v}" for k, v in zip(keys, row, strict=True))
        for row in where[keys].itertuples(index=False)
    )
    print(f"  over strict, {name}: {int(over.sum())} rows ({spots})")
    first = first_divergence(clip_id, expected, actual, strict)
    assert over.sum() <= max_loose_rows, (
        f"{name}: {clip_id} has {int(over.sum())} rows over the strict tolerances, "
        f"at most {max_loose_rows} allowed; first: {first}"
    )


def _round_trip(table: pd.DataFrame, path: Path) -> pd.DataFrame:
    table.to_parquet(path, engine="pyarrow", index=False)
    return pd.read_parquet(path)


def _print_drift(name: str, expected: pd.DataFrame, actual: pd.DataFrame) -> None:
    """Largest absolute drift per float column, so a creeping drift is seen early."""
    drift = {k: v for k, v in max_abs_drift(expected, actual).items() if v > 0}
    text = ", ".join(f"{k} {v:.3g}" for k, v in drift.items()) or "none"
    print(f"  drift {name}: {text}")
