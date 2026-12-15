"""The ball stage (bfcv.engine.ball): parameters in diameters and seconds, one chain per
shot with det ids kept, compensation of the camera's motion, the table contract and the
stage in a run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_engine_detect import RFDETR_ARM, dets
from test_engine_ingest_shots import GREEN_PARAMS, write_segments
from test_engine_motion import MOTION, frame_motion, shift
from test_engine_run import VIDEO, write_registry

from bfcv import registry
from bfcv.engine import ball, detect, schema
from bfcv.engine.run import EngineConfig, EngineError, available_stages, plan_stages, run_engine
from bfcv.eval.results import Revision

REVISION = Revision(commit="0" * 40, dirty=False)
# Project 2's chain (configs/touch_rfdetr_ball_track.yaml) for a 16 px ball at 25 fps,
# in diameters and seconds.
BALL: dict[str, Any] = {
    "compensation": "none",
    "min_score": 0.05,
    "start_score": 0.25,
    "meas_std_diam": 0.25,
    "jerk_std_diamps3": 1875.0,
    "acc_tau_s": 0.1,
    "init_vel_std_diamps": 50.0,
    "init_acc_std_diamps2": 312.5,
    "gate_chi2": 9.21,
    "max_gap_s": 0.2,
    "min_tracklet_len": 2,
    "max_speed_diamps": 160.0,
    "max_bridge_s": 0.4,
    "switch_penalty": 0.25,
    "break_penalty": 2.0,
    "static_extent_diam": 3.0,
    "static_weight": 0.2,
    "gap_fill_max_s": None,
    "gap_check_diam": None,
}


def params(**change: Any) -> ball.BallParams:
    return ball.BallParams.from_dict({**BALL, **change})


def boxes(rows: list[tuple[int, float, float, float]], d: float = 16.0) -> pd.DataFrame:
    """Ball boxes ``d`` px wide centred at ``(frame, x, y)`` with a score; det ids count
    up within a frame."""
    df = pd.DataFrame(rows, columns=["frame", "x", "y", "score_raw"])
    df["x1_px"], df["x2_px"] = df["x"] - d / 2, df["x"] + d / 2
    df["y1_px"], df["y2_px"] = df["y"] - d / 2, df["y"] + d / 2
    df["det_id"] = df.groupby("frame").cumcount() + 10
    return df[["frame", "det_id", "x1_px", "y1_px", "x2_px", "y2_px", "score_raw"]]


# Parameters ------------------------------------------------------------------------------


def test_project_2_settings_come_back_at_25_fps_for_a_16_px_ball() -> None:
    cfg = params().chain_config(25.0, 16.0)
    assert cfg.meas_std_px == 4.0 and cfg.jerk_std_pxps3 == 3.0e4
    assert cfg.init_vel_std_pxps == 800.0 and cfg.init_acc_std_pxps2 == 5000.0
    assert cfg.max_gap == 5 and cfg.max_bridge == 10 and cfg.max_speed_diam_per_frame == 6.4


def test_frame_counts_follow_the_frame_rate() -> None:
    cfg = params().chain_config(50.0, 8.0)
    assert cfg.max_gap == 10 and cfg.max_bridge == 20 and cfg.max_speed_diam_per_frame == 3.2
    assert cfg.meas_std_px == 2.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"compensation": "partial"}, "compensation"),
        ({"min_score": 0.5}, "min_score"),
        ({"max_gap_s": 0}, "max_gap_s"),
        ({"min_tracklet_len": 0}, "min_tracklet_len"),
        ({"fps": 25}, "unknown keys"),
        ({"gap_fill_max_s": -0.1}, "gap_fill_max_s"),
        ({"gap_check_diam": 0}, "gap_check_diam"),
    ],
)
def test_bad_parameters_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        params(**change)


# One shot ----------------------------------------------------------------------------------


def straight(frames: range, x0: float = 100.0, step: float = 16.0) -> list[tuple]:
    return [(f, x0 + step * (f - 1), 300.0, 0.8) for f in frames]


def test_the_chain_follows_the_ball_keeps_det_ids_and_bridges_a_short_gap() -> None:
    frames = np.arange(1, 41)
    # The ball crosses at one diameter per frame, unseen on frames 15 to 18 (0.16 s);
    # a static distractor scores higher on every frame.
    rows = straight(range(1, 15)) + straight(range(19, 41))
    rows += [(f, 900.0, 100.0, 0.95) for f in frames]
    out = ball.ball_shot(frames, boxes(rows), params(), 25.0)
    assert out["frame"].tolist() == frames.tolist()
    obs = out[out["ball_state"] == "observed"]
    assert obs["frame"].tolist() == [*range(1, 15), *range(19, 41)]
    assert (obs["det_id"] == 10).all() and np.allclose(obs["score_raw"], 0.8)
    assert (out.loc[out["frame"].between(15, 18), "ball_state"] == "bridged").all()
    gap = out[out["frame"].between(15, 18)]
    assert np.allclose(gap["x_px"], 100 + 16 * (gap["frame"] - 1), atol=1.0)
    assert np.allclose(gap["diameter_px"], 16.0) and gap["det_id"].isna().all()
    assert np.allclose(obs["x_px"], 100 + 16 * (obs["frame"] - 1), atol=1.0)


def test_observed_rows_carry_their_own_box_size_and_score() -> None:
    # det_id is unique only within a frame: each observed row must report the size and
    # score of the box it took on that frame, not another frame's box with the same id.
    frames = np.arange(1, 21)
    parts = []
    for f in frames:
        d = 12.0 + f  # the ball grows by a pixel a frame
        parts.append(boxes([(int(f), 100 + 16.0 * (f - 1), 300.0, 0.5 + 0.02 * f)], d=d))
    out = ball.ball_shot(frames, pd.concat(parts, ignore_index=True), params(), 25.0)
    obs = out[out["ball_state"] == "observed"]
    assert len(obs) == len(frames)
    assert np.allclose(obs["diameter_px"], 12.0 + obs["frame"])
    assert np.allclose(obs["score_raw"], 0.5 + 0.02 * obs["frame"])


def test_a_gap_longer_than_the_bridge_is_missing() -> None:
    frames = np.arange(1, 41)
    rows = straight(range(1, 10)) + straight(range(25, 41))  # 15 frames: 0.6 s
    out = ball.ball_shot(frames, boxes(rows), params(), 25.0)
    assert (out.loc[out["frame"].between(10, 24), "ball_state"] == "missing").all()
    assert out.loc[out["ball_state"] == "missing", ["x_px", "diameter_px"]].isna().all().all()


# Gap rules (step 1.5a) ---------------------------------------------------------------------


def test_bridge_residual_allows_one_change_of_velocity() -> None:
    z = np.zeros(2)
    v = np.array([400.0, 0.0])
    # Constant velocity, then a kick half way: 0.4 s right, then 0.2 s right, 0.2 s down.
    assert ball.bridge_residual(z, v, np.array([160.0, 0.0]), v, 0.4) == pytest.approx(0.0)
    down = np.array([0.0, 400.0])
    assert ball.bridge_residual(z, v, np.array([80.0, 80.0]), down, 0.4) == pytest.approx(0.0)
    # Arriving 50 px off any one-kick path.
    assert ball.bridge_residual(z, v, np.array([160.0, 50.0]), v, 0.4) == pytest.approx(50.0)


def gapped(gap: range, after: Any = None) -> pd.DataFrame:
    """A ball right at 16 px a frame over 40 frames, unseen on ``gap``; ``after(f)``
    gives its centre after the gap instead."""
    rows = []
    for f in range(1, 41):
        if f in gap:
            continue
        x, y = (100.0 + 16.0 * (f - 1), 300.0) if after is None or f < gap.start else after(f)
        rows.append((f, x, y, 0.8))
    return boxes(rows)


def test_gaps_are_labelled_by_kind_and_length() -> None:
    frames = np.arange(1, 41)
    out = ball.ball_shot(frames, gapped(range(15, 19)), params(), 25.0)
    gap = out[out["frame"].between(15, 18)]
    assert (gap["gap_kind"] == "predicted").all() and (gap["gap_frames"] == 4).all()
    out = ball.ball_shot(frames, gapped(range(15, 23)), params(), 25.0)  # over max_gap
    gap = out[out["frame"].between(15, 22)]
    assert (gap["ball_state"] == "bridged").all()
    assert (gap["gap_kind"] == "bridge").all() and (gap["gap_frames"] == 8).all()
    assert (out.loc[out["ball_state"] == "observed", "gap_kind"] == "").all()


def test_a_gap_over_the_fill_limit_turns_missing() -> None:
    frames, b = np.arange(1, 41), gapped(range(15, 23))  # 8 frames, 0.32 s
    kept = ball.ball_shot(frames, b, params(gap_fill_max_s=0.4), 25.0)
    assert (kept.loc[kept["frame"].between(15, 22), "ball_state"] == "bridged").all()
    cut = ball.ball_shot(frames, b, params(gap_fill_max_s=0.2), 25.0)
    gap = cut[cut["frame"].between(15, 22)]
    assert (gap["ball_state"] == "missing").all() and gap["x_px"].isna().all()
    assert gap["diameter_px"].isna().all()
    none = ball.ball_shot(frames, gapped(range(15, 19)), params(gap_fill_max_s=0), 25.0)
    assert set(none["ball_state"]) == {"observed", "missing"}


def test_the_check_keeps_a_touch_and_refuses_a_jump() -> None:
    frames = np.arange(1, 41)
    # A touch in the gap: right at 16 px a frame up to frame 18, then down at 16.
    touch = gapped(range(15, 23), lambda f: (100.0 + 16 * 17, 300.0 + 16 * (f - 18)))
    out = ball.ball_shot(frames, touch, params(gap_check_diam=1.0), 25.0)
    assert (out.loc[out["frame"].between(15, 22), "ball_state"] == "bridged").all()
    # Another object after the gap: 60 px below where any one-kick path could arrive.
    jump = gapped(range(15, 23), lambda f: (100.0 + 16.0 * (f - 1), 360.0))
    loose = ball.ball_shot(frames, jump, params(), 25.0)
    assert (loose.loc[loose["frame"].between(15, 22), "ball_state"] == "bridged").all()
    out = ball.ball_shot(frames, jump, params(gap_check_diam=1.0), 25.0)
    assert (out.loc[out["frame"].between(15, 22), "ball_state"] == "missing").all()


def test_the_check_leaves_predicted_gaps_and_observed_rows_alone() -> None:
    frames, b = np.arange(1, 41), gapped(range(15, 19))
    base = ball.ball_shot(frames, b, params(), 25.0)
    out = ball.ball_shot(frames, b, params(gap_check_diam=1e-6), 25.0)
    assert (out.loc[out["frame"].between(15, 18), "ball_state"] == "bridged").all()
    for change in ({"gap_check_diam": 1e-6}, {"gap_fill_max_s": 0.0}):
        other = ball.ball_shot(frames, gapped(range(15, 23)), params(**change), 25.0)
        ref = ball.ball_shot(frames, gapped(range(15, 23)), params(), 25.0)
        obs = ref["ball_state"] == "observed"
        assert (other.loc[obs, "ball_state"] == "observed").all()
        pd.testing.assert_frame_equal(other[obs], ref[obs])
    assert base.equals(ball.ball_shot(frames, b, params(), 25.0))


def test_the_same_track_at_25_and_50_fps_once_frame_counts_are_seconds() -> None:
    # A 0.32 s gap: 8 frames at 25 fps, 16 at 50, both under the 0.4 s bridge.
    def run(fps: float) -> pd.DataFrame:
        k = int(fps / 25)
        n = 40 * k
        seen = [f for f in range(1, n + 1) if not (14 * k < f <= 22 * k)]
        rows = [(f, 100.0 + 16.0 * (f - 1) / k, 300.0, 0.8) for f in seen]
        out = ball.ball_shot(np.arange(1, n + 1), boxes(rows), params(), fps)
        return out.assign(t=(out["frame"] - 1) / fps)

    a, b = run(25.0), run(50.0)
    assert (a["ball_state"] != "missing").all() and (b["ball_state"] != "missing").all()
    both = a.merge(b, on="t")
    assert np.allclose(both["x_px_x"], both["x_px_y"], atol=1.0)


def test_compensation_needs_the_motion_of_every_frame() -> None:
    with pytest.raises(EngineError, match="camera motion"):
        ball.ball_shot(np.arange(1, 5), boxes([]), params(compensation="static"), 25.0)
    m = frame_motion([None, shift(1), shift(1)])
    with pytest.raises(EngineError, match="camera motion"):
        ball.ball_shot(np.arange(1, 5), boxes([]), params(compensation="full"), 25.0, m)


def test_full_compensation_maps_the_track_back_to_each_frame() -> None:
    # The camera pans 30 px per frame, so a ball resting in the scene runs left at 30 px
    # per frame in the image; a rolling one (higher score, unseen on frame 12) at 10. With
    # the pan removed the resting ball is static and down-weighted, so the chain takes the
    # rolling one and bridges frame 12.
    n = 30
    m = frame_motion([None, *[shift(-30.0)] * (n - 1)])
    rows = [(f, 1500.0 - 30 * (f - 1), 300.0, 0.3) for f in range(1, n + 1)]
    rows += [(f, 1200.0 - 10 * (f - 1), 500.0, 0.9) for f in range(1, n + 1) if f != 12]
    frames = np.arange(1, n + 1)
    for compensation in ("static", "full"):
        out = ball.ball_shot(frames, boxes(rows), params(compensation=compensation), 25.0, m)
        obs = out[out["ball_state"] == "observed"]
        assert (obs["det_id"] == 11).all(), compensation
        assert out.loc[out["ball_state"] == "bridged", "frame"].tolist() == [12]
        # The rows are in each frame's own pixels, not the first frame's.
        assert np.allclose(out["x_px"], 1200.0 - 10 * (frames - 1), atol=1.0)
        assert np.allclose(out["y_px"], 500.0, atol=1.0)


def test_full_compensation_marks_a_resting_ball_static() -> None:
    # Only a resting ball, seen while the camera pans: in the first frame's pixels its
    # path stays put, so the chain keeps it at the static weight yet still follows it.
    n = 20
    m = frame_motion([None, *[shift(-25.0)] * (n - 1)])
    rows = [(f, 900.0 - 25 * (f - 1), 300.0, 0.6) for f in range(1, n + 1)]
    out = ball.ball_shot(np.arange(1, n + 1), boxes(rows), params(compensation="full"), 25.0, m)
    assert (out["ball_state"] == "observed").all()
    assert np.allclose(out["x_px"], [900.0 - 25 * f for f in range(n)], atol=0.5)


def test_no_ball_box_gives_missing_rows() -> None:
    out = ball.ball_shot(np.arange(1, 6), boxes([]), params(), 25.0)
    assert (out["ball_state"] == "missing").all() and len(out) == 5


# The table -------------------------------------------------------------------------------


def detections_table(rows: list[tuple], frames: pd.DataFrame) -> pd.DataFrame:
    b = boxes(rows).merge(frames, on="frame")
    return b.assign(run_id="r", cls="ball", detector_sha="s", shot_id=0)


def test_one_chain_per_shot_and_nothing_bridged_across_a_cut() -> None:
    frames = pd.DataFrame(
        {"frame": np.arange(1, 31), "source_frame": np.arange(30), "t_s": np.arange(30) / 25}
    )
    shots = pd.DataFrame({"shot_id": [0, 1], "first_frame": [1, 16], "last_frame": [15, 30]})
    # Seen on frames 1 to 13 and 18 to 30: the 4 frames between would be bridged in one
    # shot, but the cut at frame 16 lies between them.
    rows = straight(range(1, 14)) + straight(range(18, 31))
    table = ball.ball_image_table(
        "r", frames, shots, detections_table(rows, frames), None, params(), 25.0
    )
    schema.validate("ball_image", table)
    assert table["frame"].tolist() == list(range(1, 31))
    assert table.loc[table["frame"].between(14, 17), "ball_state"].tolist() == ["missing"] * 4
    assert table.loc[table["frame"] == 16, "shot_id"].item() == 1


# The stage in a run ----------------------------------------------------------------------


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    workspace, videos = tmp_path / "ws", tmp_path / "videos"
    write_segments(videos / VIDEO)
    write_registry(workspace / registry.REGISTRY_DIR)
    monkeypatch.setattr(
        detect,
        "build_detector",
        lambda arm, device: (
            lambda image: dets([[1, 2, 20, 40], [30, 20, 34, 24]], [0.9, 0.7], [0, 3])
        ),
    )
    return {"workspace": workspace, "videos": videos}


def engine_run(ws: dict[str, Any], ball_params: dict[str, Any]) -> Any:
    stages = {
        "ingest": {},
        "shots": GREEN_PARAMS,
        "detect": {"arm": RFDETR_ARM},
        "motion": MOTION,
        "ball": ball_params,
    }
    cfg = EngineConfig.from_dict("synthetic", {"video": VIDEO, "stages": stages})
    return run_engine(cfg, ws["workspace"], ws["videos"], available_stages(), REVISION)


def test_the_stage_is_registered_and_needs_motion() -> None:
    assert available_stages()["ball"] is ball.BALL
    stages = {"ingest": {}, "shots": GREEN_PARAMS, "detect": {"arm": RFDETR_ARM}, "ball": BALL}
    cfg = EngineConfig.from_dict("x", {"video": VIDEO, "stages": stages})
    with pytest.raises(EngineError, match="needs"):
        plan_stages(cfg, available_stages())


@pytest.mark.parametrize("compensation", ["none", "static", "full"])
def test_the_stage_writes_a_ball_row_per_frame(ws: dict[str, Any], compensation: str) -> None:
    result = engine_run(ws, {**BALL, "compensation": compensation})
    table = schema.read_table("ball_image", result.run_dir / "ball")
    frames = schema.read_table("frames", result.run_dir / "ingest")
    dets_table = schema.read_table("detections", result.run_dir / "detect")
    assert table["frame"].tolist() == frames["frame"].tolist()
    # The ball box sits still on every frame: followed in every shot from its first frame.
    obs = table[table["ball_state"] == "observed"]
    assert len(obs) == len(frames)
    joined = obs.merge(dets_table, on=["frame", "det_id"], validate="1:1")
    assert (joined["cls"] == "ball").all()
    assert np.allclose(table["x_px"], 32.0) and np.allclose(table["diameter_px"], 4.0)
