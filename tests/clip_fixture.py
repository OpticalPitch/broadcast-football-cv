"""A synthetic engine run for the clip viewer's tests (``bfcv.render.clip_view``,
``bfcv.render.clip_page``).

The video's pixels encode each decoded frame's index: the top third holds ``BITS``
vertical bands, white for a set bit, black otherwise, so a rendered frame can be traced
back to the decoded frame it shows. The run goes through ``run_engine`` with the real
ingest and possession stages and hand-built ``shots``, ``calibrate`` and ``assemble``
stages: three shots (main camera, close-up, main camera; two cuts), fifteen frames of the
second main-camera shot without calibration (0.6 s, past the possession stage's gap
limit), missing and bridged balls.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from bfcv import registry
from bfcv.engine import schema
from bfcv.engine.ingest import INGEST
from bfcv.engine.possession import POSSESSION
from bfcv.engine.run import EngineConfig, RunResult, Stage, StageContext, run_engine
from bfcv.eval.results import Revision

REVISION = Revision(commit="0" * 40, dirty=False)
VIDEO = "streams/test_match/clip.mp4"
NATIVE_FPS = 60.0
N_DECODED = 180  # 3 s
SIZE = (320, 180)  # width, height
BITS = 8
# Processed frames (25 fps: 75 frames) of each shot, inclusive, and its type.
SHOTS = ((1, 30, "main_wide"), (31, 45, "close"), (46, 75, "main_wide"))
NO_CALIB = range(52, 67)  # 0.6 s of the last shot without a valid calibration
BALL_MISSING = range(20, 25)
BALL_BRIDGED = range(25, 27)
BOX_W, BOX_H = 12.0, 30.0
BALL_D = 6.0
# Pixels to pitch metres: a scale, so a homography exists and is easy to check.
M_PER_PX = (105.0 / SIZE[0], 68.0 / SIZE[1])
POSSESSION_PARAMS = {
    "r_enter": 2.5,
    "r_exit": 4.1,
    "r_contest": 2.5,
    "v_rel": 8.0,
    "t_enter": 0.12,
    "t_exit": 0.2,
    "t_loose_max": 2.0,
    "t_flight_max": 4.0,
    "t_gap_max": 0.5,
    "v_reject": 40.0,
    "t_static": 2.0,
    "m_out": 1.0,
    "t_out": 0.4,
    "v_moving": 1.0,
}


def encode_index(i: int) -> np.ndarray:
    """A BGR frame whose top third encodes ``i`` in ``BITS`` bands."""
    w, h = SIZE
    img = np.full((h, w, 3), (60, 120, 60), np.uint8)
    band = w // BITS
    for b in range(BITS):
        if (i >> b) & 1:
            img[: h // 3, b * band : (b + 1) * band] = 255
        else:
            img[: h // 3, b * band : (b + 1) * band] = 0
    return img


def decode_index(picture: np.ndarray) -> int:
    """The index ``encode_index`` put in ``picture`` (any size, same aspect)."""
    h, w = picture.shape[:2]
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    y = int(h / 6)
    value = 0
    for b in range(BITS):
        x = int((b + 0.5) * w / BITS)
        if gray[y - 2 : y + 3, x - 2 : x + 3].mean() > 127:
            value |= 1 << b
    return value


def write_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), NATIVE_FPS, SIZE)
    for i in range(N_DECODED):
        writer.write(encode_index(i))
    writer.release()


def write_registry(directory: Path, redistribution: str = "no") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    footage = {c: "" for c in registry.footage_columns()}
    footage.update(
        source_id="test_streams",
        root="VIDEO_LOCAL_DIR",
        local_path="streams",
        camera_type="broadcast",
        analysis="owner-research-decision",
        training="unknown",
        redistribution=redistribution,
        permission_evidence="test fixture",
    )
    weights = {c: "" for c in registry.weights_columns()}
    weights.update(
        weights_id="unused", sha256="ab" * 32, status="research-only", permission_evidence="x"
    )
    for name, columns, row in (
        (registry.FOOTAGE_FILE, registry.footage_columns(), footage),
        (registry.WEIGHTS_FILE, registry.weights_columns(), weights),
    ):
        with (directory / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerow(row)


def shot_of(frame: int) -> int:
    for sid, (a, b, _) in enumerate(SHOTS):
        if a <= frame <= b:
            return sid
    raise ValueError(frame)


def calib_valid(frame: int) -> bool:
    return SHOTS[shot_of(frame)][2] == "main_wide" and frame not in NO_CALIB


def _base(frames: pd.DataFrame) -> pd.DataFrame:
    out = frames[["run_id", "frame", "source_frame", "t_s"]].copy()
    out["shot_id"] = [shot_of(int(f)) for f in out["frame"]]
    return out


def run_shots(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    frames = ctx.table("frames").set_index("frame")
    rows = []
    for sid, (a, b, kind) in enumerate(SHOTS):
        rows.append(
            {
                "run_id": ctx.run_id,
                "shot_id": sid,
                "first_frame": a,
                "last_frame": b,
                "first_source_frame": int(frames.loc[a, "source_frame"]),
                "last_source_frame": int(frames.loc[b, "source_frame"]),
                "shot_type": kind,
                "live_candidate": kind == "main_wide",
                "green_share": 0.5,
                "box_height_share": np.nan,
                "n_boxes": np.nan,
            }
        )
    return {"shots": pd.DataFrame(rows)}


def run_calibrate(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    out = _base(ctx.table("frames"))
    valid = np.array([calib_valid(int(f)) for f in out["frame"]])
    h = np.diag([M_PER_PX[0], M_PER_PX[1], 1.0]).ravel()
    for k, name in enumerate(schema.H_COLUMNS):
        out[name] = np.where(valid, h[k], np.nan)
    key = {sid: a for sid, (a, _, kind) in enumerate(SHOTS) if kind == "main_wide"}
    key_frame = [key[s] if v else None for s, v in zip(out["shot_id"], valid, strict=True)]
    own = [k is not None and k == f for k, f in zip(key_frame, out["frame"], strict=True)]
    out["source"] = np.where(own, "keyframe", np.where(valid, "propagated", "none"))
    out["valid"] = valid
    kinds = {sid: kind for sid, (_, _, kind) in enumerate(SHOTS)}
    out["reason"] = [
        "ok" if v else ("not_main_camera" if kinds[s] != "main_wide" else "carry_limit")
        for s, v in zip(out["shot_id"], valid, strict=True)
    ]
    out["key_frame"] = pd.array(key_frame, dtype="Int64")
    t_of = dict(zip(out["frame"], out["t_s"], strict=True))
    out["carry_s"] = [
        np.nan if k is None else abs(t - t_of[k])
        for k, t in zip(key_frame, out["t_s"], strict=True)
    ]
    out["key_status"] = [("accepted" if o else None) for o in own]
    out["loss"] = [(0.01 if o else np.nan) for o in own]
    out["jump_m"] = np.nan
    return {"calibration": out}


def foot(track: int, frame: int) -> tuple[float, float]:
    """Image foot point of a fixture track: four people spread over the picture, slowly
    moving right."""
    slot = track % 10
    return 40.0 + 70.0 * (slot - 1) + 0.5 * frame, 150.0 - 20.0 * (slot % 2)


def ball_px(frame: int) -> tuple[float, float]:
    """Close to track 1's (team A) feet, so possession is decided."""
    x, y = foot(1, frame)
    return x + 3.0, y - 1.0


def run_assemble(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    frames = _base(ctx.table("frames"))
    rows: list[dict[str, Any]] = []
    det = 0
    for f in frames.itertuples():
        kind = SHOTS[f.shot_id][2]
        tracks = (1, 2, 3, 4) if kind == "main_wide" else (5,)
        for t in tracks:
            tid = t + 10 * f.shot_id
            fx, fy = foot(t, f.frame)
            valid = calib_valid(f.frame)
            interpolated = f.frame % 10 == 0 and t == 2 and valid
            team = "A" if t in (1, 2, 5) else "B"
            rows.append(
                {
                    "run_id": f.run_id,
                    "frame": f.frame,
                    "source_frame": f.source_frame,
                    "t_s": f.t_s,
                    "shot_id": f.shot_id,
                    "track_id": tid,
                    "match_track_id": None,
                    "tracklet_id": None if interpolated else tid,
                    "det_id": None if interpolated else det,
                    "role": "player",
                    "x1_px": fx - BOX_W / 2,
                    "y1_px": fy - BOX_H,
                    "x2_px": fx + BOX_W / 2,
                    "y2_px": fy,
                    "foot_x_px": fx,
                    "foot_y_px": fy,
                    "pitch_x_m": fx * M_PER_PX[0] if valid else np.nan,
                    "pitch_y_m": fy * M_PER_PX[1] if valid else np.nan,
                    "pos_source": "interpolated" if interpolated else "observed",
                    "team": team,
                    "team_conf_raw": 0.5,
                    "team_reason": "kit",
                    "calib_valid": valid,
                    "vx_mps": np.nan,
                    "vy_mps": np.nan,
                    "speed_mps": np.nan,
                }
            )
            det += 1
    tracks = pd.DataFrame(rows)
    for c in ("match_track_id", "tracklet_id", "det_id"):
        tracks[c] = pd.array(tracks[c], dtype="Int64")
    balls = []
    for f in frames.itertuples():
        kind = SHOTS[f.shot_id][2]
        state = "missing"
        if kind == "main_wide":
            state = (
                "missing"
                if f.frame in BALL_MISSING
                else "bridged"
                if f.frame in BALL_BRIDGED
                else "observed"
            )
        x, y = ball_px(f.frame) if state != "missing" else (np.nan, np.nan)
        valid = calib_valid(f.frame)
        pitch = valid and state != "missing"
        balls.append(
            {
                "run_id": f.run_id,
                "frame": f.frame,
                "source_frame": f.source_frame,
                "t_s": f.t_s,
                "shot_id": f.shot_id,
                "x_px": x,
                "y_px": y,
                "diameter_px": BALL_D if state != "missing" else np.nan,
                "ball_state": state,
                "det_id": 1000 + f.frame if state == "observed" else None,
                "score_raw": 0.9 if state == "observed" else np.nan,
                "calib_valid": valid,
                "pitch_x_m": x * M_PER_PX[0] if pitch else np.nan,
                "pitch_y_m": y * M_PER_PX[1] if pitch else np.nan,
                "ground_assumed": pitch,
                "vx_mps": np.nan,
                "vy_mps": np.nan,
                "speed_mps": np.nan,
                "size_ratio": np.nan,
                "projection_reliable": pitch,
            }
        )
    ball = pd.DataFrame(balls)
    ball["det_id"] = pd.array(ball["det_id"], dtype="Int64")
    return {"tracks": tracks, "ball": ball}


STAGES = {
    "ingest": INGEST,
    "shots": Stage("shots", "1", ("shots",), run_shots, needs=("ingest",)),
    "calibrate": Stage("calibrate", "1", ("calibration",), run_calibrate, needs=("ingest",)),
    "assemble": Stage("assemble", "1", ("tracks", "ball"), run_assemble, needs=("ingest", "shots")),
    "possession": POSSESSION,
}


def make_run(
    tmp_path: Path, possession: bool = True, redistribution: str = "no"
) -> tuple[RunResult, Path, Path]:
    """A run of the fixture; returns the result, the video root and the registry folder."""
    workspace = tmp_path / "ws"
    videos = tmp_path / "videos"
    write_video(videos / VIDEO)
    reg = workspace / registry.REGISTRY_DIR
    write_registry(reg, redistribution)
    stages: dict[str, Any] = {"ingest": {}, "shots": {}, "calibrate": {}, "assemble": {}}
    if possession:
        stages["possession"] = dict(POSSESSION_PARAMS)
    cfg = EngineConfig.from_dict("clip_run", {"video": VIDEO, "fps": 25, "stages": stages})
    result = run_engine(cfg, workspace, videos, STAGES, REVISION)
    return result, videos, reg
