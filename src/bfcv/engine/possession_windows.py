"""Inputs of possession condition E (``docs/plans/ACTIVE.md``, section 5.18): an engine
run and the owner's labels of one broadcast window, brought to the same frames.

- **Reference.** The label at each processed frame's time ``t_s``, half-open intervals
  (:func:`label_reference`). Label times are written to the millisecond, so a boundary set
  on the frame at 35.816667 s reads 35.817: a frame up to ``LABEL_STEP_S`` before a
  boundary belongs to what follows it (decoded frames are 17 ms apart). ``loose`` is
  ``unattributed``; ``replay`` and ``other_view`` are one state, non-live; a possession or
  view labelled ``unknown``, and the frames after the last label, are not scored.
- **Segments.** One per live interval of the labels (a cut or a replay ends it): transitions
  are counted inside a segment.
- **Input coverage.** What the engine gives the possession stage on reference team time,
  before any possession logic (:func:`input_seconds`, :func:`input_table`).
- **Team mapping.** The engine's A and B are arbitrary in every run, the labels' are kits.
  :func:`crop_rows` and :func:`draw_sheet` show random crops of each engine cluster, without
  any ball or possession; the mapping read off them is one letter per window, the labels'
  team that the engine's A is.

Core dependencies only. Nothing here runs the possession stage.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.engine import possession, schema
from bfcv.engine import possession_eval as pe
from bfcv.engine.annotations import LIVE, Annotations
from bfcv.engine.run import SOURCE_FILE, EngineError

LABEL_STEP_S = 0.001
MAIN = "main_wide"
STATE_OF_LABEL = {
    "A": "A",
    "B": "B",
    "contested": "contested",
    "loose": "unattributed",
    "stopped": "stopped",
    "unknown": pe.UNREFERENCED,
}
OTHER_TEAM = {"A": "B", "B": "A"}
POOLED = "pooled"


def match_of(window_id: str) -> str:
    """``npl_vic_01825`` is a window of ``npl_vic``."""
    return window_id.rsplit("_", 1)[0]


# ---------------------------------------------------------------------------------------
# Reference


@dataclass(frozen=True)
class Reference:
    """The labels on one window's processed frames.

    Attributes:
        state: the reference state (``bfcv.engine.possession_eval``).
        segment: the live interval's number, -1 on other frames.
        live: the label says ``live`` (also where the possession is ``unknown``).
        keeper: the number of the keeper spell (a possession row with the flag), else -1.
    """

    state: NDArray[np.str_]
    segment: NDArray[np.int64]
    live: NDArray[np.bool_]
    keeper: NDArray[np.int64]


def _row_at(rows: pd.DataFrame, t: NDArray[np.float64]) -> NDArray[np.int64]:
    """The row (by position) whose ``[start_s, end_s)`` holds each time, else -1."""
    start, end = rows["start_s"].to_numpy(float), rows["end_s"].to_numpy(float)
    if not len(rows):
        return np.full(len(t), -1)
    at = t + LABEL_STEP_S
    k = np.searchsorted(start, at, side="right") - 1
    return np.where((k >= 0) & (at < end[np.clip(k, 0, None)]), k, -1)


def label_reference(views: pd.DataFrame, states: pd.DataFrame, t: NDArray[np.float64]) -> Reference:
    """One window's ``views`` (``start_s``, ``end_s``, ``view``) and possession ``states``
    (``start_s``, ``end_s``, ``state``, ``keeper``), both in time order, at times ``t``.

    Raises:
        EngineError: if a live frame has no possession label.
    """
    v = _row_at(views, t)
    view = np.where(v >= 0, views["view"].to_numpy(object)[np.clip(v, 0, None)], "")
    live = view == LIVE
    s = _row_at(states, t)
    if (bad := live & (s < 0)).any():
        raise EngineError(f"no possession label on live time, e.g. at {t[bad][0]:.3f} s")
    state = np.full(len(t), pe.UNREFERENCED, dtype=object)
    state[np.isin(view, pe.NON_LIVE_VIEWS)] = pe.NON_LIVE
    labels = states["state"].map(STATE_OF_LABEL).to_numpy(object)
    state[live] = labels[s[live]]
    number = np.cumsum(views["view"].to_numpy(object) == LIVE) - 1
    segment = np.where(live, number[np.clip(v, 0, None)], -1)
    flag = states["keeper"].to_numpy(bool)
    spell = np.where(flag, np.cumsum(flag) - 1, -1)
    keeper = np.where(live, spell[s], -1)
    return Reference(state.astype(str), segment, live, keeper)


# ---------------------------------------------------------------------------------------
# Windows


@dataclass
class Window:
    """One window: the possession stage's input tables and the labels on their frames."""

    window_id: str
    match: str
    frames: pd.DataFrame
    shots: pd.DataFrame
    tracks: pd.DataFrame
    ball: pd.DataFrame
    ref: Reference
    fps: float
    pitch: tuple[float, float]
    height_px: float

    @cached_property
    def t(self) -> NDArray[np.float64]:
        return self.frames["t_s"].to_numpy(float)

    @cached_property
    def dur(self) -> NDArray[np.float64]:
        return possession.frame_durations(self.frames, self.fps)

    @cached_property
    def shot_id(self) -> NDArray[np.int64]:
        return self.ball["shot_id"].to_numpy(np.int64)

    @cached_property
    def main(self) -> NDArray[np.bool_]:
        """Frames the engine calls live: its shot is the main camera's."""
        ids = self.shots.loc[self.shots["shot_type"] == MAIN, "shot_id"]
        return np.isin(self.shot_id, ids)


def load_window(window_id: str, run_dir: Path, labels: Annotations) -> Window:
    """The window's engine tables (``run_dir``) and its labels.

    Raises:
        EngineError: if the ball table does not have one row per processed frame, or a live
            frame has no possession label.
    """
    source = json.loads((run_dir / SOURCE_FILE).read_text())
    frames = schema.read_table("frames", run_dir / "ingest").sort_values("frame")
    ball = schema.read_table("ball", run_dir / "assemble").sort_values("frame")
    if frames["frame"].tolist() != ball["frame"].tolist():
        raise EngineError(f"{run_dir}: the ball table does not cover the processed frames")
    views = labels.views[labels.views["window_id"] == window_id]
    states = labels.possession[labels.possession["window_id"] == window_id]
    return Window(
        window_id=window_id,
        match=match_of(window_id),
        frames=frames.reset_index(drop=True),
        shots=schema.read_table("shots", run_dir / "shots"),
        tracks=schema.read_table("tracks", run_dir / "assemble"),
        ball=ball.reset_index(drop=True),
        ref=label_reference(views, states, frames["t_s"].to_numpy(float)),
        fps=float(source["processed_fps"]),
        pitch=(float(source["pitch_length_m"]), float(source["pitch_width_m"])),
        height_px=float(source["height_px"]),
    )


NEEDS_CALIBRATION = {
    "tracks": ("pitch_x_m", "pitch_y_m", "vx_mps", "vy_mps", "speed_mps"),
    "ball": ("pitch_x_m", "pitch_y_m", "vx_mps", "vy_mps", "speed_mps", "size_ratio"),
}


def without_calibration(w: Window) -> Window:
    """The window as if no frame had a valid calibration: what the image fallback would
    work from everywhere. Pixels, teams and labels stay."""
    tracks, ball = w.tracks.copy(), w.ball.copy()
    tracks[list(NEEDS_CALIBRATION["tracks"])] = np.nan
    ball[list(NEEDS_CALIBRATION["ball"])] = np.nan
    tracks["calib_valid"] = False
    ball[["calib_valid", "ground_assumed", "projection_reliable"]] = False
    return replace(w, tracks=tracks, ball=ball)


# ---------------------------------------------------------------------------------------
# Input coverage


def _since_metres(w: Window) -> NDArray[np.float64]:
    """Seconds since the ball was last observed in metres in the same shot (0 on such a
    frame, infinite before the first)."""
    ball = w.ball
    has = ((ball["ball_state"] == "observed") & ball["pitch_x_m"].notna()).to_numpy(bool)
    last = pd.Series(np.where(has, w.t, np.nan)).groupby(w.shot_id).ffill().to_numpy(float)
    return np.where(np.isnan(last), np.inf, w.t - last)


def input_seconds(w: Window, gaps: Sequence[float]) -> dict[str, float]:
    """Seconds of reference team time with each input, and what the coverage bands need on
    reference live time. ``ball_metres_<gap>_s``: the ball observed in metres on the frame
    or at most ``gap`` seconds before it in the same shot, the ceiling on what spatial mode
    can decide with ``t_gap_max`` at that value."""
    d, team = w.dur, np.isin(w.ref.state, pe.TEAMS)
    observed = (w.ball["ball_state"] == "observed").to_numpy(bool)
    valid = w.ball["calib_valid"].to_numpy(bool)
    since = _since_metres(w)

    def seconds(*on: NDArray[np.bool_]) -> float:
        return float(d[np.logical_and.reduce(on)].sum())

    return {
        "ref_ab_s": seconds(team),
        "ref_a_s": seconds(w.ref.state == "A"),
        "ref_b_s": seconds(w.ref.state == "B"),
        "ref_live_s": seconds(w.ref.live),
        "main_wide_s": seconds(team, w.main),
        "ball_observed_s": seconds(team, observed),
        "calib_valid_s": seconds(team, valid),
        **{f"ball_metres_{g:g}_s": seconds(team, since <= g + possession.EPS) for g in gaps},
        "ball_observed_live_s": seconds(w.ref.live, observed),
        "calib_valid_live_s": seconds(w.ref.live, valid),
    }


def input_table(per: Mapping[str, Mapping[str, float]], without_match: str) -> pd.DataFrame:
    """Per window, pooled, and pooled without ``without_match``: the seconds and, of
    reference team time, each input's share; and what naming the team with more of the ball
    would score, per window and per match (it needs the labels, so it is no arm)."""
    df = pd.DataFrame(per).T
    df["best_window_s"] = df[["ref_a_s", "ref_b_s"]].max(axis=1)
    match = pd.Series([match_of(str(w)) for w in df.index], index=df.index)
    out = df.copy()
    for name, on in (
        (POOLED, np.ones(len(df), bool)),
        (f"{POOLED}_without_{without_match}", (match != without_match).to_numpy()),
    ):
        out.loc[name] = df[on].sum()
        by_match = df.loc[on, ["ref_a_s", "ref_b_s"]].groupby(match[on]).sum()
        out.loc[name, "best_match_s"] = by_match.max(axis=1).sum()
    team = out["ref_ab_s"].where(out["ref_ab_s"] > 0)
    skip = {"ref_ab_s", "ref_a_s", "ref_b_s", "ref_live_s", "best_window_s", "best_match_s"}
    for c in df.columns:
        if c not in skip and not c.endswith("_live_s"):
            out[c.removesuffix("_s")] = out[c] / team
    out["dominant_by_window"] = out["best_window_s"] / team
    out["dominant_by_match"] = out["best_match_s"] / team
    return out


# ---------------------------------------------------------------------------------------
# Team mapping


def mapping_sha256(engine_a: Mapping[str, str]) -> str:
    """The hash that freezes a team mapping (window id to the labels' team of engine A)."""
    text = json.dumps(dict(sorted(engine_a.items())), separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def to_label_teams(states: NDArray[np.str_], engine_a: str) -> NDArray[np.str_]:
    """Engine states under the labels' team names; ``engine_a`` is the labels' team that
    the engine's A is."""
    if engine_a == "A":
        return np.asarray(states)
    return np.array([OTHER_TEAM.get(str(s), str(s)) for s in states])


def crop_rows(tracks: pd.DataFrame, shots: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """``n`` random observed player boxes per engine team (all of them if fewer) on
    main-camera shots, team A first, each team in drawing order."""
    main = shots.loc[shots["shot_type"] == MAIN, "shot_id"]
    rows = tracks[
        tracks["shot_id"].isin(main)
        & tracks["role"].isin(possession.FIELD_ROLES)
        & (tracks["pos_source"] == "observed")
    ].sort_values(["frame", "track_id"])
    rng = np.random.default_rng(seed)
    parts = []
    for team in pe.TEAMS:
        of_team = rows[rows["team"] == team]
        parts.append(of_team.iloc[rng.permutation(len(of_team))[:n]])
    return pd.concat(parts).reset_index(drop=True)


CELL_W, CELL_H, TITLE_H = 110, 220, 28


def draw_sheet(
    rows: pd.DataFrame, images: Mapping[int, NDArray[np.uint8]], title: str, n: int
) -> NDArray[np.uint8]:
    """The crops of :func:`crop_rows` (``images``: BGR by processed frame), engine A in the
    upper row and engine B in the lower, numbered from 1."""
    sheet = np.full((2 * (TITLE_H + CELL_H), max(n, 4) * CELL_W, 3), 235, np.uint8)
    for k, team in enumerate(pe.TEAMS):
        top = k * (TITLE_H + CELL_H)
        cv2.putText(sheet, f"{title}: engine {team}", (6, top + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 1, cv2.LINE_AA)  # fmt: skip
        for i, row in enumerate(rows[rows["team"] == team].itertuples()):
            image = images[int(row.frame)]
            x1, y1 = max(0, int(row.x1_px)), max(0, int(row.y1_px))
            x2, y2 = min(image.shape[1], int(row.x2_px)), min(image.shape[0], int(row.y2_px))
            if x2 <= x1 or y2 <= y1:
                continue
            scale = min((CELL_W - 6) / (x2 - x1), (CELL_H - 20) / (y2 - y1))
            size = (max(1, round((x2 - x1) * scale)), max(1, round((y2 - y1) * scale)))
            crop = cv2.resize(image[y1:y2, x1:x2], size, interpolation=cv2.INTER_CUBIC)
            x, y = i * CELL_W + 3, top + TITLE_H
            sheet[y : y + size[1], x : x + size[0]] = crop
            cv2.putText(sheet, str(i + 1), (x, y + CELL_H - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 1, cv2.LINE_AA)  # fmt: skip
    return sheet
