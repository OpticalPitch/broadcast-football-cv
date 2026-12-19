"""Possession stage (step 2.2, ``docs/possession.md``): synthetic scenarios.

Each scenario builds contract tables (``frames``, ``shots``, ``tracks``, ``ball``) from
positions in pitch metres over time, so the rules are checked on what the engine's
assembly stage writes, without a video.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bfcv.engine import exports, possession, schema
from bfcv.engine.run import EngineError, SourceInfo, StageContext, available_stages

FPS = 25.0
PX_PER_M = 10.0  # the scenes' image: 10 px per metre, origin at pixel (0, 0)
BALL_DIAMETER_PX = 2.2

PARAMS: dict[str, Any] = {
    "r_enter": 1.2,
    "r_exit": 2.0,
    "r_contest": 1.2,
    "v_rel": 3.0,
    "t_enter": 0.2,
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

XY = tuple[float, float] | Callable[[float], tuple[float, float]]


def params(**change: Any) -> possession.PossessionParams:
    return possession.PossessionParams.from_dict({**PARAMS, **change})


def moving(start: tuple[float, float], velocity: tuple[float, float], t0: float = 0.0):
    """A position that moves at ``velocity`` (m/s) from ``start`` at time ``t0``."""
    return lambda t: (start[0] + velocity[0] * (t - t0), start[1] + velocity[1] * (t - t0))


def path(*legs: tuple[float, XY]):
    """Piecewise positions: each leg ``(t_from, xy)`` holds from ``t_from`` to the next."""

    def at(t: float) -> tuple[float, float]:
        xy = legs[0][1]
        for t_from, leg in legs:
            if t >= t_from - 1e-9:
                xy = leg
        return xy(t) if callable(xy) else xy

    return at


@dataclass
class Scene:
    """A synthetic clip: people and a ball in pitch metres on processed frames."""

    seconds: float
    shots: Sequence[tuple[float, float, str]] = ((0.0, float("inf"), "main_wide"),)
    people: list[dict[str, Any]] = field(default_factory=list)
    ball_xy: dict[int, tuple[float, float]] = field(default_factory=dict)
    ball_air: set[int] = field(default_factory=set)
    no_calib: set[int] = field(default_factory=set)

    @property
    def n(self) -> int:
        return round(self.seconds * FPS)

    def t(self, frame: int) -> float:
        return (frame - 1) / FPS

    def frames_in(self, a: float, b: float) -> list[int]:
        """Frames with ``a <= t_s < b``."""
        return [f for f in range(1, self.n + 1) if a - 1e-9 <= self.t(f) < b - 1e-9]

    def shot_of(self, frame: int) -> int:
        t = self.t(frame)
        for i, (a, b, _) in enumerate(self.shots):
            if a - 1e-9 <= t < b - 1e-9:
                return i
        raise AssertionError(f"frame {frame} in no shot")

    def player(
        self,
        track: int,
        team: str,
        xy: XY,
        during: tuple[float, float] = (0.0, float("inf")),
        role: str | None = None,
    ) -> None:
        role = role or ("referee" if team == "referee" else "player")
        for f in self.frames_in(*during):
            pos = xy(self.t(f)) if callable(xy) else xy
            self.people.append(
                {
                    "frame": f,
                    "track_id": track,
                    "team": team,
                    "role": role,
                    "x": pos[0],
                    "y": pos[1],
                }
            )

    def ball(self, xy: XY, during: tuple[float, float] = (0.0, float("inf")), air=False) -> None:
        for f in self.frames_in(*during):
            self.ball_xy[f] = xy(self.t(f)) if callable(xy) else xy
            if air:
                self.ball_air.add(f)

    def no_ball(self, during: tuple[float, float]) -> None:
        for f in self.frames_in(*during):
            self.ball_xy.pop(f, None)

    def invalid_calibration(self, during: tuple[float, float]) -> None:
        self.no_calib |= set(self.frames_in(*during))

    # -- tables ------------------------------------------------------------------------

    def frame_cols(self, frames: Sequence[int]) -> dict[str, Any]:
        return {
            "run_id": "r",
            "frame": list(frames),
            "source_frame": [f - 1 for f in frames],
            "t_s": [self.t(f) for f in frames],
            "shot_id": [self.shot_of(f) for f in frames],
        }

    def frames_table(self) -> pd.DataFrame:
        cols = self.frame_cols(range(1, self.n + 1))
        cols.pop("shot_id")
        return pd.DataFrame(cols)

    def shots_table(self) -> pd.DataFrame:
        rows = []
        for i, (_, _, kind) in enumerate(self.shots):
            fs = [f for f in range(1, self.n + 1) if self.shot_of(f) == i]
            rows.append(
                {
                    "run_id": "r",
                    "shot_id": i,
                    "first_frame": fs[0],
                    "last_frame": fs[-1],
                    "first_source_frame": fs[0] - 1,
                    "last_source_frame": fs[-1] - 1,
                    "shot_type": kind,
                    "live_candidate": kind == "main_wide",
                    "green_share": 0.5,
                    "box_height_share": 0.1,
                    "n_boxes": 10.0,
                }
            )
        return pd.DataFrame(rows)

    def _velocity(self, frames: np.ndarray, xy: np.ndarray, ok: np.ndarray) -> np.ndarray:
        """Velocities by central differences over runs of consecutive frames of one shot
        with metres; NaN on runs shorter than two frames."""
        v = np.full_like(xy, np.nan)
        shots = np.array([self.shot_of(int(f)) for f in frames])
        start = 0
        for i in range(1, len(frames) + 1):
            end_run = (
                i == len(frames)
                or frames[i] != frames[i - 1] + 1
                or shots[i] != shots[i - 1]
                or ok[i] != ok[i - 1]
            )
            if end_run:
                if ok[start] and i - start >= 2:
                    t = (frames[start:i] - 1) / FPS
                    v[start:i, 0] = np.gradient(xy[start:i, 0], t)
                    v[start:i, 1] = np.gradient(xy[start:i, 1], t)
                start = i
        return v

    def tracks_table(self) -> pd.DataFrame:
        df = pd.DataFrame(self.people)
        if df.empty:
            return schema.empty_table("tracks")
        df = df.sort_values(["track_id", "frame"]).reset_index(drop=True)
        calib = ~df["frame"].isin(self.no_calib)
        v = np.full((len(df), 2), np.nan)
        for _, idx in df.groupby("track_id").groups.items():
            idx = np.asarray(idx)
            v[idx] = self._velocity(
                df.loc[idx, "frame"].to_numpy(),
                df.loc[idx, ["x", "y"]].to_numpy(float),
                calib.to_numpy()[idx],
            )
        fx, fy = df["x"] * PX_PER_M, df["y"] * PX_PER_M
        unknown = df["team"] == "unknown"
        out = pd.DataFrame(
            {
                **self.frame_cols(df["frame"].tolist()),
                "track_id": df["track_id"],
                "match_track_id": pd.array([None] * len(df), dtype="Int64"),
                "tracklet_id": pd.array(df["track_id"], dtype="Int64"),
                "det_id": pd.array(df["track_id"], dtype="Int64"),
                "role": df["role"],
                "x1_px": fx - 10,
                "y1_px": fy - 60,
                "x2_px": fx + 10,
                "y2_px": fy,
                "foot_x_px": fx,
                "foot_y_px": fy,
                "pitch_x_m": df["x"].where(calib),
                "pitch_y_m": df["y"].where(calib),
                "pos_source": "observed",
                "team": df["team"],
                "team_conf_raw": np.where(unknown, np.nan, 0.5),
                "team_reason": np.select(
                    [unknown, df["team"] == "referee"], ["low_margin", "referee_class"], "kit"
                ),
                "calib_valid": calib,
                "vx_mps": v[:, 0],
                "vy_mps": v[:, 1],
                "speed_mps": np.hypot(v[:, 0], v[:, 1]),
            }
        )
        schema.validate("tracks", out)
        return out

    def ball_table(self) -> pd.DataFrame:
        frames = np.arange(1, self.n + 1)
        seen = np.array([f in self.ball_xy for f in frames])
        calib = np.array([f not in self.no_calib for f in frames])
        xy = np.array([self.ball_xy.get(int(f), (np.nan, np.nan)) for f in frames], float)
        metres = seen & calib
        v = np.full((len(frames), 2), np.nan)
        v[seen] = self._velocity(frames[seen], xy[seen], metres[seen])
        air = np.array([f in self.ball_air for f in frames])
        out = pd.DataFrame(
            {
                **self.frame_cols(frames.tolist()),
                "x_px": np.where(seen, xy[:, 0] * PX_PER_M, np.nan),
                "y_px": np.where(seen, xy[:, 1] * PX_PER_M, np.nan),
                "diameter_px": np.where(seen, BALL_DIAMETER_PX, np.nan),
                "ball_state": np.where(seen, "observed", "missing"),
                "det_id": pd.array(
                    [int(f) if s else None for f, s in zip(frames, seen, strict=True)],
                    dtype="Int64",
                ),
                "score_raw": np.where(seen, 0.8, np.nan),
                "calib_valid": calib,
                "pitch_x_m": np.where(metres, xy[:, 0], np.nan),
                "pitch_y_m": np.where(metres, xy[:, 1], np.nan),
                "ground_assumed": metres,
                "vx_mps": np.where(metres, v[:, 0], np.nan),
                "vy_mps": np.where(metres, v[:, 1], np.nan),
                "speed_mps": np.where(metres, np.hypot(v[:, 0], v[:, 1]), np.nan),
                "size_ratio": np.where(metres, np.where(air, 3.0, 1.0), np.nan),
                "projection_reliable": metres & ~air,
            }
        )
        # A velocity needs both neighbours' metres; keep the pairs null together.
        out.loc[out["vx_mps"].isna(), ["vy_mps", "speed_mps"]] = np.nan
        schema.validate("ball", out)
        return out

    def run(self, **change: Any) -> pd.DataFrame:
        out = possession.possession_table(
            "r",
            self.frames_table(),
            self.shots_table(),
            self.tracks_table(),
            self.ball_table(),
            params(**change),
            pitch=(105.0, 68.0),
            fps=FPS,
        )
        schema.validate("possession", out)
        return out


def at(df: pd.DataFrame, t: float) -> pd.Series:
    """The row of the frame at time ``t``."""
    return df.loc[(df["t_s"] - t).abs().idxmin()]


def between(df: pd.DataFrame, a: float, b: float) -> pd.DataFrame:
    return df[(df["t_s"] >= a - 1e-9) & (df["t_s"] < b - 1e-9)]


def dribble(scene: Scene, track: int, team: str, during=(0.0, float("inf")), y=30.0) -> None:
    """A player running at 3 m/s along x with the ball 0.5 m ahead of the foot."""
    scene.player(track, team, moving((40.0, y), (3.0, 0.0)), during)
    scene.ball(moving((40.5, y), (3.0, 0.0)), during)


# ---------------------------------------------------------------------------------------
# Parameters and stage


def test_parameters_must_be_complete_and_known() -> None:
    with pytest.raises(EngineError, match="missing keys"):
        possession.PossessionParams.from_dict({k: v for k, v in PARAMS.items() if k != "r_exit"})
    with pytest.raises(EngineError, match="unknown keys"):
        possession.PossessionParams.from_dict({**PARAMS, "r_enter_px": 45})


def test_exit_radius_is_not_inside_the_entry_radius() -> None:
    with pytest.raises(EngineError, match="r_exit"):
        params(r_exit=1.0)


def test_times_and_distances_are_positive() -> None:
    with pytest.raises(EngineError, match="over 0"):
        params(t_enter=0.0)


def test_the_stage_is_registered_and_reads_the_assembled_tables() -> None:
    stage = available_stages()["possession"]
    assert stage.outputs == ("possession",)
    assert set(stage.needs) == {"ingest", "shots", "assemble"}
    assert stage.keys == frozenset(PARAMS) | {"image"}


def _source() -> SourceInfo:
    return SourceInfo(
        source_id="s",
        path="v.mp4",
        fingerprint="f",
        camera_type="broadcast",
        width_px=1920,
        height_px=1080,
        native_fps=25.0,
        container_n_frames=50,
        container_duration_s=2.0,
        processed_fps=FPS,
        pitch_length_m=105.0,
        pitch_width_m=68.0,
        team_a="",
        team_b="",
        teams_source="unset",
        attack_first_half="unknown",
    )


def test_the_stage_writes_one_row_per_processed_frame(tmp_path: Path) -> None:
    scene = Scene(2.0)
    dribble(scene, 1, "A")
    inputs = {}
    for name, df in {
        "frames": scene.frames_table(),
        "shots": scene.shots_table(),
        "tracks": scene.tracks_table(),
        "ball": scene.ball_table(),
    }.items():
        schema.write_table(df, name, tmp_path / name)
        inputs[name] = tmp_path / name
    ctx = StageContext("r", tmp_path / "v.mp4", _source(), PARAMS, "cpu", inputs, tmp_path)
    out = available_stages()["possession"].run(ctx)["possession"]
    schema.validate("possession", out)
    assert out["frame"].tolist() == list(range(1, 51))
    assert (out["team_possession"] == "A").all()


# ---------------------------------------------------------------------------------------
# Durations and views


def test_frame_durations_sum_to_the_source_duration() -> None:
    scene = Scene(3.0, shots=((0, 1, "main_wide"), (1, 2, "close"), (2, 9, "main_wide")))
    dribble(scene, 1, "A", (0, 1))
    dribble(scene, 2, "A", (2, 3))
    out = scene.run()
    assert out["dur_s"].sum() == pytest.approx(3.0)
    assert out["dur_s"].iloc[-1] == pytest.approx(1 / FPS)


def test_durations_follow_the_frame_times_not_the_frame_count() -> None:
    frames = pd.DataFrame(
        {"run_id": "r", "frame": [1, 2, 3], "source_frame": [0, 2, 3], "t_s": [0.0, 0.1, 0.14]}
    )
    assert possession.frame_durations(frames, FPS).tolist() == pytest.approx([0.1, 0.04, 0.04])


def test_non_live_views_carry_no_possession() -> None:
    scene = Scene(3.0, shots=((0, 1, "main_wide"), (1, 2, "close"), (2, 9, "other")))
    dribble(scene, 1, "A", (0, 1))
    scene.ball((45.0, 30.0), (1, 3))
    out = scene.run()
    close = between(out, 1, 2)
    assert (close["view_state"] == "other_view").all()
    assert (close["team_possession"] == "none").all()
    assert (close["reason"] == "non_live_view").all()
    assert (close["ball_obs"] == "observed").all()  # what the frame shows, never judged
    assert (between(out, 2, 3)["view_state"] == "other_view").all()
    assert (between(out, 0, 1)["view_state"] == "live").all()


def test_unknown_shot_type_is_an_unknown_view() -> None:
    scene = Scene(1.0, shots=((0, 9, "unknown"),))
    out = scene.run()
    assert (out["view_state"] == "unknown").all()
    assert (out["team_possession"] == "none").all()


# ---------------------------------------------------------------------------------------
# Control: dribble, back-dating, referees, the air


def test_dribble_is_one_controlled_possession() -> None:
    scene = Scene(3.0)
    dribble(scene, 7, "A")
    scene.player(8, "B", (60.0, 40.0))
    out = scene.run()
    assert (out["team_possession"] == "A").all()
    assert (out["ball_control"] == "player").all()
    assert (out["controller_track_id"] == 7).all()
    assert (out["play_state"] == "in_play").all()
    assert (out["evidence_mode"] == "spatial").all()
    assert set(out["reason"].iloc[:5]) == {"control_established"}
    assert set(out["reason"].iloc[5:]) == {"control_held"}
    assert at(out, 1.0)["dist"] == pytest.approx(0.5)
    assert at(out, 1.0)["dist_unit"] == "m"
    assert at(out, 1.0)["rel_speed"] == pytest.approx(0.0, abs=1e-6)
    assert at(out, 1.0)["second_dist"] > 10


def test_control_is_back_dated_to_the_start_of_its_window() -> None:
    scene = Scene(3.0)
    scene.player(1, "A", (40.0, 30.0))
    # Rolling in at 2 m/s (under v_rel) from 4 m away; within r_enter from t = 1.4 s.
    scene.ball(path((0.0, moving((36.0, 30.0), (2.0, 0.0))), (2.0, (40.0, 30.0))))
    out = scene.run()
    first = out[out["ball_control"] == "player"].iloc[0]
    assert first["t_s"] == pytest.approx(1.4)
    assert first["reason"] == "control_established"
    before = between(out, 0.0, 1.4)
    assert (before["team_possession"] == "unknown").all()
    assert (before["reason"] == "after_cut").all()


def test_a_fast_ball_passing_a_player_is_not_controlled() -> None:
    scene = Scene(2.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.ball(moving((30.0, 30.3), (10.0, 0.0)))  # 10 m/s past the foot: over v_rel
    out = scene.run()
    assert not (out["ball_control"] == "player").any()


def test_referees_never_control_the_ball() -> None:
    scene = Scene(2.0)
    scene.player(1, "referee", (40.0, 30.0))
    scene.ball((40.3, 30.0))
    out = scene.run()
    assert not (out["ball_control"] == "player").any()
    assert (out["team_possession"] == "unknown").all()


def test_an_airborne_ball_is_not_controlled_and_has_no_distance_in_metres() -> None:
    scene = Scene(2.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.ball(moving((39.0, 30.0), (1.0, 0.0)), air=True)
    out = scene.run()
    assert (out["ball_height"] == "in_flight").all()
    assert not (out["ball_control"] == "player").any()
    assert out["dist"].isna().all()
    assert (out["dist_unit"] == "none").all()


# ---------------------------------------------------------------------------------------
# Passes, interceptions, loose balls, clearances


def _pass(receiver_team: str) -> pd.DataFrame:
    """A1 holds the ball 1 s, passes 10 m at 10 m/s; the receiver holds it from t = 2 s."""
    scene = Scene(3.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, receiver_team, (51.0, 30.0))
    scene.ball(
        path(
            (0.0, (40.5, 30.0)), (1.0, moving((40.5, 30.0), (10.0, 0.0), 1.0)), (2.0, (50.5, 30.0))
        )
    )
    return scene.run()


def test_a_completed_pass_keeps_the_team_in_possession() -> None:
    out = _pass("A")
    assert (out["team_possession"] == "A").all()
    assert (between(out, 0.0, 1.1)["controller_track_id"] == 1).all()
    flight = between(out, 1.2, 1.9)
    assert flight["controller_track_id"].isna().all()
    assert (flight["ball_control"] == "loose").all()
    assert (flight["reason"] == "loose_within_limit").all()
    assert (between(out, 2.1, 3.0)["controller_track_id"] == 2).all()
    assert "teammate_control" in set(between(out, 1.9, 2.3)["reason"])
    assert "opponent_control" not in set(out["reason"])


def test_an_interception_changes_possession() -> None:
    out = _pass("B")
    assert (between(out, 0.0, 1.9)["team_possession"] == "A").all()
    assert (between(out, 2.1, 3.0)["team_possession"] == "B").all()
    assert "opponent_control" in set(between(out, 1.9, 2.3)["reason"])


def test_a_long_loose_ball_becomes_unattributed() -> None:
    scene = Scene(5.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.ball(path((0.0, (40.5, 30.0)), (1.0, moving((40.5, 30.0), (5.0, 0.0), 1.0))))
    out = scene.run()
    # Control ends when the ball is beyond r_exit (t = 1.32 s); A holds 2 s more.
    assert (between(out, 1.4, 3.3)["team_possession"] == "A").all()
    late = between(out, 3.4, 5.0)
    assert (late["team_possession"] == "unattributed").all()
    assert (late["reason"] == "loose_expired").all()
    assert (late["play_state"] == "in_play").all()


def _clearance(flight_s: float) -> pd.DataFrame:
    """A1 controls 1 s, then the ball flies at 10 m/s for ``flight_s`` and lands at B1."""
    scene = Scene(2.0 + flight_s)
    land = (40.5 + 10.0 * flight_s, 30.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "B", (land[0] + 0.5, 30.0))
    scene.ball((40.5, 30.0), (0.0, 1.0))
    scene.ball(moving((40.5, 30.0), (10.0, 0.0), 1.0), (1.0, 1.0 + flight_s), air=True)
    scene.ball(land, (1.0 + flight_s, 9.0))
    return scene.run()


def test_a_clearance_in_the_air_stays_with_the_kicking_team_until_it_lands() -> None:
    out = _clearance(3.0)
    flight = between(out, 1.0, 4.0)
    assert (flight["team_possession"] == "A").all()
    assert (flight["ball_height"] == "in_flight").all()
    assert (flight["reason"] == "pass_or_flight").all()
    assert flight["dist"].isna().all()
    assert (between(out, 4.1, 5.0)["team_possession"] == "B").all()


def test_a_flight_longer_than_its_limit_becomes_unattributed() -> None:
    out = _clearance(5.0)
    assert (between(out, 1.0, 5.0)["team_possession"] == "A").all()
    late = between(out, 5.1, 6.0)
    assert (late["team_possession"] == "unattributed").all()
    assert (late["reason"] == "flight_expired").all()


# ---------------------------------------------------------------------------------------
# Duels and contests


def test_a_fifty_fifty_ball_is_contested_and_never_allocated() -> None:
    scene = Scene(4.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "B", path((0.0, (41.0, 30.0)), (2.0, moving((41.0, 30.0), (4.0, 0.0), 2.0))))
    # The ball arrives between them, so both are within r_contest from the same frame;
    # B2 runs off at t = 2 s and leaves it to A1.
    scene.ball(path((0.0, moving((40.5, 28.0), (0.0, 2.0))), (1.0, (40.5, 30.0))))
    out = scene.run()
    duel = between(out, 1.0, 2.1)
    assert (duel["team_possession"] == "contested").all()
    assert (duel["ball_control"] == "contested").all()
    assert duel["controller_track_id"].isna().all()
    won = between(out, 2.3, 4.0)
    assert (won["team_possession"] == "A").all()
    assert (won["controller_track_id"] == 1).all()


def test_a_challenge_on_a_player_in_control_does_not_take_possession() -> None:
    scene = Scene(3.0)
    dribble(scene, 1, "A")
    scene.player(2, "B", moving((40.5, 30.8), (3.0, 0.0)), (1.0, 2.0))  # alongside, 0.8 m
    out = scene.run()
    assert (out["team_possession"] == "A").all()
    assert (out["controller_track_id"] == 1).all()
    assert at(out, 1.5)["second_dist"] == pytest.approx(0.8)


def test_a_contested_ball_that_leaves_both_returns_to_the_previous_possession() -> None:
    scene = Scene(6.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "A", (45.0, 33.0))
    scene.player(3, "B", (46.0, 33.0))
    # A1 holds 1 s; a pass of 0.5 s reaches the 50-50 between A2 and B3 at (45.5, 33);
    # contested 1 s; then the ball runs loose into space at 4 m/s (over v_rel).
    scene.ball(
        path(
            (0.0, (40.5, 30.0)),
            (1.0, moving((40.5, 30.0), (10.0, 6.0), 1.0)),
            (1.5, (45.5, 33.0)),
            (2.5, moving((45.5, 33.0), (0.0, -4.0), 2.5)),
        )
    )
    out = scene.run()
    assert (between(out, 1.6, 2.5)["team_possession"] == "contested").all()
    after = between(out, 3.0, 3.5)
    assert (after["team_possession"] == "A").all()
    assert (after["reason"] == "loose_within_limit").all()


# ---------------------------------------------------------------------------------------
# Cuts, gaps, calibration, identity


def test_a_cut_resets_control_and_possession() -> None:
    scene = Scene(4.0, shots=((0, 2, "main_wide"), (2, 9, "main_wide")))
    dribble(scene, 1, "A", (0, 2))
    scene.player(2, "A", (80.0, 30.0), (2, 4))
    scene.ball(moving((60.0, 30.0), (2.0, 0.0), 2.0), (2, 4))  # loose, nobody near
    out = scene.run()
    second = between(out, 2.0, 4.0)
    assert (second["team_possession"] == "unknown").all()
    assert (second["reason"] == "after_cut").all()


def test_control_after_a_cut_is_established_again_not_held() -> None:
    scene = Scene(4.0, shots=((0, 2, "main_wide"), (2, 9, "main_wide")))
    dribble(scene, 1, "A", (0, 2))
    dribble(scene, 2, "A", (2, 4), y=40.0)
    out = scene.run()
    first_of_shot = at(out, 2.0)
    assert first_of_shot["shot_id"] == 1
    assert first_of_shot["reason"] == "control_established"
    assert (out["team_possession"] == "A").all()


def test_a_short_ball_gap_holds_every_state() -> None:
    scene = Scene(3.0)
    dribble(scene, 1, "A")
    scene.no_ball((1.0, 1.4))
    out = scene.run()
    gap = between(out, 1.0, 1.4)
    assert (gap["ball_obs"] == "missing").all()
    assert (gap["team_possession"] == "A").all()
    assert (gap["controller_track_id"] == 1).all()
    assert (gap["reason"] == "ball_missing_hold").all()
    assert (gap["ball_height"] == "unknown").all()


def test_a_long_ball_gap_becomes_unknown_until_control_again() -> None:
    scene = Scene(3.0)
    dribble(scene, 1, "A")
    scene.no_ball((1.0, 2.0))
    out = scene.run()
    # Last observation at 0.96 s: held to 1.46 s, unknown after.
    assert (between(out, 1.0, 1.47)["team_possession"] == "A").all()
    lost = between(out, 1.48, 2.0)
    assert (lost["team_possession"] == "unknown").all()
    assert (lost["reason"] == "ball_missing_expired").all()
    assert at(out, 2.0)["reason"] == "control_established"
    assert (between(out, 2.0, 3.0)["team_possession"] == "A").all()


def test_invalid_calibration_beyond_the_gap_limit_is_unknown() -> None:
    scene = Scene(3.0)
    dribble(scene, 1, "A")
    scene.invalid_calibration((1.0, 2.0))
    out = scene.run()
    assert (between(out, 1.0, 1.47)["team_possession"] == "A").all()
    lost = between(out, 1.48, 2.0)
    assert (lost["team_possession"] == "unknown").all()
    assert (lost["reason"] == "calibration_invalid").all()
    assert (lost["ball_height"] == "unknown").all()
    assert (between(out, 2.0, 3.0)["team_possession"] == "A").all()


def test_a_new_track_on_the_controller_keeps_possession_without_a_transition() -> None:
    scene = Scene(3.0)
    scene.player(1, "A", moving((40.0, 30.0), (3.0, 0.0)), (0.0, 1.5))
    scene.player(3, "A", moving((40.0, 30.0), (3.0, 0.0)), (1.5, 3.0))
    scene.ball(moving((40.5, 30.0), (3.0, 0.0)))
    out = scene.run()
    assert (out["team_possession"] == "A").all()
    assert (out["ball_control"] == "player").all()
    assert at(out, 1.48)["controller_track_id"] == 1
    assert at(out, 1.52)["controller_track_id"] == 3
    assert at(out, 1.52)["reason"] == "controller_track_changed"


# ---------------------------------------------------------------------------------------
# Unknown teams, stoppages, false balls


def test_a_controller_of_unknown_team_holds_possession_only_within_the_loose_limit() -> None:
    scene = Scene(6.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "unknown", (51.0, 30.0))
    scene.ball(
        path(
            (0.0, (40.5, 30.0)), (1.0, moving((40.5, 30.0), (10.0, 0.0), 1.0)), (2.0, (50.5, 30.0))
        )
    )
    out = scene.run()
    held = between(out, 2.1, 3.1)
    assert (held["team_possession"] == "A").all()
    assert (held["controller_track_id"] == 2).all()
    assert (held["reason"] == "controller_team_unknown").all()
    late = between(out, 3.3, 6.0)
    assert (late["team_possession"] == "unattributed").all()
    assert (late["ball_control"] == "player").all()


def test_a_controller_of_unknown_team_starts_no_possession() -> None:
    scene = Scene(2.0)
    scene.player(1, "unknown", (40.0, 30.0))
    scene.ball((40.5, 30.0))
    out = scene.run()
    assert (out["team_possession"] == "unattributed").all()
    assert (out["reason"] == "controller_team_unknown").all()


def test_a_ball_beyond_the_touchline_stops_play_until_the_next_control() -> None:
    scene = Scene(5.0)
    scene.player(1, "A", (50.0, 66.0), (0.0, 2.0))  # then out of view
    scene.player(2, "B", (50.0, 67.3), (3.4, 5.0))
    # A1 holds 1 s; the ball rolls over y = 68 at 5 m/s (beyond 69 m from t = 1.64 s) and
    # stops beside the pitch; B2 picks it up out of view and throws it in at t = 3.5 s.
    scene.ball(
        path(
            (0.0, (50.5, 66.0)),
            (1.0, moving((50.5, 66.0), (0.0, 5.0), 1.0)),
            (2.0, (50.5, 71.0)),
            (3.5, (50.5, 67.0)),
        )
    )
    scene.no_ball((3.0, 3.5))
    out = scene.run()
    assert at(out, 1.6)["play_state"] == "in_play"
    stop = between(out, 1.64, 3.5)
    assert (stop["play_state"] == "stopped").all()
    assert (stop["team_possession"] == "none").all()
    assert (stop["reason"] == "stoppage_out_of_line").all()
    restart = between(out, 3.5, 5.0)
    assert (restart["team_possession"] == "B").all()
    assert restart["reason"].iloc[0] == "control_established"


def test_a_short_excursion_beyond_the_line_is_not_a_stoppage() -> None:
    scene = Scene(4.0)
    scene.player(1, "A", (50.0, 66.0))
    # Beyond 69 m from t = 1.44 s to 1.76 s only (0.36 s, under t_out).
    scene.ball(
        path(
            (0.0, (50.5, 66.0)),
            (1.0, moving((50.5, 66.0), (0.0, 7.0), 1.0)),
            (1.6, moving((50.5, 70.2), (0.0, -7.0), 1.6)),
            (2.2, (50.5, 66.0)),
        )
    )
    out = scene.run()
    assert not (out["play_state"] == "stopped").any()


def test_a_static_ball_far_from_every_player_is_rejected() -> None:
    scene = Scene(4.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.ball((80.0, 10.0))  # a logo, a lamp, a ball beside the pitch
    out = scene.run()
    assert (out["ball_obs"] == "rejected").all()
    assert (out["reason"] == "ball_rejected").all()
    assert (out["ball_height"] == "unknown").all()


def test_a_static_ball_at_a_players_feet_is_kept() -> None:
    scene = Scene(4.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.ball((40.5, 30.0))
    out = scene.run()
    assert (out["ball_obs"] == "observed").all()
    assert (out["team_possession"] == "A").all()


def test_a_ball_that_jumps_faster_than_any_kick_is_rejected() -> None:
    scene = Scene(3.0)
    dribble(scene, 1, "A")
    jump = scene.frames_in(1.0, 1.04)[0]
    scene.ball_xy[jump] = (95.0, 5.0)
    out = scene.run()
    assert out.loc[out["frame"] == jump, "ball_obs"].item() == "rejected"
    assert (out["team_possession"] == "A").all()
    assert (out["controller_track_id"] == 1).all()


def test_play_state_is_unknown_without_evidence() -> None:
    scene = Scene(1.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "B", (30.0, 30.0))
    scene.ball((35.0, 30.0))  # static, nobody within r_enter, under t_static
    out = scene.run()
    assert (out["play_state"] == "unknown").all()
    assert (out["team_possession"] == "unknown").all()


# ---------------------------------------------------------------------------------------
# Image fallback (arm P3, ``docs/possession.md`` 5.2). The scenes draw 10 px per metre and
# boxes 60 px tall: 0.67 box heights are 4.02 m, 1.1 are 6.6 m, 1.7 per second are 10.2 m/s.

IMAGE = {"r_enter": 0.67, "r_exit": 1.1, "r_contest": 0.67, "v_rel": 1.7, "window_s": 0.12}


def run_image(
    scene: Scene, pan_px_s: float = 0.0, heights: dict[int, float] | None = None, **change: Any
) -> pd.DataFrame:
    """The stage with the fallback on; ``pan_px_s`` moves the whole picture, ``heights``
    redraws players' boxes."""
    tracks, ball = scene.tracks_table(), scene.ball_table()
    for col in ("x1_px", "x2_px", "foot_x_px"):
        tracks[col] += pan_px_s * tracks["t_s"]
    ball["x_px"] += pan_px_s * ball["t_s"]
    for track, height in (heights or {}).items():
        of = tracks["track_id"] == track
        tracks.loc[of, "y1_px"] = tracks.loc[of, "y2_px"] - height
    image = {**IMAGE, **change.pop("image", {})}
    out = possession.possession_table(
        "r", scene.frames_table(), scene.shots_table(), tracks, ball,
        params(image=image, **change), pitch=(105.0, 68.0), fps=FPS,
    )  # fmt: skip
    schema.validate("possession", out)
    return out


@pytest.mark.parametrize(
    ("image", "message"),
    [
        ({k: v for k, v in IMAGE.items() if k != "v_rel"}, "image: missing keys.*v_rel"),
        ({**IMAGE, "t_enter": 0.2}, "image: .*unknown keys.*t_enter"),
        ({**IMAGE, "r_exit": 0.5}, "image: r_exit"),
        ({**IMAGE, "r_enter": 0.0}, "image: .*over 0"),
        (None, "image: parameters must be a mapping"),
    ],
)
def test_image_parameters_are_complete_known_and_positive(image: Any, message: str) -> None:
    with pytest.raises(EngineError, match=message):
        params(image=image)


def test_with_a_valid_calibration_the_fallback_changes_nothing() -> None:
    scene = Scene(4.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "B", (51.0, 30.0))
    scene.ball(path((0.0, (40.5, 30.0)), (1.0, moving((40.5, 30.0), (10.0, 0.0), 1.0)),
                    (2.0, (50.5, 30.0))))  # fmt: skip
    scene.no_ball((2.5, 2.8))
    pd.testing.assert_frame_equal(run_image(scene), scene.run())


def test_without_calibration_distances_are_box_heights() -> None:
    scene = Scene(2.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "B", (60.0, 30.0))
    scene.ball((43.0, 30.0))  # 30 px: half a box height; 3 m would be beyond r_enter
    scene.invalid_calibration((0.0, 2.0))
    out = run_image(scene)
    assert (out["team_possession"] == "A").all()
    assert (out["controller_track_id"] == 1).all()
    assert (out["evidence_mode"] == "image").all()
    assert (out["dist_unit"] == "px_norm").all()
    assert out["dist"].to_numpy() == pytest.approx(0.5)
    assert out["second_dist"].to_numpy() == pytest.approx(170 / 60)
    assert out["rel_speed"].to_numpy() == pytest.approx(0.0, abs=1e-9)
    assert (out["ball_height"] == "unknown").all()
    # The same scene without the fallback stays undecided.
    assert (scene.run()["team_possession"] == "unknown").all()


def test_each_player_is_measured_in_their_own_box_height() -> None:
    scene = Scene(1.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "B", (44.0, 30.0))
    scene.ball((41.5, 30.0))  # 15 px from A, 25 px from B
    scene.invalid_calibration((0.0, 1.0))
    out = run_image(scene, heights={2: 200.0}, image={"r_contest": 0.1})
    assert (out["team_possession"] == "B").all()  # 0.125 of B's height, 0.25 of A's
    assert out["dist"].to_numpy() == pytest.approx(0.125)


def test_a_moving_camera_does_not_change_the_relative_speed() -> None:
    scene = Scene(2.0)
    dribble(scene, 1, "A")
    scene.invalid_calibration((0.0, 2.0))
    out = run_image(scene, pan_px_s=600.0)  # 10 box heights per second
    assert (out["team_possession"] == "A").all()
    assert out["rel_speed"].to_numpy() == pytest.approx(0.0, abs=1e-6)


def test_a_fast_ball_is_not_controlled_in_the_image() -> None:
    scene = Scene(1.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.ball(moving((30.0, 30.0), (20.0, 0.0)))  # 200 px/s: 3.3 box heights per second
    scene.invalid_calibration((0.0, 1.0))
    out = run_image(scene)
    assert at(out, 0.5)["rel_speed"] == pytest.approx(200 / 60)
    assert not (out["ball_control"] == "player").any()
    assert (run_image(scene, image={"v_rel": 3.4})["ball_control"] == "player").any()


def test_control_in_the_image_ends_beyond_its_exit_distance() -> None:
    scene = Scene(6.0)
    scene.player(1, "A", (40.0, 30.0))
    # Away at 4 m/s from t = 1 s: past 1.1 box heights (6.6 m) at t = 2.65 s.
    scene.ball(path((0.0, (40.0, 30.0)), (1.0, moving((40.0, 30.0), (4.0, 0.0), 1.0))))
    scene.invalid_calibration((0.0, 6.0))
    out = run_image(scene)
    held = out[out["ball_control"] == "player"]
    assert held["t_s"].max() == pytest.approx(2.64)
    assert at(out, 4.0)["team_possession"] == "A"  # loose, within t_loose_max
    assert at(out, 5.0)["team_possession"] == "unattributed"


def test_opponents_at_the_ball_contest_it_in_the_image() -> None:
    scene = Scene(1.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "B", (43.0, 30.0))
    scene.ball((41.5, 30.0))
    scene.invalid_calibration((0.0, 1.0))
    assert (run_image(scene)["team_possession"] == "contested").all()


def test_a_change_of_mode_resets_nothing() -> None:
    scene = Scene(6.0)
    dribble(scene, 1, "A")
    scene.invalid_calibration((2.0, 4.0))
    out = run_image(scene)
    assert (out["team_possession"] == "A").all()
    assert (out["controller_track_id"] == 1).all()
    assert (out["reason"] == "control_established").sum() == 5  # once, at the start
    modes = [set(between(out, a, b)["evidence_mode"]) for a, b in ((0, 2), (2, 4), (4, 6))]
    assert modes == [{"spatial"}, {"image"}, {"spatial"}]


def test_a_held_gap_keeps_the_mode_of_the_last_evidence() -> None:
    scene = Scene(3.0)
    dribble(scene, 1, "A")
    scene.no_ball((1.0, 1.4))
    scene.invalid_calibration((0.0, 1.2))
    out = run_image(scene)
    gap = between(out, 1.0, 1.4)
    assert set(gap["evidence_mode"]) == {"image"}
    assert set(gap["reason"]) == {"ball_missing_hold"}
    assert set(between(out, 1.4, 3.0)["evidence_mode"]) == {"spatial"}


def test_without_a_player_row_an_image_frame_has_no_candidate() -> None:
    scene = Scene(2.0)
    scene.player(1, "A", (40.0, 30.0), (0.0, 1.0))
    scene.player(3, "referee", (40.5, 30.0))
    scene.ball((40.5, 30.0))
    scene.invalid_calibration((0.0, 2.0))
    out = run_image(scene)
    assert set(between(out, 1.0, 2.0)["reason"]) == {"no_candidate"}
    assert at(out, 1.9)["team_possession"] == "unknown"


def test_the_image_decides_nothing_about_the_lines() -> None:
    scene = Scene(3.0)
    scene.player(1, "A", (40.0, 60.0))
    scene.ball((40.0, 72.0))  # 4 m beyond the touchline, nobody near
    scene.invalid_calibration((0.0, 3.0))
    assert not (run_image(scene, t_static=5.0)["play_state"] == "stopped").any()
    # Beyond the line in metres for 0.2 s on each side of 0.2 s in the image: 0.4 s in all.
    scene.no_calib = set(scene.frames_in(0.2, 0.4)) | set(scene.frames_in(0.6, 3.0))
    out = run_image(scene, t_static=5.0)
    assert (out["play_state"] == "stopped").all()


def test_a_still_ball_at_a_players_feet_is_no_false_ball_in_the_image() -> None:
    scene = Scene(3.0)
    scene.player(1, "A", (40.0, 30.0))
    scene.ball((41.0, 30.0))
    scene.invalid_calibration((0.0, 3.0))
    assert (run_image(scene)["ball_obs"] == "observed").all()
    far = Scene(3.0)
    far.player(1, "A", (40.0, 30.0))
    far.ball((60.0, 30.0))
    far.invalid_calibration((0.0, 3.0))
    assert (run_image(far)["ball_obs"] == "rejected").all()


def test_control_is_handed_over_between_tracks_only_in_metres() -> None:
    scene = Scene(3.0)
    scene.player(1, "A", (40.0, 30.0), (0.0, 1.0))
    scene.player(2, "A", (40.2, 30.0), (1.0, 3.0))
    scene.ball((40.4, 30.0))
    assert "controller_track_changed" in set(run_image(scene)["reason"])
    scene.invalid_calibration((0.0, 3.0))
    out = run_image(scene)
    assert "controller_track_changed" not in set(out["reason"])
    assert (out["team_possession"] == "A").all()
    assert at(out, 2.0)["controller_track_id"] == 2


def test_places_in_the_image_are_never_compared_with_metres() -> None:
    """At the corner of the pitch, box heights from the ball and metres are numbers of the
    same size; the new track is 3 m from the old one, so it is no successor."""
    scene = Scene(3.0)
    scene.player(1, "A", (0.5, 4.0), (0.0, 1.0))
    scene.player(2, "A", (0.5, 1.0), (1.0, 3.0))
    scene.ball((0.5, 3.9))
    scene.invalid_calibration((0.0, 1.0))
    assert "controller_track_changed" not in set(run_image(scene)["reason"])


def test_a_track_first_seen_without_metres_is_not_a_new_track_later() -> None:
    """Track 2 stands beside the controller throughout; its first row with metres comes
    just after the controller vanishes. It is no successor."""
    scene = Scene(3.0)
    scene.player(1, "A", (40.0, 30.0), (0.0, 1.0))
    scene.player(2, "A", (41.5, 30.0))
    scene.ball((40.1, 30.0))
    scene.invalid_calibration((0.0, 0.9))
    tracks = scene.tracks_table()
    late = (tracks["track_id"] == 2) & tracks["t_s"].between(0.9, 1.01)
    tracks.loc[late, ["pitch_x_m", "pitch_y_m", "vx_mps", "vy_mps", "speed_mps"]] = np.nan
    out = possession.possession_table(
        "r", scene.frames_table(), scene.shots_table(), tracks, scene.ball_table(),
        params(image=IMAGE), pitch=(105.0, 68.0), fps=FPS,
    )  # fmt: skip
    assert "controller_track_changed" not in set(out["reason"])


# ---------------------------------------------------------------------------------------
# Exports (step 2.4) of the stage's own table


def test_the_exports_partition_the_stage_table() -> None:
    """An interception, a cut, a close-up and a new live shot: the spans give back every
    frame's value, and the partition and spans sum to the source duration."""
    scene = Scene(6.0, shots=((0, 3, "main_wide"), (3, 4, "close"), (4, 9, "main_wide")))
    scene.player(1, "A", (40.0, 30.0))
    scene.player(2, "B", (51.0, 30.0))
    scene.ball(
        path(
            (0.0, (40.5, 30.0)), (1.0, moving((40.5, 30.0), (10.0, 0.0), 1.0)), (2.0, (50.5, 30.0))
        )
    )
    poss = scene.run()
    ball = scene.ball_table()
    spans = exports.possession_spans(poss)
    expanded = np.repeat(spans["team_possession"].to_numpy(), spans["n_frames"].to_numpy())
    assert expanded.tolist() == poss["team_possession"].tolist()
    assert spans["shot_id"].tolist() == sorted(spans["shot_id"])
    assert spans.iloc[-1]["end_t_s"] == pytest.approx(6.0)
    assert "opponent_control" in set(spans["end_reason"])
    assert "shot_end" in set(spans["end_reason"])
    stats = exports.match_stats(poss, params=PARAMS, source={}, stage_key="k",
                                commercial_status="research-only")  # fmt: skip
    assert sum(stats["durations_s"].values()) == pytest.approx(6.0)
    assert stats["durations_s"]["other_view"] == pytest.approx(1.0)
    assert stats["durations_s"]["team_a"] > 0 and stats["durations_s"]["team_b"] > 0
    quality = exports.quality_report(poss, ball, stage_key="k", commercial_status="r")
    assert quality["shots"] == {"total": 3, "live": 2, "cuts": 2}
    # Control is back-dated to each live shot's first frame: no unknown time after a cut.
    assert quality["unknown_after_cuts"]["seconds"] == 0.0
