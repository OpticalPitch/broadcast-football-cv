"""Possession stage: who has the ball, frame by frame (``docs/plans/ACTIVE.md``, step 2.2;
the definitions are ``docs/possession.md``, approved by the owner on 2026-12-15).

The stage reads ``frames``, ``shots``, ``tracks`` and ``ball`` and writes ``possession``.
It runs no model: changing a threshold reruns this stage alone, in seconds. Without the
optional ``image`` parameters it runs in spatial mode only (arm P2): a frame without metres
is evidence-free. With them, the image fallback (arm P3) judges the frames without a valid
calibration; step 2.3 decides whether it passes its bar (``docs/possession.md``, 5.2), and
until then no config of the engine sets them.

Per processed frame, three dimensions are kept apart (``docs/possession.md``, section 3):

- A, the view: ``live`` on a ``main_wide`` shot; ``other_view`` on ``close`` and ``other``;
  ``unknown`` on ``unknown``. ``replay`` is never written: no replay detector exists
  (risk 5), and its leakage is measured in step 2.3. Non-live frames carry nothing else.
- B, match and ball: the ball observed (a box on the frame), missing (no box, or a
  bridged position: B1a has none) or rejected (section 4.5); on the ground or possibly in
  the air (the assembly stage's ``projection_reliable``, which applies ``air_ratio`` and
  ``v_flight``); play stopped (the ball beyond a line, rule 1 of section 4.6; the restart
  rule 2 is not implemented), in play or unknown.
- C, who has the ball: player control with hysteresis (4.1), team possession through
  passes, flights and loose phases within limits (4.2), contests (4.4).

Each live shot runs on its own: a cut resets every state (4.7). Inside a shot, three
passes over its frames:

1. The ball. Observed boxes are rejected when they stay within one diameter of one image
   point for longer than ``t_static`` with no player within ``r_exit`` on any of those
   frames, or when reaching them from the last accepted ground ball needs a speed over
   ``v_reject``.
2. Control. A frame is evidence-free (a "gap") when the ball is missing or rejected, has
   no metres (calibration invalid) or no player has metres. Gaps hold every state up to
   ``t_gap_max`` after the last frame with evidence, then end control. On a frame with a
   ground ball in metres: the players within ``r_enter`` whose speed relative to the ball
   is at most ``v_rel`` qualify, the nearest wins, and the frame is a contest frame when
   players of both teams are within ``r_contest``. A player establishes control after
   ``t_enter`` of frames won (a contest after ``t_enter`` of contest frames, only when
   nobody controls the ball), back-dated to the first of them. Control ends, back-dated
   too, after ``t_exit`` of frames with the ball beyond ``r_exit`` from the controller, in
   the air or outside the pitch by more than ``CONTROL_MARGIN_M``; a contest after
   ``t_exit`` with the ball beyond ``r_exit`` from both teams. Another player's control
   ends the current one. A controller whose track ends and is followed, within
   ``t_gap_max`` and ``r_exit``, by a new track of the same team hands over at once
   (``controller_track_changed``, 4.8); a controller absent longer than ``t_gap_max``
   without a successor loses control from the frame after it was last seen.
3. Possession. A control by a player of team A or B gives that team possession; it
   persists after control ends while the ball is loose (up to ``t_loose_max`` from the end
   of the last control or contest) or has been in the air since (``t_flight_max``), then
   becomes ``unattributed``. A controller of unknown team neither starts nor changes
   possession (4.9). Play stops when an observed ground ball stays beyond a line by more
   than ``m_out`` for ``t_out`` (back-dated), and restarts at the next control or contest.

Interpretations of ``docs/possession.md`` recorded in step 2.2 (section 5.11 of the plan):
an invalid calibration holds every state for ``t_gap_max`` like a missing ball; the loose
limit runs from the end of the last control or contest; once the ball has been in the air
since the last control, the flight limit applies to the whole phase; "moving" (4.6) is a
speed of at least ``v_moving``; a frame with no player in metres is a gap
(``no_candidate``); non-live frames keep the raw ball observation (observed or missing).

The image fallback (5.2; interpretations in section 5.18 of the plan). A frame with an
observed ball and no valid calibration is judged in the image: each player's distance is
from the ball's centre to the foot point in that player's own box heights, the relative
speed is the slope of ball minus foot point over ``window_s`` (so a moving camera cancels)
in box heights per second, and the four image thresholds replace the spatial ones on that
frame. Everything else is one state machine: a change of mode resets nothing, and times are
shared. Image mode makes no out-of-play decision (such a frame neither starts nor breaks a
run beyond a line), judges no ball height (``size_ratio`` needs a calibration), does not
test a ball's jump (``v_reject`` is in metres) and hands no control over between tracks
(4.8 compares places, which a moving camera shifts); the static test does use it. A frame's
``evidence_mode`` is its own mode or, while a gap is held, that of the last frame with
evidence.

Units: metres and seconds, or box heights where ``dist_unit`` is ``px_norm``; every duration
is a sum of frame durations (section 2).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.engine import schema
from bfcv.engine.assemble import window_velocity
from bfcv.engine.run import EngineError, Stage, StageContext

KEYS = frozenset(
    {
        "r_enter",
        "r_exit",
        "r_contest",
        "v_rel",
        "t_enter",
        "t_exit",
        "t_loose_max",
        "t_flight_max",
        "t_gap_max",
        "v_reject",
        "t_static",
        "m_out",
        "t_out",
        "v_moving",
    }
)
# The optional image fallback: box heights, box heights per second, seconds.
IMAGE = "image"
IMAGE_KEYS = frozenset({"r_enter", "r_exit", "r_contest", "v_rel", "window_s"})
IMAGE_MIN_SAMPLES = 3  # positions behind a relative speed, as the assembly's ball velocity
# ``docs/possession.md`` 4.1: control only of a ball inside the pitch or within 1 m of it.
CONTROL_MARGIN_M = 1.0
FIELD_ROLES = ("player", "goalkeeper")
TEAMS = ("A", "B")
VIEW_OF_SHOT = {
    "main_wide": "live",
    "close": "other_view",
    "other": "other_view",
    "unknown": "unknown",
}
# Tolerance on comparisons of seconds and metres built from sums of floats.
EPS = 1e-6

# Frame kinds inside a live shot (pass 2).
GAP, AIR, OUT, JUDGE = "gap", "air", "out", "judge"
# Why a gap frame is a gap; the reason it gives while held and once expired.
GAP_REASONS = {
    "missing": ("ball_missing_hold", "ball_missing_expired"),
    "rejected": ("ball_rejected", "ball_rejected"),
    "calibration": ("calibration_invalid", "calibration_invalid"),
    "no_candidate": ("no_candidate", "no_candidate"),
}


def _numbers(where: str, d: Any, keys: frozenset[str]) -> dict[str, float]:
    """Exactly ``keys``, each a finite number over 0; ``EngineError`` otherwise."""
    if not isinstance(d, Mapping):
        raise EngineError(f"{where}: parameters must be a mapping")
    missing, unknown = sorted(keys - set(d)), sorted(set(d) - keys)
    if missing or unknown:
        raise EngineError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    try:
        out = {k: float(d[k]) for k in keys}
    except (TypeError, ValueError) as err:
        raise EngineError(f"{where}: every parameter is a number: {err}") from err
    if not all(math.isfinite(v) and v > 0 for v in out.values()):
        raise EngineError(f"{where}: every parameter must be finite and over 0")
    if out["r_exit"] < out["r_enter"]:
        raise EngineError(f"{where}: r_exit must be at least r_enter (hysteresis)")
    return out


@dataclass(frozen=True)
class ImageParams:
    """Thresholds of the image fallback (``docs/possession.md`` 5.2) in box heights of the
    candidate player (``v_rel``: per second); ``window_s`` is the span of the relative
    speed's fit."""

    r_enter: float
    r_exit: float
    r_contest: float
    v_rel: float
    window_s: float


@dataclass(frozen=True)
class PossessionParams:
    """Thresholds of ``docs/possession.md``, metres and seconds; starting candidates until
    step 2.3 sets them on development data. ``image`` switches the fallback on."""

    r_enter: float
    r_exit: float
    r_contest: float
    v_rel: float
    t_enter: float
    t_exit: float
    t_loose_max: float
    t_flight_max: float
    t_gap_max: float
    v_reject: float
    t_static: float
    m_out: float
    t_out: float
    v_moving: float
    image: ImageParams | None = None

    @classmethod
    def from_dict(cls, d: Any) -> PossessionParams:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        image = None
        if isinstance(d, Mapping) and IMAGE in d:
            image = ImageParams(**_numbers("possession.image", d[IMAGE], IMAGE_KEYS))
            d = {k: v for k, v in d.items() if k != IMAGE}
        return cls(**_numbers("possession", d, KEYS), image=image)

    def radii(self, image: bool) -> PossessionParams | ImageParams:
        """Whose ``r_enter``, ``r_exit``, ``r_contest`` and ``v_rel`` judge a frame."""
        if not image:
            return self
        assert self.image is not None
        return self.image


def check_params(params: Mapping[str, Any]) -> None:
    PossessionParams.from_dict(params)


# ---------------------------------------------------------------------------------------
# Frames, shots, inputs


def frame_durations(frames: pd.DataFrame, fps: float) -> NDArray[np.float64]:
    """Each processed frame's duration: up to the next frame's ``t_s``; the last frame
    lasts one processed frame period (``docs/possession.md``, section 2)."""
    t = frames.sort_values("frame")["t_s"].to_numpy(float)
    dur = np.append(np.diff(t), 1.0 / fps)
    if (dur <= 0).any():
        raise EngineError("possession: frame times must increase")
    return dur


def _shot_of_frames(frames: NDArray[np.int64], shots: pd.DataFrame) -> NDArray[np.int64]:
    s = shots.sort_values("first_frame")
    first = s["first_frame"].to_numpy(np.int64)
    last = s["last_frame"].to_numpy(np.int64)
    pos = np.searchsorted(first, frames, side="right") - 1
    ok = (pos >= 0) & (frames <= last[np.clip(pos, 0, None)])
    if not ok.all():
        raise EngineError(f"possession: frames in no shot, e.g. {frames[~ok][:3].tolist()}")
    return s["shot_id"].to_numpy(np.int64)[pos]


@dataclass(frozen=True)
class Candidates:
    """The players of one frame that can control the ball: field roles, not referees, with
    pitch metres (``xy``, ``v``). On a frame judged in the image, ``xy`` and ``v`` are the
    foot point's place and speed relative to the ball, in the player's box heights."""

    track: NDArray[np.int64]
    team: NDArray[np.str_]
    xy: NDArray[np.float64]
    v: NDArray[np.float64]


def _field_players(tracks: pd.DataFrame) -> pd.Series:
    return tracks["role"].isin(FIELD_ROLES) & (tracks["team"] != "referee")


def _by_frame(
    df: pd.DataFrame, xy: NDArray[np.float64], v: NDArray[np.float64]
) -> dict[int, Candidates]:
    frame = df["frame"].to_numpy(np.int64)
    # A stable sort keeps each frame's rows in table order, as a groupby would.
    order = np.argsort(frame, kind="stable")
    f = frame[order]
    track = df["track_id"].to_numpy(np.int64)[order]
    team = df["team"].to_numpy(str)[order]
    xy, v = xy[order], v[order]
    if not len(f):
        return {}
    starts = np.flatnonzero(np.r_[True, f[1:] != f[:-1]])
    ends = np.r_[starts[1:], len(f)]
    return {
        int(f[a]): Candidates(track[a:b], team[a:b], xy[a:b], v[a:b])
        for a, b in zip(starts, ends, strict=True)
    }


def _candidates(tracks: pd.DataFrame) -> dict[int, Candidates]:
    df = tracks[_field_players(tracks) & tracks["pitch_x_m"].notna()]
    return _by_frame(
        df, df[["pitch_x_m", "pitch_y_m"]].to_numpy(float), df[["vx_mps", "vy_mps"]].to_numpy(float)
    )


def image_candidates(
    tracks: pd.DataFrame, ball: pd.DataFrame, window_s: float, fps: float
) -> dict[int, Candidates]:
    """Every frame with an observed ball: the candidate players relative to it, in box
    heights. The speed is a least-squares slope over the frames within ``window_s`` on
    which the player has a row and the ball is observed; NaN with fewer than three."""
    seen = ball[ball["ball_state"] == "observed"].set_index("frame")[["x_px", "y_px"]]
    df = tracks[_field_players(tracks) & tracks["frame"].isin(seen.index)]
    height = (df["y2_px"] - df["y1_px"]).to_numpy(float)
    df, height = df[height > 0], height[height > 0]
    at_ball = seen.loc[df["frame"]].to_numpy(float)
    px = df[["foot_x_px", "foot_y_px"]].to_numpy(float) - at_ball
    frame = df["frame"].to_numpy(np.int64)
    half = max(1, round(window_s * fps / 2))
    v = np.full_like(px, np.nan)
    for idx in df.groupby(["shot_id", "track_id"], sort=False).indices.values():
        v[idx] = window_velocity(frame[idx], px[idx], fps, half, IMAGE_MIN_SAMPLES, math.inf)
    return _by_frame(df, px / height[:, None], v / height[:, None])


# ---------------------------------------------------------------------------------------
# One live shot


@dataclass
class _Interval:
    """A control (``player``) or contest over shot-local frames ``start`` to ``end - 1``,
    confirmed on frame ``confirm``."""

    kind: str
    start: int
    confirm: int
    track: int = -1
    team: str = ""
    how: str = "established"
    end: int = -1
    last_seen: int = -1


@dataclass
class _Shot:
    """The inputs of one live shot, shot-local arrays."""

    frames: NDArray[np.int64]
    t: NDArray[np.float64]
    dur: NDArray[np.float64]
    observed: NDArray[np.bool_]
    ball_px: NDArray[np.float64]
    diameter_px: NDArray[np.float64]
    ball_m: NDArray[np.float64]
    ball_v: NDArray[np.float64]
    speed: NDArray[np.float64]
    reliable: NDArray[np.bool_]
    cands: list[Candidates | None]
    image: NDArray[np.bool_]  # frames judged in the image
    first_seen: dict[int, tuple[int, NDArray[np.float64]]] = field(default_factory=dict)

    def dist(self, j: int) -> NDArray[np.float64]:
        """Each candidate's distance to the ball, metres or box heights."""
        c = self.cands[j]
        assert c is not None
        return np.hypot(*(c.xy if self.image[j] else c.xy - self.ball_m[j]).T)

    def rel_speed(self, j: int) -> NDArray[np.float64]:
        c = self.cands[j]
        assert c is not None
        return np.hypot(*(c.v if self.image[j] else c.v - self.ball_v[j]).T)


def _near_player(shot: _Shot, j: int, p: PossessionParams) -> bool:
    image = bool(shot.image[j])
    if shot.cands[j] is None or not (image or np.isfinite(shot.ball_m[j]).all()):
        return False
    return bool((shot.dist(j) <= p.radii(image).r_exit + EPS).any())


def reject_balls(shot: _Shot, p: PossessionParams) -> NDArray[np.bool_]:
    """Observed boxes the layer refuses as probable false balls (section 4.5)."""
    rejected = np.zeros(len(shot.t), bool)
    obs = np.flatnonzero(shot.observed)

    def close_run(run: list[int]) -> None:
        span = shot.t[run[-1]] + shot.dur[run[-1]] - shot.t[run[0]]
        if span > p.t_static + EPS and not any(_near_player(shot, j, p) for j in run):
            rejected[run] = True

    run: list[int] = []
    for j in obs:
        if run and np.hypot(*(shot.ball_px[j] - shot.ball_px[run[0]])) > shot.diameter_px[run[0]]:
            close_run(run)
            run = []
        run.append(int(j))
    if run:
        close_run(run)

    ref = -1
    for j in obs:
        if rejected[j] or not shot.reliable[j]:
            continue
        if ref >= 0:
            d = float(np.hypot(*(shot.ball_m[j] - shot.ball_m[ref])))
            if d > p.v_reject * (shot.t[j] - shot.t[ref]) + EPS:
                rejected[j] = True
                continue
        ref = int(j)
    return rejected


def _inside(xy: NDArray[np.float64], pitch: tuple[float, float], margin: float) -> bool:
    return bool(-margin <= xy[0] <= pitch[0] + margin and -margin <= xy[1] <= pitch[1] + margin)


@dataclass
class _Frames:
    """Pass 2's per-frame classification of one shot."""

    kind: list[str]
    gap: list[str]
    accepted: NDArray[np.bool_]
    metres: NDArray[np.bool_]


def classify(shot: _Shot, rejected: NDArray[np.bool_], pitch: tuple[float, float]) -> _Frames:
    n = len(shot.t)
    accepted = shot.observed & ~rejected
    metres = accepted & np.isfinite(shot.ball_m).all(axis=1)
    kind, gap = [GAP] * n, [""] * n
    for j in range(n):
        if not accepted[j]:
            gap[j] = "rejected" if rejected[j] else "missing"
        elif shot.image[j] and shot.cands[j] is not None:
            kind[j] = JUDGE
        elif shot.image[j]:
            gap[j] = "no_candidate"
        elif not metres[j]:
            gap[j] = "calibration"
        elif not shot.reliable[j]:
            kind[j] = AIR
        elif not _inside(shot.ball_m[j], pitch, CONTROL_MARGIN_M):
            kind[j] = OUT
        elif shot.cands[j] is None:
            gap[j] = "no_candidate"
        else:
            kind[j] = JUDGE
    return _Frames(kind, gap, accepted, metres)


@dataclass(frozen=True)
class _Judged:
    """A judged frame: who wins it (``close``), whether it is a contest frame, and the
    teams within ``r_exit``."""

    close: int | None
    contest: bool
    near_exit: frozenset[str]


def judge(shot: _Shot, j: int, p: PossessionParams) -> _Judged:
    c = shot.cands[j]
    assert c is not None
    r = p.radii(bool(shot.image[j]))
    d = shot.dist(j)
    slow = ~(shot.rel_speed(j) > r.v_rel + EPS)  # an unknown speed does not disqualify
    close = (d <= r.r_enter + EPS) & slow
    in_contest = d <= r.r_contest + EPS
    contest = all((in_contest & (c.team == team)).any() for team in TEAMS)
    winner = None
    if close.any():
        winner = int(c.track[np.flatnonzero(close)[np.argmin(d[close])]])
    near = frozenset(str(team) for team in c.team[d <= r.r_exit + EPS] if team in TEAMS)
    return _Judged(winner, contest, near)


def _team_of(shot: _Shot, j: int, track: int) -> str:
    c = shot.cands[j]
    assert c is not None
    return str(c.team[np.flatnonzero(c.track == track)[0]])


def _present(shot: _Shot, j: int, track: int) -> bool:
    c = shot.cands[j]
    return c is not None and bool((c.track == track).any())


def _dist_to(shot: _Shot, j: int, track: int) -> float | None:
    """The ball's distance to ``track`` on frame ``j``; None when it has no row there."""
    c = shot.cands[j]
    if c is None:
        return None
    rows = np.flatnonzero(c.track == track)
    return float(shot.dist(j)[rows[0]]) if len(rows) else None


def _successor(shot: _Shot, j: int, cur: _Interval, p: PossessionParams) -> int | None:
    """A new track of the controller's team that starts within ``t_gap_max`` and
    ``r_exit`` of the controller's last row (section 4.8); only between places in metres."""
    c = shot.cands[j]
    if c is None or cur.team not in TEAMS or cur.last_seen < 0:
        return None
    if shot.image[j] or shot.image[cur.last_seen]:
        return None
    last = shot.cands[cur.last_seen]
    assert last is not None
    last_xy = last.xy[np.flatnonzero(last.track == cur.track)[0]]
    for track, team in zip(c.track, c.team, strict=True):
        first, xy = shot.first_seen[int(track)]
        if (
            team == cur.team
            and int(track) != cur.track
            and first > cur.last_seen
            and shot.t[first] - shot.t[cur.last_seen] <= p.t_gap_max + EPS
            and np.hypot(*(xy - last_xy)) <= p.r_exit + EPS
        ):
            return int(track)
    return None


def control(
    shot: _Shot, fr: _Frames, p: PossessionParams
) -> tuple[list[_Interval], NDArray[np.bool_]]:
    """Pass 2: control and contest intervals with hysteresis, and the gap frames past
    ``t_gap_max`` (``expired``)."""
    n = len(shot.t)
    intervals: list[_Interval] = []
    expired = np.zeros(n, bool)
    cur: _Interval | None = None
    streak: tuple[tuple[str, int], int, float] | None = None  # key, start, seconds
    exit_run: tuple[int, float] | None = None
    last_evidence = -1

    def close_cur(end: int) -> None:
        nonlocal cur, exit_run
        assert cur is not None
        cur.end = max(end, cur.start + 1)
        cur = None
        exit_run = None

    def open_interval(iv: _Interval) -> None:
        nonlocal cur, streak, exit_run
        if cur is not None:
            close_cur(iv.start)
        if intervals and intervals[-1].end > iv.start:
            prev = intervals[-1]
            prev.end = max(prev.start + 1, iv.start)
            iv.start = max(iv.start, prev.end)
        intervals.append(iv)
        cur, streak, exit_run = iv, None, None

    for j in range(n):
        kind = fr.kind[j]
        if kind == GAP:
            if last_evidence < 0 or shot.t[j] - shot.t[last_evidence] > p.t_gap_max + EPS:
                expired[j] = True
                if cur is not None:
                    close_cur(j)
                streak, exit_run = None, None
            continue
        last_evidence = j

        if cur is not None and cur.kind == "player":
            if _present(shot, j, cur.track):
                cur.last_seen = j
            elif kind == JUDGE:
                nxt = _successor(shot, j, cur, p)
                if nxt is not None:
                    team = cur.team
                    open_interval(_Interval("player", j, j, nxt, team, "track_changed", -1, j))
                    continue
                if cur.last_seen >= 0 and shot.t[j] - shot.t[cur.last_seen] > p.t_gap_max + EPS:
                    close_cur(cur.last_seen + 1)

        judged = judge(shot, j, p) if kind == JUDGE else None
        key: tuple[str, int] | None = None
        if judged is not None:
            if judged.contest:
                key = ("contest", -1) if cur is None else None
            elif judged.close is not None:
                holder = cur is not None and cur.kind == "player" and cur.track == judged.close
                key = None if holder else ("close", judged.close)
        if key is None:
            streak = None
        elif streak is not None and streak[0] == key:
            streak = (key, streak[1], streak[2] + shot.dur[j])
        else:
            streak = (key, j, shot.dur[j])
        if streak is not None and streak[2] >= p.t_enter - EPS:
            (what, track), start, _ = streak
            if what == "contest":
                open_interval(_Interval("contest", start, j))
            else:
                team = _team_of(shot, j, track)
                open_interval(_Interval("player", start, j, track, team, "established", -1, j))
            continue

        if cur is None:
            continue
        if kind in (AIR, OUT):
            leaving = True
        elif judged is None:
            leaving = False
        elif cur.kind == "player":
            d = _dist_to(shot, j, cur.track)
            leaving = d is not None and d > p.radii(bool(shot.image[j])).r_exit + EPS
        else:
            leaving = not judged.near_exit
        if not leaving:
            exit_run = None
            continue
        exit_run = (exit_run[0], exit_run[1] + shot.dur[j]) if exit_run else (j, shot.dur[j])
        if exit_run[1] >= p.t_exit - EPS:
            close_cur(exit_run[0])

    if cur is not None:
        cur.end = n
    return intervals, expired


def stoppages(
    shot: _Shot,
    fr: _Frames,
    intervals: list[_Interval],
    p: PossessionParams,
    pitch: tuple[float, float],
) -> NDArray[np.bool_]:
    """Rule 1 of section 4.6: a ground ball beyond a line by more than ``m_out`` for
    ``t_out`` stops play from the run's first frame until the next control or contest."""
    n = len(shot.t)
    beyond = np.array(
        [
            fr.kind[j] in (OUT, JUDGE) and not _inside(shot.ball_m[j], pitch, p.m_out)
            for j in range(n)
        ]
    )
    starts: list[int] = []
    run: tuple[int, float] | None = None
    for j in range(n):
        if fr.kind[j] == GAP or shot.image[j]:
            continue
        if not beyond[j]:
            run = None
            continue
        run = (run[0], run[1] + shot.dur[j]) if run else (j, shot.dur[j])
        if run[1] >= p.t_out - EPS and (not starts or starts[-1] != run[0]):
            starts.append(run[0])
    stopped = np.zeros(n, bool)
    for s in starts:
        end = next((iv.start for iv in intervals if iv.start > s), n)
        stopped[s:end] = True
    return stopped


def moving_ball(shot: _Shot, fr: _Frames, p: PossessionParams, pitch: tuple[float, float]):
    """Frames with an observed ball moving inside the pitch (``v_moving``)."""
    return np.array(
        [
            bool(fr.metres[j])
            and _inside(shot.ball_m[j], pitch, 0.0)
            and bool(shot.speed[j] >= p.v_moving - EPS)
            for j in range(len(shot.t))
        ]
    )


@dataclass
class _Out:
    """Per-frame outputs of one shot."""

    play: list[str]
    ball_obs: list[str]
    height: list[str]
    control: list[str]
    controller: list[float]
    team: list[str]
    reason: list[str]
    dist: list[float]
    second: list[float]
    rel: list[float]
    mode: list[str]


def attribute(
    shot: _Shot,
    fr: _Frames,
    rejected: NDArray[np.bool_],
    intervals: list[_Interval],
    expired: NDArray[np.bool_],
    stopped: NDArray[np.bool_],
    moving: NDArray[np.bool_],
    p: PossessionParams,
) -> _Out:
    """Pass 3: team possession, play state and the evidence columns of every frame."""
    n = len(shot.t)
    nan = float("nan")
    out = _Out([], [], [], [], [], [], [], [], [], [], [])
    of_frame = np.full(n, -1)
    for k, iv in enumerate(intervals):
        of_frame[iv.start : iv.end] = k
    est_reason: dict[int, str] = {}
    poss: str | None = None
    anchor = 0.0
    flight = False
    base = ("unknown", "after_cut")
    last_controller = -1
    last_moving = -math.inf
    mode = "spatial"

    for j in range(n):
        kind, k = fr.kind[j], int(of_frame[j])
        if kind != GAP:
            mode = "image" if shot.image[j] else "spatial"
        iv = intervals[k] if k >= 0 else None
        if moving[j]:
            last_moving = shot.t[j]
        gap_hold, gap_end = GAP_REASONS.get(fr.gap[j], ("", ""))
        control = "loose" if kind != GAP else "unknown"
        controller = nan
        if stopped[j]:
            team, reason, control = "none", "stoppage_out_of_line", "unknown"
            poss, flight, base = None, False, ("unknown", "after_cut")
        elif iv is not None and iv.kind == "contest":
            team, reason, control = "contested", "contested", "contested"
            anchor, flight = shot.t[j] + shot.dur[j], False
        elif iv is not None:
            control, controller = "player", float(iv.track)
            if iv.team in TEAMS:
                if k not in est_reason:
                    if iv.how == "track_changed":
                        est_reason[k] = "controller_track_changed"
                    elif poss == iv.team and last_controller not in (-1, iv.track):
                        est_reason[k] = "teammate_control"
                    elif poss is not None and poss != iv.team:
                        est_reason[k] = "opponent_control"
                    else:
                        est_reason[k] = "control_established"
                reason = est_reason[k] if j <= iv.confirm else "control_held"
                poss, team = iv.team, iv.team
                anchor, flight = shot.t[j] + shot.dur[j], False
            else:
                reason = "controller_team_unknown"
                if poss is not None and shot.t[j] - anchor <= p.t_loose_max + EPS:
                    team = poss
                else:
                    poss, team = None, "unattributed"
                    base = ("unattributed", "controller_team_unknown")
            last_controller = iv.track
        elif kind == GAP and expired[j]:
            team, reason = "unknown", gap_end
            poss, flight, base = None, False, ("unknown", gap_end)
        else:
            flight = flight or kind == AIR
            if poss is not None:
                limit = p.t_flight_max if flight else p.t_loose_max
                if shot.t[j] - anchor <= limit + EPS:
                    team = poss
                    reason = "pass_or_flight" if kind == AIR else "loose_within_limit"
                else:
                    reason = "flight_expired" if flight else "loose_expired"
                    poss, team, base = None, "unattributed", ("unattributed", reason)
            else:
                team, reason = base
        if kind == GAP and not stopped[j]:
            reason = gap_end if expired[j] else gap_hold

        if stopped[j]:
            play = "stopped"
        elif iv is not None or shot.t[j] - last_moving <= p.t_gap_max + EPS:
            play = "in_play"
        else:
            play = "unknown"
        if rejected[j]:
            ball_obs, height = "rejected", "unknown"
        elif not shot.observed[j]:
            ball_obs, height = "missing", "unknown"
        else:
            ball_obs = "observed"
            height = (
                "unknown" if not fr.metres[j] else ("ground" if shot.reliable[j] else "in_flight")
            )

        dist = second = rel = nan
        in_metres = fr.metres[j] and shot.reliable[j]
        in_image = shot.image[j] and fr.accepted[j]
        if (in_metres or in_image) and shot.cands[j] is not None:
            c = shot.cands[j]
            assert c is not None
            d = shot.dist(j)
            here = np.flatnonzero(c.track == int(controller)) if not math.isnan(controller) else []
            ref = int(here[0]) if len(here) else int(np.argmin(d))
            dist = float(d[ref])
            rel = float(shot.rel_speed(j)[ref])
            if c.team[ref] in TEAMS:
                opp = (c.team != c.team[ref]) & np.isin(c.team, TEAMS)
                second = float(d[opp].min()) if opp.any() else nan

        out.play.append(play)
        out.ball_obs.append(ball_obs)
        out.height.append(height)
        out.control.append(control)
        out.controller.append(controller)
        out.team.append(team)
        out.reason.append(reason)
        out.dist.append(dist)
        out.second.append(second)
        out.rel.append(rel)
        out.mode.append("none" if team in ("unknown", "none") else mode)
    return out


def _run_shot(shot: _Shot, p: PossessionParams, pitch: tuple[float, float]) -> _Out:
    rejected = reject_balls(shot, p)
    fr = classify(shot, rejected, pitch)
    intervals, expired = control(shot, fr, p)
    stopped = stoppages(shot, fr, intervals, p, pitch)
    moving = moving_ball(shot, fr, p, pitch)
    return attribute(shot, fr, rejected, intervals, expired, stopped, moving, p)


# ---------------------------------------------------------------------------------------
# The table


def possession_table(
    run_id: str,
    frames: pd.DataFrame,
    shots: pd.DataFrame,
    tracks: pd.DataFrame,
    ball: pd.DataFrame,
    p: PossessionParams,
    pitch: tuple[float, float],
    fps: float,
) -> pd.DataFrame:
    """The ``possession`` table: one row per processed frame (module docstring).

    Raises:
        EngineError: if a frame is in no shot or frame times do not increase.
    """
    frames = frames.sort_values("frame").reset_index(drop=True)
    fnum = frames["frame"].to_numpy(np.int64)
    n = len(frames)
    dur = frame_durations(frames, fps) if n else np.zeros(0)
    shot_ids = _shot_of_frames(fnum, shots) if n else np.zeros(0, np.int64)
    shot_type = dict(zip(shots["shot_id"], shots["shot_type"], strict=True))
    b = ball.set_index("frame").reindex(fnum)
    observed = (b["ball_state"] == "observed").to_numpy(bool)
    nan = float("nan")
    cols: dict[str, Any] = {
        "run_id": run_id,
        "frame": fnum,
        "source_frame": frames["source_frame"].to_numpy(np.int64),
        "t_s": frames["t_s"].to_numpy(float),
        "shot_id": shot_ids,
        "dur_s": dur,
        "view_state": [VIEW_OF_SHOT[shot_type[s]] for s in shot_ids],
        "play_state": ["unknown"] * n,
        "ball_obs": np.where(observed, "observed", "missing").tolist(),
        "ball_height": ["unknown"] * n,
        "ball_control": ["unknown"] * n,
        "controller_track_id": [nan] * n,
        "team_possession": ["none"] * n,
        "evidence_mode": ["none"] * n,
        "reason": ["non_live_view"] * n,
        "dist": [nan] * n,
        "second_dist": [nan] * n,
        "rel_speed": [nan] * n,
    }
    cands = _candidates(tracks)
    in_image = np.zeros(n, bool)
    # With the fallback on, a track's first row counts with or without metres.
    placed = tracks["pitch_x_m"].notna() | (p.image is not None)
    if p.image is not None:
        in_image = observed & ~b["calib_valid"].fillna(False).to_numpy(bool)
        seen = image_candidates(tracks, ball, p.image.window_s, fps)
        for f in fnum[in_image]:
            cands.pop(int(f), None)
            if int(f) in seen:
                cands[int(f)] = seen[int(f)]
    first_rows = tracks.loc[
        tracks["track_id"].isin({int(t) for c in cands.values() for t in c.track}) & placed
    ].sort_values("frame")
    first_rows = first_rows.groupby("track_id").head(1)
    index_of = {int(f): i for i, f in enumerate(fnum)}
    for sid in np.unique(shot_ids):
        if shot_type[int(sid)] != "main_wide":
            continue
        idx = np.flatnonzero(shot_ids == sid)
        sf = fnum[idx]
        shot = _Shot(
            frames=sf,
            t=cols["t_s"][idx],
            dur=dur[idx],
            observed=observed[idx],
            ball_px=b[["x_px", "y_px"]].to_numpy(float)[idx],
            diameter_px=b["diameter_px"].to_numpy(float)[idx],
            ball_m=b[["pitch_x_m", "pitch_y_m"]].to_numpy(float)[idx],
            ball_v=b[["vx_mps", "vy_mps"]].to_numpy(float)[idx],
            speed=b["speed_mps"].to_numpy(float)[idx],
            reliable=b["projection_reliable"].fillna(False).to_numpy(bool)[idx],
            cands=[cands.get(int(f)) for f in sf],
            image=in_image[idx],
        )
        first = int(idx[0])
        for row in first_rows[first_rows["shot_id"] == sid].itertuples():
            shot.first_seen[int(row.track_id)] = (
                index_of[int(row.frame)] - first,
                np.array([row.pitch_x_m, row.pitch_y_m], float),
            )
        res = _run_shot(shot, p, pitch)
        for name, values in (
            ("play_state", res.play),
            ("ball_obs", res.ball_obs),
            ("ball_height", res.height),
            ("ball_control", res.control),
            ("controller_track_id", res.controller),
            ("team_possession", res.team),
            ("reason", res.reason),
            ("dist", res.dist),
            ("second_dist", res.second),
            ("rel_speed", res.rel),
            ("evidence_mode", res.mode),
        ):
            for i, v in zip(idx, values, strict=True):
                cols[name][i] = v
    out = pd.DataFrame(cols)
    out["controller_track_id"] = pd.array(
        [None if math.isnan(v) else int(v) for v in out["controller_track_id"]], dtype="Int64"
    )
    out["dist_unit"] = np.where(out["dist"].isna(), "none", np.where(in_image, "px_norm", "m"))
    out["conf_raw"] = nan
    return out[schema.POSSESSION.names]


def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    p = PossessionParams.from_dict(ctx.params)
    table = possession_table(
        ctx.run_id,
        ctx.table("frames"),
        ctx.table("shots"),
        ctx.table("tracks"),
        ctx.table("ball"),
        p,
        pitch=(ctx.source.pitch_length_m, ctx.source.pitch_width_m),
        fps=ctx.source.processed_fps,
    )
    return {"possession": table}


POSSESSION = Stage(
    name="possession",
    version="1",
    outputs=("possession",),
    run=run,
    needs=("ingest", "shots", "assemble"),
    keys=KEYS | {IMAGE},
    check=check_params,
)
