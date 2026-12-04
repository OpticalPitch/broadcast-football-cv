"""Roadmap B5: the pilot report. One match in, one PDF and one clip per set piece out.

The report reads the analyst's check of the teams (a ``team_review`` run and its checked
labels): per set piece, the boxes on the kick's frame with their feet on the pitch, each
labelled A, B, GK, referee or other by the analyst, and per half which team defends the
left goal. With the goal each set piece attacks (the analyst's input, or for SoccerTrack
v2 the events), it computes the box shape at the kick (``soccertrack_demo.kick_shape``) and
box control (the taking side's control over the attacked box, own model), draws a top
view with the attacked goal at the top, cuts a clip around the kick, and lays it out as a
PDF: a summary page, one page per set piece, a method page.

Positions come from the chain (T2 on tiles, the calibration of the review run). Nothing
here is GSR. Frames are 1-based video frames; pitch coordinates are metres, origin at a
corner, 105 by 68.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import contourpy
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from bfcv.pitch_control import EmptyTeamError, PitchControlConfig, PitchGrid
from bfcv.soccertrack_demo import (
    BOX_DEPTH_M,
    BOX_WIDTH_M,
    KickShape,
    area_grid,
    box_share,
    frame_surface,
    kick_shape,
    to_still,
)
from bfcv.soccertrack_positions import PITCH_M
from bfcv.tracking import ByteTrackConfig
from bfcv.tracklets import Association
from bfcv.velocity import VelocityConfig, estimate_velocity

GOALS = ("left", "right")
TEAM_INDEX = {"A": 0, "B": 1}
# Taking side and the other, as ``kick_shape`` and ``frame_surface`` name them.
ATTACK, DEFENCE = "left", "right"
SET_PIECE_COLUMNS = [
    "half", "set_piece", "kind", "frame", "game_time", "attacks", "taking", "attackers_box",
    "defenders_box", "attackers_six", "defenders_six", "line_height_m", "attackers_marked",
    "box_control", "players", "keepers", "dropped_duplicates", "near_box", "team_over_11",
    "control_peak", "control_peak_s", "tracked_share",
]  # fmt: skip
# In set_pieces.csv only, after those (the report document keeps its columns): W4, how far
# the camera moved since its marks were clicked, and how far the half's worst painted line
# sits from the calibration (``bfcv.line_check``); NaN where not checked or unknown.
# ``added_players``: players the analyst added in the team check (internal: the yardstick
# for detector recall; nothing a club receives tells them apart).
CSV_EXTRA_COLUMNS = ["calibration_drift_m", "calibration_line_m", "added_players"]


@dataclass(frozen=True)
class ClipConfig:
    """The clip of each set piece: from ``before_s`` before the kick to ``after_s`` after,
    cropped to the players at the kick plus a margin, scaled to ``width_px``."""

    before_s: float
    after_s: float
    width_px: int
    margin_px: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ClipConfig:
        cfg = cls(
            float(d["before_s"]), float(d["after_s"]), int(d["width_px"]), int(d["margin_px"])
        )
        if cfg.before_s < 0 or cfg.after_s <= 0 or cfg.width_px < 320 or cfg.width_px % 2:
            raise ValueError("pilot_report.clips: before_s >= 0, after_s > 0, width_px even >= 320")
        return cfg


@dataclass(frozen=True)
class PlayerVelocity:
    """W3: how the tracked players' velocities are fitted after the kick (``velocity``,
    a line through each track's positions within ``window_s``).

    Attributes:
        window_s, min_samples, max_speed_mps: as ``velocity.VelocityConfig``.
        min_speed_mps: a slower fit counts as standing: A3 found the fitted velocity of
            players under 1 m/s further from the truth than zero.
    """

    window_s: float
    min_samples: int
    max_speed_mps: float
    min_speed_mps: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PlayerVelocity:
        if unknown := sorted(set(d) - {"window_s", "min_samples", "max_speed_mps",
                                       "min_speed_mps"}):  # fmt: skip
            raise ValueError(f"pilot_report.after_kick.velocity: unknown keys {unknown}")
        cfg = cls(float(d["window_s"]), int(d["min_samples"]), float(d["max_speed_mps"]),
                  float(d["min_speed_mps"]))  # fmt: skip
        if cfg.min_speed_mps < 0 or cfg.min_speed_mps >= cfg.max_speed_mps:
            raise ValueError("after_kick.velocity: 0 <= min_speed_mps < max_speed_mps")
        return cfg

    def config(self, fps: float) -> VelocityConfig:
        return VelocityConfig(fps, self.window_s, self.min_samples, self.max_speed_mps)


@dataclass(frozen=True)
class AfterKickConfig:
    """Box control over the seconds after the kick (roadmap B5, second step): the players
    of a set piece near the box tracked from the kick on, each track taking the team the
    analyst checked for its box at the kick.

    Attributes:
        seconds: how long after the kick.
        every: every this many frames are run.
        snapshots_s: top views at these seconds after the kick.
        min_iou: a track's box on the kick's frame takes a checked box's team from this
            overlap on (the same detector on the same frame gives the same boxes).
        bytetrack: the tracker (its ``frame_rate`` the rate after ``every``).
        association: roadmap B2's linking of tracklets; teams carried from the kick keep
            tracklets of the two teams apart (W5), and ``appearance_weight`` weighs in the
            kits by the review's learned team feature.
        kinds: the set-piece kinds that get the curve. Free kicks only for now: at
            corners the tracks lose and swap players in the crowd within a second or two
            (roadmap log, 132877).
        velocity: W3: the players' velocities for the integrated control model, or None
            (everyone at rest, as at the kick).
    """

    seconds: float
    every: int
    snapshots_s: tuple[float, ...]
    min_iou: float
    bytetrack: ByteTrackConfig
    association: Association
    kinds: tuple[str, ...] = ("free_kick", "corner")
    velocity: PlayerVelocity | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AfterKickConfig:
        cfg = cls(
            seconds=float(d["seconds"]),
            every=int(d["every"]),
            snapshots_s=tuple(float(v) for v in d["snapshots_s"]),
            min_iou=float(d["min_iou"]),
            bytetrack=ByteTrackConfig.from_dict(d["bytetrack"]),
            association=Association.from_dict(d["association"]),
            kinds=tuple(str(k) for k in d.get("kinds", ("free_kick", "corner"))),
            velocity=None if d.get("velocity") is None else PlayerVelocity.from_dict(d["velocity"]),
        )
        if cfg.seconds <= 0 or cfg.every < 1 or not 0 < cfg.min_iou <= 1:
            raise ValueError("pilot_report.after_kick: seconds > 0, every >= 1, min_iou in (0, 1]")
        if any(not 0 < t <= cfg.seconds for t in cfg.snapshots_s):
            raise ValueError("pilot_report.after_kick.snapshots_s: within (0, seconds]")
        return cfg


@dataclass(frozen=True)
class PilotReportConfig:
    """A ``pilot_report:`` run (roadmap B5).

    Attributes:
        name: config name.
        review_config: the ``team_review`` config whose pre-labels and checked labels the
            report reads.
        attacks: ``review``: the goal each set piece attacks as the analyst's kicks CSV of
            the review run gave it (a club's match); ``events``: from the review run's
            event team (SoccerTrack v2's side names are the goal a side defends in the
            half); or a CSV path (``half, set_piece, attacks``).
        title: the report's title.
        pitch_control: the box control model and its grid.
        display_grid_m: spacing of the grid the control bands are drawn from (display only).
        levels: band edges of the taking side's control, increasing in [0.5, 1).
        marked_within_m: an attacker in the box with an outfield defender this close is
            marked.
        duplicate_overlap: a box whose overlap with a higher-scored box of the same team
            covers more than this share of the smaller one is the same player twice.
        duplicate_max_field: with a number, the filter only acts on a team with more
            field players than this, and drops (lowest score first) only down to it: the
            analyst marks second boxes ``other``, and players behind one another overlap
            like a part box (roadmap log, 132877). None: always.
        clips: the clips, or None for none.
        after_kick: box control over the seconds after the kick, or None for the kick only.
        show_frames: put the kick's video frame on each set-piece page (customer footage:
            yes; footage whose players' consent is not stated: no).
        source_note: one line on where the footage comes from, printed on every page.
        out_dir: outputs, relative to the repo root.
    """

    name: str
    review_config: Path
    attacks: str
    title: str
    pitch_control: PitchControlConfig
    display_grid_m: float
    levels: tuple[float, ...]
    marked_within_m: float
    duplicate_overlap: float
    duplicate_max_field: int | None
    clips: ClipConfig | None
    after_kick: AfterKickConfig | None
    show_frames: bool
    source_note: str
    out_dir: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PilotReportConfig:
        s = d["pilot_report"]
        cfg = cls(
            name=name,
            review_config=Path(s["review_config"]),
            attacks=str(s["attacks"]),
            title=str(s["title"]),
            pitch_control=PitchControlConfig.from_dict(s["pitch_control"]),
            display_grid_m=float(s["display_grid_m"]),
            levels=tuple(float(v) for v in s["levels"]),
            marked_within_m=float(s["marked_within_m"]),
            duplicate_overlap=float(s["duplicate_overlap"]),
            duplicate_max_field=(
                None if s.get("duplicate_max_field") is None else int(s["duplicate_max_field"])
            ),
            clips=None if s.get("clips") is None else ClipConfig.from_dict(s["clips"]),
            after_kick=None
            if s.get("after_kick") is None
            else AfterKickConfig.from_dict(s["after_kick"]),
            show_frames=bool(s["show_frames"]),
            source_note=str(s["source_note"]),
            out_dir=Path(s["out_dir"]),
        )
        lv = np.asarray(cfg.levels)
        if not len(lv) or lv[0] < 0.5 or lv[-1] >= 1 or (len(lv) > 1 and np.diff(lv).min() <= 0):
            raise ValueError("pilot_report.levels: increasing, in [0.5, 1)")
        if not (0 < cfg.display_grid_m <= 1 and cfg.marked_within_m > 0):
            raise ValueError("pilot_report: display_grid_m in (0, 1], marked_within_m over 0")
        if not 0 < cfg.duplicate_overlap <= 1:
            raise ValueError("pilot_report.duplicate_overlap: in (0, 1]")
        if not cfg.title.strip() or not cfg.source_note.strip():
            raise ValueError("pilot_report: title and source_note must not be empty")
        return cfg


def taking_team(attacks: str, left_defender: str) -> str:
    """``A`` or ``B``: the team that takes a set piece attacking ``attacks``, given the
    team that defends the left goal in that half."""
    if attacks not in GOALS or left_defender not in TEAM_INDEX:
        raise ValueError(f"attacks {attacks!r} or left defender {left_defender!r} unknown")
    other = "B" if left_defender == "A" else "A"
    return other if attacks == "left" else left_defender


def attacks_from_event(event_team: str) -> str:
    """The goal a SoccerTrack v2 side attacks: its side name is the goal it defends."""
    if event_team not in GOALS:
        raise ValueError(f"event team {event_team!r} is not one of {GOALS}")
    return "right" if event_team == "left" else "left"


def drop_duplicates(
    labelled: pd.DataFrame, overlap: float, max_field: int | None = None
) -> pd.DataFrame:
    """The players of one kick frame (``team`` 0 or 1) without a second box on the same
    player: going down the scores, a box is dropped where its intersection with a kept
    box of the same team covers more than ``overlap`` of the smaller of the two. In a
    crowd the detector gives one player a box and a part box; the check labels both.
    With ``max_field``, only a team with more field players (``keeper`` False) than that
    loses boxes, the lowest-scored of the overlapping ones first, down to ``max_field``.
    A player the analyst added (``added`` True) is never dropped and is kept first, so a
    detector box on it goes; it still counts toward ``max_field``."""
    p = labelled[labelled["team"] >= 0]
    if max_field is None:
        return _overlap_filter(p, overlap)
    kept = []
    for _, t in p.groupby("team"):
        field = t[~t["keeper"].to_numpy(bool)]
        excess = len(field) - max_field
        if excess > 0:
            gone = field.drop(_overlap_filter(t, overlap).index, errors="ignore")
            t = t.drop(gone.sort_values("score").index[:excess])
        kept.append(t)
    return pd.concat(kept).sort_index() if kept else p


def _added(p: pd.DataFrame) -> np.ndarray:
    """(n,) bool: the rows the analyst added (none in a check without the column)."""
    return p["added"].to_numpy(bool) if "added" in p else np.zeros(len(p), bool)


def _overlap_filter(p: pd.DataFrame, overlap: float) -> pd.DataFrame:
    """``drop_duplicates`` without a cap, on player rows; added rows first and kept."""
    p = p.sort_values("score", ascending=False)
    added = _added(p)
    if added.any():
        p = pd.concat([p[added], p[~added]])
        added = _added(p)
    b = p[["x1_px", "y1_px", "x2_px", "y2_px"]].to_numpy(float)
    team = p["team"].to_numpy()
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep: list[int] = []
    for i in range(len(p)):
        same = [j for j in keep if team[j] == team[i]]
        if same and not added[i]:
            k = np.asarray(same)
            iw = np.clip(np.minimum(b[k, 2], b[i, 2]) - np.maximum(b[k, 0], b[i, 0]), 0, None)
            ih = np.clip(np.minimum(b[k, 3], b[i, 3]) - np.maximum(b[k, 1], b[i, 1]), 0, None)
            if (iw * ih / np.maximum(np.minimum(area[k], area[i]), 1e-9) > overlap).any():
                continue
        keep.append(i)
    return p.iloc[keep].sort_index()


def kick_objects(labelled: pd.DataFrame, taking: str) -> pd.DataFrame:
    """The players of one kick frame (``team_review.with_labels`` rows with ``team`` 0 or
    1) as ``kick_shape`` and ``frame_surface`` read them: ``role`` goalkeeper or player,
    ``side`` ``ATTACK`` for the taking team and ``DEFENCE`` for the other."""
    p = labelled[labelled["team"] >= 0]
    side = np.where(p["team"].to_numpy() == TEAM_INDEX[taking], ATTACK, DEFENCE)
    role = np.where(p["keeper"].to_numpy(bool), "goalkeeper", "player")
    return pd.DataFrame(
        {
            "role": role,
            "side": side,
            "x_m": p["x_m"].to_numpy(float),
            "y_m": p["y_m"].to_numpy(float),
        }
    )


@dataclass(frozen=True)
class KickAnalysis:
    """One set piece at the kick.

    Attributes:
        shape: the box shape.
        box_control: the taking side's mean control over the attacked box, 0 to 1.
        bands: per band edge pair ``(low, high)``, contour polygons in the still's frame
            as ``(points, codes)`` (``to_still``; codes as matplotlib's ``Path``).
        players: ``objects`` with ``u, v`` in the still's frame.
        marks: index pairs ``(attacker, defender)`` into ``players`` of the marked attackers.
    """

    shape: KickShape
    box_control: float
    bands: list[tuple[float, float, list[tuple[np.ndarray, np.ndarray]]]]
    players: pd.DataFrame
    marks: list[tuple[int, int]]


def kick_spot(
    objects: pd.DataFrame, goal: str, kind: str, taker_within_m: float = 3.0
) -> tuple[float, float] | None:
    """W3: where the ball is kicked from, for the control model's flight time. A corner
    is taken from the flag of the attacked goal line that an attacking outfield player
    stands within ``taker_within_m`` of; a free kick's spot, and a corner without such a
    taker, are not known (None: no flight time)."""
    if kind != "corner":
        return None
    x = 0.0 if goal == "left" else PITCH_M[0]
    flags = np.array([[x, 0.0], [x, PITCH_M[1]]])
    takers = objects[(objects["side"] == ATTACK) & (objects["role"] == "player")]
    if takers.empty:
        return None
    d = np.linalg.norm(takers[["x_m", "y_m"]].to_numpy(float)[:, None] - flags[None], axis=2)
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    if d[i, j] > taker_within_m:
        return None
    return float(flags[j, 0]), float(flags[j, 1])


def with_velocities(objects: pd.DataFrame, fps: float, v: PlayerVelocity) -> pd.DataFrame:
    """``window_objects`` rows with ``vx_mps, vy_mps``: each tracked player's velocity
    fitted over their own rows (``velocity.estimate_velocity``), zero where the fit is
    missing, too fast, or under ``min_speed_mps``."""
    if objects.empty:
        return objects.assign(vx_mps=pd.Series(dtype=float), vy_mps=pd.Series(dtype=float))
    rows = pd.DataFrame({"split": "w", "clip_id": 0, "track_id": objects["player"].to_numpy(),
                         "frame_idx": objects["frame"].to_numpy(),
                         "x_m": objects["x_m"].to_numpy(float),
                         "y_m": objects["y_m"].to_numpy(float)})  # fmt: skip
    vel = estimate_velocity(rows, v.config(fps))
    speed = np.hypot(vel.v_mps[:, 0], vel.v_mps[:, 1])
    out = np.where((vel.valid & (speed >= v.min_speed_mps))[:, None], vel.v_mps, 0.0)
    return objects.assign(vx_mps=out[:, 0], vy_mps=out[:, 1])


def analyse_kick(
    objects: pd.DataFrame,
    goal: str,
    pc: PitchControlConfig,
    display_grid_m: float,
    levels: Sequence[float],
    marked_within_m: float,
    kick_xy: tuple[float, float] | None = None,
    elapsed_s: float = 0.0,
) -> KickAnalysis:
    """Box shape, box control, control bands and marking of one kick (``kick_objects``),
    the taking side attacking ``goal``. The integrated control model also reads the
    rows' velocities (``vx_mps, vy_mps``, where there are) and a ball kicked from
    ``kick_xy`` ``elapsed_s`` ago.

    Raises:
        EmptyTeamError: if a side has no player (its control would read as even).
    """
    shape = kick_shape(objects, ATTACK, goal, marked_within_m)
    grid = PitchGrid.build(pc.grid_nx, pc.grid_ny)
    control = box_share(frame_surface(objects, ATTACK, grid, pc, kick_xy, elapsed_s), grid, goal)
    fine = area_grid(goal, BOX_DEPTH_M, BOX_WIDTH_M, display_grid_m)
    surface = frame_surface(objects, ATTACK, fine, pc, kick_xy, elapsed_s)
    gen = contourpy.contour_generator(fine.xx, fine.yy, surface, fill_type="OuterCode")
    edges = [*levels, 1.0]
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        polys, codes = gen.filled(lo, hi + 1e-9 if hi == 1.0 else hi)
        bands.append((lo, hi, [(to_still(p, goal), c) for p, c in zip(polys, codes, strict=True)]))
    uv = to_still(objects[["x_m", "y_m"]].to_numpy(float), goal)
    players = objects.assign(u=uv[:, 0], v=uv[:, 1]).reset_index(drop=True)
    marks = []
    attack = players.index[(players["side"] == ATTACK) & (players["role"] == "player")]
    defend = players.index[(players["side"] == DEFENCE) & (players["role"] == "player")]
    in_box = (players["v"] <= BOX_DEPTH_M) & (
        (players["u"] - PITCH_M[1] / 2).abs() <= BOX_WIDTH_M / 2
    )
    for a in attack:
        if not in_box[a] or not len(defend):
            continue
        d = np.hypot(players.loc[defend, "u"] - players.at[a, "u"],
                     players.loc[defend, "v"] - players.at[a, "v"])  # fmt: skip
        if d.min() <= marked_within_m:
            marks.append((int(a), int(d.idxmin())))
    return KickAnalysis(shape, float(control), bands, players, marks)


def clip_box(
    boxes_xyxy: np.ndarray, size: tuple[int, int], margin_px: int, aspect: float = 16 / 9
) -> tuple[int, int, int, int]:
    """``(x1, y1, x2, y2)`` around the given boxes plus ``margin_px``, widened to
    ``aspect`` where the frame allows, inside the frame ``size`` (width, height)."""
    w, h = size
    if len(boxes_xyxy) == 0:
        return 0, 0, w, h
    x1 = max(0.0, boxes_xyxy[:, 0].min() - margin_px)
    y1 = max(0.0, boxes_xyxy[:, 1].min() - margin_px)
    x2 = min(float(w), boxes_xyxy[:, 2].max() + margin_px)
    y2 = min(float(h), boxes_xyxy[:, 3].max() + margin_px)
    cw, ch = x2 - x1, y2 - y1
    if cw / max(ch, 1) < aspect:
        grow = aspect * ch - cw
        x1, x2 = max(0.0, x1 - grow / 2), min(float(w), x2 + grow / 2)
    else:
        grow = cw / aspect - ch
        y1, y2 = max(0.0, y1 - grow / 2), min(float(h), y2 + grow / 2)
    return int(x1), int(y1), int(x2), int(y2)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, m) IoU of (n, 4) and (m, 4) boxes ``x1, y1, x2, y2``."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    iw = np.clip(
        np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None
    )
    ih = np.clip(
        np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None
    )
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def carry_teams(
    kick_tracks: pd.DataFrame, checked: pd.DataFrame, min_iou: float
) -> dict[int, tuple[int, bool]]:
    """Per tracked player id, the team and goalkeeper flag of the checked box its box on
    the kick's frame overlaps most (one to one, from ``min_iou``). ``kick_tracks``: rows
    with ``player`` and the box; ``checked``: ``drop_duplicates`` rows."""
    cols = ["x1_px", "y1_px", "x2_px", "y2_px"]
    if kick_tracks.empty or checked.empty:
        return {}
    iou = box_iou(kick_tracks[cols].to_numpy(float), checked[cols].to_numpy(float))
    rows, cols_ = linear_sum_assignment(-iou)
    out = {}
    for r, c in zip(rows, cols_, strict=True):
        if iou[r, c] >= min_iou:
            out[int(kick_tracks["player"].iloc[r])] = (
                int(checked["team"].iloc[c]),
                bool(checked["keeper"].iloc[c]),
            )
    return out


def track_teams(kick_tracks: pd.DataFrame, checked: pd.DataFrame, min_iou: float) -> dict[int, int]:
    """W5: per ``track_id`` on the kick's frame, the team of the checked box its box
    overlaps (``carry_teams`` before the tracklets are linked), for ``associate``."""
    kick_tracks = kick_tracks[kick_tracks["track_id"] >= 0]  # boxes without an id take none
    if kick_tracks.empty:
        return {}
    carried = carry_teams(kick_tracks.assign(player=kick_tracks["track_id"]), checked, min_iou)
    return {tid: team for tid, (team, _) in carried.items()}


def box_features(
    tracked: pd.DataFrame, found: pd.DataFrame, columns: Sequence[str], max_px: float = 1.0
) -> np.ndarray:
    """(len(tracked), len(columns)): for each tracked box the embedding of the found box
    of its frame it lies within ``max_px`` of (largest coordinate difference; the tracker
    hands back the boxes it was given), else NaN. ``tracked`` and ``found``: rows with
    ``frame`` and the box; ``found`` also with ``columns``."""
    cols = ["x1_px", "y1_px", "x2_px", "y2_px"]
    out = np.full((len(tracked), len(columns)), np.nan)
    by_frame = {int(f): g for f, g in found.groupby("frame")}
    frames = tracked["frame"].to_numpy()
    boxes = tracked[cols].to_numpy(float)
    for f in np.unique(frames):
        g = by_frame.get(int(f))
        if g is None:
            continue
        rows = np.flatnonzero(frames == f)
        diff = np.abs(boxes[rows][:, None, :] - g[cols].to_numpy(float)[None, :, :]).max(axis=2)
        best = diff.argmin(axis=1)
        ok = diff[np.arange(len(rows)), best] <= max_px
        out[rows[ok]] = g[list(columns)].to_numpy(float)[best[ok]]
    return out


def content_key(parts: Mapping[str, Any]) -> str:
    """The first 16 hex digits of the sha256 of ``parts`` as sorted JSON (paths and other
    objects as their ``str``): a cache file named by it is never read for other inputs."""
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def window_objects(
    tracks: pd.DataFrame, teams: Mapping[int, tuple[int, bool]], taking: str
) -> pd.DataFrame:
    """The tracked players with a carried team, per frame, as ``kick_shape`` and
    ``frame_surface`` read them (plus ``frame`` and ``player``)."""
    t = tracks[tracks["player"].isin(list(teams))]
    team = np.array([teams[int(p)][0] for p in t["player"]], dtype=np.int64)
    keeper = np.array([teams[int(p)][1] for p in t["player"]], dtype=bool)
    return pd.DataFrame(
        {
            "frame": t["frame"].to_numpy(),
            "player": t["player"].to_numpy(),
            "role": np.where(keeper, "goalkeeper", "player"),
            "side": np.where(team == TEAM_INDEX[taking], ATTACK, DEFENCE),
            "x_m": t["x_m"].to_numpy(float),
            "y_m": t["y_m"].to_numpy(float),
        }
    )


@dataclass(frozen=True)
class AfterKick:
    """A set piece over the seconds after its kick.

    Attributes:
        curve: per frame ``frame, t_s, box_control, attackers_box, defenders_box,
            players`` (players with a carried team on that frame).
        snapshots: ``(t_s, KickAnalysis)`` at the configured times.
        tracked_share: the share of the kick's checked players whose track carried a team.
    """

    curve: pd.DataFrame
    snapshots: list[tuple[float, KickAnalysis]]
    tracked_share: float


def after_kick(
    objects: pd.DataFrame,
    goal: str,
    kick_frame: int,
    fps: float,
    pc: PitchControlConfig,
    cfg: AfterKickConfig,
    display_grid_m: float,
    levels: Sequence[float],
    marked_within_m: float,
    tracked_share: float,
    kick_xy: tuple[float, float] | None = None,
) -> AfterKick:
    """The curve of box control and the box counts per frame, and the snapshots, from
    ``window_objects`` rows (W3: with ``vx_mps, vy_mps`` where velocities were fitted,
    and the ball's flight from ``kick_xy``). A frame where a side has no tracked player
    gets NaN control, not an even 0.5, and no snapshot."""
    grid = PitchGrid.build(pc.grid_nx, pc.grid_ny)
    rows = []
    by_frame = dict(tuple(objects.groupby("frame")))
    for frame in sorted(by_frame):
        o = by_frame[frame]
        shape = kick_shape(o, ATTACK, goal, marked_within_m)
        t_s = (int(frame) - kick_frame) / fps
        try:
            control = box_share(frame_surface(o, ATTACK, grid, pc, kick_xy, t_s), grid, goal)
        except EmptyTeamError:
            control = float("nan")
        rows.append(
            {
                "frame": int(frame),
                "t_s": t_s,
                "box_control": control,
                "attackers_box": shape.attackers_box,
                "defenders_box": shape.defenders_box,
                "players": len(o),
            }
        )
    curve = pd.DataFrame(
        rows, columns=["frame", "t_s", "box_control", "attackers_box", "defenders_box", "players"]
    )
    snapshots = []
    valid = curve[curve["box_control"].notna()]
    for t in cfg.snapshots_s:
        if valid.empty:
            break
        frame = int(valid.iloc[(valid["t_s"] - t).abs().argmin()]["frame"])
        o = by_frame[frame].drop(columns=["frame", "player"])
        elapsed = (frame - kick_frame) / fps
        a = analyse_kick(o, goal, pc, display_grid_m, levels, marked_within_m, kick_xy, elapsed)
        snapshots.append((elapsed, a))
    return AfterKick(curve, snapshots, tracked_share)


def _metres(v: float) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.1f} m"


def shape_lines(row: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The numbers of a set-piece page, as (value, label)."""
    return [
        (f"{row['attackers_box']} v {row['defenders_box']}", "attackers v defenders in the box"),
        (f"{row['attackers_six']} v {row['defenders_six']}", "in the six-yard box"),
        (_metres(row["line_height_m"]), "defensive line from the goal line"),
        (f"{row['attackers_marked']} of {row['attackers_box']}", "attackers in the box marked"),
        (f"{100 * row['box_control']:.0f}%", "box control of the attacking side"),
    ]


KIND_NAMES = {"free_kick": "Free kick", "corner": "Corner"}
HALF_NAMES = {"1st": "1st half", "2nd": "2nd half"}

METHOD = [
    (
        "Positions",
        "Players are found in every frame by our detector and placed on the pitch "
        "through a calibration of the fixed camera from pitch marks. Near the goals one pixel "
        "of the panorama covers 0.3 to 0.6 m of pitch, so a position there is good to about "
        "1 m.",
    ),
    (
        "Teams",
        "Each player at the kick is labelled by an analyst (team A, team B, "
        "goalkeeper, referee, other) from a pre-label by kit colour.",
    ),
    (
        "Box shape",
        "Counts of outfield players inside the penalty box and the six-yard box "
        "at the kick. Defensive line: distance of the second-last defender (goalkeeper "
        "included) from the goal line. Marked: an attacker in the box with an outfield "
        "defender within the stated distance.",
    ),
    (
        "Box control",
        "For every point of the box, which side would get there first from "
        "where the players stand (a time-to-intercept model). Shaded: space the attacking "
        "side reaches first, darker where it is clearer. Box control is the attacking side's "
        "share over the whole box.",
    ),
    (
        "Limits",
        "The shape and control at the kick; the seconds after it for free kicks near "
        "the box only (at corners the tracking still loses players in the crowd). Players "
        "hidden behind others can be missing. No ball position. The numbers are a "
        "measurement aid for the analyst, not validated statistics.",
    ),
]
