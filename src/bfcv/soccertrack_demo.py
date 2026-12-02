"""D1, a demo on SoccerTrack v2: Pitch Control from the ground truth on set pieces.

Project 1 plan, D1. Positions and teams are the dataset's annotations (GSR), not this
repo's detection, calibration or team stage; Pitch Control is the repo's own model
(``bfcv.pitch_control``) on them. Nothing here is a measurement of the pipeline.

Per set piece of one half (free kicks from the dataset's 12-class events, corners from
its 8-class events), from the kick's frame to ``window_s`` seconds later, the run writes
a top view (players, direction of travel, the ball, the taking side's control surface)
as a video and a still, and a second video with the panorama cut to the attacked half
above the top view. The top view shows no person, so it is the one to send; the
panorama video is for showing live only (consent scope UNVERIFIED, ``docs/licensing.md``).

Frames are 1-based video frames; pitch coordinates are metres, origin at a corner.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import contourpy
import cv2
import numpy as np
import pandas as pd

from bfcv.interfaces import Image
from bfcv.pitch_control import PitchControlConfig, PitchGrid, surface
from bfcv.soccertrack_calibration import to_video
from bfcv.soccertrack_positions import CENTRE_M, PITCH_M, SIDES, FisheyeCalibration

KINDS = ("free_kick", "corner")
KIND_NAMES = {"free_kick": "Free kick", "corner": "Corner"}
HALVES = {"1st": "1", "2nd": "2"}
NOT_CORNER = ("THROW IN", "FREE KICK")  # restarts after an OUT that are not corners
ROLES = ("player", "goalkeeper")
OBJECT_COLUMNS = [
    "frame", "track_id", "role", "side", "x_m", "y_m", "x1_px", "y1_px", "x2_px", "y2_px",
]  # fmt: skip
SET_PIECE_COLUMNS = [
    "set_piece", "kind", "frame", "end_frame", "game_time", "team", "source",
    "attacked_goal", "ball_x_kick_m", "attacking_third", "box_share_kick", "box_share_min",
    "box_share_max", "box_share_end", "attackers_box", "defenders_box", "attackers_six",
    "defenders_six", "line_height_m", "attackers_marked", "nearest_median_m",
]  # fmt: skip

# BGR, 0 to 255; the side colours of the Streamlit demo (``bfcv.demo.draw.TEAM_RGB``).
SIDE_BGR = {"left": (201, 110, 38), "right": (65, 69, 214)}
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

BOX_DEPTH_M = 16.5
BOX_WIDTH_M = 40.32
SIX_DEPTH_M = 5.5
SIX_WIDTH_M = 18.32
SPOT_M = 11.0
CIRCLE_M = 9.15

FRAMING = "Positions and teams: SoccerTrack v2 annotations, not our detection."
MODEL_NOTE = "Pitch Control: own model on those positions."
NOT_VALIDATED = "not validated"


@dataclass(frozen=True)
class CornerSource:
    """Corners from the 8-class event file, whose clock runs ``offset_ms`` behind the
    12-class one in the half (checked on the free kicks both files hold).

    Attributes:
        file: the 8-class file, relative to the match folder.
        offset_ms: milliseconds to subtract from its positions.
        tolerance_frames: how far a 12-class event may lie from the shifted time.
    """

    file: str
    offset_ms: float
    tolerance_frames: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CornerSource:
        c = cls(str(d["file"]), float(d["offset_ms"]), int(d["tolerance_frames"]))
        if c.tolerance_frames < 0:
            raise ValueError("corners.tolerance_frames must be at least 0")
        return c


@dataclass(frozen=True)
class BallCorners:
    """Corners from the 12-class file and the dataset's ball, for the matches without an
    8-class file: the first event after an ``OUT`` (not a throw-in or free kick) with the
    ball within ``flag_m`` of a corner flag on both axes. On 132877 it finds the 8-class
    file's four corners and nothing else (2026-12-01)."""

    flag_m: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BallCorners:
        c = cls(float(d["flag_m"]))
        if c.flag_m <= 0:
            raise ValueError("corners.from_ball.flag_m must be above 0")
        return c


@dataclass(frozen=True)
class StillConfig:
    """The website still (P1 plan, D1, owner 2026-11-29): one set piece at the kick, the
    attacked goal at the top, the taking side's control inside the box as bands.

    Attributes:
        set_piece: the set piece's id (``03_corner``).
        depth_m: how far from the attacked goal line the still reaches, metres.
        grid_step_m: spacing of the display grid the bands are drawn from, metres. For
            display only: the box share of the run stays on ``pitch_control``'s grid.
        levels: band edges of the taking side's control, increasing in [0.5, 1); a band
            runs from each edge to the next, the last to 1.
    """

    set_piece: str
    depth_m: float
    grid_step_m: float
    levels: tuple[float, ...]

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> StillConfig:
        cfg = cls(
            set_piece=str(d["set_piece"]),
            depth_m=float(d["depth_m"]),
            grid_step_m=float(d["grid_step_m"]),
            levels=tuple(float(v) for v in d["levels"]),
        )
        if not BOX_DEPTH_M <= cfg.depth_m <= PITCH_M[0]:
            raise ValueError(f"panorama_demo.still.depth_m: {BOX_DEPTH_M} to {PITCH_M[0]} m")
        if not 0 < cfg.grid_step_m <= 1:
            raise ValueError("panorama_demo.still.grid_step_m: over 0, at most 1 m")
        lv = np.asarray(cfg.levels)
        if not len(lv) or lv[0] < 0.5 or lv[-1] >= 1 or (len(lv) > 1 and np.diff(lv).min() <= 0):
            raise ValueError("panorama_demo.still.levels: increasing, in [0.5, 1)")
        return cfg


@dataclass(frozen=True)
class PanoramaDemoConfig:
    """A ``panorama_demo:`` run (Project 1 plan, D1).

    Attributes:
        name: config name (file stem).
        match: the match id.
        match_dir: the match folder, relative to ``VIDEO_LOCAL_DIR``.
        half: ``1st`` or ``2nd``.
        video, gsr, ball, intrinsics, homography, events: files of the half, relative
            to the match folder (``events`` is the 12-class file).
        corners: where corners come from; None for none.
        kinds: the set pieces shown, of ``KINDS``.
        window_s: seconds shown from the kick on.
        velocity_span: frames before and after for the direction of travel.
        pitch_control: the model's settings (``attack_team`` is not used: the side
            taking the set piece attacks).
        numbers: show the taking side's share of the attacked box (not validated).
        marked_within_m: an attacker in the box with a defender this close counts as
            marked (D1 revision 2).
        width_px: width of the videos.
        attribution: the CC BY 4.0 attribution written on every video and the page.
        out_dir: where the run writes, relative to the repo root.
        still: the website still, written to ``still/<set_piece>.json``; None for none.
        anim_every, bands_every: the page's top view moves every this many video frames,
            its control bands every this many (B8, ``animation:``).
        band_levels, band_grid_m: the bands' edges and the grid they are drawn from.
    """

    name: str
    match: str
    match_dir: Path
    half: str
    video: str
    gsr: str
    ball: str
    intrinsics: str
    homography: str
    events: str
    corners: CornerSource | None
    kinds: tuple[str, ...]
    window_s: float
    velocity_span: int
    pitch_control: PitchControlConfig
    numbers: bool
    marked_within_m: float
    width_px: int
    attribution: str
    out_dir: Path
    still: StillConfig | None = None
    anim_every: int = 2
    bands_every: int = 5
    band_levels: tuple[float, ...] = (0.5, 0.65, 0.8)
    band_grid_m: float = 1.0

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PanoramaDemoConfig:
        s = d["panorama_demo"]
        corners, anim = s.get("corners"), s.get("animation") or {}
        cfg = cls(
            name=name,
            match=str(s["match"]),
            match_dir=Path(s["match_dir"]),
            half=str(s["half"]),
            video=str(s["video"]),
            gsr=str(s["gsr"]),
            ball=str(s["ball"]),
            intrinsics=str(s["intrinsics"]),
            homography=str(s["homography"]),
            events=str(s["events"]),
            corners=None if corners is None else CornerSource.from_dict(corners),
            kinds=tuple(str(k) for k in s["kinds"]),
            window_s=float(s["window_s"]),
            velocity_span=int(s["velocity_span"]),
            pitch_control=PitchControlConfig.from_dict(s["pitch_control"]),
            numbers=bool(s["numbers"]),
            marked_within_m=float(s["marked_within_m"]),
            width_px=int(s["width_px"]),
            attribution=str(s["attribution"]),
            out_dir=Path(s["out_dir"]),
            still=None if s.get("still") is None else StillConfig.from_dict(s["still"]),
            anim_every=int(anim.get("every", 2)),
            bands_every=int(anim.get("bands_every", 5)),
            band_levels=tuple(float(v) for v in anim.get("levels", (0.5, 0.65, 0.8))),
            band_grid_m=float(anim.get("grid_m", 1.0)),
        )
        if cfg.anim_every < 1 or cfg.bands_every < 1 or not 0 < cfg.band_grid_m <= 2:
            raise ValueError(
                "panorama_demo.animation: every and bands_every at least 1, grid_m in (0, 2]"
            )
        if cfg.half not in HALVES:
            raise ValueError(f"panorama_demo.half must be one of {tuple(HALVES)}")
        if not cfg.kinds or set(cfg.kinds) - set(KINDS):
            raise ValueError(f"panorama_demo.kinds: one or more of {KINDS}")
        if "corner" in cfg.kinds and cfg.corners is None:
            raise ValueError("panorama_demo: corners need a corners section")
        if cfg.window_s <= 0 or cfg.velocity_span < 1:
            raise ValueError("panorama_demo: window_s over 0, velocity_span at least 1")
        if not cfg.marked_within_m > 0:
            raise ValueError("panorama_demo.marked_within_m: over 0 metres")
        if cfg.width_px < 320 or cfg.width_px % 2:
            raise ValueError("panorama_demo.width_px: even, at least 320")
        if not cfg.attribution.strip():
            raise ValueError("panorama_demo.attribution: CC BY 4.0 needs one")
        return cfg


@dataclass(frozen=True)
class SetPiece:
    """One set piece of the half.

    Attributes:
        set_piece: its id, number in frame order and kind (``03_corner``).
        kind: one of ``KINDS``.
        frame: 1-based video frame of the kick.
        team: the side taking it, ``left`` or ``right`` (GSR's sides).
        source: where frame and team come from.
    """

    set_piece: str
    kind: str
    frame: int
    team: str
    source: str


def _half_events(actions: Iterable[Mapping[str, Any]], half: str) -> list[Mapping[str, Any]]:
    """The events whose ``gameTime`` starts with the half's number (``1 - 12:38``)."""
    prefix = f"{HALVES[half]} - "
    return [a for a in actions if str(a.get("gameTime", "")).startswith(prefix)]


def ms_to_frame(ms: float, fps: float) -> int:
    """1-based video frame of a time in milliseconds from the half's first frame."""
    return int(round(ms * fps / 1000.0)) + 1


def free_kicks(bas: Mapping[str, Any], half: str) -> list[tuple[int, str]]:
    """``(frame, team)`` of every ``FREE KICK`` of the half in the 12-class file."""
    return [
        (int(a["frame"]), str(a["team"]))
        for a in _half_events(bas["actions"], half)
        if a["label"] == "FREE KICK"
    ]


def check_corner_clock(
    bas: Mapping[str, Any],
    eight: Mapping[str, Any],
    half: str,
    corners: CornerSource,
    fps: float,
) -> int:
    """How many of the half's free kicks in the 8-class file have a 12-class free kick
    within the tolerance once shifted by ``offset_ms``.

    Raises:
        ValueError: if the 8-class file has no free kick in the half, or one of them has
            no partner: the offset does not hold for this half.
    """
    frames = np.array([f for f, _ in free_kicks(bas, half)], dtype=np.int64)
    shifted = [
        ms_to_frame(float(a["position"]) - corners.offset_ms, fps)
        for a in _half_events(eight["annotations"], half)
        if a["label"] == "FREE KICK"
    ]
    if not shifted:
        raise ValueError(f"{corners.file}: no free kick in the {half} half to check the clock")
    lost = [
        f
        for f in shifted
        if len(frames) == 0 or np.abs(frames - f).min() > corners.tolerance_frames
    ]
    if lost:
        raise ValueError(
            f"{corners.file}: {len(lost)} of {len(shifted)} free kicks have no 12-class "
            f"partner at offset {corners.offset_ms:g} ms (first at frame {lost[0]})"
        )
    return len(shifted)


def corner_kicks(
    bas: Mapping[str, Any],
    eight: Mapping[str, Any],
    half: str,
    corners: CornerSource,
    fps: float,
) -> list[tuple[int, str, str]]:
    """``(frame, team, label)`` of every ``CORNER KICK`` of the half in the 8-class file:
    its frame from the shifted time, its team from the nearest 12-class event within the
    tolerance (that event's label is returned with it).

    Raises:
        ValueError: if a corner has no 12-class event within the tolerance.
    """
    events = _half_events(bas["actions"], half)
    frames = np.array([int(a["frame"]) for a in events], dtype=np.int64)
    out = []
    for a in _half_events(eight["annotations"], half):
        if a["label"] != "CORNER KICK":
            continue
        frame = ms_to_frame(float(a["position"]) - corners.offset_ms, fps)
        gap = np.abs(frames - frame) if len(frames) else np.array([])
        if len(gap) == 0 or gap.min() > corners.tolerance_frames:
            raise ValueError(f"corner at {a['gameTime']}: no 12-class event near frame {frame}")
        nearest = events[int(gap.argmin())]
        out.append((int(nearest["frame"]), str(nearest["team"]), str(nearest["label"])))
    return out


def ball_corners(
    bas: Mapping[str, Any], ball: pd.DataFrame, half: str, flag_m: float
) -> list[tuple[int, str, str]]:
    """``(frame, team, label)`` of every corner of the half as ``BallCorners`` finds them;
    ``ball`` as ``soccertrack_labels.load_ball`` (corner origin, one row per frame)."""
    at = ball.set_index("frame_idx")[["ball_x_m", "ball_y_m"]]
    events = _half_events(bas["actions"], half)
    out = []
    for before, a in zip(events, events[1:], strict=False):
        frame = int(a["frame"])
        if before["label"] != "OUT" or a["label"] in NOT_CORNER or frame not in at.index:
            continue
        x, y = at.loc[frame].to_numpy(float)
        if min(x, PITCH_M[0] - x) <= flag_m and min(y, PITCH_M[1] - y) <= flag_m:
            out.append((frame, str(a["team"]), str(a["label"])))
    return out


def set_pieces(
    bas: Mapping[str, Any],
    eight: Mapping[str, Any] | None,
    half: str,
    kinds: Sequence[str],
    corners: CornerSource | BallCorners | None,
    fps: float,
    ball: pd.DataFrame | None = None,
) -> list[SetPiece]:
    """The half's set pieces of the given kinds, in frame order, numbered from 1; corners
    from the 8-class file (``CornerSource``) or the ball (``BallCorners`` and ``ball``).

    Raises:
        ValueError: if a set piece's team is not one of GSR's sides, or corners from the
            ball come without it.
    """
    found: list[tuple[int, str, str, str]] = []
    if "free_kick" in kinds:
        found += [(f, t, "free_kick", "12-class FREE KICK") for f, t in free_kicks(bas, half)]
    if "corner" in kinds and isinstance(corners, BallCorners):
        if ball is None:
            raise ValueError("corners from the ball need the half's ball file")
        found += [
            (f, t, "corner", f"12-class {label} after OUT, ball at a corner flag")
            for f, t, label in ball_corners(bas, ball, half, corners.flag_m)
        ]
    elif "corner" in kinds:
        assert eight is not None and corners is not None
        found += [
            (f, t, "corner", f"8-class CORNER KICK, team from 12-class {label}")
            for f, t, label in corner_kicks(bas, eight, half, corners, fps)
        ]
    found.sort()
    out = []
    for i, (frame, team, kind, source) in enumerate(found, start=1):
        if team not in SIDES:
            raise ValueError(f"set piece at frame {frame}: team {team!r} is not one of {SIDES}")
        out.append(SetPiece(f"{i:02d}_{kind}", kind, frame, team, source))
    return out


def gsr_objects(labels: Mapping[str, Any], frames: Iterable[int]) -> pd.DataFrame:
    """``OBJECT_COLUMNS``: players and goalkeepers of a GSR file on the given frames, the
    pitch position (bottom middle of ``bbox_pitch``, moved to the corner origin) and the
    image box (``bbox_image``, pixels)."""
    wanted = set(frames)
    frame_of = {img["image_id"]: int(Path(img["file_name"]).stem) for img in labels["images"]}
    rows = []
    for a in labels["annotations"]:
        if a.get("supercategory") != "object":
            continue
        frame = frame_of.get(a["image_id"])
        attrs = a.get("attributes") or {}
        pitch, box = a.get("bbox_pitch"), a.get("bbox_image")
        if frame not in wanted or attrs.get("role") not in ROLES or not pitch or not box:
            continue
        x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
        rows.append(
            (
                frame,
                int(a["track_id"]),
                str(attrs["role"]),
                str(attrs.get("team")),
                float(pitch["x_bottom_middle"]) + CENTRE_M[0],
                float(pitch["y_bottom_middle"]) + CENTRE_M[1],
                x,
                y,
                x + w,
                y + h,
            )
        )
    return pd.DataFrame(rows, columns=OBJECT_COLUMNS).sort_values(["frame", "track_id"])


def with_velocity(objects: pd.DataFrame, span: int, fps: float) -> pd.DataFrame:
    """``objects`` with ``vx_mps, vy_mps``: each track's displacement from ``span`` frames
    before to ``span`` after, over that time; at a track's ends the frames it has."""
    parts = []
    for _, g in objects.groupby("track_id", sort=False):
        g = g.sort_values("frame")
        frames = g["frame"].to_numpy()
        xy = g[["x_m", "y_m"]].to_numpy(float)
        lo = np.searchsorted(frames, frames - span, side="left")
        hi = np.searchsorted(frames, frames + span, side="right") - 1
        dt = np.maximum(frames[hi] - frames[lo], 1) / fps
        v = (xy[hi] - xy[lo]) / dt[:, None]
        parts.append(g.assign(vx_mps=v[:, 0], vy_mps=v[:, 1]))
    if not parts:
        return objects.assign(vx_mps=pd.Series(dtype=float), vy_mps=pd.Series(dtype=float))
    return pd.concat(parts).sort_values(["frame", "track_id"]).reset_index(drop=True)


def defended_goals(objects: pd.DataFrame) -> dict[str, str]:
    """Which goal each side defends in the half, ``left`` (x = 0) or ``right`` (x = 105):
    by the median x of its goalkeeper, or of all its players if both sides do not have
    one.

    Raises:
        ValueError: if a side is missing or both stand on the same median x.
    """
    keepers = objects[objects["role"] == "goalkeeper"]
    use = keepers if set(keepers["side"]) >= set(SIDES) else objects
    median = use.groupby("side")["x_m"].median()
    if not set(median.index) >= set(SIDES) or median[SIDES[0]] == median[SIDES[1]]:
        raise ValueError("cannot tell which goal each side defends")
    low = SIDES[0] if median[SIDES[0]] < median[SIDES[1]] else SIDES[1]
    return {low: "left", next(s for s in SIDES if s != low): "right"}


def attacked_goal(team: str, defended: Mapping[str, str]) -> str:
    """The goal ``team`` attacks: the one it does not defend."""
    return "right" if defended[team] == "left" else "left"


def box_share(surface: np.ndarray, grid: PitchGrid, goal: str) -> float:
    """Mean control of the attacking side over the grid points of the penalty box at
    ``goal``."""
    mask = grid.box_left if goal == "left" else grid.box_right
    return float(surface[mask].mean())


@dataclass(frozen=True)
class KickShape:
    """The set piece at the kick, from the positions (D1 revision 2). Attackers are the
    taking side, defenders the other; goalkeepers are not counted.

    Attributes:
        attackers_box, defenders_box: outfield players in the attacked penalty box.
        attackers_six, defenders_six: the same in its six-yard box.
        line_height_m: the second-to-last defender's distance from the attacked goal
            line, goalkeeper included (the offside line); NaN with fewer than two.
        attackers_marked: attackers in the box with an outfield defender within
            ``marked_within_m``.
        nearest_median_m: the median over the attackers in the box of the distance to
            the nearest outfield defender; NaN without either.
    """

    attackers_box: int
    defenders_box: int
    attackers_six: int
    defenders_six: int
    line_height_m: float
    attackers_marked: int
    nearest_median_m: float


def depth_from_goal(x_m: np.ndarray, goal: str) -> np.ndarray:
    """Metres from the goal line of ``goal`` (``left``: x = 0) into the pitch."""
    x = np.asarray(x_m, dtype=np.float64)
    return x if goal == "left" else PITCH_M[0] - x


def in_area(xy: np.ndarray, goal: str, depth_m: float, width_m: float) -> np.ndarray:
    """(n,) whether (n, 2) pitch positions lie in the area ``depth_m`` deep and
    ``width_m`` wide in front of ``goal``, edges included."""
    p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    d = depth_from_goal(p[:, 0], goal)
    return (d >= 0) & (d <= depth_m) & (np.abs(p[:, 1] - PITCH_M[1] / 2) <= width_m / 2)


def kick_shape(
    frame_objects: pd.DataFrame, team: str, goal: str, marked_within_m: float
) -> KickShape:
    """Box and six-yard counts, the defensive line and the marking on the kick's frame
    (``OBJECT_COLUMNS``), ``team`` attacking ``goal``."""
    side = frame_objects["side"].to_numpy()
    outfield = frame_objects["role"].to_numpy() == "player"
    xy = frame_objects[["x_m", "y_m"]].to_numpy(float).reshape(-1, 2)
    attack = side == team
    defend = (side != team) & np.isin(side, SIDES)
    box = in_area(xy, goal, BOX_DEPTH_M, BOX_WIDTH_M)
    six = in_area(xy, goal, SIX_DEPTH_M, SIX_WIDTH_M)
    depth = np.sort(depth_from_goal(xy[defend, 0], goal))
    line = float(depth[1]) if len(depth) >= 2 else float("nan")
    attackers = xy[attack & outfield & box]
    markers = xy[defend & outfield]
    if len(attackers) and len(markers):
        nearest = np.linalg.norm(attackers[:, None] - markers[None], axis=2).min(axis=1)
        marked, median = int((nearest <= marked_within_m).sum()), float(np.median(nearest))
    else:
        marked, median = 0, float("nan")
    return KickShape(
        attackers_box=int((attack & outfield & box).sum()),
        defenders_box=int((defend & outfield & box).sum()),
        attackers_six=int((attack & outfield & six).sum()),
        defenders_six=int((defend & outfield & six).sum()),
        line_height_m=line,
        attackers_marked=marked,
        nearest_median_m=median,
    )


def frame_surface(
    frame_objects: pd.DataFrame,
    team: str,
    grid: PitchGrid,
    cfg: PitchControlConfig,
    ball_xy: tuple[float, float] | None = None,
    elapsed_s: float = 0.0,
) -> np.ndarray:
    """(ny, nx) control of ``team`` against the other side on one frame, by ``cfg.model``
    (``pitch_control.surface``). The integrated model reads the rows' ``vx_mps, vy_mps``
    where the table has them (missing values as at rest) and the ball kicked from
    ``ball_xy`` ``elapsed_s`` ago.

    Raises:
        EmptyTeamError: if either side has no row.
    """
    xy = frame_objects[["x_m", "y_m"]].to_numpy(float).reshape(-1, 2)
    side = frame_objects["side"].to_numpy()
    att, dfd = side == team, (side != team) & np.isin(side, SIDES)
    v = None
    if {"vx_mps", "vy_mps"} <= set(frame_objects.columns):
        v = np.nan_to_num(frame_objects[["vx_mps", "vy_mps"]].to_numpy(float).reshape(-1, 2))
    return surface(
        xy[att], xy[dfd], grid, cfg,
        None if v is None else v[att], None if v is None else v[dfd], ball_xy, elapsed_s,
    )  # fmt: skip


def game_time(frame: int, fps: float) -> str:
    """``mm:ss`` of a 1-based frame from the half's first frame."""
    s = int((frame - 1) / fps)
    return f"{s // 60:02d}:{s % 60:02d}"


def in_attacking_third(ball_x_m: float, goal: str) -> bool:
    """Whether the ball lies within a third of the pitch length of the attacked goal
    line; False without a ball position."""
    if not np.isfinite(ball_x_m):
        return False
    third = PITCH_M[0] / 3
    return bool(ball_x_m <= third) if goal == "left" else bool(ball_x_m >= PITCH_M[0] - third)


def panorama_crop(
    cal: FisheyeCalibration, goal: str, size: tuple[int, int], pad_px: int = 40
) -> tuple[int, int, int, int]:
    """``(x1, y1, x2, y2)``: the part of the video that shows the attacked half."""
    x0, x1 = (0.0, PITCH_M[0] / 2) if goal == "left" else (PITCH_M[0] / 2, PITCH_M[0])
    edge = np.r_[
        np.c_[np.linspace(x0, x1, 20), np.zeros(20)],
        np.c_[np.linspace(x0, x1, 20), np.full(20, PITCH_M[1])],
        np.c_[np.full(20, x0), np.linspace(0, PITCH_M[1], 20)],
        np.c_[np.full(20, x1), np.linspace(0, PITCH_M[1], 20)],
    ]
    px = to_video(cal, edge)
    w, h = size
    left = int(max(0, np.floor(px[:, 0].min()) - pad_px))
    top = int(max(0, np.floor(px[:, 1].min()) - pad_px))
    right = int(min(w, np.ceil(px[:, 0].max()) + pad_px))
    bottom = int(min(h, np.ceil(px[:, 1].max()) + pad_px))
    if right - left < 2 or bottom - top < 2:
        return 0, 0, w, h
    return left, top, right, bottom


def draw_panorama(
    image: Image,
    frame_objects: pd.DataFrame,
    ball_px: tuple[float, float] | None,
    crop: tuple[int, int, int, int],
    width_px: int,
) -> Image:
    """The video frame with GSR's image boxes in the side colours and the ball, cut to
    ``crop`` and scaled to ``width_px`` (even height). ``image`` is not modified."""
    out = image.copy()
    for p in frame_objects.itertuples(index=False):
        p1 = (int(round(p.x1_px)), int(round(p.y1_px)))
        p2 = (int(round(p.x2_px)), int(round(p.y2_px)))
        width = 4 if p.role == "goalkeeper" else 2
        cv2.rectangle(out, p1, p2, SIDE_BGR.get(p.side, (150, 150, 150)), width)
    if ball_px is not None and np.isfinite(ball_px).all():
        centre = (int(round(ball_px[0])), int(round(ball_px[1])))
        cv2.circle(out, centre, 16, BLACK, 6, cv2.LINE_AA)
        cv2.circle(out, centre, 16, WHITE, 3, cv2.LINE_AA)
    x1, y1, x2, y2 = crop
    cut = out[y1:y2, x1:x2]
    h = int(round(cut.shape[0] * width_px / cut.shape[1]))
    return cv2.resize(cut, (width_px, h + h % 2), interpolation=cv2.INTER_AREA)


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """An MP4 writer: H.264 where OpenCV has it (plays in a browser), else MPEG-4."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for code in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"cannot open a video writer for {path}")


def summary(shares: Sequence[float]) -> dict[str, float]:
    """Kick, smallest, largest and last value of a window's box shares."""
    a = np.asarray(shares, dtype=np.float64)
    return {
        "box_share_kick": float(a[0]),
        "box_share_min": float(a.min()),
        "box_share_max": float(a.max()),
        "box_share_end": float(a[-1]),
    }


def to_still(xy: np.ndarray, goal: str) -> np.ndarray:
    """(n, 2) pitch metres to the still's frame: ``u`` across the pitch (0 to 68), ``v``
    metres from the attacked goal line into the pitch. A rotation, never a mirror, so the
    scene keeps its handedness; drawn with ``v`` downwards, the goal is at the top."""
    p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if goal == "left":
        return np.column_stack([PITCH_M[1] - p[:, 1], p[:, 0]])
    return np.column_stack([p[:, 1], PITCH_M[0] - p[:, 0]])


def to_still_vector(v: np.ndarray, goal: str) -> np.ndarray:
    """(n, 2) velocities in pitch axes, metres per second, turned as ``to_still``."""
    p = np.asarray(v, dtype=np.float64).reshape(-1, 2)
    if goal == "left":
        return np.column_stack([-p[:, 1], p[:, 0]])
    return np.column_stack([p[:, 1], -p[:, 0]])


def area_grid(goal: str, depth_m: float, width_m: float, step_m: float) -> PitchGrid:
    """A grid over the area ``depth_m`` deep and ``width_m`` wide in front of ``goal``,
    edges included, points at most ``step_m`` apart; its zone masks are all False."""
    x0 = 0.0 if goal == "left" else PITCH_M[0] - depth_m
    y0 = PITCH_M[1] / 2 - width_m / 2
    nx = int(np.ceil(depth_m / step_m)) + 1
    ny = int(np.ceil(width_m / step_m)) + 1
    xx, yy = np.meshgrid(np.linspace(x0, x0 + depth_m, nx), np.linspace(y0, y0 + width_m, ny))
    none = np.zeros_like(xx, dtype=bool)
    return PitchGrid(
        xx=xx, yy=yy, points=np.column_stack([xx.ravel(), yy.ravel()]),
        box_left=none, box_right=none, third_left=none, third_right=none,
    )  # fmt: skip


def _svg_path(points: np.ndarray, codes: np.ndarray) -> str:
    """An SVG path from contourpy's (n, 2) points and codes (1 move, 2 line, 79 close)."""
    out = []
    for (u, v), code in zip(points, codes, strict=True):
        if code == 79:
            out.append("Z")
        else:
            out.append(f"{'M' if code == 1 else 'L'}{u:.2f} {v:.2f}")
    return "".join(out)


def band_paths(
    surface: np.ndarray, grid: PitchGrid, goal: str, levels: Sequence[float]
) -> list[dict[str, Any]]:
    """The taking side's control on ``grid`` as filled bands, one per edge of ``levels``
    (from it to the next, the last to 1), each an SVG path in the still's frame."""
    gen = contourpy.contour_generator(grid.xx, grid.yy, surface, fill_type="OuterCode")
    edges = [*levels, 1.0]
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        polys, codes = gen.filled(lo, hi + 1e-9 if hi == 1.0 else hi)
        d = "".join(_svg_path(to_still(p, goal), c) for p, c in zip(polys, codes, strict=True))
        bands.append({"from": lo, "to": hi, "d": d})
    return bands


def still_scene(
    still: StillConfig,
    sp: SetPiece,
    frame_objects: pd.DataFrame,
    ball_xy: tuple[float, float] | None,
    goal: str,
    shape: KickShape,
    pitch_control: PitchControlConfig,
    match: str,
    half: str,
    game_time: str,
) -> dict[str, Any]:
    """The website still of one set piece at its kick (``game_time`` of ``half`` of
    ``match``), in the still's frame
    (``to_still``): the players in view with their velocity (``OBJECT_COLUMNS`` with
    ``vx_mps, vy_mps``), the ball, the taking side's control inside the attacked box as
    bands, and the kick's shape. Everything in metres and metres per second."""
    side = frame_objects["side"].to_numpy()
    keep = np.isin(side, SIDES)
    objs = frame_objects[keep]
    xy = objs[["x_m", "y_m"]].to_numpy(float).reshape(-1, 2)
    uv = to_still(xy, goal)
    vel = to_still_vector(objs[["vx_mps", "vy_mps"]].to_numpy(float).reshape(-1, 2), goal)
    shown = uv[:, 1] <= still.depth_m
    players = [
        {
            "team": "attack" if s == sp.team else "defence",
            "role": str(r),
            "u": round(float(p[0]), 2),
            "v": round(float(p[1]), 2),
            "du": round(float(w[0]), 2),
            "dv": round(float(w[1]), 2),
        }
        for s, r, p, w, ok in zip(objs["side"], objs["role"], uv, vel, shown, strict=True)
        if ok
    ]
    grid = area_grid(goal, BOX_DEPTH_M, BOX_WIDTH_M, still.grid_step_m)
    surface = frame_surface(frame_objects, sp.team, grid, pitch_control)
    ball = None
    if ball_xy is not None and np.isfinite(ball_xy).all():
        b = to_still(np.array([ball_xy]), goal)[0]
        ball = {"u": round(float(b[0]), 2), "v": round(float(b[1]), 2)}
    return {
        "set_piece": sp.set_piece,
        "kind": sp.kind,
        "match": match,
        "half": half,
        "game_time": game_time,
        "frame": sp.frame,
        "view": {"width_m": PITCH_M[1], "depth_m": still.depth_m},
        "players": players,
        "players_beyond_view": int((~shown).sum()),
        "ball": ball,
        "bands": band_paths(surface, grid, goal, still.levels),
        "box_share_display": float(surface.mean()),
        "shape": {
            "attackers_box": shape.attackers_box,
            "defenders_box": shape.defenders_box,
            "attackers_six": shape.attackers_six,
            "defenders_six": shape.defenders_six,
            "line_height_m": None if np.isnan(shape.line_height_m) else shape.line_height_m,
            "attackers_marked": shape.attackers_marked,
        },
        "framing": FRAMING,
        "model": MODEL_NOTE,
        "validated": False,
    }


def write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2))
