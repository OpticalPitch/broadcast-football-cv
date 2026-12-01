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

import html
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
from bfcv.pitch_control import PitchControlConfig, PitchGrid, control_surface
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
SIDE_NAMES = {"left": "blue", "right": "red"}
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
TURF_BGR = (79, 125, 47)
BAR_BGR = (32, 32, 32)
TRAIL_BGR = (235, 235, 235)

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

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PanoramaDemoConfig:
        s = d["panorama_demo"]
        corners = s.get("corners")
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
    frame_objects: pd.DataFrame, team: str, grid: PitchGrid, cfg: PitchControlConfig
) -> np.ndarray:
    """(ny, nx) control of ``team`` against the other side on one frame."""
    xy = frame_objects[["x_m", "y_m"]].to_numpy(float).reshape(-1, 2)
    side = frame_objects["side"].to_numpy()
    return control_surface(xy[side == team], xy[(side != team) & np.isin(side, SIDES)], grid, cfg)


@dataclass(frozen=True)
class TopView:
    """A drawn pitch seen from above, turned to match the panorama.

    Attributes:
        width_px: image width.
        flip_x: x = 105 drawn on the left.
        flip_y: y = 68 drawn at the top.
        margin_px: turf around the lines.
    """

    width_px: int
    flip_x: bool
    flip_y: bool
    margin_px: int = 24

    @property
    def scale(self) -> float:
        """Pixels per metre."""
        return (self.width_px - 2 * self.margin_px) / PITCH_M[0]

    @property
    def height_px(self) -> int:
        h = int(round(PITCH_M[1] * self.scale)) + 2 * self.margin_px
        return h + h % 2

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        """(n, 2) pitch metres to (n, 2) image pixels."""
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2).copy()
        if self.flip_x:
            p[:, 0] = PITCH_M[0] - p[:, 0]
        if self.flip_y:
            p[:, 1] = PITCH_M[1] - p[:, 1]
        return self.margin_px + p * self.scale


def view_for(cal: FisheyeCalibration, width_px: int) -> TopView:
    """The top view as the camera sees the pitch: the goal on the image's left drawn on
    the left, the touch line nearer the camera (lower in the image) at the bottom."""
    left, right, far, near = to_video(cal, np.array([[0.0, 34.0], [105.0, 34.0], [52.5, 0.0],
                                                     [52.5, 68.0]]))  # fmt: skip
    return TopView(width_px, flip_x=bool(left[0] > right[0]), flip_y=bool(far[1] > near[1]))


def _polyline(img: Image, view: TopView, xy: np.ndarray, closed: bool = False) -> None:
    pts = np.round(view.to_px(xy)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], closed, WHITE, 2, cv2.LINE_AA)


def _rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _circle(cx: float, cy: float, r: float, n: int = 72) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]


def draw_lines(img: Image, view: TopView) -> None:
    """The markings of a 105 by 68 m pitch."""
    length, width = PITCH_M
    mid = width / 2
    _polyline(img, view, _rect(0, 0, length, width), closed=True)
    _polyline(img, view, np.array([[length / 2, 0], [length / 2, width]]))
    _polyline(img, view, _circle(length / 2, mid, CIRCLE_M), closed=True)
    for x0, sign in ((0.0, 1.0), (length, -1.0)):
        for depth, w in ((BOX_DEPTH_M, BOX_WIDTH_M), (SIX_DEPTH_M, SIX_WIDTH_M)):
            _polyline(img, view, _rect(x0, mid - w / 2, x0 + sign * depth, mid + w / 2), True)
        spot = x0 + sign * SPOT_M
        arc = _circle(spot, mid, CIRCLE_M, 144)
        outside = sign * (arc[:, 0] - x0) > BOX_DEPTH_M
        arc = arc[outside]
        arc = arc[np.argsort(arc[:, 1])]
        _polyline(img, view, arc)
        u, v = np.round(view.to_px([[spot, mid]])[0]).astype(int)
        cv2.circle(img, (u, v), 2, WHITE, -1, cv2.LINE_AA)


def _blend(low: tuple[int, int, int], high: tuple[int, int, int], v: np.ndarray) -> np.ndarray:
    """(h, w, 3) colours from ``low`` (v = 0) through white (0.5) to ``high`` (1)."""
    lo, hi, white = (np.array(c, dtype=np.float64) for c in (low, high, WHITE))
    t = v[..., None]
    below = lo + (white - lo) * (2 * t)
    above = white + (hi - white) * (2 * t - 1)
    return np.where(t < 0.5, below, above)


def draw_top(
    view: TopView,
    frame_objects: pd.DataFrame,
    ball_xy: tuple[float, float] | None,
    surface: np.ndarray | None,
    team: str,
    alpha: float = 0.75,
    trail: np.ndarray | None = None,
    kick_xy: tuple[float, float] | None = None,
) -> Image:
    """The top view of one frame: the taking side's control surface, the markings, the
    ball's trail and the kick's position, the players with their direction of travel
    over the next second (goalkeepers as squares), and the ball.

    Args:
        view: the view.
        frame_objects: ``OBJECT_COLUMNS`` with ``vx_mps, vy_mps`` of the frame.
        ball_xy: the ball in pitch metres, None if the dataset has none.
        surface: (ny, nx) control of ``team``, None for none.
        team: the side taking the set piece.
        trail: (n, 2) the ball's last positions in pitch metres, oldest first; NaN rows
            are skipped.
        kick_xy: the ball at the kick in pitch metres, drawn as a cross.

    Returns:
        (H, W, 3) uint8 BGR image.
    """
    img = np.zeros((view.height_px, view.width_px, 3), np.uint8)
    img[:] = TURF_BGR
    if surface is not None:
        s = surface
        if view.flip_x:
            s = s[:, ::-1]
        if view.flip_y:
            s = s[::-1, :]
        (x0, y0), (x1, y1) = np.round(view.to_px([[0, 0], [PITCH_M[0], PITCH_M[1]]])).astype(int)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        big = cv2.resize(s.astype(np.float64), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        other = next(x for x in SIDES if x != team)
        colour = _blend(SIDE_BGR[other], SIDE_BGR[team], np.clip(big, 0, 1))
        patch = img[y0:y1, x0:x1].astype(np.float64)
        img[y0:y1, x0:x1] = np.round((1 - alpha) * patch + alpha * colour).astype(np.uint8)
    draw_lines(img, view)
    r = max(int(round(0.9 * view.scale)), 4)
    if kick_xy is not None and np.isfinite(kick_xy).all():
        u, v = np.round(view.to_px([kick_xy])[0]).astype(int)
        k = max(int(round(0.6 * r)), 4)
        for colour, width in ((BLACK, 4), (WHITE, 2)):
            cv2.line(img, (u - k, v - k), (u + k, v + k), colour, width, cv2.LINE_AA)
            cv2.line(img, (u - k, v + k), (u + k, v - k), colour, width, cv2.LINE_AA)
    if trail is not None:
        t = np.asarray(trail, dtype=np.float64).reshape(-1, 2)
        t = t[np.isfinite(t).all(axis=1)]
        if len(t) >= 2:
            pts = np.round(view.to_px(t)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, BLACK, 5, cv2.LINE_AA)
            cv2.polylines(img, [pts], False, TRAIL_BGR, 3, cv2.LINE_AA)
    for p in frame_objects.itertuples(index=False):
        (u, v) = view.to_px([[p.x_m, p.y_m]])[0]
        (u2, v2) = view.to_px([[p.x_m + p.vx_mps, p.y_m + p.vy_mps]])[0]
        c = (int(round(u)), int(round(v)))
        if np.hypot(u2 - u, v2 - v) > r:
            cv2.arrowedLine(img, c, (int(round(u2)), int(round(v2))), WHITE, 1, cv2.LINE_AA,
                            tipLength=0.25)  # fmt: skip
        fill = SIDE_BGR.get(p.side, (150, 150, 150))
        if p.role == "goalkeeper":
            corner1, corner2 = (c[0] - r, c[1] - r), (c[0] + r, c[1] + r)
            cv2.rectangle(img, corner1, corner2, fill, -1, cv2.LINE_AA)
            cv2.rectangle(img, corner1, corner2, WHITE, 2, cv2.LINE_AA)
        else:
            cv2.circle(img, c, r, fill, -1, cv2.LINE_AA)
            cv2.circle(img, c, r, WHITE, 2, cv2.LINE_AA)
    if ball_xy is not None and np.isfinite(ball_xy).all():
        u, v = np.round(view.to_px([ball_xy])[0]).astype(int)
        rb = max(int(round(0.75 * r)), 5)
        cv2.circle(img, (int(u), int(v)), rb + 2, BLACK, -1, cv2.LINE_AA)
        cv2.circle(img, (int(u), int(v)), rb, WHITE, -1, cv2.LINE_AA)
    return img


def _text(img: Image, text: str, org: tuple[int, int], scale: float, colour=WHITE) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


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


def header(width: int, sp: SetPiece, frame: int, fps: float) -> Image:
    """The slim bar above the video: the set piece, who takes it, and the clock from the
    kick. Numbers and explanations are on the page (D1 revision 2)."""
    bar = np.zeros((36, width, 3), np.uint8)
    bar[:] = BAR_BGR
    title = f"{KIND_NAMES[sp.kind]}  {game_time(sp.frame, fps)}  taken by {SIDE_NAMES[sp.team]}"
    _text(bar, title, (12, 24), 0.6)
    clock = f"+{(frame - sp.frame) / fps:.1f} s"
    (w, _), _ = cv2.getTextSize(clock, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    _text(bar, clock, (width - 12 - w, 24), 0.6)
    return bar


def footer(width: int, attribution: str) -> Image:
    """The bar below: the framing and the CC BY 4.0 attribution, for a video passed on
    without the page."""
    bar = np.zeros((44, width, 3), np.uint8)
    bar[:] = BAR_BGR
    _text(bar, f"{FRAMING} {MODEL_NOTE}", (12, 18), 0.4, (190, 190, 190))
    _text(bar, attribution, (12, 36), 0.4, (190, 190, 190))
    return bar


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


LIVE_BANNER = (
    "For showing live only, do not send or hand out: the panorama shows the players, and "
    "whether their consent covers showing them to third parties is not stated (consent "
    "scope UNVERIFIED). The page to send is index.html, top views only."
)


SIDE_HEX = {"left": "#266ec9", "right": "#d64541"}  # SIDE_BGR as CSS colours
CURVE_W, CURVE_H = 600, 80

PAGE_CSS = """
:root { --bg: #0e1014; --card: #161a21; --line: #262b35; --text: #e8eaed;
  --muted: #9aa1ab; --blue: #266ec9; --red: #d64541; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1320px; margin: 0 auto; padding: 2.5rem 1.5rem 4rem; }
.eyebrow { color: var(--muted); font-size: .78rem; letter-spacing: .12em;
  text-transform: uppercase; margin: 0 0 .4rem; }
h1 { font-size: 2.1rem; line-height: 1.15; margin: 0 0 .6rem; letter-spacing: -.01em; }
h2.section { font-size: 1.05rem; margin: 2.4rem 0 1rem; color: var(--muted);
  font-weight: 600; }
.lead { color: var(--muted); max-width: 70ch; margin: 0 0 1.2rem; }
.note { border: 1px solid var(--line); border-radius: 12px; padding: 1rem 1.2rem;
  color: var(--muted); font-size: .88rem; max-width: 110ch; }
.note b { color: var(--text); }
.banner { background: #3a1517; border: 1px solid #7a2a2e; color: #ffd9d9;
  border-radius: 12px; padding: .9rem 1.2rem; margin: 0 0 1.2rem; }
.card { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 1.4rem;
  background: var(--card); border: 1px solid var(--line); border-radius: 16px;
  padding: 1.2rem; margin: 0 0 1.2rem; }
.card video { width: 100%; display: block; border-radius: 10px; background: #000; }
.panel h3 { margin: .1rem 0 .5rem; font-size: 1.35rem; }
.kind { color: var(--muted); font-size: .78rem; letter-spacing: .1em;
  text-transform: uppercase; }
.pill { display: inline-block; border-radius: 999px; padding: .15rem .7rem;
  font-size: .8rem; font-weight: 600; color: #fff; }
.pill.left { background: var(--blue); } .pill.right { background: var(--red); }
.big { font-size: 2.4rem; font-weight: 700; line-height: 1; margin: 1.1rem 0 .2rem; }
.sub { color: var(--muted); font-size: .82rem; }
dl { display: grid; grid-template-columns: 1fr auto; gap: .45rem 1rem; margin: 1.1rem 0 0;
  border-top: 1px solid var(--line); padding-top: 1rem; }
dt { color: var(--muted); } dd { margin: 0; font-weight: 600; text-align: right; }
.muted { color: var(--muted); }
.curve { margin-top: .8rem; }
.curve svg { width: 100%; height: 80px; display: block; cursor: pointer;
  background: #0b0d11; border-radius: 8px; }
.curve .label { display: flex; justify-content: space-between; color: var(--muted);
  font-size: .75rem; margin-top: .25rem; }
details { margin-top: 2.4rem; } summary { cursor: pointer; color: var(--muted);
  font-weight: 600; margin-bottom: 1rem; }
footer { color: var(--muted); font-size: .8rem; margin-top: 3rem; }
@media (max-width: 900px) { .card { grid-template-columns: 1fr; } }
"""

# Moves each curve's marker with its video, and seeks the video on a click on the curve.
PAGE_JS = """
document.querySelectorAll("video[data-for]").forEach(function (video) {
  var svg = document.querySelector('svg[data-curve="' + video.dataset.for + '"]');
  if (!svg) return;
  var head = svg.querySelector(".head");
  function move() {
    if (video.duration) {
      var x = (video.currentTime / video.duration) * CURVE_W;
      head.setAttribute("x1", x); head.setAttribute("x2", x);
    }
  }
  function loop() { move(); if (!video.paused) requestAnimationFrame(loop); }
  video.addEventListener("timeupdate", move);
  video.addEventListener("play", loop);
  svg.addEventListener("click", function (e) {
    var box = svg.getBoundingClientRect();
    if (video.duration) {
      video.currentTime = ((e.clientX - box.left) / box.width) * video.duration;
      move();
    }
  });
});
""".replace("CURVE_W", str(CURVE_W))


def curve_svg(set_piece: str, shares: Sequence[float], team: str) -> str:
    """The taking side's box control over the window as an inline SVG, 0 (bottom) to 1
    (top) over ``CURVE_W`` by ``CURVE_H``, a dashed line at 0.5, and a marker (``.head``)
    the page's script moves with the video."""
    a = np.clip(np.asarray(shares, dtype=np.float64), 0, 1)
    xs = np.linspace(0, CURVE_W, len(a)) if len(a) > 1 else np.zeros(len(a))
    points = " ".join(f"{x:.1f},{CURVE_H * (1 - y):.1f}" for x, y in zip(xs, a, strict=True))
    colour = SIDE_HEX[team]
    half = CURVE_H / 2
    return (
        f'<svg data-curve="{html.escape(set_piece)}" viewBox="0 0 {CURVE_W} {CURVE_H}" '
        'preserveAspectRatio="none" role="img" aria-label="box control over the window">'
        f'<line x1="0" x2="{CURVE_W}" y1="{half}" y2="{half}" stroke="#3a404c" '
        'stroke-dasharray="4 4" vector-effect="non-scaling-stroke"/>'
        f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2.5" '
        'vector-effect="non-scaling-stroke"/>'
        f'<line class="head" x1="0" x2="0" y1="0" y2="{CURVE_H}" stroke="#fff" '
        'stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>'
    )


def _metres(v: float) -> str:
    return "n/a" if not np.isfinite(v) else f"{v:.1f} m"


def _card(cfg: PanoramaDemoConfig, r: Any, folder: str, curve: Sequence[float] | None) -> str:
    """One set piece: the video, the curve under it, and the panel beside it."""
    key = html.escape(str(r.set_piece))
    video = (
        f'<video controls preload="none" data-for="{key}" poster="{folder}/{key}.png" '
        f'src="{folder}/{key}.mp4"></video>'
    )
    side = SIDE_NAMES[r.team]
    media = video
    stats = ""
    if r.attacking_third:
        if cfg.numbers and curve is not None and len(curve):
            media += (
                f'<div class="curve">{curve_svg(str(r.set_piece), curve, r.team)}'
                f'<div class="label"><span>kick</span><span>box control of {side} over '
                f"{cfg.window_s:g} s ({NOT_VALIDATED}); dashed: 50%</span>"
                f"<span>+{cfg.window_s:g} s</span></div></div>"
            )
        if cfg.numbers:
            stats += (
                f'<div class="big">{100 * r.box_share_kick:.0f}%</div>'
                f'<div class="sub">control of the attacked box by {side} at the kick, '
                f"{100 * r.box_share_min:.0f} to {100 * r.box_share_max:.0f}% over the "
                f"window ({NOT_VALIDATED})</div>"
            )
        marked = (
            f"{int(r.attackers_marked)} of {int(r.attackers_box)}" if r.attackers_box else "n/a"
        )
        rows = [
            ("Attackers in the box", f"{int(r.attackers_box)}"),
            ("Defenders in the box", f"{int(r.defenders_box)}"),
            ("In the six-yard box", f"{int(r.attackers_six)} v {int(r.defenders_six)}"),
            ("Defensive line from goal", _metres(r.line_height_m)),
            (f"Marked, within {cfg.marked_within_m:g} m", marked),
            ("Nearest defender, median", _metres(r.nearest_median_m)),
        ]
        stats += "<dl>" + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in rows) + "</dl>"
    else:
        stats = '<p class="muted">Ball not in the attacking third at the kick: no box numbers.</p>'
    return (
        '<article class="card">'
        f'<div class="media">{media}</div>'
        '<aside class="panel">'
        f'<div class="kind">{html.escape(KIND_NAMES[r.kind])}</div>'
        f'<h3>{r.game_time} <span class="muted">{cfg.half} half</span></h3>'
        f'<span class="pill {r.team}">taken by {side}</span>'
        f"{stats}</aside></article>"
    )


def page(
    cfg: PanoramaDemoConfig,
    table: pd.DataFrame,
    fps: float,
    live: bool = False,
    curves: Mapping[str, Sequence[float]] | None = None,
) -> str:
    """The page over every set piece: by default the one to send, top views only, no
    video frames; with ``live`` the one to show live, the panorama above the top view.
    The set pieces in the attacking third come first, each with its counts at the kick
    and, with ``curves`` (the box control per frame of the window), the curve under its
    video; the others fold under one toggle (D1 revision 2)."""
    folder = "live" if live else "topview"
    curves = curves or {}
    near = [r for r in table.itertuples(index=False) if r.attacking_third]
    deep = [r for r in table.itertuples(index=False) if not r.attacking_third]
    near_html = "".join(_card(cfg, r, folder, curves.get(r.set_piece)) for r in near)
    deep_html = "".join(_card(cfg, r, folder, None) for r in deep)
    if not near:
        near_html = '<p class="muted">No set piece of the half lies in the attacking third.</p>'
    folded = (
        f"<details><summary>Set pieces from deep ({len(deep)}): no box numbers</summary>"
        f"{deep_html}</details>"
        if deep
        else ""
    )
    banner = f'<p class="banner"><b>{html.escape(LIVE_BANNER)}</b></p>' if live else ""
    title = "Set pieces with Pitch Control" + (", live demo" if live else "")
    view = "the panorama above the top view" if live else "the top view"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Set pieces, Pitch Control: SoccerTrack v2 {html.escape(cfg.match)}</title>
<style>{PAGE_CSS}</style></head><body><main>
<p class="eyebrow">SoccerTrack v2, match {html.escape(cfg.match)}, {cfg.half} half</p>
<h1>{title}</h1>
{banner}
<p class="lead">Each video shows {view}, {cfg.window_s:g} s from the kick. The shade is the
share of the pitch the taking side would reach first.</p>
<p class="note"><b>What this shows.</b> {html.escape(FRAMING)} {html.escape(MODEL_NOTE)}
Arrows: each player's direction of travel over the next second. Squares are goalkeepers.
The white line is the ball's last second, the cross the ball at the kick. Numbers are
shown only where the ball lies in the attacking third at the kick. Counts are outfield
players in the penalty box and six-yard box; the defensive line is the second-to-last
defender's distance from the goal line; an attacker counts as marked with an outfield
defender within {cfg.marked_within_m:g} m. Box control is the taking side's mean control
over the box it attacks. It is {NOT_VALIDATED}: not checked against outcomes, and no set
piece is rated good or bad.</p>
<h2 class="section">Near the box ({len(near)})</h2>
{near_html}
{folded}
<footer>{html.escape(cfg.attribution)}</footer>
</main><script>{PAGE_JS}</script></body></html>
"""


def live_note(cfg: PanoramaDemoConfig) -> str:
    """The note beside the panorama videos."""
    return (
        "These videos show the panorama with the players. Show them live only, do not "
        "hand them out: whether the players' consent covers showing them to third "
        "parties is not stated (docs/licensing.md, SoccerTrack v2, consent scope "
        "UNVERIFIED; Project 1 plan, D1).\n"
        f"{cfg.attribution}\n"
    )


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
