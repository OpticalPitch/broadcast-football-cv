"""Step 9 on SoccerTrack v2 (docs/archive/plans/soccertrack-v2-plan.md): teams checked by a person
at each set piece.

A ``team_review:`` config names one match. ``bfcv run`` writes pre-labels for the event
frame of every set piece: T2's boxes, field teams by HSV per track over a window around
the frame (step 7's track stage), the goalkeepers per box by step 8's learned feature,
T2's referees apart, boxes with the foot off the pitch as ``other``; and the frames as
JPEGs. ``bfcv teams`` opens them in a window where a click on a box cycles its label and
every frame is timed; the result goes to the config's ``clicks`` file. ``bfcv eval``
scores the pre-labels and the checked labels against GSR.

W1 (audit 2026-12-02): a typed ``mm:ss`` kick time is only good to about a second. With
``kick_frames`` set, ``bfcv teams`` first opens the video around each typed time, the
analyst steps frame by frame to the kick and locks it (``KickSession``), and ``bfcv run``
pre-labels the locked frames; the typed time and its frame are kept next to them.

``ReviewSession`` holds the state and does the arithmetic, so it is tested without a
window; ``run_review_window`` is the thin OpenCV loop around it.

Pixels are video pixels; pitch metres have the origin at a corner, 105 by 68. Frames are
1-based video frames of the half.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from bfcv.interfaces import Image
from bfcv.line_check import LineCheck
from bfcv.pitch import PITCH_LENGTH_M, PITCH_WIDTH_M
from bfcv.pitch_control import PitchControlConfig
from bfcv.player_detector import PlayerDetectorConfig
from bfcv.runtime import RuntimeConfig
from bfcv.soccertrack_calibration import DriftCheck, MarkCheck, Refit
from bfcv.soccertrack_demo import BallCorners, CornerSource
from bfcv.soccertrack_positions import ByTrack, KeeperFeature, defending_clusters, on_pitch
from bfcv.team import HsvKMeansConfig
from bfcv.tiling import TileConfig

# Keys of a ``team_review`` config; any other key is an error (CLAUDE.md, config hygiene).
REVIEW_KEYS = frozenset(
    {
        "match", "match_dir", "halves", "events", "corners", "kinds", "calibration",
        "detector", "tiles", "device", "player_class", "referee_class", "by_track", "team",
        "goalkeepers", "pitch_margin_m", "display", "clicks", "out_dir", "labels", "kicks",
        "kick_frames", "side_from_takers_m", "runtime",
    }
)  # fmt: skip
CALIBRATION_KEYS = frozenset(
    {"intrinsics", "homography", "keypoints", "smoothing", "marks", "line_check"}
)
SCORE_KEYS = frozenset(
    {"max_match_m", "pass_rule", "results_dir", "match", "image_max_px", "image_align",
     "pitch_control"}
)  # fmt: skip
# Keys that pointed a product run at a research config until 2026-12-02 (audit C3).
MOVED_KEYS = {
    "pipeline_config": "inline its detector settings as team_review.detector and its "
    "pitch_control section as score.pitch_control",
    "team_config": "inline its team crop and kmeans as team_review.team",
}

LABELS = ("A", "B", "GK_A", "GK_B", "referee", "other")  # step 9
ROLE_LABELS = ("A", "B", "GK", "referee", "other")  # step 9b: a goalkeeper as a role only
TEAM_OF = {"A": 0, "B": 1, "GK_A": 0, "GK_B": 1}
LEFT_GOAL_X_M = 52.5  # a goalkeeper nearer x = 0 stands in the left goal
LEGEND = {
    "A": "A, B: the two teams as the pre-labels split them",
    "GK": "GK: a goalkeeper of either team (its team: the one defending that goal)",
    "GK_A": "GK_A, GK_B: the goalkeeper of team A, of team B",
    "referee": "referee: a match official",
    "other": "other: anyone not playing (substitutes, ball kids, spectators)",
}
COLOURS = {  # BGR
    "A": (255, 128, 0),
    "B": (0, 0, 255),
    "GK_A": (255, 255, 0),
    "GK_B": (255, 0, 255),
    "GK": (255, 255, 0),
    "referee": (0, 255, 255),
    "other": (160, 160, 160),
}
COORDS = ["x1_px", "y1_px", "x2_px", "y2_px"]
PRELABEL_COLUMNS = [
    "half", "set_piece", "kind", "frame", "box", *COORDS, "score", "class_id", "x_m", "y_m",
    "label",
]  # fmt: skip
KEYS_CONFIRM = (13, 32)  # Enter, space
KEY_BACK, KEY_HOME, KEY_WRITE, KEY_LEFT = ord("b"), ord("h"), ord("w"), ord("l")
KEY_ZOOM = ord("z")
KEY_REMOVE = ord("x")  # remove the added player under the pointer
# Set the label of the box under the pointer in one key press (owner, 2026-12-04); a
# click still cycles. A key for a label the check's set lacks does nothing.
LABEL_KEYS = {ord("1"): "A", ord("2"): "B", ord("3"): "GK", ord("4"): "referee",
              ord("0"): "other"}  # fmt: skip
KEY_OF_LABEL = {lab: chr(k) for k, lab in LABEL_KEYS.items()}
NO_BOX = "no box under the pointer"
OFF_PITCH = "off the pitch: not added"
WHITE = (255, 255, 255)
KEYS_QUIT = (ord("q"), 27)
BAR_PX = 78  # the status bar above the kick frame
REVIEW_BAR_PX = 102  # the team check's status bar: four lines
# A player the detector missed, added by the analyst: ids from here up, far above the
# detector's box ids (row indices of a frame).
ADDED_BOX_ID0 = 10000
ADDED_DEFAULT_WH = (25.0, 70.0)  # px: an added box's size when the frame has no player box
NOT_PLAYERS = ("referee", "other")


@dataclass(frozen=True)
class Half:
    """One half's files, relative to the match folder; ``corner_offset_ms`` shifts the
    8-class clock onto the 12-class one in this half (None: no corners). ``gsr`` is None
    for a match without the dataset's annotations (a club's match). ``ball``: the
    dataset's ball file, for corners found from the ball (``BallCorners``)."""

    name: str
    video: str
    gsr: str | None
    corner_offset_ms: float | None
    ball: str | None = None


@dataclass(frozen=True)
class MarksCalibration:
    """The calibration of a camera without the dataset's (roadmap B1, B5): the fisheye
    camera fitted on the pitch marks an analyst clicked once for the venue, started from
    another camera's calibration.

    Attributes:
        clicks: the clicked marks (``bfcv click`` CSV: ``mark, x_m, y_m, x_px, y_px``,
            one row per mark and frame), relative to the repo root.
        start_intrinsics, start_homography: a calibration of a camera of the same kind to
            start from, relative to ``VIDEO_LOCAL_DIR``.
        smoothing: the spline on the residuals.
        refit: the least-squares settings, with W4's prior toward the start camera.
        check: W4: the fit is refused when its marks, each held out, land too far off;
            None: not checked.
        drift: W4: how each set piece's frame is checked for a camera that moved since
            the marks were clicked; None: not checked.
    """

    clicks: Path
    start_intrinsics: str
    start_homography: str
    smoothing: float
    refit: Refit
    check: MarkCheck | None = None
    drift: DriftCheck | None = None

    KEYS = frozenset({"clicks", "start_intrinsics", "start_homography", "smoothing", "refit",
                      "check", "drift"})  # fmt: skip

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MarksCalibration:
        if unknown := sorted(set(d) - cls.KEYS):
            raise ValueError(f"team_review.calibration.marks: unknown keys {unknown}")
        return cls(
            clicks=Path(d["clicks"]),
            start_intrinsics=str(d["start_intrinsics"]),
            start_homography=str(d["start_homography"]),
            smoothing=float(d["smoothing"]),
            refit=Refit.from_dict(d["refit"]),
            check=None if d.get("check") is None else MarkCheck.from_dict(d["check"]),
            drift=None if d.get("drift") is None else DriftCheck.from_dict(d["drift"]),
        )


KICK_COLUMNS = ("half", "time", "kind", "attacks")


KICK_WINDOW_S = 2.0  # W1: the analyst steps this far either side of the typed time


@dataclass(frozen=True)
class TypedKick:
    """One kick as the analyst typed it.

    Attributes:
        half: the half's name.
        set_piece: its id, numbered over the half in typed time order (``03_corner``).
        kind: ``free_kick`` or ``corner``.
        attacks: the goal attacked as seen in the camera, ``left`` or ``right``.
        time: the time as typed, ``mm:ss`` (or seconds) from the half's start.
        frame: the 1-based video frame of the typed time.
    """

    half: str
    set_piece: str
    kind: str
    attacks: str
    time: str
    frame: int

    @property
    def key(self) -> str:
        return f"{self.half}/{self.set_piece}"


def typed_kicks(path: Path, half: str, fps: float, kinds: Sequence[str]) -> list[TypedKick]:
    """The analyst's kicks of one half from a CSV with ``half, time, kind, attacks``;
    ``time`` is ``mm:ss`` (or seconds) from the half's start, ``kind`` ``free_kick`` or
    ``corner``, ``attacks`` the goal attacked as seen in the camera, ``left`` or
    ``right``. Ids number the half's set pieces in time order.

    Raises:
        ValueError: on a missing column, an unknown kind or goal, or a bad time.
    """
    table = pd.read_csv(path, dtype=str)
    if missing := set(KICK_COLUMNS) - set(table.columns):
        raise ValueError(f"{path}: columns {sorted(missing)} missing")
    rows = []
    for r in table[table["half"].str.strip() == half].itertuples():
        kind, attacks, t = r.kind.strip(), r.attacks.strip(), r.time.strip()
        if kind not in kinds or attacks not in ("left", "right"):
            raise ValueError(f"{path}: kind {kind!r} or attacks {attacks!r} not allowed")
        try:
            mm, _, ss = t.rpartition(":")
            seconds = float(ss) + (60 * float(mm) if mm else 0.0)
        except ValueError as e:
            raise ValueError(f"{path}: time {t!r} is not mm:ss") from e
        if seconds < 0:
            raise ValueError(f"{path}: time {t!r} before the half")
        rows.append((int(round(seconds * fps)) + 1, kind, attacks, t))
    rows.sort()
    return [
        TypedKick(half, f"{i:02d}_{kind}", kind, attacks, t, frame)
        for i, (frame, kind, attacks, t) in enumerate(rows, start=1)
    ]


def read_kicks(
    path: Path,
    half: str,
    fps: float,
    kinds: Sequence[str],
    refined: Mapping[str, Any] | None = None,
) -> list[tuple[Any, str]]:
    """The analyst's kicks of one half (``typed_kicks``) as ``(SetPiece, attacks)``.

    Without ``refined`` the frame is the typed time's. With ``refined`` (a ``kick_frames``
    file of ``bfcv teams``, W1) it is the frame the analyst locked; ids stay those of the
    typed order.

    Raises:
        ValueError: as ``typed_kicks``; with ``refined``, on a kick not locked or locked
            for another typed time (the CSV changed since).
    """
    from bfcv.soccertrack_demo import SetPiece

    out = []
    for k in typed_kicks(path, half, fps, kinds):
        frame = k.frame
        if refined is not None:
            saved = refined.get("kicks", {}).get(k.key)
            if saved is None or not saved.get("locked"):
                raise ValueError(f"kick {k.key} ({k.time}) has no locked frame; lock it in "
                                 "`bfcv teams`")  # fmt: skip
            if int(saved["typed_frame"]) != k.frame:
                raise ValueError(f"kick {k.key}: locked for typed frame {saved['typed_frame']}, "
                                 f"the CSV now gives {k.frame}; lock it again")  # fmt: skip
            frame = int(saved["frame"])
        out.append((SetPiece(k.set_piece, k.kind, frame, "", f"kicks {path.name}"), k.attacks))
    out.sort(key=lambda t: t[0].frame)
    return out


@dataclass(frozen=True)
class Display:
    """The window: the frame cut into a left and a right part, stacked, each scaled to
    ``width_px``; the parts overlap by ``overlap_px`` and keep ``margin_px`` above and
    below the boxes. ``z`` or a right click zooms to ``zoom`` display pixels per frame
    pixel around the pointer, ``zoom_height_px`` display rows high: in a crowded box the
    overview is too small to tell the kits apart. A corner opens zoomed onto the boxes
    in the attacked end, ``corner_focus`` = (metres from the goal line, metres from the
    pitch's long axis) as in ``corner_focus`` (None: in the overview); ``z`` goes back to
    the overview."""

    width_px: int
    overlap_px: int
    margin_px: int
    zoom: float = 3.0
    zoom_height_px: int = 900
    corner_focus: tuple[float, float] | None = None


@dataclass(frozen=True)
class TeamReviewConfig:
    """A ``team_review:`` config. Paths are relative to the repo root unless noted.

    Attributes:
        name: config name.
        match: the match id.
        match_dir: the match folder, relative to ``VIDEO_LOCAL_DIR``.
        halves: the halves read.
        events: the 12-class event file, relative to the match folder.
        corners_file: the 8-class file (relative to the match folder), or None.
        ball_corners: corners from the ball instead (``corners.from_ball``), or None.
        corner_tolerance_frames: as ``soccertrack_demo.CornerSource``.
        kinds: set piece kinds read (``free_kick``, ``corner``).
        intrinsics, homography, keypoints: calibration files, relative to the match folder.
        smoothing: of the ``keypoints`` arm.
        line_check: whether the calibration puts the painted lines where each half's kick
            frames show them (``bfcv.line_check``); None: not checked.
        detector: the player detector (T2), inlined; never a research pipeline config.
        tiles: the tiled detector's settings, as ``panorama_positions``.
        device: ``mps`` or ``cpu``.
        player_class, referee_class: classes of the pipeline's detector.
        by_track: the windows and tracker rate of the HSV team stage (step 3c).
        team: the torso band and KMeans of the HSV team stage (k is always 2).
        keepers: step 8's learned feature, pinned (``KeeperFeature``; ``refit`` unused).
        pitch_margin_m: a player box whose foot lies farther off the pitch is ``other``.
        display: the window's layout.
        clicks: the checked labels (written by ``bfcv teams``).
        out_dir: pre-labels and frames.
        max_match_m: detections matched to GSR players within this distance.
        pass_rule: ``seconds_median_max``, ``purity_min``, ``pc_grid_above_gsr_max``.
        results_dir: where ``eval`` writes its results table.
        label_set: ``team`` (step 9: GK_A and GK_B) or ``role`` (step 9b: GK, its team
            from the goal it stands nearer to and a per-half setting of which team
            defends the left goal).
        match_by: ``pitch`` (step 9: players matched on the pitch within
            ``max_match_m``) or ``image`` (step 9b: labels matched to GSR's image boxes,
            foot to foot, within ``image_max_px``; Pitch Control stays on the pitch).
        image_max_px: see ``match_by``.
        image_align: ``frame_median``: the image scores against GSR's feet shifted per
            frame (``align_gsr``), the unshifted ones as ``image_raw``; None: unshifted.
        pitch_control: the Pitch Control model ``eval`` scores with (``score.pitch_control``);
            None when the config is never scored.
        kicks: the analyst's kick times (``typed_kicks``), or None (dataset events).
        kick_frames: W1: the kick frames the analyst locked in ``bfcv teams`` around the
            typed times (``KickSession``); ``bfcv run`` then needs every kick locked.
            None: the typed times' frames.
        side_from_takers_m: the side per half from the corner takers within this many
            metres of a flag (``taker_sides``), the goal-line vote over the other set
            pieces where a half has no corner; None: the goal-line vote over all.
        runtime: how fast, never what (``bfcv.runtime``): the video reader and the
            detector's tiles per forward call.
    """

    name: str
    match: str
    match_dir: Path
    halves: tuple[Half, ...]
    events: str | None
    corners_file: str | None
    corner_tolerance_frames: int
    kinds: tuple[str, ...]
    intrinsics: str | None
    homography: str | None
    keypoints: str | None
    smoothing: float
    detector: PlayerDetectorConfig
    tiles: TileConfig
    device: str
    player_class: int
    referee_class: int
    by_track: ByTrack
    team: HsvKMeansConfig
    keepers: KeeperFeature
    pitch_margin_m: float
    display: Display
    clicks: Path
    out_dir: Path
    max_match_m: float
    pass_rule: Mapping[str, float]
    results_dir: Path
    label_set: str = "team"
    match_by: str = "pitch"
    image_max_px: float = 25.0
    kicks: Path | None = None
    kick_frames: Path | None = None
    marks: MarksCalibration | None = None
    line_check: LineCheck | None = None
    side_from_takers_m: float | None = None
    image_align: str | None = None
    ball_corners: BallCorners | None = None
    pitch_control: PitchControlConfig | None = None
    runtime: RuntimeConfig = RuntimeConfig()

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> TeamReviewConfig:
        unknown = sorted(set(d) - {"team_review", "score"})
        if unknown:
            raise ValueError(f"{name}: unknown top-level keys {unknown}")
        s, score = d["team_review"], d["score"]
        for key, how in MOVED_KEYS.items():
            if key in s:
                raise ValueError(f"team_review.{key} is no longer read: {how}")
        unknown = sorted(set(s) - REVIEW_KEYS)
        if unknown:
            raise ValueError(f"team_review: unknown keys {unknown}")
        unknown = sorted(set(score) - SCORE_KEYS)
        if unknown:
            raise ValueError(f"score: unknown keys {unknown}")
        cal, disp, corners = s["calibration"], s["display"], s.get("corners")
        unknown = sorted(set(cal) - CALIBRATION_KEYS)
        if unknown:
            raise ValueError(f"team_review.calibration: unknown keys {unknown}")
        halves = tuple(
            Half(
                str(h["name"]),
                str(h["video"]),
                None if h.get("gsr") is None else str(h["gsr"]),
                None if h.get("corner_offset_ms") is None else float(h["corner_offset_ms"]),
                None if h.get("ball") is None else str(h["ball"]),
            )
            for h in s["halves"]
        )
        cfg = cls(
            name=name,
            match=str(s["match"]),
            match_dir=Path(s["match_dir"]),
            halves=halves,
            events=None if s.get("events") is None else str(s["events"]),
            corners_file=None if corners is None or "file" not in corners else str(corners["file"]),
            corner_tolerance_frames=int((corners or {}).get("tolerance_frames", 0)),
            ball_corners=None
            if corners is None or "from_ball" not in corners
            else BallCorners.from_dict(corners["from_ball"]),
            kinds=tuple(str(k) for k in s["kinds"]),
            intrinsics=None if "marks" in cal else str(cal["intrinsics"]),
            homography=None if "marks" in cal else str(cal["homography"]),
            keypoints=None if "marks" in cal else str(cal["keypoints"]),
            smoothing=0.0 if "marks" in cal else float(cal["smoothing"]),
            detector=PlayerDetectorConfig.from_dict(s["detector"]),
            tiles=TileConfig.from_dict(s["tiles"]),
            device=str(s["device"]),
            player_class=int(s["player_class"]),
            referee_class=int(s["referee_class"]),
            by_track=ByTrack.from_dict(s["by_track"]),
            team=HsvKMeansConfig.from_dict(s["team"]),
            keepers=KeeperFeature.from_dict(s["goalkeepers"] | {"refit": False}),
            pitch_margin_m=float(s["pitch_margin_m"]),
            display=Display(
                int(disp["width_px"]),
                int(disp["overlap_px"]),
                int(disp["margin_px"]),
                float(disp.get("zoom", 3.0)),
                int(disp.get("zoom_height_px", 900)),
                None
                if disp.get("corner_focus") is None
                else (
                    float(disp["corner_focus"]["end_m"]),
                    float(disp["corner_focus"]["half_width_m"]),
                ),
            ),
            clicks=Path(s["clicks"]),
            out_dir=Path(s["out_dir"]),
            max_match_m=float(score["max_match_m"]),
            pass_rule={k: float(v) for k, v in score["pass_rule"].items()},
            results_dir=Path(score["results_dir"]),
            label_set=str(s.get("labels", "team")),
            match_by=str(score.get("match", "pitch")),
            image_max_px=float(score.get("image_max_px", 25.0)),
            kicks=None if s.get("kicks") is None else Path(s["kicks"]),
            kick_frames=None if s.get("kick_frames") is None else Path(s["kick_frames"]),
            marks=MarksCalibration.from_dict(cal["marks"]) if "marks" in cal else None,
            line_check=None if "line_check" not in cal else LineCheck.from_dict(cal["line_check"]),
            image_align=None if score.get("image_align") is None else str(score["image_align"]),
            side_from_takers_m=None
            if s.get("side_from_takers_m") is None
            else float(s["side_from_takers_m"]),
            pitch_control=None
            if score.get("pitch_control") is None
            else PitchControlConfig.from_dict(score["pitch_control"]),
            runtime=RuntimeConfig.from_dict(s.get("runtime")),
        )
        if cfg.team.kmeans.n_clusters != 2:
            raise ValueError("team_review.team.kmeans.n_clusters must be 2: two teams")
        if cfg.detector.player.classes != (cfg.player_class, cfg.referee_class):
            raise ValueError("team_review.detector.classes must be [player_class, referee_class]")
        if (cfg.events is None) == (cfg.kicks is None):
            raise ValueError("team_review: either events (SoccerTrack v2) or kicks (a CSV)")
        if cfg.kicks is not None and cfg.corners_file is not None:
            raise ValueError("team_review: corners come from the kicks CSV, not a corners file")
        if cfg.kick_frames is not None and cfg.kicks is None:
            raise ValueError("team_review.kick_frames refines the kicks CSV; set kicks too")
        if cfg.kick_frames is not None and (
            not cfg.kick_frames.parts or cfg.kick_frames.parts[0] != "data"
        ):
            raise ValueError("team_review.kick_frames lies under data/clicks/, as the clicks do")
        if cfg.image_align not in (None, "frame_median"):
            raise ValueError("score.image_align: frame_median, or leave it out")
        if cfg.label_set not in ("team", "role") or cfg.match_by not in ("pitch", "image"):
            raise ValueError("team_review.labels: team or role; score.match: pitch or image")
        if not set(cfg.kinds) <= {"free_kick", "corner"} or not cfg.kinds:
            raise ValueError("team_review.kinds: free_kick and/or corner")
        if (cfg.corners_file is None) == (cfg.ball_corners is None) and corners is not None:
            raise ValueError("team_review.corners: either file or from_ball")
        if "corner" in cfg.kinds and cfg.events is not None:
            by_file = cfg.corners_file is not None and all(
                h.corner_offset_ms is not None for h in halves
            )
            by_ball = cfg.ball_corners is not None and all(h.ball is not None for h in halves)
            if not (by_file or by_ball):
                raise ValueError(
                    "team_review: corners need corners.file and every half's offset, or "
                    "corners.from_ball and every half's ball file"
                )
        if set(cfg.pass_rule) != {"seconds_median_max", "purity_min", "pc_grid_above_gsr_max"}:
            raise ValueError("score.pass_rule: seconds_median_max, purity_min, "
                             "pc_grid_above_gsr_max")  # fmt: skip
        if not cfg.clicks.parts or cfg.clicks.parts[0] != "data":
            raise ValueError("team_review.clicks lies under data/clicks/, as the marks do")
        return cfg

    def corners(self, half: Half) -> CornerSource | BallCorners | None:
        if "corner" not in self.kinds:
            return None
        if self.ball_corners is not None:
            return self.ball_corners
        if self.corners_file is None:
            return None
        assert half.corner_offset_ms is not None
        return CornerSource(self.corners_file, half.corner_offset_ms, self.corner_tolerance_frames)

    @property
    def prelabels(self) -> Path:
        return self.out_dir / "prelabels.parquet"

    @property
    def labels(self) -> tuple[str, ...]:
        return ROLE_LABELS if self.label_set == "role" else LABELS

    @property
    def sides(self) -> Path:
        """Step 9b: per half the label of the team the vote puts in the left goal."""
        return self.out_dir / "sides.json"

    def frame_image(self, half: str, frame: int) -> Path:
        return self.out_dir / "frames" / f"{half}_{frame:06d}.jpg"


# Pre-labels ------------------------------------------------------------------------


def box_keepers(
    frames: np.ndarray,
    x_m: np.ndarray,
    scores: np.ndarray,
    tau: float,
    thirds_m: tuple[float, float],
) -> np.ndarray:
    """Per frame and goal, the player box in the goal's third with the largest outlier
    score, if at least ``tau`` (step 8's pass 1, per box).

    Returns:
        (n,) goal (0 at x = 0, 1 at x = 105) of each picked box, -1 elsewhere.
    """
    goal = np.full(len(frames), -1, dtype=np.int64)
    for f in np.unique(frames):
        for g, inside in ((0, x_m < thirds_m[0]), (1, x_m >= thirds_m[1])):
            cand = np.flatnonzero((frames == f) & inside)
            if cand.size:
                best = int(cand[np.argmax(scores[cand])])
                if scores[best] >= tau:
                    goal[best] = g
    return goal


def prelabel(team: np.ndarray, keeper_goal: np.ndarray, defender: Mapping[int, int],
             class_id: np.ndarray, off_pitch: np.ndarray, player_class: int,
             referee_class: int, role_only: bool = False) -> list[str]:  # fmt: skip
    """The label of each box: a goalkeeper takes the side that defends its goal (``A``
    for cluster 0), or with ``role_only`` is ``GK``; a field player its cluster; a referee
    box ``referee``; a player box off the pitch, or one without a cluster, ``other``."""
    out = []
    for t, g, c, off in zip(team, keeper_goal, class_id, off_pitch, strict=True):
        if c == referee_class:
            out.append("referee")
        elif c != player_class or off:
            out.append("other")
        elif g >= 0 and role_only:
            out.append("GK")
        elif g >= 0 and g in defender:
            out.append("GK_A" if defender[g] == 0 else "GK_B")
        elif t in (0, 1):
            out.append("A" if t == 0 else "B")
        else:
            out.append("other")
    return out


# The session ---------------------------------------------------------------------


@dataclass(frozen=True)
class Added:
    """A player added by the analyst: the clicked foot point (video pixels), its pitch
    position (metres, from the review's calibration at click time) and the estimated box."""

    fx: float
    fy: float
    x_m: float
    y_m: float
    xyxy: tuple[float, float, float, float]

    def to_json(self) -> dict[str, float]:
        x1, y1, x2, y2 = self.xyxy
        return {"fx": self.fx, "fy": self.fy, "x_m": self.x_m, "y_m": self.y_m,
                "x1_px": x1, "y1_px": y1, "x2_px": x2, "y2_px": y2}  # fmt: skip

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Added:
        xyxy = tuple(float(d[c]) for c in COORDS)
        return cls(float(d["fx"]), float(d["fy"]), float(d["x_m"]), float(d["y_m"]),
                   xyxy)  # type: ignore[arg-type]  # fmt: skip


def added_box(players_xyxy: np.ndarray, fx: float, fy: float) -> tuple[float, float, float, float]:
    """The box of a player added with the feet at ``(fx, fy)``: centred on ``fx``, bottom
    at ``fy``, width and height the medians of the three player boxes whose bottom is
    nearest ``fy`` in height (size follows perspective); fewer than three: all of them;
    none: ``ADDED_DEFAULT_WH``."""
    xyxy = np.asarray(players_xyxy, float).reshape(-1, 4)
    if len(xyxy):
        near = xyxy[np.argsort(np.abs(xyxy[:, 3] - fy), kind="stable")[:3]]
        w = float(np.median(near[:, 2] - near[:, 0]))
        h = float(np.median(near[:, 3] - near[:, 1]))
    else:
        w, h = ADDED_DEFAULT_WH
    return (fx - w / 2, fy - h, fx + w / 2, fy)


@dataclass
class FrameState:
    labels: dict[int, str]
    seconds: float = 0.0
    changes: list[dict[str, Any]] = field(default_factory=list)
    confirmed: bool = False
    added: dict[int, Added] = field(default_factory=dict)
    recheck_seconds: float = 0.0  # time spent on the frame after a re-check reopened it
    reopened: bool = False
    # Reopened by a re-check at some point: its time and changes stay the re-check's, also
    # when the analyst steps back to it after confirming it again.
    rechecked: bool = False

    @property
    def in_recheck(self) -> bool:
        return self.reopened or self.rechecked


@dataclass
class ReviewSession:
    """One check of a match's set-piece frames, independent of any window.

    Attributes:
        frames: ``(half, frame)`` in order.
        boxes: ``(half, frame)`` -> (n, 4) boxes and (n,) box ids.
        states: ``(half, frame)`` -> its labels, time and changes.
        home: half -> ``A`` or ``B``, the home team's label.
        pos: index of the frame on screen.
        labels: the label set a click cycles through.
        left: step 9b: half -> ``A`` or ``B``, the team defending the left goal; empty in
            step 9.
        kinds: ``(half, frame)`` -> the set-piece kind of the frame (``corner``, ...).
        last_added: the label a newly added player gets: that of the last player added in
            this session (after any cycling), at first ``labels[0]``.
    """

    frames: list[tuple[str, int]]
    boxes: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]
    states: dict[tuple[str, int], FrameState]
    home: dict[str, str]
    pos: int = 0
    shown_at: float | None = None
    labels: tuple[str, ...] = LABELS
    left: dict[str, str] = field(default_factory=dict)
    last_added: str | None = None
    kinds: dict[tuple[str, int], str] = field(default_factory=dict)

    @classmethod
    def start(
        cls,
        prelabels: pd.DataFrame,
        saved: Mapping[str, Any] | None,
        labels: tuple[str, ...] = LABELS,
        left: Mapping[str, str] | None = None,
    ) -> ReviewSession:
        """From the pre-labels, or from an earlier session's file, resumed at the first
        frame not confirmed. ``left`` pre-sets step 9b's side per half."""
        frames, boxes, states, kinds = [], {}, {}, {}
        for (half, frame), g in prelabels.groupby(["half", "frame"], sort=False):
            key = (str(half), int(frame))
            frames.append(key)
            kinds[key] = str(g["kind"].iloc[0]) if "kind" in g else ""
            boxes[key] = (g[COORDS].to_numpy(float), g["box"].to_numpy(np.int64))
            states[key] = FrameState(dict(zip(g["box"].astype(int), g["label"], strict=True)))
        home = {str(h): "A" for h in prelabels["half"].unique()}
        sides = dict(left or {})
        if saved:
            home |= dict(saved.get("home", {}))
            sides |= dict(saved.get("left", {}))
            for k, v in saved.get("frames", {}).items():
                half, frame = k.split("/")
                key = (half, int(frame))
                if key in states:
                    states[key] = FrameState(
                        {int(b): str(lab) for b, lab in v["labels"].items()},
                        float(v["seconds"]),
                        list(v["changes"]),
                        bool(v["confirmed"]),
                        {int(b): Added.from_json(a) for b, a in v.get("added", {}).items()},
                        float(v.get("recheck_seconds", 0.0)),
                        bool(v.get("reopened", False)),
                        bool(v.get("rechecked", _was_rechecked(v))),
                    )
        session = cls(frames, boxes, states, home, labels=labels, left=sides, kinds=kinds)
        open_ = [i for i, k in enumerate(frames) if not states[k].confirmed]
        session.pos = open_[0] if open_ else len(frames) - 1
        return session

    @property
    def key(self) -> tuple[str, int]:
        return self.frames[self.pos]

    def frame_boxes(self, key: tuple[str, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The frame's detector boxes, then its added players' boxes, with their ids."""
        key = self.key if key is None else key
        xyxy, ids = self.boxes[key]
        added = self.states[key].added
        if not added:
            return xyxy, ids
        extra = np.array([a.xyxy for a in added.values()], float)
        return (np.vstack([xyxy.reshape(-1, 4), extra]),
                np.concatenate([ids, np.fromiter(added, np.int64)]))  # fmt: skip

    def box_at(self, x: float, y: float, slack_px: float = 4.0) -> int | None:
        """The id of the box under a frame point (the smallest containing it, else the
        nearest within ``slack_px`` of its edge), or None. Added players count as boxes."""
        xyxy, ids = self.frame_boxes()
        if not len(ids):
            return None
        dx = np.maximum(np.maximum(xyxy[:, 0] - x, x - xyxy[:, 2]), 0)
        dy = np.maximum(np.maximum(xyxy[:, 1] - y, y - xyxy[:, 3]), 0)
        gap = np.hypot(dx, dy)
        area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        near = np.flatnonzero(gap <= slack_px)
        if not near.size:
            return None
        best = near[np.lexsort((area[near], gap[near]))[0]]
        return int(ids[best])

    def cycle(self, box: int, now: float | None = None) -> str:
        """The box's next label, logged as a change made by a click (``now``: the clock,
        for the change's frame time)."""
        st = self.states[self.key]
        old = st.labels[box]
        new = self.labels[(self.labels.index(old) + 1) % len(self.labels)]
        st.labels[box] = new
        self._log(st, box, old, new, "click", now)
        if box in st.added:
            self.last_added = new
        return new

    def assign(self, box: int, label: str, now: float | None = None) -> bool:
        """Set the box's label directly, logged as a change made by a key; True if the
        label changed. Setting the label it already has changes nothing and is logged as
        a no-op (``noop``), so it counts as an action but never as a change.

        Raises:
            ValueError: if ``label`` is not in the check's label set.
        """
        if label not in self.labels:
            raise ValueError(f"no label {label} in this check")
        st = self.states[self.key]
        old = st.labels[box]
        if old == label:
            self._log(st, box, old, label, "key", now, noop=True)
            return False
        st.labels[box] = label
        self._log(st, box, old, label, "key", now)
        if box in st.added:
            self.last_added = label
        return True

    def add(self, fx: float, fy: float, x_m: float, y_m: float, now: float | None = None) -> int:
        """Add a player the detector missed, feet at ``(fx, fy)`` (video pixels) and
        ``(x_m, y_m)`` on the pitch, to the frame on screen; its label is ``last_added``.
        Returns its box id."""
        st = self.states[self.key]
        xyxy, ids = self.boxes[self.key]
        players = [i for i, b in enumerate(ids) if st.labels[int(b)] not in NOT_PLAYERS]
        box = max([ADDED_BOX_ID0 - 1, *st.added]) + 1
        label = self.last_added or self.labels[0]
        st.added[box] = Added(fx, fy, x_m, y_m, added_box(xyxy[players], fx, fy))
        st.labels[box] = label
        self._log(st, box, None, label, "add", now)
        self.last_added = label
        return box

    def remove(self, box: int, now: float | None = None) -> bool:
        """Remove an added player and its label from the frame on screen; False (nothing
        done) for a detector box."""
        st = self.states[self.key]
        if box not in st.added:
            return False
        del st.added[box]
        self._log(st, box, st.labels.pop(box), None, "remove", now)
        return True

    def _log(
        self,
        st: FrameState,
        box: int,
        old: str | None,
        new: str | None,
        via: str,
        now: float | None,
        noop: bool = False,
    ) -> None:
        """A change of the frame on screen: how it was made (``via``: ``click``, ``key``,
        ``add`` or ``remove``) and, with a clock, ``t``: the seconds spent on the frame
        so far in this phase (the check, or a re-check), as ``tick`` would count them. On
        a frame a re-check reopened it is marked as such, also after the frame was
        confirmed again; a key that set the label the box had is marked ``noop``."""
        change: dict[str, Any] = {"box": box, "from": old, "to": new, "via": via}
        if now is not None:
            spent = st.recheck_seconds if st.in_recheck else st.seconds
            since = now - self.shown_at if self.shown_at is not None else 0.0
            change["t"] = round(spent + since, 3)
        if noop:
            change["noop"] = True
        if st.in_recheck:
            change["recheck"] = True
        st.changes.append(change)

    def reopen(self, kind: str) -> int:
        """A re-check: reopen every confirmed frame of the set-piece ``kind`` (``all``:
        every kind) with its labels and additions as they are, and go to the first.
        Returns how many. Refused while an earlier re-check is open (a quit half-way must
        not reopen frames already re-checked) and for a kind not in the pre-labels."""
        if any(st.reopened for st in self.states.values()):
            raise ValueError("finish the open re-check first: bfcv teams <config>")
        present = sorted(set(self.kinds.values()))
        if kind != "all" and kind not in present:
            raise ValueError(f"no set piece of kind {kind!r}; kinds here: {', '.join(present)}")
        hit = [i for i, k in enumerate(self.frames)
               if self.states[k].confirmed and kind in ("all", self.kinds.get(k))]  # fmt: skip
        for i in hit:
            st = self.states[self.frames[i]]
            st.confirmed, st.reopened, st.rechecked = False, True, True
        if hit:
            self.pos = hit[0]
        return len(hit)

    def tick(self, now: float) -> None:
        """Add the time since the frame was shown to its seconds (on a frame a re-check
        reopened, to its ``recheck_seconds``)."""
        if self.shown_at is not None:
            st = self.states[self.key]
            if st.in_recheck:
                st.recheck_seconds += now - self.shown_at
            else:
                st.seconds += now - self.shown_at
        self.shown_at = now

    def confirm(self, now: float) -> bool:
        """Confirm the frame on screen and move on to the next frame not yet confirmed
        (in a re-check only the reopened ones), else the next frame; True once every
        frame is confirmed."""
        self.tick(now)
        st = self.states[self.key]
        st.confirmed, st.reopened = True, False
        n = len(self.frames)
        after = [(self.pos + i) % n for i in range(1, n)]
        open_ = [i for i in after if not self.states[self.frames[i]].confirmed]
        self.pos = open_[0] if open_ else min(self.pos + 1, n - 1)
        return not open_

    def back(self, now: float) -> None:
        self.tick(now)
        self.pos = max(self.pos - 1, 0)

    def toggle_left(self) -> str:
        """Step 9b: switch which team defends the left goal in the half on screen."""
        half = self.key[0]
        self.left[half] = "B" if self.left.get(half, "A") == "A" else "A"
        return self.left[half]

    def toggle_home(self) -> str:
        half = self.key[0]
        self.home[half] = "B" if self.home[half] == "A" else "A"
        return self.home[half]

    def to_json(self) -> dict[str, Any]:
        return {
            "home": self.home,
            "left": self.left,
            "frames": {
                f"{h}/{f}": {
                    "labels": {str(b): lab for b, lab in st.labels.items()},
                    "seconds": st.seconds,
                    "changes": st.changes,
                    "confirmed": st.confirmed,
                    "added": {str(b): a.to_json() for b, a in st.added.items()},
                    "recheck_seconds": st.recheck_seconds,
                    "reopened": st.reopened,
                    "rechecked": st.rechecked,
                }
                for (h, f), st in self.states.items()
            },
        }


def _was_rechecked(frame: Mapping[str, Any]) -> bool:
    """A frame of a file written before ``rechecked`` existed was re-checked if it has
    re-check time or re-check changes."""
    return float(frame.get("recheck_seconds", 0.0)) > 0 or any(
        c.get("recheck") for c in frame.get("changes", [])
    )


def load_session_file(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def save_session_file(path: Path, session: ReviewSession | KickSession) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(session.to_json(), indent=1))
    tmp.replace(path)


# Kick frames (W1) ----------------------------------------------------------------

KEY_FRAME_BACK, KEY_FRAME_ON = ord(","), ord(".")  # one frame
KEY_JUMP_BACK, KEY_JUMP_ON = ord("["), ord("]")  # KICK_JUMP_FRAMES
KEY_TYPED = ord("t")
KICK_JUMP_FRAMES = 10


@dataclass
class KickSession:
    """W1: the analyst steps from each typed kick time to the frame of the kick itself,
    independent of any window. A typed ``mm:ss`` is a second wide and analysts truncate,
    so the frame of the typed time can lie a second before the kick.

    Attributes:
        kicks: the typed kicks, in order.
        fps: frames per second of the videos.
        frames: kick key -> the frame on screen for it (the typed frame at first).
        locked: keys of the kicks whose frame the analyst locked.
        lo, hi: kick key -> the first and last frame it may step to, ``window_s`` either
            side of the typed frame and inside the video.
        pos: index of the kick on screen.
        window_s: how far from the typed time the analyst may step.
    """

    kicks: list[TypedKick]
    fps: float
    frames: dict[str, int]
    locked: set[str]
    lo: dict[str, int]
    hi: dict[str, int]
    pos: int = 0
    window_s: float = KICK_WINDOW_S

    @classmethod
    def start(
        cls,
        kicks: Sequence[TypedKick],
        fps: float,
        last: Mapping[str, int],
        saved: Mapping[str, Any] | None = None,
        window_s: float = KICK_WINDOW_S,
    ) -> KickSession:
        """From the typed kicks, or resumed from an earlier session's file at the first
        kick not locked. ``last``: per half its last frame. A saved kick whose typed frame
        is not the CSV's any more starts over.

        Raises:
            ValueError: if there is no kick, or a typed time lies beyond its video.
        """
        if not kicks:
            raise ValueError("no kick to lock")
        span = int(round(window_s * fps))
        old = dict((saved or {}).get("kicks", {}))
        frames, locked, lo, hi = {}, set(), {}, {}
        for k in kicks:
            if k.frame > last[k.half]:
                raise ValueError(f"kick {k.key} at {k.time}: frame {k.frame} is beyond the "
                                 f"video ({last[k.half]} frames)")  # fmt: skip
            lo[k.key], hi[k.key] = max(1, k.frame - span), min(last[k.half], k.frame + span)
            frames[k.key] = k.frame
            s = old.get(k.key)
            if s is not None and int(s["typed_frame"]) == k.frame:
                frames[k.key] = int(np.clip(int(s["frame"]), lo[k.key], hi[k.key]))
                if s.get("locked"):
                    locked.add(k.key)
        session = cls(list(kicks), fps, frames, locked, lo, hi, window_s=window_s)
        open_ = [i for i, k in enumerate(session.kicks) if k.key not in locked]
        session.pos = open_[0] if open_ else 0
        return session

    @property
    def kick(self) -> TypedKick:
        return self.kicks[self.pos]

    @property
    def frame(self) -> int:
        return self.frames[self.kick.key]

    @property
    def window(self) -> range:
        """The frames the kick on screen may step through."""
        key = self.kick.key
        return range(self.lo[key], self.hi[key] + 1)

    @property
    def offset_s(self) -> float:
        """Seconds from the typed frame to the frame on screen."""
        return (self.frame - self.kick.frame) / self.fps

    @property
    def done(self) -> bool:
        return all(k.key in self.locked for k in self.kicks)

    def step(self, n: int) -> int:
        """Move ``n`` frames (inside the window); a locked kick is unlocked."""
        key = self.kick.key
        self.frames[key] = int(np.clip(self.frames[key] + n, self.lo[key], self.hi[key]))
        self.locked.discard(key)
        return self.frames[key]

    def to_typed(self) -> int:
        """Back to the typed frame; a locked kick is unlocked."""
        return self.step(self.kick.frame - self.frame)

    def lock(self) -> bool:
        """Lock the frame on screen as the kick's and move on to the next kick not yet
        locked; True once every kick is locked."""
        self.locked.add(self.kick.key)
        n = len(self.kicks)
        after = [(self.pos + i) % n for i in range(1, n)]
        open_ = [i for i in after if self.kicks[i].key not in self.locked]
        self.pos = open_[0] if open_ else min(self.pos + 1, n - 1)
        return not open_

    def back(self) -> None:
        self.pos = max(self.pos - 1, 0)

    def to_json(self) -> dict[str, Any]:
        """Per kick the typed time and its frame next to the locked frame."""
        return {
            "fps": self.fps,
            "window_s": self.window_s,
            "kicks": {
                k.key: {
                    "half": k.half,
                    "set_piece": k.set_piece,
                    "kind": k.kind,
                    "time": k.time,
                    "typed_frame": k.frame,
                    "frame": self.frames[k.key],
                    "offset_s": round((self.frames[k.key] - k.frame) / self.fps, 3),
                    "locked": k.key in self.locked,
                }
                for k in self.kicks
            },
        }


class KickFrames:
    """The frames of one kick's window at a time, kept JPEG-encoded in memory.

    Frames are decoded in order from the start of the video, not by seeking: a seek in
    an MP4 can land a few frames off, and the point is the exact frame. Moving on to a
    later kick decodes on from where the last window ended; going back to an earlier
    kick opens the video again.
    """

    def __init__(self, videos: Mapping[str, Path], quality: int = 95) -> None:
        self._videos = dict(videos)
        self._quality = quality
        self._capture: Any = None
        self._half: str | None = None
        self._next = 1  # the 1-based frame the capture reads next
        self._window: tuple[str, range] | None = None
        self._jpeg: dict[int, bytes] = {}

    def image(self, half: str, window: range, frame: int) -> Image:
        """Frame ``frame`` of ``half``, decoding ``window`` first if it is not held."""
        if self._window != (half, window):
            self._load(half, window)
        return cv2.imdecode(np.frombuffer(self._jpeg[frame], np.uint8), cv2.IMREAD_COLOR)

    def _load(self, half: str, window: range) -> None:
        if self._capture is None or half != self._half or window.start < self._next:
            self.close()
            self._capture = cv2.VideoCapture(str(self._videos[half]))
            if not self._capture.isOpened():
                raise ValueError(f"cannot open {self._videos[half]}")
            self._half, self._next = half, 1
        while self._next < window.start:
            if not self._capture.grab():
                raise ValueError(f"{self._videos[half]} ends before frame {window.start}")
            self._next += 1
        jpeg = {}
        for f in window:
            ok, image = self._capture.read()
            if not ok:
                raise ValueError(f"{self._videos[half]} ends before frame {f}")
            self._next += 1
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self._quality])
            jpeg[f] = buf.tobytes()
        self._jpeg, self._window = jpeg, (half, window)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
        self._capture, self._half, self._next, self._window = None, None, 1, None


def draw_kick(image: Image, session: KickSession, parts: Sequence[Part], title: str) -> Image:
    """The frame's parts under a status bar: the kick, its typed time and frame, the
    frame on screen and how far it lies from the typed one."""
    shown = []
    for p in parts:
        h = round((p.y1 - p.y0) * p.scale)
        inter = cv2.INTER_AREA if p.scale < 1 else cv2.INTER_CUBIC
        size = (round((p.x1 - p.x0) * p.scale), h)
        shown.append(cv2.resize(image[p.y0 : p.y1, p.x0 : p.x1], size, interpolation=inter))
    body = np.vstack(shown)
    k = session.kick
    state = "LOCKED" if k.key in session.locked else "not locked"
    first, last = session.window.start, session.window.stop - 1
    lines = [
        f"{title}  kick {session.pos + 1}/{len(session.kicks)} ({len(session.locked)} locked)  "
        f"half {k.half}  {k.set_piece}  attacks {k.attacks}",
        f"typed {k.time} = frame {k.frame}   on screen: frame {session.frame} "
        f"({session.frame - k.frame:+d} frames, {session.offset_s:+.2f} s)   {state}   "
        f"window {first} to {last}",
        ", .: one frame   [ ]: ten frames   t: typed frame   z or right click: zoom   "
        "Enter/space: lock and next   b: back   w: write and quit   q: quit (saved)",
    ]
    bar = np.zeros((BAR_PX, body.shape[1], 3), np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(bar, line, (8, 20 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 if i < 2 else 0.42, WHITE, 1)  # fmt: skip
    return np.vstack([bar, body])


def run_kick_window(
    session: KickSession,
    load: Callable[[str, range, int], Image],
    display: Display,
    save: Callable[[KickSession], None],
    title: str,
) -> bool:
    """Show the kicks until every one is locked or the analyst writes (True) or quits
    (False). The session is saved after every lock. ``load(half, window, frame)`` gives
    the frame. A zoom stays while stepping, so the ball can be watched leave the foot."""
    window = f"bfcv teams {title}: kick frames"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    state: dict[str, Any] = {"parts": [], "pointer": None, "at": None, "kick": None}

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        pt = to_frame(state["parts"], x, y - BAR_PX)
        if event == cv2.EVENT_MOUSEMOVE:
            state["pointer"] = pt
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["at"] = None if state["at"] is not None else pt

    cv2.setMouseCallback(window, on_mouse)
    try:
        while True:
            if state["kick"] != session.pos:
                state["kick"], state["at"] = session.pos, None
            k = session.kick
            image = load(k.half, session.window, session.frame)
            width, height = image.shape[1], image.shape[0]
            if state["at"] is None:
                state["parts"] = [Part(0, width, 0, height, display.width_px / width, 0)]
            else:
                state["parts"] = zoom_layout(width, height, state["at"], display)
            cv2.imshow(window, draw_kick(image, session, state["parts"], title))
            key = cv2.waitKey(30) & 0xFF
            if key == KEY_ZOOM:
                state["at"] = None if state["at"] is not None else state["pointer"]
            elif key in (KEY_FRAME_BACK, KEY_FRAME_ON):
                session.step(-1 if key == KEY_FRAME_BACK else 1)
            elif key in (KEY_JUMP_BACK, KEY_JUMP_ON):
                session.step(-KICK_JUMP_FRAMES if key == KEY_JUMP_BACK else KICK_JUMP_FRAMES)
            elif key == KEY_TYPED:
                session.to_typed()
            elif key in KEYS_CONFIRM:
                finished = session.lock()
                save(session)
                if finished:
                    return True
            elif key == KEY_BACK:
                session.back()
            elif key == KEY_WRITE:
                save(session)
                return True
            elif key in KEYS_QUIT:
                save(session)
                return False
    finally:
        cv2.destroyWindow(window)


# The window ----------------------------------------------------------------------


@dataclass(frozen=True)
class Part:
    """One stacked part of the frame: frame pixels ``[x0, x1) x [y0, y1)`` shown at
    ``scale`` from display row ``top``."""

    x0: int
    x1: int
    y0: int
    y1: int
    scale: float
    top: int


def layout(width: int, height: int, xyxy: np.ndarray, display: Display) -> list[Part]:
    """The left and right part of a frame, cut to the boxes' rows plus the margin."""
    if len(xyxy):
        y0 = max(0, int(xyxy[:, 1].min()) - display.margin_px)
        y1 = min(height, int(np.ceil(xyxy[:, 3].max())) + display.margin_px)
    else:
        y0, y1 = 0, height
    mid = width // 2
    spans = [(0, min(width, mid + display.overlap_px)), (max(0, mid - display.overlap_px), width)]
    parts, top = [], 0
    for x0, x1 in spans:
        scale = display.width_px / (x1 - x0)
        parts.append(Part(x0, x1, y0, y1, scale, top))
        top += round((y1 - y0) * scale) + 4
    return parts


def zoom_layout(
    width: int,
    height: int,
    centre: tuple[float, float],
    display: Display,
    scale: float | None = None,
) -> list[Part]:
    """One part of the frame around ``centre`` (frame pixels) at ``scale`` display pixels
    per frame pixel (default ``display.zoom``), kept inside the frame."""
    z = display.zoom if scale is None else scale
    w = min(width, round(display.width_px / z))
    h = min(height, round(display.zoom_height_px / z))
    x0 = int(np.clip(round(centre[0] - w / 2), 0, width - w))
    y0 = int(np.clip(round(centre[1] - h / 2), 0, height - h))
    return [Part(x0, x0 + w, y0, y0 + h, display.width_px / w, 0)]


def focus_layout(
    width: int, height: int, rect: tuple[float, float, float, float], display: Display
) -> list[Part]:
    """``zoom_layout`` around a frame rectangle ``x0, y0, x1, y1`` plus
    ``display.margin_px``: as large as fits the window, at most ``display.zoom``."""
    w = rect[2] - rect[0] + 2 * display.margin_px
    h = rect[3] - rect[1] + 2 * display.margin_px
    scale = min(display.zoom, display.width_px / w, display.zoom_height_px / h)
    centre = ((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)
    return zoom_layout(width, height, centre, display, scale)


def taker_sides(rows: pd.DataFrame, max_m: float) -> dict[str, Any]:
    """Which cluster defends which goal in a half, from its corners' takers.

    At each corner the outfield box nearest a corner flag, within ``max_m``, is the
    taker; its cluster attacks that end, so the other cluster defends that goal. The
    goal-line vote (``soccertrack_positions.defending_clusters``) fails at corners: the
    box nearest the attacked goal line is the taker at the flag, an attacker (118578,
    2026-12-01: both halves inverted).

    Args:
        rows: ``frame``, ``kind``, ``x_m``, ``y_m`` and ``team`` (0, 1; else unknown) of
            the outfield boxes of a half; only ``corner`` frames vote.

    Returns:
        ``defender`` ({goal: cluster}, goal 0 the left one; empty without votes or on a
        tie), ``corners`` (corners with a taker of known cluster) and ``share`` (the
        majority's share of them).
    """
    flags = np.array([[0.0, 0.0], [0.0, PITCH_WIDTH_M], [PITCH_LENGTH_M, 0.0],
                      [PITCH_LENGTH_M, PITCH_WIDTH_M]])  # fmt: skip
    votes = np.zeros(2)  # votes for cluster 0, 1 defending the left goal
    for _, g in rows[rows["kind"] == "corner"].groupby("frame", sort=False):
        xy = g[["x_m", "y_m"]].to_numpy(float)
        d = np.linalg.norm(xy[:, None] - flags[None], axis=2)
        box, flag = np.unravel_index(int(np.argmin(d)), d.shape)
        team = int(g["team"].iloc[box])
        if d[box, flag] > max_m or team not in (0, 1):
            continue
        attacks_left = flags[flag, 0] == 0.0
        votes[1 - team if attacks_left else team] += 1
    n = int(votes.sum())
    if n == 0 or votes[0] == votes[1]:
        return {"defender": {}, "corners": n, "share": 0.5 if n else 0.0}
    left = int(np.argmax(votes))
    return {"defender": {0: left, 1: 1 - left}, "corners": n, "share": float(votes.max() / n)}


def half_defender(
    outfield: pd.DataFrame, takers_m: float | None
) -> tuple[dict[int, int], dict[str, Any]]:
    """Which cluster defends which goal in a half ({goal: cluster}, goal 0 the left one),
    and how that was decided. With ``takers_m``, the corner takers decide
    (``taker_sides``); without a majority there, the goal-line vote
    (``soccertrack_positions.defending_clusters``) over the frames that are not corners,
    else over all. ``outfield`` as ``taker_sides`` takes it."""
    if takers_m is not None:
        takers = taker_sides(outfield, takers_m)
        if takers["defender"]:
            return takers["defender"], {"by": "corner takers", **takers}
        not_corner = outfield[outfield["kind"] != "corner"]
        if len(not_corner):
            outfield = not_corner  # at a corner the goal-line vote reads the taker
    vote = defending_clusters(outfield)
    return vote["defender"], {"by": "goal-line vote", "frames": int(outfield["frame"].nunique())}


def corner_focus(
    prelabels: pd.DataFrame, end_m: float, half_width_m: float
) -> dict[tuple[str, int], tuple[float, float, float, float]]:
    """Per corner frame, the frame rectangle ``x0, y0, x1, y1`` (pixels) around the boxes
    whose foot lies within ``end_m`` of a goal line and ``half_width_m`` of the pitch's
    long axis, at the end with more of them: the crowd in and around the attacked box,
    where the overview is too small to tell the kits apart (132877, 2026-12-01). The
    corner taker at the flag is left out, so the crowd fills the window."""
    out = {}
    corners = prelabels[prelabels["kind"] == "corner"]
    for (half, frame), g in corners.groupby(["half", "frame"], sort=False):
        x = g["x_m"].to_numpy(float)
        central = np.abs(g["y_m"].to_numpy(float) - PITCH_WIDTH_M / 2) <= half_width_m
        left = central & (x < end_m)
        right = central & (x > PITCH_LENGTH_M - end_m)
        near = g[left] if left.sum() >= right.sum() else g[right]
        if len(near):
            out[(str(half), int(frame))] = (
                float(near["x1_px"].min()),
                float(near["y1_px"].min()),
                float(near["x2_px"].max()),
                float(near["y2_px"].max()),
            )
    return out


def to_frame(parts: Sequence[Part], x: int, y: int) -> tuple[float, float] | None:
    """A display point back in frame pixels, or None between the parts."""
    for p in parts:
        h = round((p.y1 - p.y0) * p.scale)
        if p.top <= y < p.top + h:
            return p.x0 + (x + 0.5) / p.scale - 0.5, p.y0 + (y - p.top + 0.5) / p.scale - 0.5
    return None


def click(
    session: ReviewSession,
    pt: tuple[float, float],
    shift: bool,
    to_pitch: Callable[[np.ndarray], np.ndarray],
    margin_m: float,
    now: float | None = None,
) -> str | None:
    """A left click at frame point ``pt``: on a box (detector or added) it cycles the
    box's label, with Shift or without; with Shift in empty space it adds a player whose
    feet are at ``pt``, if they map on the pitch (``to_pitch``, grown by ``margin_m``),
    else returns a message for the status bar; without Shift in empty space it does
    nothing (a stray click adds no phantom player). ``now``: the clock, for the change's
    frame time."""
    box = session.box_at(*pt)
    if box is not None:
        session.cycle(box, now)
        return None
    if not shift:
        return None
    x_m, y_m = (float(v) for v in np.asarray(to_pitch(np.array([pt], float)), float)[0])
    if not on_pitch(np.array([x_m]), np.array([y_m]), margin_m)[0]:
        return OFF_PITCH
    session.add(float(pt[0]), float(pt[1]), x_m, y_m, now)
    return None


def label_key(session: ReviewSession, box: int | None, key: int, now: float) -> str | None:
    """A label key (``LABEL_KEYS``) pressed with the pointer on ``box`` (detector or
    added, None: none): set that label. Returns a message for the status bar when nothing
    changed: no box, a label the check's set lacks (nothing logged), or the label the box
    already has (logged as a no-op)."""
    label = LABEL_KEYS[key]
    if box is None:
        return NO_BOX
    if label not in session.labels:
        return f"no label {label} in this check"
    return None if session.assign(box, label, now) else f"already {label}"


def draw(
    image: Image,
    session: ReviewSession,
    parts: Sequence[Part],
    title: str,
    hover: int | None = None,
    message: str | None = None,
) -> Image:
    """The stacked parts with every box (added players included) drawn in its label's
    colour and a status bar; the box a click would change (``hover``) gets a white frame
    around its colour. ``message`` (e.g. a refused addition) ends the first line."""
    xyxy, ids = session.frame_boxes()
    st = session.states[session.key]
    shown = []
    for p in parts:
        h = round((p.y1 - p.y0) * p.scale)
        inter = cv2.INTER_AREA if p.scale < 1 else cv2.INTER_CUBIC
        part = cv2.resize(image[p.y0 : p.y1, p.x0 : p.x1],
                          (round((p.x1 - p.x0) * p.scale), h), interpolation=inter)  # fmt: skip
        for b, box in zip(ids, xyxy, strict=True):
            lab = st.labels[int(b)]
            a = (round((box[0] - p.x0) * p.scale), round((box[1] - p.y0) * p.scale))
            c = (round((box[2] - p.x0) * p.scale), round((box[3] - p.y0) * p.scale))
            if int(b) == hover:
                cv2.rectangle(part, (a[0] - 3, a[1] - 3), (c[0] + 3, c[1] + 3), WHITE, 2)
            cv2.rectangle(part, a, c, COLOURS[lab], 3 if lab.startswith("GK") else 2)
        shown.append(part)
        shown.append(np.zeros((4, part.shape[1], 3), np.uint8))
    body = np.vstack(shown[:-1])
    done = sum(s.confirmed for s in session.states.values())
    n = {lab: sum(v == lab for v in st.labels.values()) for lab in ("A", "B")}
    flag = {lab: " (over 10: double box?)" if k > 10 else "" for lab, k in n.items()}
    counts = "  ".join(f"{lab} {k}{flag[lab]}" for lab, k in n.items())
    half = session.key[0]
    changed = sum(not c.get("noop") for c in st.changes)
    side = (
        f"{session.left.get(half, 'A')} defends the LEFT goal (l: switch)"
        if session.left
        else f"home = {session.home[half]} (h: switch)"
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    bar = np.zeros((REVIEW_BAR_PX, body.shape[1], 3), np.uint8)
    first = (
        f"{title}  frame {session.pos + 1}/{len(session.frames)} ({done} confirmed)  "
        f"half {half}: {side}  changes here: {changed}  boxes: {counts}  "
        f"added here: {len(st.added)}" + (f"  [{message}]" if message else "")
    )
    cv2.putText(bar, first, (8, 20), font, 0.5, WHITE, 1)
    # line 2: each label's colour with its key, then how to label
    x = 8
    for lab in session.labels:
        cv2.rectangle(bar, (x, 32), (x + 14, 46), COLOURS[lab], -1)
        name = f"{KEY_OF_LABEL[lab]}: {lab}" if lab in KEY_OF_LABEL else lab
        cv2.putText(bar, name, (x + 18, 44), font, 0.5, WHITE, 1)
        x += 18 + cv2.getTextSize(name, font, 0.5, 1)[0][0] + 16
    labelling = (
        "(key with the pointer on a box)   click a box: next label   "
        "Shift+click: add a missed player at the feet   x: remove an added player"
    )
    cv2.putText(bar, labelling, (x, 44), font, 0.5, WHITE, 1)
    rest = [
        "z or right click: zoom at the pointer (again: overview)   Enter/space: confirm and "
        "next   b: back   w: write and quit   q: quit (saved)",
        "   ".join(LEGEND[lab] for lab in session.labels if lab in LEGEND),
    ]
    for i, line in enumerate(rest):
        cv2.putText(bar, line, (8, 68 + 24 * i), font, 0.5 if i == 0 else 0.42, WHITE, 1)
    return np.vstack([bar, body])


def run_review_window(
    session: ReviewSession,
    load: Callable[[str, int], Image],
    display: Display,
    save: Callable[[ReviewSession], None],
    title: str,
    focus: Mapping[tuple[str, int], tuple[float, float, float, float]] | None = None,
    to_pitch: Callable[[np.ndarray], np.ndarray] | None = None,
    margin_m: float = 0.0,
) -> bool:
    """Show the session until every frame is confirmed or the owner writes (True) or
    quits (False). The session is saved after every confirmed frame. A frame in
    ``focus`` (``corner_focus``) opens zoomed onto its rectangle, any other in the
    overview. With ``to_pitch`` (the review's calibration) a Shift+click in empty space
    adds a missed player (``click``) and ``x`` removes the added player under the
    pointer. A label key (``LABEL_KEYS``) sets the label of the box under the pointer
    (``label_key``). Every change carries its frame time."""
    window = f"bfcv teams {title}"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    focus = focus or {}
    # view: None (overview), ("at", frame point) or ("focus", frame rectangle)
    state: dict[str, Any] = {
        "parts": [], "pointer": None, "view": None, "shown": None, "message": None,
    }  # fmt: skip

    def hovered() -> int | None:
        return None if state["pointer"] is None else session.box_at(*state["pointer"])

    def zoom_at(pt: tuple[float, float] | None) -> None:
        state["view"] = None if state["view"] is not None or pt is None else ("at", pt)

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        pt = to_frame(state["parts"], x, y - REVIEW_BAR_PX)
        if event == cv2.EVENT_MOUSEMOVE:
            state["pointer"] = pt
        elif event == cv2.EVENT_RBUTTONDOWN:
            zoom_at(pt)
        elif event == cv2.EVENT_LBUTTONDOWN and pt is not None:
            now = time.monotonic()
            if to_pitch is None:
                box = session.box_at(*pt)
                if box is not None:
                    session.cycle(box, now)
            else:
                shift = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
                state["message"] = click(session, pt, shift, to_pitch, margin_m, now)

    cv2.setMouseCallback(window, on_mouse)
    cache: dict[tuple[str, int], Image] = {}
    session.shown_at = time.monotonic()
    try:
        while True:
            key = session.key
            if key not in cache:
                cache.clear()
                cache[key] = load(*key)
            image = cache[key]
            if state["shown"] != key:
                state["shown"] = key
                state["message"] = None
                state["view"] = ("focus", focus[key]) if key in focus else None
            width, height, view = image.shape[1], image.shape[0], state["view"]
            if view is None:
                state["parts"] = layout(width, height, session.boxes[key][0], display)
            elif view[0] == "at":
                state["parts"] = zoom_layout(width, height, view[1], display)
            else:
                state["parts"] = focus_layout(width, height, view[1], display)
            shown = draw(image, session, state["parts"], title, hovered(), state["message"])
            cv2.imshow(window, shown)
            k = cv2.waitKey(30) & 0xFF
            if k == KEY_ZOOM:
                zoom_at(state["pointer"])
            elif k in LABEL_KEYS:
                state["message"] = label_key(session, hovered(), k, time.monotonic())
            elif k == KEY_REMOVE and to_pitch is not None:
                box = hovered()
                if box is not None:
                    session.remove(box, time.monotonic())
            elif k in KEYS_CONFIRM:
                finished = session.confirm(time.monotonic())
                save(session)
                if finished:
                    return True
            elif k == KEY_BACK:
                session.back(time.monotonic())
            elif k == KEY_HOME and not session.left:
                session.toggle_home()
            elif k == KEY_LEFT and session.left:
                session.toggle_left()
            elif k == KEY_WRITE:
                session.tick(time.monotonic())
                save(session)
                return True
            elif k in KEYS_QUIT:
                session.tick(time.monotonic())
                save(session)
                return False
    finally:
        cv2.destroyWindow(window)


# Scoring -------------------------------------------------------------------------


def checked_added(
    saved: Mapping[str, Any], prelabels: pd.DataFrame, player_class: int
) -> pd.DataFrame:
    """The players the analyst added in a saved check, as pre-label rows
    (``PRELABEL_COLUMNS`` plus ``added`` True): the half, set piece and kind of the frame's
    pre-labels, the review's ``player_class``, score 1.0, the frame's label of the box."""
    rows = []
    for k, v in saved["frames"].items():
        if not v.get("added"):
            continue
        half, frame = k.split("/")
        here = prelabels[(prelabels["half"].astype(str) == half)
                         & (prelabels["frame"].astype(int) == int(frame))]  # fmt: skip
        if here.empty:
            continue
        first = here.iloc[0]
        for b, a in v["added"].items():
            rows.append({"half": first["half"], "set_piece": first["set_piece"],
                         "kind": first["kind"], "frame": first["frame"], "box": int(b),
                         **{c: float(a[c]) for c in COORDS}, "score": 1.0,
                         "class_id": player_class, "x_m": float(a["x_m"]),
                         "y_m": float(a["y_m"]), "label": str(v["labels"][str(b)]),
                         "added": True})  # fmt: skip
    return pd.DataFrame(rows, columns=[*PRELABEL_COLUMNS, "added"])


def with_labels(
    prelabels: pd.DataFrame,
    labels: Mapping[tuple[str, int, int], str],
    left: Mapping[str, str] | None = None,
    added: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Every pre-label row, and the analyst's ``added`` players (``checked_added``)
    appended, with ``label`` replaced by ``labels`` where given, and ``team``: 0 for A and
    GK_A, 1 for B and GK_B, for a step 9b ``GK`` the team that ``left`` says defends the
    goal it stands nearer to; -1 else. ``added`` (bool) marks the appended rows."""
    out = prelabels.copy()
    out["added"] = out["added"].astype(bool) if "added" in out else False
    if added is not None and len(added):
        out = pd.concat([out, added.astype({"added": bool})], ignore_index=True)
    keys = zip(out["half"].astype(str), out["frame"].astype(int), out["box"].astype(int),
               strict=True)  # fmt: skip
    out["label"] = [labels.get(k, lab) for k, lab in zip(keys, out["label"], strict=True)]
    team = np.array(out["label"].map(TEAM_OF).fillna(-1), dtype=np.int64)
    gk = (out["label"] == "GK").to_numpy()
    if gk.any():
        if not left:
            raise ValueError("GK labels need which team defends the left goal per half")
        defends_left = np.array([TEAM_OF[left[str(h)]] for h in out["half"]], dtype=np.int64)
        in_left = out["x_m"].to_numpy(float) < LEFT_GOAL_X_M
        team[gk] = np.where(in_left, defends_left, 1 - defends_left)[gk]
    out["team"] = team
    out["keeper"] = out["label"].str.startswith("GK")
    return out


def keeper_sides(labelled: pd.DataFrame) -> dict[str, str]:
    """Per half, the team (``A`` or ``B``) defending the left goal, from the goalkeepers
    of a step 9 check (``GK_A``, ``GK_B``), which never wrote ``sides.json``: each keeper
    votes for its own team if it stands nearer the left goal (``x_m`` below
    ``LEFT_GOAL_X_M``), else for the other. A half without keepers, or with a tied vote,
    is left out. ``labelled`` as ``with_labels`` returns it (``half``, ``label``, ``x_m``)."""
    out = {}
    keepers = labelled[labelled["label"].isin(["GK_A", "GK_B"])]
    for half, rows in keepers.groupby(keepers["half"].astype(str)):
        is_a = (rows["label"] == "GK_A").to_numpy()
        in_left = rows["x_m"].to_numpy(float) < LEFT_GOAL_X_M
        a_defends_left = int(np.sum(is_a == in_left))
        b_defends_left = len(rows) - a_defends_left
        if a_defends_left != b_defends_left:
            out[half] = "A" if a_defends_left > b_defends_left else "B"
    return out


def labelled_feet(
    prelabels: pd.DataFrame,
    labels: Mapping[tuple[str, int, int], str],
    left: Mapping[str, str] | None = None,
    added: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """``with_labels`` for the players only (referees and ``other`` left out: the scores
    match players)."""
    out = with_labels(prelabels, labels, left, added)
    return out[out["team"] >= 0].copy()


def gsr_image_feet(labels: Mapping[str, Any], half: str, frames: Sequence[int]) -> pd.DataFrame:
    """GSR's players and goalkeepers on the given frames with the foot of their image
    box (projected by the dataset through its calibration): ``half, frame, track_id,
    role, side, fx, fy`` in video pixels."""
    wanted = set(int(f) for f in frames)
    frame_of = {img["image_id"]: int(Path(img["file_name"]).stem) for img in labels["images"]}
    rows = []
    for a in labels["annotations"]:
        attrs = a.get("attributes") or {}
        frame = frame_of.get(a["image_id"])
        b = a.get("bbox_image")
        if (a.get("supercategory") != "object" or frame not in wanted or not b
                or attrs.get("role") not in ("player", "goalkeeper")):  # fmt: skip
            continue
        rows.append((half, frame, int(a["track_id"]), str(attrs["role"]), str(attrs.get("team")),
                     float(b["x_center"]), float(b["y"]) + float(b["h"])))  # fmt: skip
    return pd.DataFrame(rows, columns=["half", "frame", "track_id", "role", "side", "fx", "fy"])


def align_gsr(boxes: pd.DataFrame, gsr: pd.DataFrame) -> pd.DataFrame:
    """GSR's feet moved, per frame, by the median offset from the boxes' feet (team boxes
    paired one to one, Hungarian, no limit): GSR's projection sits off the picture by a
    common shift in places (118578's right end: about 20 px right and 28 px up), which a
    fixed radius reads as missing players. Frames without a team box stay as they are.
    The result has a fresh index (``gsr``'s may repeat across halves)."""
    from scipy.optimize import linear_sum_assignment

    out = gsr.reset_index(drop=True)
    teams = boxes[boxes["team"] >= 0] if "team" in boxes else boxes
    by = {k: g for k, g in teams.groupby(["half", "frame"])}
    for (half, frame), g in out.groupby(["half", "frame"]):
        b = by.get((half, frame))
        if b is None or not len(b):
            continue
        det = np.c_[(b["x1_px"] + b["x2_px"]) / 2, b["y2_px"]].astype(float)
        ref = g[["fx", "fy"]].to_numpy(float)
        r, c = linear_sum_assignment(np.linalg.norm(det[:, None] - ref[None], axis=2))
        dx, dy = np.median(ref[c] - det[r], axis=0)
        out.loc[g.index, "fx"] = g["fx"] - dx
        out.loc[g.index, "fy"] = g["fy"] - dy
    return out


def image_pairs(boxes: pd.DataFrame, gsr: pd.DataFrame, max_px: float) -> pd.DataFrame:
    """Every labelled box matched one to one to a GSR person of its frame, foot to foot in
    video pixels within ``max_px`` (Hungarian): ``half, frame, box, label, team, role,
    side, ambiguous``; unmatched GSR people and boxes are left out. ``ambiguous``: GSR
    players of both sides stand within ``max_px`` of the box's foot, so the picture
    cannot say whose box it is (at corners, one box often covers two players)."""
    from scipy.optimize import linear_sum_assignment

    rows = []
    by = {k: g for k, g in gsr.groupby(["half", "frame"])}
    for (half, frame), b in boxes.groupby(["half", "frame"]):
        g = by.get((half, frame))
        if g is None or not len(b):
            continue
        det = np.c_[(b["x1_px"] + b["x2_px"]) / 2, b["y2_px"]].astype(float)
        d = np.linalg.norm(det[:, None, :] - g[["fx", "fy"]].to_numpy(float)[None], axis=2)
        r, c = linear_sum_assignment(np.where(d <= max_px, d, max_px * 1e3))
        player = (g["role"] == "player").to_numpy()
        sides = g["side"].to_numpy()
        for i, j in zip(r, c, strict=True):
            if d[i, j] <= max_px:
                near = player & (d[i] <= max_px)
                rows.append(
                    (half, int(frame), int(b["box"].iloc[i]), b["label"].iloc[i],
                     int(b["team"].iloc[i]), g["role"].iloc[j], g["side"].iloc[j],
                     len(set(sides[near])) > 1)
                )  # fmt: skip
    columns = ["half", "frame", "box", "label", "team", "role", "side", "ambiguous"]
    return pd.DataFrame(rows, columns=columns)


def image_score_rows(pairs: pd.DataFrame, variant: str) -> list[dict[str, Any]]:
    """Step 9b's label scores on image-matched pairs: field purity (teams named per half
    by the better of the two namings over the field players), goalkeeper role recall
    (GSR goalkeepers marked as one) and precision (marked goalkeepers that are GSR's),
    and goalkeeper team (marked GSR goalkeepers whose team, named as the field players',
    is their side). ``purity_player_clear``: field purity on the pairs that are not
    ``ambiguous`` (``ambiguous_share`` of them are): the field purity over all pairs is a
    lower bound in a crowd, this one leaves the crowd out."""
    field_rows = pairs[
        (pairs["role"] == "player") & (pairs["team"] >= 0) & ~pairs["label"].str.startswith("GK")
    ]
    straight: dict[str, bool] = {}
    for half, g in field_rows.groupby("half"):
        agree = int(((g["team"] == 0) == (g["side"] == "left")).sum())
        straight[str(half)] = agree >= len(g) - agree

    def right(df: pd.DataFrame) -> np.ndarray:
        named = [("left" if (t == 0) == straight.get(str(h), True) else "right")
                 for h, t in zip(df["half"], df["team"], strict=True)]  # fmt: skip
        return np.asarray(named, dtype=object) == df["side"].to_numpy()

    marked = pairs["label"].str.startswith("GK")
    gsr_gk = pairs["role"] == "goalkeeper"
    off_field = (pairs["role"] == "player") & pairs["label"].isin(["other", "referee"])
    both = pairs[marked & gsr_gk & (pairs["team"] >= 0)]
    clear = field_rows[~field_rows["ambiguous"].astype(bool)]
    rows = [
        ("purity_player", float(right(field_rows).mean()) if len(field_rows) else np.nan),
        ("purity_player_clear", float(right(clear).mean()) if len(clear) else np.nan),
        ("ambiguous_share",
         float(field_rows["ambiguous"].astype(bool).mean()) if len(field_rows) else np.nan),
        ("goalkeeper_recall", float(marked[gsr_gk].mean()) if gsr_gk.any() else np.nan),
        ("goalkeeper_precision", float(gsr_gk[marked].mean()) if marked.any() else np.nan),
        ("purity_goalkeeper", float(right(both).mean()) if len(both) else np.nan),
        ("matched", float(len(pairs))),
        ("field_players_other_or_referee", float(off_field.sum())),
    ]  # fmt: skip
    return [{"check": "image", "variant": variant, "metric": m, "value": v} for m, v in rows]


def image_pass_rows(
    rows: Sequence[Mapping[str, Any]], rule: Mapping[str, float]
) -> list[dict[str, Any]]:
    """Step 9b's pass rule on the checked labels; a missing number is not met."""
    v = {(r["check"], r["variant"], r["metric"]): float(r["value"]) for r in rows}
    above = v.get(("pitch_control", "checked", "pc_mae_grid_median"), np.nan) - v.get(
        ("pitch_control", "gsr_teams", "pc_mae_grid_median"), np.nan
    )
    floor = rule["purity_min"] - 1e-9
    checks = {
        "seconds_median": v.get(("time", "checked", "seconds_median"), np.nan),
        "purity_player": v.get(("image", "checked", "purity_player"), np.nan),
        "purity_goalkeeper": v.get(("image", "checked", "purity_goalkeeper"), np.nan),
        "goalkeeper_recall": v.get(("image", "checked", "goalkeeper_recall"), np.nan),
        "goalkeeper_precision": v.get(("image", "checked", "goalkeeper_precision"), np.nan),
        "pc_grid_above_gsr": above,
    }
    ok = {
        "seconds_median": checks["seconds_median"] <= rule["seconds_median_max"],
        "pc_grid_above_gsr": above <= rule["pc_grid_above_gsr_max"] + 1e-9,
    }
    for k in ("purity_player", "purity_goalkeeper", "goalkeeper_recall", "goalkeeper_precision"):
        ok[k] = checks[k] >= floor
    out = []
    for k, value in checks.items():
        out += [
            {"check": "pass_rule", "variant": "checked", "metric": k, "value": value},
            {"check": "pass_rule", "variant": "checked", "metric": f"{k}_met",
             "value": float(bool(ok[k]))},
        ]  # fmt: skip
    out.append({"check": "pass_rule", "variant": "checked", "metric": "met",
                "value": float(all(bool(x) for x in ok.values()))})  # fmt: skip
    return out


def checked_labels(saved: Mapping[str, Any]) -> dict[tuple[str, int, int], str]:
    out = {}
    for k, v in saved["frames"].items():
        half, frame = k.split("/")
        for b, lab in v["labels"].items():
            out[(half, int(frame), int(b))] = str(lab)
    return out


VIA = ("click", "key", "add", "remove")


def change_via(change: Mapping[str, Any]) -> str:
    """How a logged change was made. Logs written before label keys existed have no
    ``via``: their changes are additions, removals or clicks."""
    if "via" in change:
        return str(change["via"])
    if change["from"] is None:
        return "add"
    return "remove" if change["to"] is None else "click"


def action_rows(done: Sequence[Mapping[str, Any]], recheck: bool) -> list[dict[str, Any]]:
    """The analyst's actions on ``done`` frames in one phase: the check (``recheck``
    False) or the re-checks (True, rows prefixed ``recheck_``).

    ``actions``: every logged action (click, key, add, remove), a no-op key included;
    ``actions_<via>`` by how it was made; ``noop_keys``: keys that set the label a box
    already had. ``net_changes``: boxes whose label differs from where the phase began
    (no-ops never count). ``actions_per_net_change``: NaN without a net change.
    ``seconds_to_last_change_median``: over the frames with timed changes in the phase,
    the frame time of the last change (NaN without any)."""
    counts = dict.fromkeys(VIA, 0)
    noop = net = 0
    last: list[float] = []
    for v in done:
        mine = [c for c in v["changes"] if bool(c.get("recheck")) == recheck]
        ends: dict[str, tuple[str | None, str | None]] = {}
        for c in mine:
            via = change_via(c)
            counts[via] = counts.get(via, 0) + 1
            noop += bool(c.get("noop"))
            first = ends.get(str(c["box"]), (c["from"], c["to"]))[0]
            ends[str(c["box"])] = (first, c["to"])
        net += sum(a != b for a, b in ends.values())
        times = [float(c["t"]) for c in mine if "t" in c]
        if times:
            last.append(max(times))
    actions = sum(counts.values())
    values = {
        "actions": actions,
        **{f"actions_{k}": n for k, n in counts.items()},
        "noop_keys": noop,
        "net_changes": net,
        "actions_per_net_change": actions / net if net else np.nan,
        "seconds_to_last_change_median": float(np.median(last)) if last else np.nan,
    }
    prefix = "recheck_" if recheck else ""
    return [{"metric": f"{prefix}{k}", "value": float(v)} for k, v in values.items()]


def time_rows(saved: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Seconds per frame (median, total) and changes per frame by kind, of the confirmed
    frames; an added player counts as ``added->label``, a removed one as
    ``label->removed`` (``boxes_changed`` and ``changed_*`` are net over the check and
    any re-check together, as before). The analyst's actions (``action_rows``) of the
    check, and of the re-checks in rows of their own. Time spent in re-checks, if any, in
    rows of its own (the check time and its median stay as they were)."""
    done = [v for v in saved["frames"].values() if v["confirmed"]]
    secs = np.array([v["seconds"] for v in done], dtype=float)
    changes: dict[str, int] = {}
    for v in done:
        net: dict[str, tuple[str, str]] = {}
        for c in v["changes"]:
            first = net.get(str(c["box"]), (c["from"], c["to"]))[0]
            net[str(c["box"])] = (first, c["to"])
        for a, b in net.values():
            if a != b:
                name = f"{a or 'added'}->{b or 'removed'}"
                changes[name] = changes.get(name, 0) + 1
    rows = [
        {"metric": "frames_confirmed", "value": float(len(done))},
        {"metric": "frames_total", "value": float(len(saved["frames"]))},
        {"metric": "seconds_median", "value": float(np.median(secs)) if len(secs) else np.nan},
        {"metric": "seconds_total", "value": float(secs.sum())},
        {"metric": "boxes_changed", "value": float(sum(changes.values()))},
    ]
    rows += [{"metric": f"changed_{k}", "value": float(n)} for k, n in sorted(changes.items())]
    rows += action_rows(done, recheck=False)
    recheck = np.array([float(v.get("recheck_seconds", 0.0)) for v in saved["frames"].values()])
    if (recheck > 0).any():
        rows += [
            {"metric": "recheck_seconds_total", "value": float(recheck.sum())},
            {"metric": "recheck_frames", "value": float((recheck > 0).sum())},
        ]
    if (recheck > 0).any() or any(c.get("recheck") for v in done for c in v["changes"]):
        rows += action_rows(done, recheck=True)
    return [{"check": "time", "variant": "checked", **r} for r in rows]


def pass_rows(rows: Sequence[Mapping[str, Any]], rule: Mapping[str, float]) -> list[dict[str, Any]]:
    """The pass rule on the checked labels; a missing number is not met."""
    v = {(r["check"], r["variant"], r["metric"]): float(r["value"]) for r in rows}
    seconds = v.get(("time", "checked", "seconds_median"), np.nan)
    field_p = v.get(("teams", "checked", "purity_player"), np.nan)
    keeper_p = v.get(("teams", "checked", "purity_goalkeeper"), np.nan)
    above = v.get(("pitch_control", "checked", "pc_mae_grid_median"), np.nan) - v.get(
        ("pitch_control", "gsr_teams", "pc_mae_grid_median"), np.nan
    )
    checks = {
        "seconds_median": (seconds, seconds <= rule["seconds_median_max"]),
        "purity_player": (field_p, field_p >= rule["purity_min"] - 1e-9),
        "purity_goalkeeper": (keeper_p, keeper_p >= rule["purity_min"] - 1e-9),
        "pc_grid_above_gsr": (above, above <= rule["pc_grid_above_gsr_max"] + 1e-9),
    }
    out = []
    for k, (value, ok) in checks.items():
        out += [
            {"check": "pass_rule", "variant": "checked", "metric": k, "value": value},
            {"check": "pass_rule", "variant": "checked", "metric": f"{k}_met",
             "value": float(bool(ok))},
        ]  # fmt: skip
    met = all(bool(ok) for _, ok in checks.values())
    out.append({"check": "pass_rule", "variant": "checked", "metric": "met", "value": float(met)})
    return out
