"""Step 9 on SoccerTrack v2 (docs/plans/soccertrack-v2-plan.md): teams checked by a person
at each set piece.

A ``team_review:`` config names one match. ``bfcv run`` writes pre-labels for the event
frame of every set piece: T2's boxes, field teams by HSV per track over a window around
the frame (step 7's track stage), the goalkeepers per box by step 8's learned feature,
T2's referees apart, boxes with the foot off the pitch as ``other``; and the frames as
JPEGs. ``bfcv teams`` opens them in a window where a click on a box cycles its label and
every frame is timed; the result goes to the config's ``clicks`` file. ``bfcv eval``
scores the pre-labels and the checked labels against GSR.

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
from bfcv.soccertrack_demo import CornerSource
from bfcv.soccertrack_positions import ByTrack, KeeperFeature
from bfcv.tiling import TileConfig

LABELS = ("A", "B", "GK_A", "GK_B", "referee", "other")
TEAM_OF = {"A": 0, "B": 1, "GK_A": 0, "GK_B": 1}
COLOURS = {  # BGR
    "A": (255, 128, 0),
    "B": (0, 0, 255),
    "GK_A": (255, 255, 0),
    "GK_B": (255, 0, 255),
    "referee": (0, 255, 255),
    "other": (160, 160, 160),
}
COORDS = ["x1_px", "y1_px", "x2_px", "y2_px"]
PRELABEL_COLUMNS = [
    "half", "set_piece", "kind", "frame", "box", *COORDS, "score", "class_id", "x_m", "y_m",
    "label",
]  # fmt: skip
KEYS_CONFIRM = (13, 32)  # Enter, space
KEY_BACK, KEY_HOME, KEY_WRITE = ord("b"), ord("h"), ord("w")
KEYS_QUIT = (ord("q"), 27)


@dataclass(frozen=True)
class Half:
    """One half's files, relative to the match folder; ``corner_offset_ms`` shifts the
    8-class clock onto the 12-class one in this half (None: no corners)."""

    name: str
    video: str
    gsr: str
    corner_offset_ms: float | None


@dataclass(frozen=True)
class Display:
    """The window: the frame cut into a left and a right part, stacked, each scaled to
    ``width_px``; the parts overlap by ``overlap_px`` and keep ``margin_px`` above and
    below the boxes."""

    width_px: int
    overlap_px: int
    margin_px: int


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
        corner_tolerance_frames: as ``soccertrack_demo.CornerSource``.
        kinds: set piece kinds read (``free_kick``, ``corner``).
        intrinsics, homography, keypoints: calibration files, relative to the match folder.
        smoothing: of the ``keypoints`` arm.
        pipeline_config: the detector and Pitch Control settings (T2).
        tiles: the tiled detector's settings, as ``panorama_positions``.
        device: ``mps`` or ``cpu``.
        player_class, referee_class: classes of the pipeline's detector.
        by_track: the windows and tracker rate of the HSV team stage (step 3c).
        team_config: the config whose ``team`` section gives the torso band and KMeans.
        keepers: step 8's learned feature, pinned (``KeeperFeature``; ``refit`` unused).
        pitch_margin_m: a player box whose foot lies farther off the pitch is ``other``.
        display: the window's layout.
        clicks: the checked labels (written by ``bfcv teams``).
        out_dir: pre-labels and frames.
        max_match_m: detections matched to GSR players within this distance.
        pass_rule: ``seconds_median_max``, ``purity_min``, ``pc_grid_above_gsr_max``.
        results_dir: where ``eval`` writes its results table.
    """

    name: str
    match: str
    match_dir: Path
    halves: tuple[Half, ...]
    events: str
    corners_file: str | None
    corner_tolerance_frames: int
    kinds: tuple[str, ...]
    intrinsics: str
    homography: str
    keypoints: str
    smoothing: float
    pipeline_config: Path
    tiles: TileConfig
    device: str
    player_class: int
    referee_class: int
    by_track: ByTrack
    team_config: Path
    keepers: KeeperFeature
    pitch_margin_m: float
    display: Display
    clicks: Path
    out_dir: Path
    max_match_m: float
    pass_rule: Mapping[str, float]
    results_dir: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> TeamReviewConfig:
        s, score = d["team_review"], d["score"]
        cal, disp, corners = s["calibration"], s["display"], s.get("corners")
        halves = tuple(
            Half(
                str(h["name"]),
                str(h["video"]),
                str(h["gsr"]),
                None if h.get("corner_offset_ms") is None else float(h["corner_offset_ms"]),
            )
            for h in s["halves"]
        )
        cfg = cls(
            name=name,
            match=str(s["match"]),
            match_dir=Path(s["match_dir"]),
            halves=halves,
            events=str(s["events"]),
            corners_file=None if corners is None else str(corners["file"]),
            corner_tolerance_frames=0 if corners is None else int(corners["tolerance_frames"]),
            kinds=tuple(str(k) for k in s["kinds"]),
            intrinsics=str(cal["intrinsics"]),
            homography=str(cal["homography"]),
            keypoints=str(cal["keypoints"]),
            smoothing=float(cal["smoothing"]),
            pipeline_config=Path(s["pipeline_config"]),
            tiles=TileConfig.from_dict(s["tiles"]),
            device=str(s["device"]),
            player_class=int(s["player_class"]),
            referee_class=int(s["referee_class"]),
            by_track=ByTrack.from_dict(s["by_track"]),
            team_config=Path(s["team_config"]),
            keepers=KeeperFeature.from_dict(s["goalkeepers"] | {"refit": False}),
            pitch_margin_m=float(s["pitch_margin_m"]),
            display=Display(int(disp["width_px"]), int(disp["overlap_px"]), int(disp["margin_px"])),
            clicks=Path(s["clicks"]),
            out_dir=Path(s["out_dir"]),
            max_match_m=float(score["max_match_m"]),
            pass_rule={k: float(v) for k, v in score["pass_rule"].items()},
            results_dir=Path(score["results_dir"]),
        )
        if not set(cfg.kinds) <= {"free_kick", "corner"} or not cfg.kinds:
            raise ValueError("team_review.kinds: free_kick and/or corner")
        if "corner" in cfg.kinds and (
            cfg.corners_file is None or any(h.corner_offset_ms is None for h in halves)
        ):
            raise ValueError("team_review: corners need corners.file and every half's offset")
        if set(cfg.pass_rule) != {"seconds_median_max", "purity_min", "pc_grid_above_gsr_max"}:
            raise ValueError("score.pass_rule: seconds_median_max, purity_min, "
                             "pc_grid_above_gsr_max")  # fmt: skip
        if not cfg.clicks.parts or cfg.clicks.parts[0] != "data":
            raise ValueError("team_review.clicks lies under data/clicks/, as the marks do")
        return cfg

    def corners(self, half: Half) -> CornerSource | None:
        if "corner" not in self.kinds or self.corners_file is None:
            return None
        assert half.corner_offset_ms is not None
        return CornerSource(self.corners_file, half.corner_offset_ms, self.corner_tolerance_frames)

    @property
    def prelabels(self) -> Path:
        return self.out_dir / "prelabels.parquet"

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
             referee_class: int) -> list[str]:  # fmt: skip
    """The label of each box: a goalkeeper takes the side that defends its goal (``A``
    for cluster 0); a field player its cluster; a referee box ``referee``; a player box
    off the pitch, or one without a cluster, ``other``."""
    out = []
    for t, g, c, off in zip(team, keeper_goal, class_id, off_pitch, strict=True):
        if c == referee_class:
            out.append("referee")
        elif c != player_class or off:
            out.append("other")
        elif g >= 0 and g in defender:
            out.append("GK_A" if defender[g] == 0 else "GK_B")
        elif t in (0, 1):
            out.append("A" if t == 0 else "B")
        else:
            out.append("other")
    return out


# The session ---------------------------------------------------------------------


@dataclass
class FrameState:
    labels: dict[int, str]
    seconds: float = 0.0
    changes: list[dict[str, Any]] = field(default_factory=list)
    confirmed: bool = False


@dataclass
class ReviewSession:
    """One check of a match's set-piece frames, independent of any window.

    Attributes:
        frames: ``(half, frame)`` in order.
        boxes: ``(half, frame)`` -> (n, 4) boxes and (n,) box ids.
        states: ``(half, frame)`` -> its labels, time and changes.
        home: half -> ``A`` or ``B``, the home team's label.
        pos: index of the frame on screen.
    """

    frames: list[tuple[str, int]]
    boxes: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]
    states: dict[tuple[str, int], FrameState]
    home: dict[str, str]
    pos: int = 0
    shown_at: float | None = None

    @classmethod
    def start(cls, prelabels: pd.DataFrame, saved: Mapping[str, Any] | None) -> ReviewSession:
        """From the pre-labels, or from an earlier session's file, resumed at the first
        frame not confirmed."""
        frames, boxes, states = [], {}, {}
        for (half, frame), g in prelabels.groupby(["half", "frame"], sort=False):
            key = (str(half), int(frame))
            frames.append(key)
            boxes[key] = (g[COORDS].to_numpy(float), g["box"].to_numpy(np.int64))
            states[key] = FrameState(dict(zip(g["box"].astype(int), g["label"], strict=True)))
        home = {str(h): "A" for h in prelabels["half"].unique()}
        if saved:
            home |= dict(saved.get("home", {}))
            for k, v in saved.get("frames", {}).items():
                half, frame = k.split("/")
                key = (half, int(frame))
                if key in states:
                    states[key] = FrameState(
                        {int(b): str(lab) for b, lab in v["labels"].items()},
                        float(v["seconds"]),
                        list(v["changes"]),
                        bool(v["confirmed"]),
                    )
        session = cls(frames, boxes, states, home)
        open_ = [i for i, k in enumerate(frames) if not states[k].confirmed]
        session.pos = open_[0] if open_ else len(frames) - 1
        return session

    @property
    def key(self) -> tuple[str, int]:
        return self.frames[self.pos]

    def box_at(self, x: float, y: float, slack_px: float = 4.0) -> int | None:
        """The id of the box under a frame point (the smallest containing it, else the
        nearest within ``slack_px`` of its edge), or None."""
        xyxy, ids = self.boxes[self.key]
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

    def cycle(self, box: int) -> str:
        """The box's next label, logged as a change."""
        st = self.states[self.key]
        old = st.labels[box]
        new = LABELS[(LABELS.index(old) + 1) % len(LABELS)]
        st.labels[box] = new
        st.changes.append({"box": box, "from": old, "to": new})
        return new

    def tick(self, now: float) -> None:
        """Add the time since the frame was shown to its seconds."""
        if self.shown_at is not None:
            self.states[self.key].seconds += now - self.shown_at
        self.shown_at = now

    def confirm(self, now: float) -> bool:
        """Confirm the frame on screen and move on; True once every frame is confirmed."""
        self.tick(now)
        self.states[self.key].confirmed = True
        self.pos = min(self.pos + 1, len(self.frames) - 1)
        return all(s.confirmed for s in self.states.values())

    def back(self, now: float) -> None:
        self.tick(now)
        self.pos = max(self.pos - 1, 0)

    def toggle_home(self) -> str:
        half = self.key[0]
        self.home[half] = "B" if self.home[half] == "A" else "A"
        return self.home[half]

    def to_json(self) -> dict[str, Any]:
        return {
            "home": self.home,
            "frames": {
                f"{h}/{f}": {
                    "labels": {str(b): lab for b, lab in st.labels.items()},
                    "seconds": st.seconds,
                    "changes": st.changes,
                    "confirmed": st.confirmed,
                }
                for (h, f), st in self.states.items()
            },
        }


def load_session_file(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def save_session_file(path: Path, session: ReviewSession) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(session.to_json(), indent=1))
    tmp.replace(path)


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


def to_frame(parts: Sequence[Part], x: int, y: int) -> tuple[float, float] | None:
    """A display point back in frame pixels, or None between the parts."""
    for p in parts:
        h = round((p.y1 - p.y0) * p.scale)
        if p.top <= y < p.top + h:
            return p.x0 + (x + 0.5) / p.scale - 0.5, p.y0 + (y - p.top + 0.5) / p.scale - 0.5
    return None


def draw(image: Image, session: ReviewSession, parts: Sequence[Part], title: str) -> Image:
    """The stacked parts with every box drawn in its label's colour and a status bar."""
    xyxy, ids = session.boxes[session.key]
    st = session.states[session.key]
    shown = []
    for p in parts:
        crop = image[p.y0 : p.y1, p.x0 : p.x1].copy()
        for b, box in zip(ids, xyxy, strict=True):
            lab = st.labels[int(b)]
            a = (int(box[0] - p.x0), int(box[1] - p.y0))
            c = (int(box[2] - p.x0), int(box[3] - p.y0))
            thick = 3 if lab.startswith("GK") else 2
            cv2.rectangle(crop, a, c, COLOURS[lab], thick)
        h = round((p.y1 - p.y0) * p.scale)
        shown.append(cv2.resize(crop, (round((p.x1 - p.x0) * p.scale), h),
                                interpolation=cv2.INTER_AREA))  # fmt: skip
        shown.append(np.zeros((4, shown[-1].shape[1], 3), np.uint8))
    body = np.vstack(shown[:-1])
    done = sum(s.confirmed for s in session.states.values())
    half = session.key[0]
    lines = [
        f"{title}  frame {session.pos + 1}/{len(session.frames)} ({done} confirmed)  "
        f"half {half}, home = {session.home[half]}  changes here: {len(st.changes)}",
        "click: next label (A, B, GK_A, GK_B, referee, other)   Enter/space: confirm   "
        "b: back   h: home team   w: write and quit   q: quit (saved)",
    ]
    bar = np.zeros((52, body.shape[1], 3), np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(bar, line, (8, 20 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1)  # fmt: skip
    x = 8
    for lab in LABELS:
        cv2.rectangle(bar, (x + 900, 6), (x + 914, 20), COLOURS[lab], -1)
        cv2.putText(bar, lab, (x + 918, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        x += 80
    return np.vstack([bar, body])


def run_review_window(
    session: ReviewSession,
    load: Callable[[str, int], Image],
    display: Display,
    save: Callable[[ReviewSession], None],
    title: str,
) -> bool:
    """Show the session until every frame is confirmed or the owner writes (True) or
    quits (False). The session is saved after every confirmed frame."""
    window = f"bfcv teams {title}"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    state: dict[str, Any] = {"parts": []}

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        pt = to_frame(state["parts"], x, y - 52)
        if pt is not None:
            box = session.box_at(*pt)
            if box is not None:
                session.cycle(box)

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
            state["parts"] = layout(image.shape[1], image.shape[0], session.boxes[key][0], display)
            cv2.imshow(window, draw(image, session, state["parts"], title))
            k = cv2.waitKey(30) & 0xFF
            if k in KEYS_CONFIRM:
                finished = session.confirm(time.monotonic())
                save(session)
                if finished:
                    return True
            elif k == KEY_BACK:
                session.back(time.monotonic())
            elif k == KEY_HOME:
                session.toggle_home()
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


def labelled_feet(
    prelabels: pd.DataFrame, labels: Mapping[tuple[str, int, int], str]
) -> pd.DataFrame:
    """The pre-label rows with ``label`` replaced by ``labels`` where given, ``team`` (0
    for A and GK_A, 1 for B and GK_B, -1 else) and ``keeper``; referees and ``other``
    are left out (the scores match players only)."""
    out = prelabels.copy()
    keys = zip(out["half"].astype(str), out["frame"].astype(int), out["box"].astype(int),
               strict=True)  # fmt: skip
    out["label"] = [labels.get(k, lab) for k, lab in zip(keys, out["label"], strict=True)]
    out = out[out["label"].isin(list(TEAM_OF))].copy()
    out["team"] = out["label"].map(TEAM_OF).astype(np.int64)
    out["keeper"] = out["label"].str.startswith("GK")
    return out


def checked_labels(saved: Mapping[str, Any]) -> dict[tuple[str, int, int], str]:
    out = {}
    for k, v in saved["frames"].items():
        half, frame = k.split("/")
        for b, lab in v["labels"].items():
            out[(half, int(frame), int(b))] = str(lab)
    return out


def time_rows(saved: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Seconds per frame (median, total) and changes per frame by kind, of the confirmed
    frames."""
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
                changes[f"{a}->{b}"] = changes.get(f"{a}->{b}", 0) + 1
    rows = [
        {"metric": "frames_confirmed", "value": float(len(done))},
        {"metric": "frames_total", "value": float(len(saved["frames"]))},
        {"metric": "seconds_median", "value": float(np.median(secs)) if len(secs) else np.nan},
        {"metric": "seconds_total", "value": float(secs.sum())},
        {"metric": "boxes_changed", "value": float(sum(changes.values()))},
    ]
    rows += [{"metric": f"changed_{k}", "value": float(n)} for k, n in sorted(changes.items())]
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
