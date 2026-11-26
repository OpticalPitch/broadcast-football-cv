"""A5, SoccerTrack v2, the arbiter of step 4: pitch marks clicked by hand.

The keypoints and GSR disagree by 1.5 to 2 m in the middle of match 117093 (step 4). The
owner clicks pitch marks on a frame of the fixed rig, without the released keypoints drawn,
and the clicks are compared with the keypoints in pixels and taken to the pitch by each
calibration arm. A mark is the same pixel on every frame of a fixed rig, so a mark hidden
by a player can be clicked on another frame.

Pitch coordinates are metres with the origin at a pitch corner, 105 by 68. Frames are
1-based video frames.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from bfcv.interfaces import Image
from bfcv.soccertrack_calibration import keypoint_groups
from bfcv.soccertrack_positions import ToPitch

CLICK_COLUMNS = ["match", "frame", "mark", "x_m", "y_m", "x_px", "y_px"]
KEY_ACCEPT = (13, 32)  # Enter, space
KEY_SKIP = ord("s")
KEY_BACK = ord("b")
KEY_FRAME = ord("f")
KEY_WRITE = ord("w")
KEYS_QUIT = (ord("q"), 27)


@dataclass(frozen=True)
class Mark:
    """A pitch mark and its point on the pitch."""

    name: str
    x_m: float
    y_m: float


@dataclass(frozen=True)
class Display:
    """How the frame is shown: the whole frame at ``scale``, and a magnified window of
    ``loupe_px`` frame pixels each way around a click, at ``loupe_zoom``."""

    scale: float
    loupe_px: int
    loupe_zoom: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Display:
        return cls(float(d["scale"]), int(d["loupe_px"]), int(d["loupe_zoom"]))


@dataclass(frozen=True)
class PanoramaMarksConfig:
    """The ``panorama_marks`` section.

    Attributes:
        name: config name.
        calibration_config: the step 4 config whose match, arms and tables are compared.
        match: the match's name in that config.
        video: the video of the frames, relative to the match directory.
        frames: candidate frames, in order.
        clicks: the clicks file, relative to the repo root (the owner's hand labels).
        display: how the frame is shown.
        marks: the marks, in the order they are asked for.
        results_dir: directory of the eval results tables.
    """

    name: str
    calibration_config: Path
    match: str
    video: Path
    frames: tuple[int, ...]
    clicks: Path
    display: Display
    marks: tuple[Mark, ...]
    results_dir: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PanoramaMarksConfig:
        p = d["panorama_marks"]
        cfg = cls(
            name=name,
            calibration_config=Path(p["calibration_config"]),
            match=str(p["match"]),
            video=Path(p["video"]),
            frames=tuple(int(f) for f in p["frames"]),
            clicks=Path(p["clicks"]),
            display=Display.from_dict(p["display"]),
            marks=tuple(Mark(str(m["name"]), float(m["x"]), float(m["y"])) for m in p["marks"]),
            results_dir=Path(d["score"]["results_dir"]),
        )
        names = [m.name for m in cfg.marks]
        if not cfg.frames or not names or len(set(names)) != len(names):
            raise ValueError("panorama_marks: no frame, no mark, or a mark twice")
        return cfg


@dataclass
class MarkSession:
    """The state of a clicking session: which mark is asked for, the candidate frame
    shown, a click waiting for its magnified refinement, and the accepted clicks."""

    match: str
    marks: tuple[Mark, ...]
    frames: tuple[int, ...]
    clicks: dict[str, tuple[int, float, float]] = field(default_factory=dict)
    index: int = 0
    frame_at: int = 0
    pending: tuple[float, float] | None = None

    @property
    def frame(self) -> int:
        return self.frames[self.frame_at]

    @property
    def mark(self) -> Mark | None:
        return self.marks[self.index] if self.index < len(self.marks) else None

    def place(self, x_px: float, y_px: float) -> None:
        """A click in frame pixels, waiting to be refined or accepted."""
        self.pending = (float(x_px), float(y_px))

    def accept(self) -> None:
        """The pending click becomes the current mark's; the next mark is asked for."""
        if self.mark is None or self.pending is None:
            return
        self.clicks[self.mark.name] = (self.frame, *self.pending)
        self.pending = None
        self.index += 1

    def skip(self) -> None:
        """The current mark is left out (not visible); a click it had is dropped."""
        if self.mark is not None:
            self.clicks.pop(self.mark.name, None)
            self.pending = None
            self.index += 1

    def back(self) -> None:
        self.pending = None
        self.index = max(0, self.index - 1)

    def next_frame(self) -> None:
        self.frame_at = (self.frame_at + 1) % len(self.frames)

    def rows(self) -> list[dict[str, object]]:
        """``CLICK_COLUMNS`` rows of the accepted clicks, in the order of the marks."""
        by_name = {m.name: m for m in self.marks}
        return [
            {
                "match": self.match,
                "frame": frame,
                "mark": name,
                "x_m": by_name[name].x_m,
                "y_m": by_name[name].y_m,
                "x_px": x,
                "y_px": y,
            }
            for name, (frame, x, y) in sorted(
                self.clicks.items(), key=lambda kv: list(by_name).index(kv[0])
            )
        ]


def load_clicks(path: Path, match: str) -> dict[str, tuple[int, float, float]]:
    """A match's saved clicks, ``mark -> (frame, x_px, y_px)``; empty if none."""
    if not path.is_file():
        return {}
    own = pd.read_csv(path)
    own = own[own["match"].astype(str) == match]
    return {
        str(r.mark): (int(r.frame), float(r.x_px), float(r.y_px))
        for r in own.itertuples(index=False)
    }


def save_clicks(path: Path, match: str, rows: Sequence[Mapping[str, object]]) -> None:
    """Write a match's clicks, keeping other matches' rows of the file."""
    keep: list[dict[str, object]] = []
    if path.is_file():
        old = pd.read_csv(path)
        keep = old[old["match"].astype(str) != match].to_dict(orient="records")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CLICK_COLUMNS)
        writer.writeheader()
        writer.writerows([*keep, *rows])


def seek_frame(path: Path, frame: int) -> Image:
    """The frame near ``frame`` (1-based) by seeking, not decoding from the start. Seeking
    in H.264 can land a few frames off, which does not move a mark of a fixed rig.

    Raises:
        ValueError: if the video cannot be read there.
    """
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
        ok, image = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError(f"{path}: no frame at {frame}")
    return image


def loupe(image: Image, centre: tuple[float, float], display: Display) -> tuple[Image, int, int]:
    """The magnified crop around ``centre`` and the frame pixel of its top left corner."""
    h, w = image.shape[:2]
    r = display.loupe_px
    x0 = int(np.clip(round(centre[0]) - r, 0, max(0, w - 2 * r)))
    y0 = int(np.clip(round(centre[1]) - r, 0, max(0, h - 2 * r)))
    crop = image[y0 : y0 + 2 * r, x0 : x0 + 2 * r]
    z = display.loupe_zoom
    big = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
    return big, x0, y0


def _overview(image: Image, session: MarkSession, display: Display) -> Image:
    s = display.scale
    shown = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for name, (_, x, y) in session.clicks.items():
        cv2.drawMarker(shown, (round(x * s), round(y * s)), (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
        cv2.putText(
            shown, name, (round(x * s) + 4, round(y * s) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
            (0, 255, 0), 1,
        )  # fmt: skip
    if session.pending is not None:
        x, y = session.pending
        cv2.circle(shown, (round(x * s), round(y * s)), 8, (0, 255, 255), 1)
    mark = session.mark
    asked = (
        f"click: {mark.name} ({mark.x_m:g}, {mark.y_m:g}) m"
        if mark
        else "all marks done: w to write"
    )
    lines = [
        f"{session.match} frame {session.frame}  "
        f"[{session.index + 1}/{len(session.marks)}] {asked}",
        "click = place, click in loupe = refine, Enter/space accept, s skip, b back, "
        "f other frame, w write and quit, q quit without writing",
    ]
    cv2.rectangle(shown, (0, 0), (shown.shape[1], 46), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(
            shown, line, (6, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
    return shown


def run_marks_window(session: MarkSession, load: Callable[[int], Image], display: Display) -> bool:
    """Show the session until the owner writes (True) or quits (False). The released
    keypoints are never drawn."""
    main, zoom = f"bfcv click {session.match}", f"bfcv click {session.match}: loupe"
    cv2.namedWindow(main, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(zoom, cv2.WINDOW_AUTOSIZE)
    origin = [0, 0]

    def on_main(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            session.place(x / display.scale, y / display.scale)

    def on_zoom(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and session.pending is not None:
            z = display.loupe_zoom
            session.place(origin[0] + (x + 0.5) / z - 0.5, origin[1] + (y + 0.5) / z - 0.5)

    cv2.setMouseCallback(main, on_main)
    cv2.setMouseCallback(zoom, on_zoom)
    cache: dict[int, Image] = {}
    try:
        while True:
            if session.frame not in cache:
                cache[session.frame] = load(session.frame)
            image = cache[session.frame]
            cv2.imshow(main, _overview(image, session, display))
            if session.pending is not None:
                big, origin[0], origin[1] = loupe(image, session.pending, display)
                z = display.loupe_zoom
                px = (
                    round((session.pending[0] - origin[0] + 0.5) * z - 0.5),
                    round((session.pending[1] - origin[1] + 0.5) * z - 0.5),
                )
                cv2.drawMarker(big, px, (0, 255, 255), cv2.MARKER_CROSS, 3 * z, 1)
                cv2.imshow(zoom, big)
            key = cv2.waitKey(30) & 0xFF
            if key in KEY_ACCEPT:
                session.accept()
            elif key == KEY_SKIP:
                session.skip()
            elif key == KEY_BACK:
                session.back()
            elif key == KEY_FRAME:
                session.next_frame()
            elif key == KEY_WRITE:
                return True
            elif key in KEYS_QUIT:
                return False
    finally:
        cv2.destroyWindow(main)
        cv2.destroyWindow(zoom)


def mark_groups(clicks: pd.DataFrame) -> np.ndarray:
    """(n,) group of each clicked mark: step 4's keypoint groups, the penalty spots
    (at 11 m from a goal line on y = 34) their own."""
    pitch = clicks[["x_m", "y_m"]].to_numpy(float)
    spot = (np.abs(pitch[:, 1] - 34.0) < 0.01) & (
        (np.abs(pitch[:, 0] - 11.0) < 0.01) | (np.abs(pitch[:, 0] - 94.0) < 0.01)
    )
    return np.where(spot, "penalty_spot", keypoint_groups(pitch))


def compare_rows(
    clicks: pd.DataFrame,
    keypoints_pitch: np.ndarray,
    keypoints_px: np.ndarray,
    arms: Mapping[str, ToPitch],
) -> pd.DataFrame:
    """Per clicked mark: its group, the pixel distance to the released keypoint of the
    same pitch point (NaN if there is none), and per arm where the click lands on the
    pitch: ``mark, group, keypoint_px, arm, x_m, y_m, error_m, dx_m, dy_m``."""
    groups = mark_groups(clicks)
    px = clicks[["x_px", "y_px"]].to_numpy(float)
    pitch = clicks[["x_m", "y_m"]].to_numpy(float)
    to_keypoint = []
    for p, q in zip(pitch, px, strict=True):
        same = np.flatnonzero(np.linalg.norm(keypoints_pitch - p, axis=1) < 0.02)
        to_keypoint.append(np.linalg.norm(keypoints_px[same[0]] - q) if len(same) else np.nan)
    parts = []
    for arm, f in arms.items():
        xy = f(px)
        parts.append(
            pd.DataFrame(
                {
                    "mark": clicks["mark"].to_numpy(),
                    "group": groups,
                    "keypoint_px": to_keypoint,
                    "arm": arm,
                    "x_m": xy[:, 0],
                    "y_m": xy[:, 1],
                    "error_m": np.linalg.norm(xy - pitch, axis=1),
                    "dx_m": xy[:, 0] - pitch[:, 0],
                    "dy_m": xy[:, 1] - pitch[:, 1],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def compare_score_rows(compared: pd.DataFrame) -> list[dict[str, object]]:
    """Results rows: per arm and group (and ``all``), the median distance and signed
    errors of the clicks on the pitch; per group, the median pixel distance of the clicks
    to the keypoints."""
    rows: list[dict[str, object]] = []
    for (arm, group), g in [
        *(((a, "all"), g) for a, g in compared.groupby("arm", sort=False)),
        *compared.groupby(["arm", "group"], sort=False),
    ]:
        for metric in ("error_m", "dx_m", "dy_m"):
            rows.append(
                {
                    "check": "marks",
                    "variant": arm,
                    "metric": f"{metric}_median_{group}",
                    "value": float(g[metric].median()),
                }
            )
        if arm == compared["arm"].iloc[0]:
            px = g["keypoint_px"].dropna()
            if len(px):
                rows.append(
                    {
                        "check": "marks",
                        "variant": "clicks",
                        "metric": f"keypoint_px_median_{group}",
                        "value": float(px.median()),
                    }
                )
    return rows
