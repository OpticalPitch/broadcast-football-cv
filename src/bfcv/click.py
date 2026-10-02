"""Analyst ball click, the A2 fallback for clips where no ball is found.

``bfcv click <config> <clip_id>`` opens the clip's frames that have a valid
homography; the analyst steps to a frame where the resting ball is visible and
clicks it once. The click is stored in full-resolution pixels with its frame and
projected at run time by ``bfcv.ball.ClickFallbackLocator``.

``ClickSession`` holds the state and does the arithmetic, so it is tested without a
window; ``run_click_window`` is the thin OpenCV loop around it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from bfcv.calibration import project_points, valid_by_frame
from bfcv.interfaces import Homographies, Image
from bfcv.io import BallClick, ClipInfo

# The window shows frames at most this wide; clicks are mapped back to full size.
DISPLAY_MAX_WIDTH_PX = 1600
KEY_NEXT, KEY_PREV, KEY_SAVE = ord("d"), ord("a"), ord("s")
KEYS_QUIT = (ord("q"), 27)  # q, Esc


@dataclass
class ClickSession:
    """One click session on a clip, independent of any window.

    Attributes:
        clip: the clip being clicked.
        H_by_frame: frame_idx to (3, 3) image-to-pitch homography, valid frames only.
        frames: the frames that can be clicked, ascending (those with a valid H).
        pos: index into ``frames`` of the frame on screen.
        click_px: the click on the frame on screen, full-resolution pixels, or None.
    """

    clip: ClipInfo
    H_by_frame: Mapping[int, NDArray[np.float64]]
    frames: list[int]
    pos: int = 0
    click_px: tuple[float, float] | None = None

    @classmethod
    def start(
        cls,
        clip: ClipInfo,
        homographies: Homographies,
        start_frame: int,
        previous: BallClick | None = None,
    ) -> ClickSession:
        """Session on the first valid frame at or after ``start_frame`` (else the last
        valid frame), or on an earlier click of the same clip, shown again.

        Raises:
            ValueError: if the clip has no frame with a valid homography.
        """
        H_by_frame = valid_by_frame(homographies)
        frames = sorted(H_by_frame)
        if not frames:
            raise ValueError(f"{clip.clip_id}: no frame with a valid homography")
        session = cls(clip, H_by_frame, frames)
        if previous is not None and previous.frame_idx in H_by_frame:
            session.pos = frames.index(previous.frame_idx)
            session.click_px = (previous.x_px, previous.y_px)
        else:
            later = [i for i, f in enumerate(frames) if f >= start_frame]
            session.pos = later[0] if later else len(frames) - 1
        return session

    @property
    def frame_idx(self) -> int:
        return self.frames[self.pos]

    def step(self, delta: int) -> None:
        """Move ``delta`` valid frames, clamped; a click belongs to its frame, so it
        is dropped when the frame changes."""
        pos = min(max(self.pos + delta, 0), len(self.frames) - 1)
        if pos != self.pos:
            self.pos = pos
            self.click_px = None

    def click(self, x_disp: float, y_disp: float, scale: float) -> None:
        """Record a click made on the frame shown at ``scale`` display px per image px."""
        self.click_px = (x_disp / scale, y_disp / scale)

    def pitch_xy(self) -> tuple[float, float] | None:
        """The click projected to pitch metres with the frame's homography, or None."""
        if self.click_px is None:
            return None
        xy = project_points(self.H_by_frame[self.frame_idx], np.array([self.click_px]))
        return float(xy[0, 0]), float(xy[0, 1])

    def result(self) -> BallClick | None:
        """The click to save, or None without a click."""
        if self.click_px is None:
            return None
        x, y = self.click_px
        return BallClick(self.clip.split, self.clip.clip_id, self.frame_idx, x, y)


def display_scale(width_px: int) -> float:
    """Display px per image px, so a frame fits ``DISPLAY_MAX_WIDTH_PX``."""
    return min(1.0, DISPLAY_MAX_WIDTH_PX / width_px)


def _draw(image: Image, session: ClickSession, scale: float) -> Image:
    """The frame scaled for display, with the click and a status line drawn on it."""
    h, w = image.shape[:2]
    shown = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    lines = [
        f"{session.clip.clip_id} frame {session.frame_idx} "
        f"({session.pos + 1}/{len(session.frames)} with homography)",
        "a/d: frame   click: ball   s: save   q: quit",
    ]
    if session.click_px is not None:
        cx, cy = (round(v * scale) for v in session.click_px)
        cv2.circle(shown, (cx, cy), 12, (0, 255, 255), 2)
        cv2.drawMarker(shown, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 8, 1)
        x_m, y_m = session.pitch_xy() or (float("nan"), float("nan"))
        lines.append(f"ball at x {x_m:.1f} m, y {y_m:.1f} m (pitch 105 x 68)")
    cv2.rectangle(shown, (0, 0), (shown.shape[1], 22 * len(lines) + 8), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(
            shown, line, (8, 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )
    return shown


def run_click_window(
    session: ClickSession, load: Callable[[int], Image | None]
) -> BallClick | None:
    """Show the session in an OpenCV window until the analyst saves or quits.

    Args:
        session: the session; changed in place.
        load: frame_idx to the full-resolution BGR frame, None if missing.

    Returns:
        The click on save, None on quit.
    """
    window = f"bfcv click {session.clip.clip_id}"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    scale = 1.0

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            session.click(x, y, scale)

    cv2.setMouseCallback(window, on_mouse)
    cached: tuple[int, Image | None] = (-1, None)
    try:
        while True:
            if cached[0] != session.frame_idx:
                cached = (session.frame_idx, load(session.frame_idx))
            image = cached[1]
            if image is None:
                image = np.zeros((1080, 1920, 3), dtype=np.uint8)
            scale = display_scale(image.shape[1])
            cv2.imshow(window, _draw(image, session, scale))
            key = cv2.waitKey(30) & 0xFF
            if key == KEY_NEXT:
                session.step(1)
            elif key == KEY_PREV:
                session.step(-1)
            elif key == KEY_SAVE and session.click_px is not None:
                return session.result()
            elif key in KEYS_QUIT:
                return None
    finally:
        cv2.destroyWindow(window)
