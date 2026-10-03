"""Touch annotator (B1): label the touches of one clip by hand.

``bfcv annotate <config> <clip_id>`` shows every frame of the clip with the GSR
ground-truth player boxes. The analyst sets the window that is labelled exhaustively,
steps to each first frame of contact, clicks the player and presses the body part key.

``TouchSession`` holds the state and does the arithmetic, so it is tested without a
window; ``run_annotate_window`` is the thin OpenCV loop around it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from bfcv.click import display_scale
from bfcv.interfaces import Image
from bfcv.io import ClipInfo
from bfcv.touch.config import (
    KEY_DELETE,
    KEY_JUMP_NEXT,
    KEY_JUMP_PREV,
    KEY_NEXT,
    KEY_NEXT_TOUCH,
    KEY_PLAY,
    KEY_PREV,
    KEY_PREV_TOUCH,
    KEY_QUIT,
    KEY_SAVE,
    KEY_WINDOW_END,
    KEY_WINDOW_START,
    TouchLabelConfig,
)
from bfcv.touch.gt_boxes import GtBox, box_at
from bfcv.touch.labels import TouchLabel, TouchWindow, validate_clip_labels

KEY_ESC = 27
# BGR colours of the overlay.
BOX_COLOUR, SELECTED_COLOUR, TOUCH_COLOUR = (200, 200, 200), (0, 255, 255), (255, 0, 255)

# A selection: the click in full-resolution pixels and the track id of the box it hit.
Selection = tuple[float, float, int | None]


def _order(t: TouchLabel) -> tuple[int, int]:
    return (t.frame_idx, -1 if t.track_id is None else t.track_id)


@dataclass
class TouchSession:
    """One annotation session on a clip, independent of any window.

    Attributes:
        clip: the clip being labelled.
        frames: every frame of the clip, ascending.
        boxes: frame_idx to the ground-truth player boxes of that frame.
        pos: index into ``frames`` of the frame on screen.
        start_frame, end_frame: bounds of the labelled window, None until set.
        touches: the touches so far, ascending by frame.
        selection: the clicked player on the frame on screen, not yet a touch.
        dirty: True once something changed that is not saved.
        quit_armed: True after a quit request that was held back for unsaved changes.
    """

    clip: ClipInfo
    frames: list[int]
    boxes: Mapping[int, Sequence[GtBox]]
    pos: int = 0
    start_frame: int | None = None
    end_frame: int | None = None
    touches: list[TouchLabel] = field(default_factory=list)
    selection: Selection | None = None
    dirty: bool = False
    quit_armed: bool = False

    @classmethod
    def start(
        cls,
        clip: ClipInfo,
        frames: Sequence[int],
        boxes: Mapping[int, Sequence[GtBox]],
        start_frame: int = 1,
        window: TouchWindow | None = None,
        touches: Sequence[TouchLabel] = (),
    ) -> TouchSession:
        """Session on ``start_frame`` (clamped), with earlier labels of the clip if any.

        Raises:
            ValueError: if the clip has no frames.
        """
        if not frames:
            raise ValueError(f"{clip.clip_id}: no frames")
        session = cls(clip, sorted(frames), boxes, touches=sorted(touches, key=_order))
        if window is not None:
            session.start_frame, session.end_frame = window.start_frame, window.end_frame
        session.seek(start_frame)
        return session

    @property
    def frame_idx(self) -> int:
        return self.frames[self.pos]

    def step(self, delta: int) -> None:
        """Move ``delta`` frames, clamped; a selection belongs to its frame, so it is
        dropped when the frame changes."""
        pos = min(max(self.pos + delta, 0), len(self.frames) - 1)
        if pos != self.pos:
            self.pos = pos
            self.selection = None

    def seek(self, frame_idx: int) -> None:
        """Go to the first frame at or after ``frame_idx``, else the last frame."""
        later = [i for i, f in enumerate(self.frames) if f >= frame_idx]
        self.step((later[0] if later else len(self.frames) - 1) - self.pos)

    def go_to_touch(self, direction: int) -> None:
        """Go to the next (``direction`` > 0) or previous touch frame, if there is one."""
        if direction > 0:
            ahead = [t.frame_idx for t in self.touches if t.frame_idx > self.frame_idx]
            target = min(ahead, default=None)
        else:
            behind = [t.frame_idx for t in self.touches if t.frame_idx < self.frame_idx]
            target = max(behind, default=None)
        if target is not None:
            self.seek(target)

    def set_start(self) -> None:
        """The window starts on the frame on screen."""
        self.start_frame = self.frame_idx
        self.dirty = True

    def set_end(self) -> None:
        """The window ends on the frame on screen (inclusive)."""
        self.end_frame = self.frame_idx
        self.dirty = True

    def click(self, x_disp: float, y_disp: float, scale: float) -> None:
        """Select the player under a click made at ``scale`` display px per image px."""
        x, y = x_disp / scale, y_disp / scale
        box = box_at(self.boxes.get(self.frame_idx, ()), x, y)
        self.selection = (x, y, None if box is None else box.track_id)

    def commit(self, body_part: str) -> bool:
        """Turn the selection into a touch on this frame; False without a selection.

        A touch of the same player on the same frame is replaced.
        """
        if self.selection is None:
            return False
        x, y, track_id = self.selection
        touch = TouchLabel(
            self.clip.split, self.clip.clip_id, self.frame_idx, track_id, x, y, body_part
        )
        kept = [t for t in self.touches if _order(t) != _order(touch)]
        self.touches = sorted([*kept, touch], key=_order)
        self.selection = None
        self.dirty = True
        return True

    def delete(self) -> bool:
        """Remove the touches on the frame on screen; False if there are none."""
        kept = [t for t in self.touches if t.frame_idx != self.frame_idx]
        if len(kept) == len(self.touches):
            return False
        self.touches = kept
        self.dirty = True
        return True

    def window(self) -> TouchWindow | None:
        """The labelled window, None until both bounds are set."""
        if self.start_frame is None or self.end_frame is None:
            return None
        return TouchWindow(self.clip.split, self.clip.clip_id, self.start_frame, self.end_frame)

    def result(self, body_parts: Sequence[str]) -> tuple[TouchWindow, list[TouchLabel]]:
        """The labels to save.

        Raises:
            ValueError: without a window, or if the labels are not valid
                (``bfcv.touch.labels.validate_clip_labels``).
        """
        window = self.window()
        if window is None:
            raise ValueError(f"{self.clip.clip_id}: set the window start and end first")
        validate_clip_labels(window, self.touches, body_parts)
        return window, list(self.touches)

    def request_quit(self) -> bool:
        """True if the session may close: nothing unsaved, or asked twice in a row."""
        if not self.dirty or self.quit_armed:
            return True
        self.quit_armed = True
        return False


def _point(x_px: float, y_px: float, scale: float) -> tuple[int, int]:
    return round(x_px * scale), round(y_px * scale)


def _status_lines(session: TouchSession, cfg: TouchLabelConfig, message: str) -> list[str]:
    start = "-" if session.start_frame is None else session.start_frame
    end = "-" if session.end_frame is None else session.end_frame
    here = [t for t in session.touches if t.frame_idx == session.frame_idx]
    parts = "  ".join(f"{key}: {part}" for key, part in cfg.body_part_keys.items())
    lines = [
        f"{session.clip.clip_id} frame {session.frame_idx} ({session.pos + 1}/"
        f"{len(session.frames)})  window {start} to {end}  touches {len(session.touches)}",
        f"a/d: frame   z/c: {cfg.jump_frames} frames   space: play   [ ]: window   "
        "n/p: touch   x: delete   s: save   q: quit",
        f"click: player   {parts}",
    ]
    if here:
        lines.append("touch here: " + ", ".join(f"track {t.track_id} {t.body_part}" for t in here))
    if session.selection is not None:
        track_id = session.selection[2]
        who = "no ground-truth box" if track_id is None else f"track {track_id}"
        lines.append(f"selected: {who}, press a body part key")
    if message:
        lines.append(message)
    return lines


def _draw(image: Image, session: TouchSession, cfg: TouchLabelConfig, message: str) -> Image:
    """The frame scaled for display, with boxes, touches, selection and status lines."""
    scale = display_scale(image.shape[1])
    h, w = image.shape[:2]
    shown = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    selected = None if session.selection is None else session.selection[2]
    for box in session.boxes.get(session.frame_idx, ()):
        is_selected = box.track_id == selected
        top_left = _point(box.x1_px, box.y1_px, scale)
        cv2.rectangle(
            shown,
            top_left,
            _point(box.x2_px, box.y2_px, scale),
            SELECTED_COLOUR if is_selected else BOX_COLOUR,
            2 if is_selected else 1,
        )
        cv2.putText(
            shown,
            str(box.track_id),
            (top_left[0], top_left[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            SELECTED_COLOUR if is_selected else BOX_COLOUR,
            1,
        )
    for t in session.touches:
        if t.frame_idx == session.frame_idx:
            cv2.circle(shown, _point(t.x_px, t.y_px, scale), 12, TOUCH_COLOUR, 2)
    if session.selection is not None:
        centre = _point(session.selection[0], session.selection[1], scale)
        cv2.drawMarker(shown, centre, SELECTED_COLOUR, cv2.MARKER_CROSS, 12, 1)
    lines = _status_lines(session, cfg, message)
    cv2.rectangle(shown, (0, 0), (shown.shape[1], 22 * len(lines) + 8), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(
            shown, line, (8, 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )
    return shown


def run_annotate_window(
    session: TouchSession, load: Callable[[int], Image | None], cfg: TouchLabelConfig
) -> tuple[TouchWindow, list[TouchLabel]] | None:
    """Show the session in an OpenCV window until the analyst saves or quits.

    Args:
        session: the session; changed in place.
        load: frame_idx to the full-resolution BGR frame, None if missing.
        cfg: body part keys, jump size and playback speed.

    Returns:
        The window and touches on save, None on quit.
    """
    name = f"bfcv annotate {session.clip.clip_id}"
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    scale = 1.0

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            session.click(x, y, scale)

    cv2.setMouseCallback(name, on_mouse)
    steps = {
        KEY_NEXT: 1,
        KEY_PREV: -1,
        KEY_JUMP_NEXT: cfg.jump_frames,
        KEY_JUMP_PREV: -cfg.jump_frames,
    }
    frame_ms = max(1, round(1000 / cfg.playback_fps))
    cached: tuple[int, Image | None] = (-1, None)
    playing, message = False, ""
    try:
        while True:
            if cached[0] != session.frame_idx:
                cached = (session.frame_idx, load(session.frame_idx))
            image = cached[1]
            if image is None:
                image = np.zeros((1080, 1920, 3), dtype=np.uint8)
            scale = display_scale(image.shape[1])
            cv2.imshow(name, _draw(image, session, cfg, message))
            code = cv2.waitKey(frame_ms if playing else 30) & 0xFF
            if code == 0xFF:  # no key
                if playing:
                    session.step(1)
                    playing = session.pos < len(session.frames) - 1
                continue
            key = "q" if code == KEY_ESC else chr(code)
            if key != KEY_QUIT:
                session.quit_armed = False
            was_playing, playing, message = playing, False, ""
            if key in steps:
                session.step(steps[key])
            elif key == KEY_PLAY:  # any other key pauses too
                playing = not was_playing
            elif key == KEY_WINDOW_START:
                session.set_start()
            elif key == KEY_WINDOW_END:
                session.set_end()
            elif key == KEY_NEXT_TOUCH:
                session.go_to_touch(1)
            elif key == KEY_PREV_TOUCH:
                session.go_to_touch(-1)
            elif key in cfg.body_part_keys:
                if not session.commit(cfg.body_part_keys[key]):
                    message = "click a player first"
            elif key == KEY_DELETE:
                session.delete()
            elif key == KEY_SAVE:
                try:
                    return session.result(cfg.body_parts)
                except ValueError as e:
                    message = f"not saved: {e}"
            elif key == KEY_QUIT:
                if session.request_quit():
                    return None
                message = "unsaved changes: s saves, q again quits without saving"
    finally:
        cv2.destroyWindow(name)
