"""Hand labels of ball touches (B1): one window per clip and one row per touch.

A clip is labelled exhaustively inside its window (set-piece kick until the ball is
dead, out of view or the clip ends), so a detection inside the window that matches no
label is a false positive. A clip with a window and no touch is labelled; a clip
without a window is not labelled yet. Frame indices are 1-based.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple, dataclass
from pathlib import Path

import pandas as pd

WINDOW_COLUMNS = ["split", "clip_id", "start_frame", "end_frame"]
TOUCH_COLUMNS = ["split", "clip_id", "frame_idx", "track_id", "x_px", "y_px", "body_part"]


@dataclass(frozen=True)
class TouchWindow:
    """The frames of a clip that are labelled exhaustively.

    Attributes:
        split: dataset split of the clip.
        clip_id: clip directory name, e.g. ``SNGS-050``.
        start_frame, end_frame: first and last labelled frame, inclusive.
    """

    split: str
    clip_id: str
    start_frame: int
    end_frame: int


@dataclass(frozen=True)
class TouchLabel:
    """One ball touch.

    Attributes:
        split: dataset split of the clip.
        clip_id: clip directory name.
        frame_idx: first frame of contact.
        track_id: GSR ground-truth track id of the player, None if the click hit no
            ground-truth box (e.g. a referee).
        x_px, y_px: the analyst's click on the player, full-resolution image pixels.
        body_part: one of the config's body parts, e.g. ``foot``.
    """

    split: str
    clip_id: str
    frame_idx: int
    track_id: int | None
    x_px: float
    y_px: float
    body_part: str


def _touch_order(t: TouchLabel) -> tuple[str, str, int, int]:
    return (t.split, t.clip_id, t.frame_idx, -1 if t.track_id is None else t.track_id)


def load_windows(path: Path) -> dict[str, TouchWindow]:
    """Windows by ``clip_id``; a missing file means no labelled clip yet."""
    if not path.is_file():
        return {}
    df = pd.read_csv(path, dtype={"split": str, "clip_id": str})
    return {
        str(r.clip_id): TouchWindow(
            str(r.split), str(r.clip_id), int(r.start_frame), int(r.end_frame)
        )
        for r in df[WINDOW_COLUMNS].itertuples(index=False)
    }


def load_touches(path: Path) -> dict[str, list[TouchLabel]]:
    """Touches by ``clip_id``, ascending by frame; clips without a touch are absent."""
    if not path.is_file():
        return {}
    df = pd.read_csv(
        path, dtype={"split": str, "clip_id": str, "track_id": "Int64", "body_part": str}
    )
    touches: dict[str, list[TouchLabel]] = {}
    for r in df[TOUCH_COLUMNS].itertuples(index=False):
        touches.setdefault(str(r.clip_id), []).append(
            TouchLabel(
                str(r.split),
                str(r.clip_id),
                int(r.frame_idx),
                None if pd.isna(r.track_id) else int(r.track_id),
                float(r.x_px),
                float(r.y_px),
                str(r.body_part),
            )
        )
    return {clip_id: sorted(rows, key=_touch_order) for clip_id, rows in touches.items()}


def validate_clip_labels(
    window: TouchWindow, touches: Sequence[TouchLabel], body_parts: Sequence[str]
) -> None:
    """Check one clip's labels.

    Raises:
        ValueError: on an empty window, a touch of another clip or outside the window,
            an unknown body part, or two touches of one player on one frame.
    """
    if window.start_frame > window.end_frame:
        raise ValueError(
            f"{window.clip_id}: start_frame {window.start_frame} is after "
            f"end_frame {window.end_frame}"
        )
    seen: set[tuple[int, int | None]] = set()
    for t in touches:
        if (t.split, t.clip_id) != (window.split, window.clip_id):
            raise ValueError(f"{window.clip_id}: touch of another clip ({t.clip_id})")
        if not window.start_frame <= t.frame_idx <= window.end_frame:
            raise ValueError(
                f"{window.clip_id}: touch on frame {t.frame_idx} is outside the window "
                f"{window.start_frame} to {window.end_frame}"
            )
        if t.body_part not in body_parts:
            raise ValueError(f"{window.clip_id}: unknown body part {t.body_part!r}")
        key = (t.frame_idx, t.track_id)
        if key in seen:
            raise ValueError(
                f"{window.clip_id}: duplicate touch on frame {t.frame_idx}, track {t.track_id}"
            )
        seen.add(key)


def save_clip_labels(
    windows_path: Path,
    touches_path: Path,
    window: TouchWindow,
    touches: Sequence[TouchLabel],
    body_parts: Sequence[str],
) -> None:
    """Write one clip's window and touches, replacing its earlier labels.

    Raises:
        ValueError: if the labels are not valid (``validate_clip_labels``); nothing is
            written then.
    """
    validate_clip_labels(window, touches, body_parts)
    windows = load_windows(windows_path)
    windows[window.clip_id] = window
    by_clip = load_touches(touches_path)
    by_clip[window.clip_id] = list(touches)
    window_rows = sorted(windows.values(), key=lambda w: (w.split, w.clip_id))
    touch_rows = sorted((t for rows in by_clip.values() for t in rows), key=_touch_order)

    windows_path.parent.mkdir(parents=True, exist_ok=True)
    touches_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([astuple(w) for w in window_rows], columns=WINDOW_COLUMNS).to_csv(
        windows_path, index=False
    )
    df = pd.DataFrame([astuple(t) for t in touch_rows], columns=TOUCH_COLUMNS)
    df["track_id"] = df["track_id"].astype("Int64")
    df.to_csv(touches_path, index=False)
