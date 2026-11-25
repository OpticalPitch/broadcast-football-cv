"""E1: one full match file in, one clip and one window per set piece.

The analyst writes ``setpieces.csv`` next to the match file: one row per corner and
direct free kick, with ``time_s`` (the dead-ball moment, seconds from the start of the
file) and ``action_class``. Seconds appear in this file only; they become the anchor
frame of the file at its own rate on reading. Each set piece is one clip, cut by
``bfcv.video.plan_clips`` from its anchor frame (frame 1 of the clip) to the end of the
main-camera shot that holds it, and one window in the format of the touch labels
(``bfcv.touch.labels.WINDOW_COLUMNS``), so every run kind of the chain takes it as it
takes a labelled clip. A clip table (``CLIP_COLUMNS``) next to it names each clip's
split and action class; a config whose ``cohort`` section names it (``clips`` and
``frames_dir``) runs on these clips in place of the SoccerNet cohort.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from pathlib import Path

import pandas as pd

from bfcv.io import ClipInfo
from bfcv.touch.labels import WINDOW_COLUMNS, TouchWindow
from bfcv.video import VIDEO_SPLIT, VideoClip, clip_info

SETPIECE_COLUMNS = ("time_s", "action_class")
CLIP_COLUMNS = ["split", "clip_id", "action_class"]
SETPIECE_ACTIONS = ("Corner", "Direct free-kick")


@dataclass(frozen=True)
class SetPiece:
    """One row of ``setpieces.csv``.

    Attributes:
        setpiece_id: ``<match>-sp<number>``, numbered by time from 1; the clip id of
            every table.
        time_s: the dead-ball moment, seconds from the start of the file.
        action_class: ``Corner`` or ``Direct free-kick``.
    """

    setpiece_id: str
    time_s: float
    action_class: str


def load_setpieces(path: Path, match: str) -> list[SetPiece]:
    """The set pieces of a match, ascending by time.

    Raises:
        ValueError: on a bad match name, a missing column, an empty file, a time that is
            negative, not finite or given twice, or an unknown action class.
    """
    if not match or any(bad in match for bad in ("__", "/")):
        raise ValueError(f"match name must be non-empty without '__' or '/': {match!r}")
    df = pd.read_csv(path)
    missing = [c for c in SETPIECE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df.empty:
        raise ValueError(f"{path}: no set piece")
    times = pd.to_numeric(df["time_s"], errors="coerce")
    bad = df.loc[~times.map(math.isfinite) | (times < 0), "time_s"].tolist()
    if bad:
        raise ValueError(f"{path}: time_s must be a finite number >= 0: {bad}")
    if times.duplicated().any():
        raise ValueError(f"{path}: time_s given twice: {times[times.duplicated()].tolist()}")
    actions = df["action_class"].astype(str)
    unknown = sorted(set(actions) - set(SETPIECE_ACTIONS))
    if unknown:
        raise ValueError(f"{path}: action_class must be one of {SETPIECE_ACTIONS}: {unknown}")
    rows = sorted(zip(times.tolist(), actions.tolist(), strict=True))
    width = max(2, len(str(len(rows))))
    return [
        SetPiece(f"{match}-sp{i:0{width}d}", float(t), a) for i, (t, a) in enumerate(rows, start=1)
    ]


def anchor_frame(time_s: float, fps: float) -> int:
    """1-based frame of the file at ``time_s``, rounded as ``bfcv.video.frame_range``."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    return round(time_s * fps) + 1


def setpiece_clips(setpieces: Sequence[SetPiece], file: Path, fps: float) -> list[VideoClip]:
    """One video clip per set piece, anchored on its dead-ball frame.

    Args:
        setpieces: from ``load_setpieces``.
        file: the match file, relative to ``VIDEO_LOCAL_DIR``.
        fps: frame rate of the file (``bfcv.video.probe``), not the rate the clips are
            written at.
    """
    return [
        VideoClip(
            clip_id=s.setpiece_id,
            file=file,
            start_s=0.0,
            end_s=None,
            action_class=s.action_class,
            anchor_frame=anchor_frame(s.time_s, fps),
        )
        for s in setpieces
    ]


def setpiece_window(clip_id: str, n_frames: int, length: int) -> TouchWindow:
    """The window of a set piece clip: from its frame 1, the dead ball, for ``length``
    frames, cut at the end of the clip, which is the end of its main-camera shot.

    Args:
        clip_id: the set piece.
        n_frames: frames written for the clip (``bfcv.video.extract_frame_range``).
        length: window length in frames of the clip.
    """
    if n_frames < 1 or length < 1:
        raise ValueError(f"{clip_id}: n_frames and length must be at least 1")
    return TouchWindow(VIDEO_SPLIT, clip_id, 1, min(length, n_frames))


def write_windows(path: Path, windows: Sequence[TouchWindow]) -> None:
    """Write the windows as a window file (``WINDOW_COLUMNS``), sorted by clip."""
    rows = sorted(windows, key=lambda w: (w.split, w.clip_id))
    if len({w.clip_id for w in rows}) != len(rows):
        raise ValueError("a clip has two windows")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([astuple(w) for w in rows], columns=WINDOW_COLUMNS).to_csv(path, index=False)


def write_clip_table(path: Path, clips: Sequence[VideoClip]) -> None:
    """Write the clips as a clip table (``CLIP_COLUMNS``), sorted by clip."""
    rows = sorted(((c.split, c.clip_id, c.action_class) for c in clips), key=lambda r: r[:2])
    if len({r[1] for r in rows}) != len(rows):
        raise ValueError("a clip is named twice")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=CLIP_COLUMNS).to_csv(path, index=False)


def load_clip_table(path: Path, frames_dir: Path) -> list[ClipInfo]:
    """The clips of a clip table, their frames under ``<frames_dir>/<clip_id>``, sorted
    by clip; frame 1 of each is its anchor (``bfcv.video.clip_info``).

    Raises:
        FileNotFoundError: if the table is missing.
        ValueError: on a missing column or a clip named twice.
    """
    if not path.is_file():
        raise FileNotFoundError(f"no clip table: {path}")
    df = pd.read_csv(path, dtype=str)
    missing = [c for c in CLIP_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df["clip_id"].duplicated().any():
        raise ValueError(f"{path}: a clip is named twice")
    return [
        clip_info(
            VideoClip(r.clip_id, Path(), 0.0, None, r.action_class, r.split),
            frames_dir / r.clip_id,
        )
        for r in df.sort_values("clip_id").itertuples(index=False)
    ]
