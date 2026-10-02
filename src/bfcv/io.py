"""SoccerNet GSR clip access: dataset root, set-piece discovery, labels and frames.

Ported in Step 0, cut point 2, from the thesis ``discover_setpiece_clips`` and
``load_frame`` (``scripts/_pipeline_core.py``) and the label parsing in
``run_optimized_clip`` (``scripts/run_optimized_pipeline.py``), both @ ``v1.0-thesis``.

A clip is a directory ``<gsr_root>/<split>/SNGS-*`` with ``Labels-GameState.json``
and the frames as ``img1/000001.jpg``, ... Frame indices are 1-based.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
from dotenv import load_dotenv

from bfcv.interfaces import Image

LABELS_FILE = "Labels-GameState.json"
FRAMES_DIR = "img1"
ENV_VAR = "SOCCERNET_LOCAL_DIR"
# Columns of the analyst ball click file (A2 fallback), one row per clip.
CLICK_COLUMNS = ["split", "clip_id", "frame_idx", "x_px", "y_px"]


@dataclass(frozen=True)
class OutputPaths:
    """Where ``run`` writes the stage outputs and ``eval`` reads them, relative to the
    repo root. Read from the ``outputs`` section of an experiment config.
    """

    detections: Path
    ball_positions: Path
    pitch_control: Path
    ball_track: Path | None = None  # A2 per-frame ball track, only if the config has one

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> OutputPaths:
        track = d.get("ball_track")
        return cls(
            detections=Path(d["detections"]),
            ball_positions=Path(d["ball_positions"]),
            pitch_control=Path(d["pitch_control"]),
            ball_track=None if track is None else Path(track),
        )

    def all(self) -> list[Path]:
        paths = [self.detections, self.ball_positions, self.pitch_control]
        return paths if self.ball_track is None else [*paths, self.ball_track]


@dataclass(frozen=True)
class ClipInfo:
    """One SoccerNet GSR clip.

    Attributes:
        split: dataset split (``train``, ``valid``, ``test``, ``challenge``).
        clip_id: clip directory name, e.g. ``SNGS-021``.
        clip_path: path to the clip directory.
        action_class: annotated action, e.g. ``Corner``.
        action_position: annotated action position (frame index, 375 if missing).
    """

    split: str
    clip_id: str
    clip_path: Path
    action_class: str
    action_position: int


def gsr_root(env_file: Path | None = None) -> Path:
    """Return the ``gamestate-2024`` directory under ``SOCCERNET_LOCAL_DIR``.

    Args:
        env_file: ``.env`` file to load first; variables already set in the
            environment win. None searches upwards from the working directory.

    Raises:
        RuntimeError: if the variable is unset or the directory does not exist.
    """
    load_dotenv(env_file)
    base = os.environ.get(ENV_VAR)
    if not base:
        raise RuntimeError(f"{ENV_VAR} is not set; add it to .env")
    root = Path(base) / "gamestate-2024"
    if not root.is_dir():
        raise RuntimeError(f"SoccerNet GSR data not found at {root}")
    return root


def discover_setpiece_clips(
    root: Path, splits: Sequence[str], actions: Sequence[str]
) -> list[ClipInfo]:
    """List the clips whose ``action_class`` is in ``actions``.

    Order follows ``splits``, then clip directory name. Clips with a missing or
    unreadable label file are skipped, as in the thesis.

    Args:
        root: the ``gamestate-2024`` directory.
        splits: split subdirectories to walk, in order.
        actions: action classes to keep.
    """
    clips: list[ClipInfo] = []
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for clip_dir in sorted(split_dir.glob("SNGS-*")):
            label_path = clip_dir / LABELS_FILE
            if not label_path.is_file():
                continue
            try:
                with open(label_path) as f:
                    info = json.load(f)["info"]
            except Exception:
                continue
            if info.get("action_class") in actions:
                clips.append(
                    ClipInfo(
                        split=split,
                        clip_id=clip_dir.name,
                        clip_path=clip_dir,
                        action_class=info["action_class"],
                        action_position=int(info.get("action_position", 375)),
                    )
                )
    return clips


def load_labels(clip_path: Path) -> dict[str, Any]:
    """Read a clip's ``Labels-GameState.json``."""
    with open(clip_path / LABELS_FILE) as f:
        return json.load(f)


def frame_image_ids(labels: Mapping[str, Any]) -> dict[int, Any]:
    """Map frame index to ``image_id`` for every ``.jpg`` entry in ``labels['images']``.

    The frame index is parsed from the file name (``000017.jpg`` -> 17). The value
    is None for entries without an ``image_id``; callers skip those frames.
    """
    return {
        int(img["file_name"].replace(".jpg", "").lstrip("0") or "0"): img.get("image_id")
        for img in labels["images"]
        if img.get("file_name", "").endswith(".jpg")
    }


def frame_path(clip_path: Path, frame_idx: int) -> Path:
    """Path of a frame's JPEG."""
    return clip_path / FRAMES_DIR / f"{frame_idx:06d}.jpg"


def load_frame(clip_path: Path, frame_idx: int) -> Image | None:
    """Read one frame as an (H, W, 3) uint8 BGR image, or None if the file is missing."""
    path = frame_path(clip_path, frame_idx)
    if not path.is_file():
        return None
    return cv2.imread(str(path))


class ClipFrames(Mapping[int, Image]):
    """Lazy ``frame_idx -> image`` mapping over a clip's JPEGs.

    Every lookup decodes the file again, so a stage can take all frames of a clip
    without holding them in memory. JPEG decoding is deterministic, so a frame read
    twice is bit-identical.
    """

    def __init__(self, clip_path: Path) -> None:
        self._clip_path = clip_path

    def __getitem__(self, frame_idx: int) -> Image:
        image = load_frame(self._clip_path, frame_idx)
        if image is None:
            raise KeyError(frame_idx)
        return image

    def __iter__(self) -> Iterator[int]:
        return iter(self._frame_indices())

    def __len__(self) -> int:
        return len(self._frame_indices())

    def _frame_indices(self) -> list[int]:
        return sorted(int(p.stem) for p in (self._clip_path / FRAMES_DIR).glob("*.jpg"))


@dataclass(frozen=True)
class BallClick:
    """One analyst click on the resting ball, the A2 fallback for a clip without one.

    Attributes:
        split: dataset split of the clip.
        clip_id: clip directory name, e.g. ``SNGS-067``.
        frame_idx: frame the click was made on; it has a valid homography.
        x_px, y_px: the click in full-resolution image pixels.
    """

    split: str
    clip_id: str
    frame_idx: int
    x_px: float
    y_px: float


def load_ball_clicks(path: Path) -> dict[str, BallClick]:
    """Clicks by ``clip_id``; a missing file means no clicks yet."""
    if not path.is_file():
        return {}
    df = pd.read_csv(path, dtype={"split": str, "clip_id": str})
    return {
        str(r.clip_id): BallClick(
            str(r.split), str(r.clip_id), int(r.frame_idx), float(r.x_px), float(r.y_px)
        )
        for r in df[CLICK_COLUMNS].itertuples(index=False)
    }


def save_ball_click(path: Path, click: BallClick) -> None:
    """Add ``click`` to the click file, replacing an earlier click on the same clip."""
    clicks = load_ball_clicks(path)
    clicks[click.clip_id] = click
    rows = sorted(clicks.values(), key=lambda c: (c.split, c.clip_id))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [[c.split, c.clip_id, c.frame_idx, c.x_px, c.y_px] for c in rows], columns=CLICK_COLUMNS
    ).to_csv(path, index=False)
