"""Config of the touch labels (B1), loaded from ``configs/<name>.yaml``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Keys of ``bfcv annotate`` that a body part cannot take.
KEY_NEXT, KEY_PREV = "d", "a"
KEY_JUMP_NEXT, KEY_JUMP_PREV = "c", "z"
KEY_PLAY = " "
KEY_WINDOW_START, KEY_WINDOW_END = "[", "]"
KEY_DELETE = "x"
KEY_NEXT_TOUCH, KEY_PREV_TOUCH = "n", "p"
KEY_SAVE, KEY_QUIT = "s", "q"
RESERVED_KEYS = frozenset(
    {
        KEY_NEXT,
        KEY_PREV,
        KEY_JUMP_NEXT,
        KEY_JUMP_PREV,
        KEY_PLAY,
        KEY_WINDOW_START,
        KEY_WINDOW_END,
        KEY_DELETE,
        KEY_NEXT_TOUCH,
        KEY_PREV_TOUCH,
        KEY_SAVE,
        KEY_QUIT,
    }
)


@dataclass(frozen=True)
class TouchLabelConfig:
    """Where the touch labels live and how ``bfcv annotate`` behaves.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        touches: touch file (``bfcv.touch.labels.TOUCH_COLUMNS``), relative to the repo
            root. A missing file means no labels yet.
        windows: window file (``bfcv.touch.labels.WINDOW_COLUMNS``), relative to the
            repo root.
        body_part_keys: annotator key to body part, e.g. ``f`` to ``foot``.
        jump_frames: frames moved by the jump keys.
        playback_fps: frames per second during playback (clips are 25 fps).
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    touches: Path
    windows: Path
    body_part_keys: Mapping[str, str]
    jump_frames: int
    playback_fps: float

    @property
    def body_parts(self) -> tuple[str, ...]:
        return tuple(self.body_part_keys.values())

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> TouchLabelConfig:
        t = d["touch_labels"]
        keys = {str(k): str(v) for k, v in t["body_part_keys"].items()}
        for key in keys:
            if len(key) != 1:
                raise ValueError(f"body_part_keys: key {key!r} must be one character")
            if key in RESERVED_KEYS:
                raise ValueError(f"body_part_keys: key {key!r} is reserved by the annotator")
        if len(set(keys.values())) != len(keys):
            raise ValueError("body_part_keys: a body part is listed twice")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            touches=Path(t["touches"]),
            windows=Path(t["windows"]),
            body_part_keys=keys,
            jump_frames=int(t["jump_frames"]),
            playback_fps=float(t["playback_fps"]),
        )


def load_touch_label_config(path: Path) -> TouchLabelConfig:
    """Read a touch label config YAML."""
    with open(path) as f:
        return TouchLabelConfig.from_dict(path.stem, yaml.safe_load(f))
