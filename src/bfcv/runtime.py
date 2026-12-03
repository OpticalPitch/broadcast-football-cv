"""How a pilot run gets its results, never what they are (perf branch, 2026-12-02).

A ``team_review`` config's optional ``runtime:`` section. Every setting here only changes
how fast a run is, never a box, a label or an exported number:

- ``video_reader``: ``seek`` (the default) seeks across long gaps and gives the same
  frames, bit for bit, or falls back to ``sequential`` where it cannot tell a frame's index
  exactly (``bfcv.frame_reader``). ``sequential`` decodes every frame from the start of
  the video (``soccertrack.iter_frames``), the reference the runs before 2026-12-02 used.
  Club pilot 118578 on an M5 Pro (MPS), cold: 1894 s sequential, 1404 s seek, every
  analytical output identical (``tools/bench_pilot.py compare``).
- ``tile_batch``: the detector's tiles per forward call; 1 (the default) runs one call
  per tile. 5 gave bit-identical boxes on MPS but no gain (RF-DETR M at 1120 px is bound
  by its compute, not by calls), so it stays off; on another backend check parity first.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from bfcv.frame_reader import READERS


@dataclass(frozen=True)
class RuntimeConfig:
    """A ``team_review`` config's ``runtime:`` section (see the module docstring)."""

    video_reader: str = "seek"
    tile_batch: int = 1

    KEYS = frozenset({"video_reader", "tile_batch"})

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> RuntimeConfig:
        d = d or {}
        if unknown := sorted(set(d) - cls.KEYS):
            raise ValueError(f"runtime: unknown keys {unknown}; known: {sorted(cls.KEYS)}")
        cfg = cls(
            video_reader=str(d.get("video_reader", cls.video_reader)),
            tile_batch=int(d.get("tile_batch", cls.tile_batch)),
        )
        if cfg.video_reader not in READERS:
            raise ValueError(f"runtime.video_reader: one of {READERS}, got {cfg.video_reader!r}")
        if cfg.tile_batch < 1:
            raise ValueError(f"runtime.tile_batch: at least 1, got {cfg.tile_batch}")
        return cfg
