"""Shots stage: camera shots of a run on its processed frames (``docs/plans/ACTIVE.md``,
step 1.2).

Cuts are found on every decoded frame at the native rate with ``bfcv.shots.detect_shots``
and the owner's settings (cut thresholds and main-camera rule, 2026-11-21), then mapped
onto the processed frames of the ingest stage's ``frames`` table: a processed frame
belongs to the shot that holds its ``source_frame``. A shot that holds no processed frame
(a flash of one or two frames between processed frames) is dropped; the frames on either
side still fall in different shots, so nothing is bridged across a cut.

Shot types: ``main_wide`` when the main-camera rule holds; ``close`` when the median
player box is taller than the rule's upper bound; ``other`` otherwise (short shots,
crowd, graphics); ``unknown`` when the rule sets no criterion. ``live_candidate`` is
``main_wide``: replays filmed by the main camera are not told apart (risk 5 of the plan).

The box signals need a player detector. The optional ``detector`` parameter names local
weights pinned by SHA-256 and the Ultralytics adapter (``bfcv.detection``, AGPL) is
imported only when it is set. Module-level imports are core dependencies only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv import registry
from bfcv.engine import schema
from bfcv.engine.run import EngineError, Stage, StageContext
from bfcv.shots import (
    CutConfig,
    MainCameraConfig,
    PlayerHeights,
    Shot,
    ShotConfig,
    detect_shots,
)

DETECTOR_KEYS = frozenset(
    {"weights", "sha256", "classes", "conf", "imgsz", "augment", "agnostic_nms"}
)
DEVICES = ("auto", "cpu", "mps", "cuda")


def _exact_keys(section: str, d: Any, expected: frozenset[str]) -> None:
    if not isinstance(d, Mapping):
        raise EngineError(f"{section} must be a mapping")
    missing, unknown = sorted(expected - set(d)), sorted(set(d) - expected)
    if missing or unknown:
        raise EngineError(f"{section}: missing keys {missing}, unknown keys {unknown}")


def _field_names(cls: type) -> frozenset[str]:
    return frozenset(f.name for f in fields(cls))


def check_params(params: Mapping[str, Any]) -> None:
    """Raises ``EngineError`` (or ``ValueError`` from ``bfcv.shots``) on a missing or
    unknown key, a bad value, or a main-camera rule on boxes without a detector."""
    _exact_keys("cut", params.get("cut"), _field_names(CutConfig))
    _exact_keys("main_camera", params.get("main_camera"), _field_names(MainCameraConfig))
    cfg = ShotConfig.from_dict(params)
    detector = params.get("detector")
    if detector is not None:
        _exact_keys("detector", detector, DETECTOR_KEYS)
    if cfg.main_camera.needs_boxes and detector is None:
        raise EngineError("the main-camera rule uses player boxes: set a detector")


def weights(params: Mapping[str, Any]) -> tuple[str, ...]:
    detector = params.get("detector")
    return () if detector is None else (str(detector["sha256"]).lower(),)


def shot_type(shot: Shot, cfg: ShotConfig) -> str:
    """The contract's shot type of one shot of ``detect_shots`` (module docstring)."""
    rule = cfg.main_camera
    if rule.green_share_min is None and not rule.needs_boxes:
        return "unknown"
    if shot.main_camera:
        return "main_wide"
    if rule.box_height_hi is not None and shot.box_height > rule.box_height_hi:
        return "close"
    return "other"


def _nullable(value: float) -> float | None:
    return None if math.isnan(value) else value


def shots_table(
    run_id: str, frames: pd.DataFrame, shots: Sequence[Shot], cfg: ShotConfig
) -> pd.DataFrame:
    """The ``shots`` table: the shots of the decoded file on the processed frames.

    Args:
        frames: the ingest stage's ``frames`` table.
        shots: the file's shots, 1-based decoded frames, covering every decoded frame.

    Raises:
        EngineError: if the shots do not reach the last processed frame.
    """
    source = frames["source_frame"].to_numpy()
    if len(source) and shots[-1].last_frame < int(source.max()) + 1:
        raise EngineError(
            f"shots end at decoded frame {shots[-1].last_frame}, the frames table "
            f"reaches {int(source.max()) + 1}: the decoder gave fewer frames than ingest"
        )
    numbers = frames["frame"].to_numpy()
    rows = []
    for shot in shots:
        # 1-based decoded frames first..last are 0-based source frames first-1..last-1.
        lo = int(np.searchsorted(source, shot.first_frame - 1, side="left"))
        hi = int(np.searchsorted(source, shot.last_frame - 1, side="right"))
        if hi <= lo:
            continue
        kind = shot_type(shot, cfg)
        rows.append(
            {
                "run_id": run_id,
                "shot_id": len(rows),
                "first_frame": int(numbers[lo]),
                "last_frame": int(numbers[hi - 1]),
                "first_source_frame": shot.first_frame - 1,
                "last_source_frame": shot.last_frame - 1,
                "shot_type": kind,
                "live_candidate": kind == "main_wide",
                "green_share": shot.green_share,
                "box_height_share": _nullable(shot.box_height),
                "n_boxes": _nullable(shot.n_boxes),
            }
        )
    if not rows:
        return schema.empty_table("shots")
    table = pd.DataFrame(rows)
    for col in ("box_height_share", "n_boxes"):
        table[col] = table[col].astype("float64")
    return table


def torch_device(device: str) -> str:
    """``auto`` as the best device torch has here: CUDA, then MPS, then CPU."""
    if device not in DEVICES:
        raise EngineError(f"device must be one of {DEVICES}, got {device!r}")
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def player_heights(detector: Mapping[str, Any], device: str) -> PlayerHeights:
    """Player box heights in pixels of one frame, from the pinned local weights."""
    # The Ultralytics adapter (AGPL); imported only when a detector is configured.
    from bfcv.detection import UltralyticsDetector, YoloPredictConfig

    path = registry.pinned_weights(Path(str(detector["weights"])).expanduser(), detector["sha256"])
    model = UltralyticsDetector.from_weights(
        path, YoloPredictConfig.from_dict(detector, torch_device(device))
    )

    def heights(image: np.ndarray) -> np.ndarray:
        boxes = model.detect(image, 0).bbox_xyxy_px
        return boxes[:, 3] - boxes[:, 1]

    return heights


def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    cfg = ShotConfig.from_dict(ctx.params)
    detector = ctx.params.get("detector")
    heights = None if detector is None else player_heights(detector, ctx.device)
    shots = detect_shots(ctx.video, cfg, heights)
    return {"shots": shots_table(ctx.run_id, ctx.table("frames"), shots, cfg)}


SHOTS = Stage(
    name="shots",
    version="1",
    outputs=("shots",),
    run=run,
    needs=("ingest",),
    keys=frozenset({"cut", "main_camera", "detector"}),
    weights=weights,
    check=check_params,
)
