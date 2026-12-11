"""Detection stage: boxes of people and the ball on every processed frame
(``docs/plans/ACTIVE.md``, step 1.3).

One detector, an *arm*, per run. Its parameters name the backend, the local weights
pinned by SHA-256, the map from model class ids to contract classes and a score floor.
Every box from the floor up is written with its raw score, so an operating threshold is
chosen downstream (on development data, ``bfcv.engine.bench_detection``) and changing it
never reruns the detector.

Backends, each behind its adapter and imported only when an arm uses it:

- ``rfdetr``: ``bfcv.detection_rfdetr`` (Apache 2.0, optional group ``rfdetr``). One
  forward pass gives every class; ``agnostic_nms_iou`` merges a person the model returns
  under two classes (a player and a goalkeeper box on one person).
- ``ultralytics``: ``bfcv.detection`` (AGPL, optional group ``research``). One pass per
  entry of ``passes``, each with its own model classes, test-time augmentation and NMS
  (Soccana's person and ball lines in the thesis chain).

``weights`` is a path; ``~`` and environment variables are expanded, e.g.
``$RFDETR_WEIGHTS_DIR/rf-detr-medium.pth``. The file must exist and have the pinned hash:
nothing is downloaded.

Frames are read through the ingest stage's ``frames`` table (decoded, 1-based
``source_frame + 1`` for the reader) and each takes the ``shot_id`` of the shot that holds
it. Module-level imports are core dependencies only.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv import registry
from bfcv.engine import schema
from bfcv.engine.run import EngineError, Stage, StageContext
from bfcv.engine.shots import torch_device
from bfcv.interfaces import Detections, Image

BACKENDS = ("rfdetr", "ultralytics")
ARM_KEYS = frozenset(
    {
        "backend",
        "weights",
        "sha256",
        "class_names",
        "score_floor",
        "resolution",
        "agnostic_nms_iou",
        "imgsz",
        "passes",
    }
)
# Keys only one backend takes.
_RFDETR_ONLY = frozenset({"resolution", "agnostic_nms_iou"})
_ULTRALYTICS_ONLY = frozenset({"imgsz", "passes"})
PASS_KEYS = frozenset({"classes", "augment", "agnostic_nms"})
READERS = ("sequential", "seek")

# Model class ids to contract class, as one detector answers.
ClassNames = Mapping[int, str]
# Detections of one BGR image, class ids the model's own.
FrameDetector = Callable[[Image], Detections]


@dataclass(frozen=True)
class UltralyticsPass:
    """One ``YOLO.predict`` call per image: the model classes it keeps, test-time
    augmentation and class-agnostic NMS."""

    classes: tuple[int, ...]
    augment: bool
    agnostic_nms: bool


@dataclass(frozen=True)
class Arm:
    """One detector of the stage (module docstring).

    Attributes:
        backend: ``rfdetr`` or ``ultralytics``.
        weights: the weight file's path as written (expanded by ``weights_path``).
        sha256: the file's pinned SHA-256, lower-case.
        class_names: model class id to contract class (``schema.DETECTION_CLASSES``);
            boxes of other model classes are dropped.
        score_floor: boxes under this raw score are not kept, in [0, 1).
        resolution: RF-DETR's square input size, None for the checkpoint's own.
        agnostic_nms_iou: RF-DETR: merge boxes of different classes over this IoU,
            None for none.
        imgsz: Ultralytics' inference size.
        passes: Ultralytics' predict calls; one with every mapped class when not set.
    """

    backend: str
    weights: str
    sha256: str
    class_names: Mapping[int, str]
    score_floor: float
    resolution: int | None = None
    agnostic_nms_iou: float | None = None
    imgsz: int | None = None
    passes: tuple[UltralyticsPass, ...] = ()

    @classmethod
    def from_dict(cls, d: Any) -> Arm:
        """Raises ``EngineError`` on a missing, unknown or bad key."""
        if not isinstance(d, Mapping):
            raise EngineError("arm must be a mapping")
        if unknown := sorted(set(d) - ARM_KEYS):
            raise EngineError(f"arm: unknown keys {unknown}; known: {sorted(ARM_KEYS)}")
        for key in ("backend", "weights", "sha256", "class_names", "score_floor"):
            if key not in d:
                raise EngineError(f"arm: {key} is required")
        backend = str(d["backend"])
        if backend not in BACKENDS:
            raise EngineError(f"arm: backend must be one of {BACKENDS}, got {backend!r}")
        other = _ULTRALYTICS_ONLY if backend == "rfdetr" else _RFDETR_ONLY
        if wrong := sorted(other & set(d)):
            raise EngineError(f"arm: {wrong} do not apply to backend {backend}")
        sha = str(d["sha256"]).lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise EngineError("arm: sha256 must be 64 hex characters")
        raw_names = d["class_names"]
        if not isinstance(raw_names, Mapping) or not raw_names:
            raise EngineError("arm: class_names must map model class ids to contract classes")
        names = {int(k): str(v) for k, v in raw_names.items()}
        if bad := sorted(set(names.values()) - set(schema.DETECTION_CLASSES)):
            raise EngineError(f"arm: classes {bad} are not in {list(schema.DETECTION_CLASSES)}")
        floor = float(d["score_floor"])
        if not 0 <= floor < 1:
            raise EngineError(f"arm: score_floor must be in [0, 1), got {floor}")
        resolution = d.get("resolution")
        nms_iou = d.get("agnostic_nms_iou")
        if nms_iou is not None and not 0 < float(nms_iou) <= 1:
            raise EngineError(f"arm: agnostic_nms_iou must be in (0, 1], got {nms_iou}")
        imgsz = d.get("imgsz")
        if backend == "ultralytics" and imgsz is None:
            raise EngineError("arm: imgsz is required for backend ultralytics")
        passes = tuple(_pass(p, names) for p in d.get("passes") or ())
        return cls(
            backend=backend,
            weights=str(d["weights"]),
            sha256=sha,
            class_names=names,
            score_floor=floor,
            resolution=None if resolution is None else int(resolution),
            agnostic_nms_iou=None if nms_iou is None else float(nms_iou),
            imgsz=None if imgsz is None else int(imgsz),
            passes=passes,
        )

    def ultralytics_passes(self) -> tuple[UltralyticsPass, ...]:
        """The passes as configured, or one over every mapped class."""
        return self.passes or (UltralyticsPass(tuple(sorted(self.class_names)), False, False),)


def _pass(d: Any, names: Mapping[int, str]) -> UltralyticsPass:
    if not isinstance(d, Mapping) or set(d) != PASS_KEYS:
        raise EngineError(f"arm: each pass needs exactly the keys {sorted(PASS_KEYS)}")
    classes = tuple(int(c) for c in d["classes"])
    if not classes or set(classes) - set(names):
        raise EngineError(f"arm: pass classes must be mapped in class_names: {classes}")
    return UltralyticsPass(classes, bool(d["augment"]), bool(d["agnostic_nms"]))


def check_params(params: Mapping[str, Any]) -> None:
    """Raises ``EngineError`` on a bad arm or reader."""
    if "arm" not in params:
        raise EngineError("detect: arm is required")
    Arm.from_dict(params["arm"])
    reader = params.get("reader", "seek")
    if reader not in READERS:
        raise EngineError(f"detect: reader must be one of {READERS}, got {reader!r}")


def weights(params: Mapping[str, Any]) -> tuple[str, ...]:
    return (str(params["arm"]["sha256"]).lower(),)


def weights_path(arm: Arm) -> Path:
    """The arm's weight file, with ``~`` and environment variables expanded, checked
    against its pinned hash. Never downloads.

    Raises:
        EngineError: if a variable is unset.
        registry.RegistryError: if the file is missing or has another hash.
    """
    expanded = os.path.expandvars(os.path.expanduser(arm.weights))
    if "$" in expanded:
        raise EngineError(f"weights path has an unset variable: {arm.weights}")
    return registry.pinned_weights(Path(expanded), arm.sha256)


def build_detector(arm: Arm, device: str) -> FrameDetector:
    """The arm's detector on the pinned weights: BGR image in, model class ids out, every
    box from the score floor up. Imports the backend's adapter here and nowhere else."""
    path = weights_path(arm)
    device = torch_device(device)
    if arm.backend == "rfdetr":
        # Apache 2.0, optional group `rfdetr`.
        from bfcv.detection_rfdetr import RFDetrConfig, RFDetrDetector

        ids = tuple(sorted(arm.class_names))
        config = RFDetrConfig(
            classes=ids,
            threshold=arm.score_floor,
            class_map={i: i for i in ids},
            agnostic_nms_iou=arm.agnostic_nms_iou,
        )
        model = RFDetrDetector.from_weights(path, config, device, arm.resolution)
        return lambda image: model.detect(image, 0)

    # AGPL (Ultralytics), optional group `research`.
    from bfcv.detection import UltralyticsDetector, YoloPredictConfig, load_yolo

    yolo = load_yolo(path)
    assert arm.imgsz is not None  # Arm.from_dict requires it for this backend
    models = [
        UltralyticsDetector(
            yolo,
            YoloPredictConfig(
                p.classes, arm.score_floor, arm.imgsz, p.augment, p.agnostic_nms, device
            ),
        )
        for p in arm.ultralytics_passes()
    ]

    def detect(image: Image) -> Detections:
        found = [m.detect(image, 0) for m in models]
        return Detections(
            frame_idx=np.concatenate([d.frame_idx for d in found]),
            bbox_xyxy_px=np.concatenate([d.bbox_xyxy_px for d in found]).reshape(-1, 4),
            score=np.concatenate([d.score for d in found]),
            class_id=np.concatenate([d.class_id for d in found]),
        )

    return detect


@dataclass(frozen=True)
class FrameBoxes:
    """The kept boxes of one image: contract classes, best score first."""

    cls: list[str]
    boxes: np.ndarray  # (N, 4) x1, y1, x2, y2 pixels
    scores: np.ndarray  # (N,)


def frame_boxes(found: Detections, class_names: ClassNames, score_floor: float) -> FrameBoxes:
    """Boxes of mapped classes from the floor up, best score first (ties in model order).

    A box of a model class without a contract class is dropped."""
    names = [class_names.get(int(c)) for c in found.class_id]
    keep = np.array(
        [n is not None and s >= score_floor for n, s in zip(names, found.score, strict=True)],
        dtype=bool,
    )
    idx = np.flatnonzero(keep)
    idx = idx[np.argsort(-found.score[idx], kind="stable")]
    return FrameBoxes(
        cls=[str(names[i]) for i in idx],
        boxes=np.asarray(found.bbox_xyxy_px, dtype=np.float64).reshape(-1, 4)[idx],
        scores=np.asarray(found.score, dtype=np.float64)[idx],
    )


def shot_of_frames(frames: pd.DataFrame, shots: pd.DataFrame) -> np.ndarray:
    """The ``shot_id`` of each row of ``frames``.

    Raises:
        EngineError: if a frame lies in no shot.
    """
    numbers = frames["frame"].to_numpy()
    out = np.full(len(numbers), -1, dtype=np.int64)
    for shot in shots.itertuples(index=False):
        out[(numbers >= shot.first_frame) & (numbers <= shot.last_frame)] = shot.shot_id
    if (out < 0).any():
        missing = numbers[out < 0][:5].tolist()
        raise EngineError(f"processed frames without a shot: {missing}")
    return out


def detections_table(
    run_id: str,
    frames: pd.DataFrame,
    shot_ids: Sequence[int],
    per_frame: Iterable[FrameBoxes],
    detector_sha: str,
) -> pd.DataFrame:
    """The ``detections`` table: one row per kept box, ``det_id`` by falling score within
    its frame.

    Args:
        frames: the ``frames`` table rows detected, in order.
        shot_ids: their shots.
        per_frame: each frame's boxes, in the same order.
    """
    columns: dict[str, list[Any]] = {c: [] for c in schema.DETECTIONS.names}
    rows = zip(frames.itertuples(index=False), shot_ids, per_frame, strict=True)
    for f, shot_id, kept in rows:
        n = len(kept.cls)
        columns["run_id"] += [run_id] * n
        columns["frame"] += [int(f.frame)] * n
        columns["source_frame"] += [int(f.source_frame)] * n
        columns["t_s"] += [float(f.t_s)] * n
        columns["shot_id"] += [int(shot_id)] * n
        columns["det_id"] += list(range(n))
        columns["cls"] += kept.cls
        for k, name in enumerate(("x1_px", "y1_px", "x2_px", "y2_px")):
            columns[name] += kept.boxes[:, k].tolist()
        columns["score_raw"] += kept.scores.tolist()
        columns["detector_sha"] += [detector_sha] * n
    if not columns["frame"]:
        return schema.empty_table("detections")
    return pd.DataFrame(columns)


def read_frames(video: Path, source_frames: Sequence[int], reader: str) -> Iterator[Image]:
    """The decoded frames ``source_frames`` (0-based, ascending, unique) of ``video``.

    Raises:
        EngineError: if the reader gives other frames than asked for.
    """
    from bfcv.frame_reader import frame_reader

    wanted = [int(s) + 1 for s in source_frames]
    got = frame_reader(reader)(video, wanted)
    for want, (index, image) in zip(wanted, got, strict=True):
        if index != want:
            raise EngineError(f"reader gave frame {index}, expected {want}")
        yield image


def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    arm = Arm.from_dict(ctx.params["arm"])
    frames = ctx.table("frames")
    shot_ids = shot_of_frames(frames, ctx.table("shots"))
    detect = build_detector(arm, ctx.device)
    images = read_frames(
        ctx.video, frames["source_frame"].tolist(), ctx.params.get("reader", "seek")
    )
    per_frame = (frame_boxes(detect(image), arm.class_names, arm.score_floor) for image in images)
    return {"detections": detections_table(ctx.run_id, frames, shot_ids, per_frame, arm.sha256)}


DETECT = Stage(
    name="detect",
    version="1",
    outputs=("detections",),
    run=run,
    needs=("ingest", "shots"),
    keys=frozenset({"arm", "reader"}),
    weights=weights,
    check=check_params,
)
