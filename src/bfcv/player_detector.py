"""The product's player detector: RF-DETR on the whole frame and on tiles.

A product config carries its own ``detector:`` section (the ``PlayerDetectorConfig``
below), so a product run never reads a research pipeline config. The values that used to
come from ``configs/pipeline_rfdetr_t2.yaml`` (T2) are inlined in the product configs; a
research test checks the two stay equal.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from bfcv.detection_rfdetr import RFDetrConfig, RFDetrDetector, RFDetrWeights, load_rfdetr
from bfcv.detection_rfdetr import resolve_weights as resolve_rfdetr_weights
from bfcv.determinism import set_deterministic, set_num_threads
from bfcv.soccertrack_positions import GOALKEEPER_CLASS
from bfcv.tiling import TileConfig, TiledDetector
from bfcv.tracking import ByteTrackConfig

DETECTOR_KEYS = frozenset(
    {
        "backend",
        "weights",
        "resolution",
        "class_map",
        "agnostic_nms_iou",
        "classes",
        "conf",
        "tracker",
        "seed",
        "num_threads",
    }
)


@dataclass(frozen=True)
class PlayerDetectorConfig:
    """A product config's ``detector:`` section.

    Attributes:
        weights: RF-DETR checkpoint under ``RFDETR_WEIGHTS_DIR``, pinned by sha256.
        resolution: square input size in pixels, None for the checkpoint's own.
        player: classes, threshold, class map and class-agnostic NMS of the player and
            referee boxes.
        tracker: standalone ByteTrack arguments.
        seed: seed for ``set_deterministic`` before the model is built.
        num_threads: torch threads; None leaves the library default.
    """

    weights: RFDetrWeights
    resolution: int | None
    player: RFDetrConfig
    tracker: ByteTrackConfig
    seed: int
    num_threads: int | None = None

    @classmethod
    def from_dict(cls, s: Mapping[str, Any]) -> PlayerDetectorConfig:
        unknown = sorted(set(s) - DETECTOR_KEYS)
        if unknown:
            raise ValueError(f"detector: unknown keys {unknown}; known: {sorted(DETECTOR_KEYS)}")
        if s.get("backend", "rfdetr") != "rfdetr":
            raise ValueError(f"detector.backend: only rfdetr, got {s['backend']!r}")
        class_map = {int(k): int(v) for k, v in s["class_map"].items()}
        nms_iou = s.get("agnostic_nms_iou")
        resolution = s.get("resolution")
        sha = s["weights"].get("sha256")
        if sha is None:
            raise ValueError("detector.weights.sha256 is required: product weights are pinned")
        return cls(
            weights=RFDetrWeights(file=str(s["weights"]["file"]), sha256=str(sha)),
            resolution=None if resolution is None else int(resolution),
            player=RFDetrConfig.from_dict(
                {"classes": s["classes"], "conf": s["conf"]},
                class_map,
                None if nms_iou is None else float(nms_iou),
            ),
            tracker=ByteTrackConfig.from_dict(s["tracker"]),
            seed=int(s["seed"]),
            num_threads=None if s.get("num_threads") is None else int(s["num_threads"]),
        )


def player_detectors(
    cfg: PlayerDetectorConfig,
    model: Any,
    tiles: TileConfig,
    goalkeeper_model_class: int | None = None,
    tile_batch: int = 1,
    device: str | None = None,
) -> tuple[RFDetrDetector, TiledDetector]:
    """The player detector over a loaded RF-DETR ``model``, on the whole frame and on tiles.

    With ``goalkeeper_model_class``, that model class keeps a class of its own
    (``soccertrack_positions.GOALKEEPER_CLASS``) in place of the one ``class_map`` gives;
    tiles still merge a goalkeeper box with player boxes, as when both were players.
    ``tile_batch``: tiles per forward call (``TiledDetector``'s ``batch``). ``device``:
    checked against the model's weights after the first predict (None: not checked).
    """
    player = cfg.player
    if goalkeeper_model_class is not None:
        player = replace(
            player,
            class_map={**player.class_map, goalkeeper_model_class: GOALKEEPER_CLASS},
            classes=(*player.classes, GOALKEEPER_CLASS),
        )
    detector = RFDetrDetector(model, player, device)
    merge_as = None
    if goalkeeper_model_class is not None:
        merge_as = {GOALKEEPER_CLASS: cfg.player.class_map[goalkeeper_model_class]}
    return detector, TiledDetector(detector, tiles, merge_as, tile_batch)


def build_player_detectors(
    cfg: PlayerDetectorConfig,
    device: str,
    tiles: TileConfig,
    weights_root: Path,
    goalkeeper_model_class: int | None = None,
    tile_batch: int = 1,
) -> tuple[RFDetrDetector, TiledDetector]:
    """``player_detectors`` over the pinned weights under ``weights_root``, after the
    thread count and the seed are set.

    Raises:
        FileNotFoundError, ValueError: if the pinned weights are missing or differ.
        RuntimeError: on the first detection, if the model is not on ``device``.
    """
    weights = resolve_rfdetr_weights(cfg.weights, weights_root)
    if cfg.num_threads is not None:
        set_num_threads(cfg.num_threads)
    set_deterministic(cfg.seed)
    model = load_rfdetr(weights, device, cfg.resolution)
    return player_detectors(cfg, model, tiles, goalkeeper_model_class, tile_batch, device)
