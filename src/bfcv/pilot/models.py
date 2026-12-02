"""The models the pilot runs on, from pinned local weights (never downloaded)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from bfcv.detection_rfdetr import weights_root as rfdetr_weights_root
from bfcv.player_detector import build_player_detectors
from bfcv.team_feature import TeamFeatureConfig
from bfcv.team_review import TeamReviewConfig
from bfcv.tiling import TiledDetector


def tiled_detector(cfg: TeamReviewConfig, workspace: Path) -> TiledDetector:
    """The review's player detector on tiles, its weights from ``RFDETR_WEIGHTS_DIR``.

    Raises:
        RuntimeError: if ``RFDETR_WEIGHTS_DIR`` is unset or missing.
        FileNotFoundError, ValueError: if the pinned weights are missing or differ.
        RuntimeError: on the first detection, if the model is not on the configured device.
    """
    weights = rfdetr_weights_root(workspace / ".env")
    _, tiled = build_player_detectors(
        cfg.detector, cfg.device, cfg.tiles, weights, tile_batch=cfg.runtime.tile_batch
    )
    return tiled


def keeper_feature_model(
    feature: Any, device: str, workspace: Path
) -> tuple[TeamFeatureConfig, Any]:
    """Step 8 (c): the final model of ``feature.config``, checked against the sha256 and
    the τ pinned in the positions config and against its own card.

    Raises:
        ValueError: if the model or its card is missing or is not the pinned one.
    """
    from bfcv import team_feature as tf

    path = workspace / feature.config
    tf_cfg = TeamFeatureConfig.from_dict(path.stem, yaml.safe_load(path.read_text()))
    weights, card_path = workspace / tf_cfg.weights, workspace / tf_cfg.card
    if not weights.is_file() or not card_path.is_file():
        raise ValueError(f"{tf_cfg.weights} or its card is missing; run {tf_cfg.name} first")
    card = json.loads(card_path.read_text())
    if tf.sha256_file(weights) != feature.sha256 or card["sha256"] != feature.sha256:
        raise ValueError(f"{tf_cfg.weights} is not the model pinned by sha256")
    if card.get("tau") is None or abs(float(card["tau"]) - feature.tau) > 1e-9:
        raise ValueError(f"tau {feature.tau} is not the one in {tf_cfg.card}: {card.get('tau')}")
    return tf_cfg, tf.load_model(weights, tf_cfg, device)
