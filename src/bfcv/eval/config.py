"""Eval settings, read from the ``outputs`` and ``eval`` sections of an experiment config."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bfcv.ball import BallConfig
from bfcv.eval.ranking import RankingConfig
from bfcv.io import OutputPaths
from bfcv.pitch_control import PitchControlConfig


@dataclass(frozen=True)
class EvalConfig:
    """What ``bfcv eval <config>`` reads and where it writes. Paths are relative to the repo root.

    Attributes:
        name: config name (file stem).
        detections: pipeline ``detections_soccana_tvcalib.parquet``.
        ball_positions: pipeline ``ball_positions.parquet``, one row per clip.
        pitch_control: pipeline per-frame pitch control.
        ball_track: pipeline per-frame ball track, None if the config has none.
        cohort: table with a ``split, clip_id`` row for every clip of the cohort,
            the denominator of ball coverage.
        gt_pitch_control: per-frame GT pitch control reference.
        gt_ball: per-frame GT ball, ``split, clip_id, frame_idx, ball_x_m, ball_y_m``.
        gt_detections: per-frame GT players, ``x_m, y_m`` and ``team`` side.
        gt_homographies: cache of the per-frame GT homographies fitted from the
            labels; built on first use, which needs ``SOCCERNET_LOCAL_DIR``.
        match_gate_m: largest distance in pitch metres at which a pipeline player
            and a GT player are matched, for the GT teams substitution.
        ball_off_m: a resting ball further than this many pitch metres from the GT
            resting ball counts as off, for ball accuracy.
        ball: the pipeline's rest window, reused for the GT resting ball.
        ranking: ranking test settings (A4).
        results_dir: directory of the per-run results tables.
        pitch_control_model: pitch control settings, for GT substitution reruns.
    """

    name: str
    detections: Path
    ball_positions: Path
    pitch_control: Path
    ball_track: Path | None
    cohort: Path
    gt_pitch_control: Path
    gt_ball: Path
    gt_detections: Path
    gt_homographies: Path
    match_gate_m: float
    ball_off_m: float
    ball: BallConfig
    ranking: RankingConfig
    results_dir: Path
    pitch_control_model: PitchControlConfig

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> EvalConfig:
        outputs, ev = OutputPaths.from_dict(d["outputs"]), d["eval"]
        return cls(
            name=name,
            detections=outputs.detections,
            ball_positions=outputs.ball_positions,
            pitch_control=outputs.pitch_control,
            ball_track=outputs.ball_track,
            cohort=Path(ev["cohort"]),
            gt_pitch_control=Path(ev["gt_pitch_control"]),
            gt_ball=Path(ev["gt_ball"]),
            gt_detections=Path(ev["gt_detections"]),
            gt_homographies=Path(ev["gt_homographies"]),
            match_gate_m=float(ev["match_gate_m"]),
            ball_off_m=float(ev["ball_off_m"]),
            ball=BallConfig.from_dict(d["ball"]),
            ranking=RankingConfig.from_dict(ev["ranking"]),
            results_dir=Path(ev["results_dir"]),
            pitch_control_model=PitchControlConfig.from_dict(d["pitch_control"]),
        )


def load_eval_config(path: Path) -> EvalConfig:
    """Read the eval settings of an experiment config YAML."""
    with open(path) as f:
        return EvalConfig.from_dict(path.stem, yaml.safe_load(f))
