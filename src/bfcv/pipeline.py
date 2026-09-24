"""Stage wiring: config loading and the per-clip detection run.

``run_clip_detections`` is the port of phases 1 to 3 of the thesis
``run_optimized_clip`` (``scripts/run_optimized_pipeline.py`` @ ``v1.0-thesis``),
together with ``build_detection_rows`` (``scripts/_pipeline_core.py``). It yields the
rows of ``detections_soccana_tvcalib.parquet`` for one clip. Phase 4 (ball position)
is cut point 3.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from bfcv.calibration import (
    PITCH_LENGTH_M,
    PITCH_WIDTH_M,
    TVCalibCache,
    project_points,
    valid_by_frame,
)
from bfcv.detection import SoccanaWeights, UltralyticsTracker, YoloTrackConfig, resolve_weights
from bfcv.interfaces import Calibrator, Detections, TeamAssigner, Tracker, Tracks
from bfcv.io import ClipFrames, ClipInfo, frame_image_ids, load_frame, load_labels
from bfcv.team import HsvKMeansConfig, HsvKMeansTeamAssigner, thesis_xywh


@dataclass(frozen=True)
class PipelineConfig:
    """One experiment, loaded from ``configs/<name>.yaml``.

    Attributes:
        name: config name (file stem).
        seed: seed for ``bfcv.determinism.set_deterministic``.
        homographies: cached TVCalib parquet, relative to the repo root.
        splits: SoccerNet splits to walk, in order.
        actions: set-piece action classes to keep.
        frame_window: half-width of the pitch control window in frames. The window
            is centred on frame ``frame_window + 1`` (clipped to the clip length).
        fitting_window: frames ``1..fitting_window`` are tracked and used to fit
            team clusters.
        weights: detector weights.
        player_class: detector class id of players.
        referee_class: detector class id of referees.
        player_tracker: tracker arguments for players and referees.
        ball_tracker: tracker arguments for the ball.
        team: team assignment settings.
    """

    name: str
    seed: int
    homographies: Path
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    frame_window: int
    fitting_window: int
    weights: SoccanaWeights
    player_class: int
    referee_class: int
    player_tracker: YoloTrackConfig
    ball_tracker: YoloTrackConfig
    team: HsvKMeansConfig

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PipelineConfig:
        device = str(d["device"])
        cfg = cls(
            name=name,
            seed=int(d["seed"]),
            homographies=Path(d["paths"]["homographies"]),
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            frame_window=int(d["windows"]["frame_window"]),
            fitting_window=int(d["windows"]["fitting_window"]),
            weights=SoccanaWeights(**d["weights"]),
            player_class=int(d["player_class"]),
            referee_class=int(d["referee_class"]),
            player_tracker=YoloTrackConfig.from_dict(d["player_tracker"], device),
            ball_tracker=YoloTrackConfig.from_dict(d["ball_tracker"], device),
            team=HsvKMeansConfig.from_dict(d["team"]),
        )
        if cfg.player_tracker.classes != (cfg.player_class, cfg.referee_class):
            raise ValueError("player_tracker.classes must be [player_class, referee_class]")
        return cfg


def load_config(path: Path) -> PipelineConfig:
    """Read a pipeline config YAML."""
    with open(path) as f:
        return PipelineConfig.from_dict(path.stem, yaml.safe_load(f))


@dataclass(frozen=True)
class Stages:
    """Stage instances for one run.

    ``ball`` runs on every frame in cut point 2 only to keep the shared ByteTrack id
    counter in step with the thesis; its output is used from cut point 3 on.
    """

    calibrator: Calibrator
    player: Tracker
    ball: Tracker
    teams: TeamAssigner


def build_stages(cfg: PipelineConfig, repo_root: Path, *, local_files_only: bool = False) -> Stages:
    """Instantiate the thesis stages. Loads both detector copies from the pinned weights."""
    weights_path = resolve_weights(cfg.weights, local_files_only=local_files_only)
    return Stages(
        calibrator=TVCalibCache(repo_root / cfg.homographies),
        player=UltralyticsTracker.from_weights(weights_path, cfg.player_tracker),
        ball=UltralyticsTracker.from_weights(weights_path, cfg.ball_tracker),
        teams=HsvKMeansTeamAssigner(cfg.team),
    )


def _concat(parts: Sequence[Tracks]) -> Tracks:
    return Tracks(
        detections=Detections(
            frame_idx=np.concatenate([p.detections.frame_idx for p in parts]),
            bbox_xyxy_px=np.concatenate([p.detections.bbox_xyxy_px for p in parts]),
            score=np.concatenate([p.detections.score for p in parts]),
            class_id=np.concatenate([p.detections.class_id for p in parts]),
        ),
        track_id=np.concatenate([p.track_id for p in parts]),
    )


def _take(tracks: Tracks, mask: np.ndarray) -> Tracks:
    d = tracks.detections
    return Tracks(
        detections=Detections(
            frame_idx=d.frame_idx[mask],
            bbox_xyxy_px=d.bbox_xyxy_px[mask],
            score=d.score[mask],
            class_id=d.class_id[mask],
        ),
        track_id=tracks.track_id[mask],
    )


def _feet(xywh: np.ndarray) -> np.ndarray:
    """(N, 2) float32 bottom-centre of float32 ``[x, y, w, h]`` boxes, in pixels."""
    return np.column_stack([xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3]])


def _on_pitch(x_m: float, y_m: float) -> bool:
    return 0 <= x_m <= PITCH_LENGTH_M and 0 <= y_m <= PITCH_WIDTH_M


def run_clip_detections(
    clip: ClipInfo, stages: Stages, cfg: PipelineConfig
) -> tuple[pd.DataFrame, str | None]:
    """Detect, track, team-assign and project one clip.

    Frames ``1..min(n_frames, fitting_window)`` are tracked (frames without an
    ``image_id`` or JPEG are skipped and do not advance the trackers). Rows are kept
    for the pitch control window, frames with a valid homography only: players with
    a team label whose foot point lands on the pitch, then referees (``track_id=-2``,
    ``team_kmeans=-1``, HSV NaN).

    Returns:
        ``(rows, skip_reason)``. ``rows`` has the columns of
        ``detections_soccana_tvcalib.parquet``; ``skip_reason`` is None on success,
        else rows is empty and the reason says why.
    """
    try:
        labels = load_labels(clip.clip_path)
    except Exception as e:
        return pd.DataFrame(), f"labels: {e}"

    n_frames = len(labels["images"])
    pc_centre = min(cfg.frame_window + 1, n_frames)
    pc_lo = max(1, pc_centre - cfg.frame_window)
    pc_hi = min(n_frames, pc_centre + cfg.frame_window)
    fit_hi = min(n_frames, cfg.fitting_window)

    stages.player.reset()
    stages.ball.reset()

    image_ids = frame_image_ids(labels)
    try:
        H_by_frame = valid_by_frame(stages.calibrator.homographies(clip.clip_id))
    except KeyError:
        H_by_frame = {}

    fitted: list[Tracks] = []
    pc_frames: list[int] = []
    n_homog_fail = 0
    for frame_idx in range(1, fit_hi + 1):
        if image_ids.get(frame_idx) is None:
            continue
        image = load_frame(clip.clip_path, frame_idx)
        if image is None:
            continue
        tracks = stages.player.update(image, frame_idx)
        stages.ball.update(image, frame_idx)  # id counter parity, see Stages
        if frame_idx not in H_by_frame:
            n_homog_fail += 1
            continue
        fitted.append(tracks)
        if pc_lo <= frame_idx <= pc_hi:
            pc_frames.append(frame_idx)

    if not pc_frames:
        return pd.DataFrame(), f"no valid PC frames (homog_fail={n_homog_fail})"

    all_tracks = _concat(fitted)
    players = _take(all_tracks, all_tracks.detections.class_id == cfg.player_class)
    referees = _take(all_tracks, all_tracks.detections.class_id == cfg.referee_class)
    teams = stages.teams.assign(players, ClipFrames(clip.clip_path))

    player_xywh = thesis_xywh(players.detections.bbox_xyxy_px)
    referee_xywh = thesis_xywh(referees.detections.bbox_xyxy_px)
    meta = {"split": clip.split, "clip_id": clip.clip_id, "action_class": clip.action_class}
    rows: list[dict[str, Any]] = []
    for frame_idx in pc_frames:
        H = H_by_frame[frame_idx]

        idx = np.flatnonzero(players.detections.frame_idx == frame_idx)
        if len(idx) > 0:
            # Project every player box of the frame in one call, as the thesis did.
            pitch_xy = project_points(H, _feet(player_xywh[idx]))
            for j, k in enumerate(idx):
                team = int(teams.team[k])
                if team < 0:
                    continue
                x_m, y_m = float(pitch_xy[j, 0]), float(pitch_xy[j, 1])
                if not _on_pitch(x_m, y_m):
                    continue
                x, y, w, h = player_xywh[k]
                rows.append(
                    {
                        **meta,
                        "frame_idx": frame_idx,
                        "track_id": int(players.track_id[k]),
                        "x_m": x_m,
                        "y_m": y_m,
                        "team_kmeans": team,
                        "is_referee": False,
                        "conf": float(players.detections.score[k]),
                        "hsv_h": float(teams.features[k, 0]),
                        "hsv_s": float(teams.features[k, 1]),
                        "hsv_v": float(teams.features[k, 2]),
                        "x1_px": float(x),
                        "y1_px": float(y),
                        "x2_px": float(x + w),
                        "y2_px": float(y + h),
                    }
                )

        idx = np.flatnonzero(referees.detections.frame_idx == frame_idx)
        if len(idx) > 0:
            pitch_xy = project_points(H, _feet(referee_xywh[idx]))
            for j, k in enumerate(idx):
                x_m, y_m = float(pitch_xy[j, 0]), float(pitch_xy[j, 1])
                if not _on_pitch(x_m, y_m):
                    continue
                x, y, w, h = referee_xywh[k]
                rows.append(
                    {
                        **meta,
                        "frame_idx": frame_idx,
                        "track_id": -2,
                        "x_m": x_m,
                        "y_m": y_m,
                        "team_kmeans": -1,
                        "is_referee": True,
                        "conf": float(referees.detections.score[k]),
                        "hsv_h": float("nan"),
                        "hsv_s": float("nan"),
                        "hsv_v": float("nan"),
                        "x1_px": float(x),
                        "y1_px": float(y),
                        "x2_px": float(x + w),
                        "y2_px": float(y + h),
                    }
                )
    return pd.DataFrame(rows), None
