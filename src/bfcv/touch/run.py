"""Pose run (B2, B3): pose the players nearest the ball inside the label windows."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bfcv.interfaces import Image, PoseEstimator
from bfcv.io import ClipInfo
from bfcv.touch.config import PoseRunConfig
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchWindow
from bfcv.touch.pose import N_KEYPOINTS, feet_scored, keypoint_height_px, nearest_players
from bfcv.touch.skeleton import halpe26_reduced_to_coco17

KEYPOINT_COLUMNS = [
    f"kp{i}_{field}" for i in range(N_KEYPOINTS) for field in ("x_px", "y_px", "score")
]
# One row per posed player and frame. ball_rank is 1 for the player nearest the ball,
# ball_dist_px the distance from the ball centre to the player box (0 inside it).
POSE_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "frame_idx",
    "track_id",
    "ball_rank",
    "ball_dist_px",
    "bbox_height_px",
    "keypoint_height_px",
    *KEYPOINT_COLUMNS,
]


@dataclass(frozen=True)
class ClipPoseRun:
    """Pose rows of one clip and what the run skipped.

    Attributes:
        rows: ``POSE_COLUMNS``.
        n_frames: window frames with an image.
        n_no_ball: of those, frames without a ball position (no pose).
        n_no_player: frames with a ball position and no player box (no pose).
        pose_s: seconds spent in the pose estimator.
    """

    rows: pd.DataFrame
    n_frames: int
    n_no_ball: int
    n_no_player: int
    pose_s: float


def pose_clip(
    clip: ClipInfo,
    window: TouchWindow,
    boxes: Mapping[int, Sequence[GtBox]],
    ball_xy_px: Mapping[int, tuple[float, float]],
    load: Callable[[int], Image | None],
    estimator: PoseEstimator,
    cfg: PoseRunConfig,
) -> ClipPoseRun:
    """Pose the ``cfg.nearest_k`` players nearest the ball on every window frame.

    Args:
        clip: the clip.
        window: its labelled frame window, inclusive.
        boxes: its player boxes per frame, from the labels or from the pipeline.
        ball_xy_px: ball centre per frame in image pixels, from the labels or from a
            ball track; frames without one get no pose.
        load: frame_idx -> (H, W, 3) BGR image, None if the frame is missing.
        estimator: the pose stage.
        cfg: run config.
    """
    parts: list[pd.DataFrame] = []
    n_frames = n_no_ball = n_no_player = 0
    pose_s = 0.0
    for frame in range(window.start_frame, window.end_frame + 1):
        image = load(frame)
        if image is None:
            continue
        n_frames += 1
        if frame not in ball_xy_px:
            n_no_ball += 1
            continue
        picked = nearest_players(ball_xy_px[frame], boxes.get(frame, ()), cfg.nearest_k)
        if not picked:
            n_no_player += 1
            continue
        bbox = np.array([[b.x1_px, b.y1_px, b.x2_px, b.y2_px] for b, _ in picked])
        t0 = time.perf_counter()
        keypoints, score = estimator.estimate(image, bbox)
        pose_s += time.perf_counter() - t0
        part = pd.DataFrame(
            {
                "split": clip.split,
                "clip_id": clip.clip_id,
                "action_class": clip.action_class,
                "frame_idx": frame,
                "track_id": [b.track_id for b, _ in picked],
                "ball_rank": np.arange(1, len(picked) + 1),
                "ball_dist_px": [d for _, d in picked],
                "bbox_height_px": bbox[:, 3] - bbox[:, 1],
                "keypoint_height_px": keypoint_height_px(keypoints, score, cfg.min_keypoint_score),
            }
        )
        flat = np.concatenate([keypoints, score[:, :, None]], axis=2).reshape(len(picked), -1)
        parts.append(pd.concat([part, pd.DataFrame(flat, columns=KEYPOINT_COLUMNS)], axis=1))
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=POSE_COLUMNS)
    return ClipPoseRun(rows[POSE_COLUMNS], n_frames, n_no_ball, n_no_player, pose_s)


def reduce_to_coco17(rows: pd.DataFrame, min_keypoint_score: float) -> pd.DataFrame:
    """Pose rows of a Halpe26 model as a COCO 17 model would give them (L1 pose round 2,
    the diagnostic arm): keypoints by ``skeleton.halpe26_reduced_to_coco17``, the keypoint
    height recomputed; every other column kept.

    Args:
        rows: ``POSE_COLUMNS``.
        min_keypoint_score: keypoints below this score are not used for the height.
    """
    if rows.empty:
        return rows[POSE_COLUMNS].copy()
    xy = rows[[c for c in KEYPOINT_COLUMNS if not c.endswith("_score")]].to_numpy(np.float64)
    kp, score = halpe26_reduced_to_coco17(xy.reshape(len(rows), N_KEYPOINTS, 2), pose_scores(rows))
    out = rows[POSE_COLUMNS].copy().reset_index(drop=True)
    out["keypoint_height_px"] = keypoint_height_px(kp, score, min_keypoint_score)
    flat = np.concatenate([kp, score[:, :, None]], axis=2).reshape(len(rows), -1)
    out[KEYPOINT_COLUMNS] = flat
    return out


def pose_scores(rows: pd.DataFrame) -> np.ndarray:
    """(N, 26) keypoint scores of pose rows."""
    return rows[[f"kp{i}_score" for i in range(N_KEYPOINTS)]].to_numpy(dtype=np.float64)


def summary_lines(runs: Sequence[tuple[ClipInfo, ClipPoseRun]], cfg: PoseRunConfig) -> list[str]:
    """Aggregates per action class and over all clips, one line each."""
    lines = []
    actions = sorted({clip.action_class for clip, _ in runs})
    for scope in [*actions, "All"]:
        part = [run for clip, run in runs if scope in (clip.action_class, "All")]
        rows = pd.concat([run.rows for run in part], ignore_index=True)
        n_frames = sum(run.n_frames for run in part)
        line = (
            f"{scope}: {len(part)} clips, {n_frames} window frames, "
            f"{sum(run.n_no_ball for run in part)} without a ball position, "
            f"{sum(run.n_no_player for run in part)} without a player box, "
            f"{len(rows)} poses"
        )
        if len(rows):
            feet = feet_scored(pose_scores(rows), cfg.min_keypoint_score)
            height = rows["keypoint_height_px"].to_numpy(dtype=np.float64)
            ratio = height / rows["bbox_height_px"].to_numpy(dtype=np.float64)
            pose_s = sum(run.pose_s for run in part)
            line += (
                f", both feet {100 * (feet == 2).mean():.1f}%, "
                f"at least one foot {100 * (feet >= 1).mean():.1f}%, "
                f"keypoint height {100 * (~np.isnan(height)).mean():.1f}%, "
                f"median keypoint/bbox height {np.nanmedian(ratio):.2f}, "
                f"{1000 * pose_s / len(rows):.0f} ms per pose"
            )
        lines.append(line)
    return lines
