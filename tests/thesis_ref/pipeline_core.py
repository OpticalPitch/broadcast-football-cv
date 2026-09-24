"""Frozen thesis reference for cut points 2 to 4. Regression oracle only, do not edit.

Verbatim copy of the helpers that ``run_optimized_clip`` and
``scripts/run_pc_soccana_tvcalib.py`` use, from ``soccernet-setpiece-vision`` @
``v1.0-thesis`` (8612380), ``scripts/_pipeline_core.py`` lines 7-20, 22-43, 74, 77-97,
136-175, 221-255, 336-380, 383-413, 416-458, 461-493, 496-543, 546-589, 662-682,
685-703, 706-711, 725-729, 732-837 and 1060-1285. Nothing was changed inside the
copied ranges.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans


PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
FRAME_WINDOW = 15
FITTING_WINDOW = 250

SPLITS = ["train", "valid", "test", "challenge"]
TARGET_ACTIONS = {"Corner", "Direct free-kick"}
YOLO_CONF = 0.25
# Soccana (Adit-jain/soccana) was trained at 1280x1280 ("yolov11_sahi_1280").
# ultralytics defaults to imgsz=640, which downscales a 1080p broadcast frame
# ~3x and pushes small objects (the ball above all) below the conf threshold.
# Running inference at the training resolution improves small-object recall and,
# combined with dropping TTA, brings player counts closer to ground truth.
# Note: the model was also trained with SAHI sliced inference; we do NOT tile
# here because SAHI does not carry ByteTrack state (tracking is load-bearing for
# team assignment and ball interpolation).
YOLO_IMGSZ = 1280
# Default to CPU for bit-reproducible runs: mps/cuda float reductions are not
# deterministic, which drifts YOLO confidences around the conf threshold, flips
# boxes in/out, and shifts every downstream stat. Override with TORCH_DEVICE=mps
# for faster (non-reproducible) experimentation only, never for committed runs.
PIPELINE_SEED = 10  # matches TVCalib seed


DEVICE = os.getenv("TORCH_DEVICE", "cpu")


def set_deterministic(seed: int = PIPELINE_SEED) -> None:
    """Pin all RNG and force deterministic kernels for byte-reproducible runs.

    Call once at the start of any pipeline entry point. On CPU the forward pass
    is bit-deterministic; the seed is hygiene (YOLO inference uses little RNG).

    Parameters
    ----------
    seed : int
        Seed applied to ``random``, ``numpy``, and ``torch`` RNGs.
    """
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # warn_only: YOLO ops without a deterministic kernel won't crash; on CPU
    # they are deterministic anyway.
    torch.use_deterministic_algorithms(True, warn_only=True)


def discover_setpiece_clips(gsr_root: Path) -> pd.DataFrame:
    """Walk the GSR directory tree and return one row per set-piece clip.

    Parameters
    ----------
    gsr_root : Path
        Root of the gamestate-2024 directory (contains train/valid/test/challenge
        subdirectories, each with SNGS-* clip folders).

    Returns
    -------
    pd.DataFrame
        Columns: split, clip_id, clip_path, action_class, action_position.
        Only clips whose action_class is in TARGET_ACTIONS are included.
    """
    rows = []
    for split in SPLITS:
        split_dir = gsr_root / split
        if not split_dir.is_dir():
            continue
        for clip_dir in sorted(split_dir.glob("SNGS-*")):
            label_path = clip_dir / "Labels-GameState.json"
            if not label_path.is_file():
                continue
            try:
                with open(label_path) as f:
                    info = json.load(f)["info"]
            except Exception:
                continue
            if info.get("action_class") in TARGET_ACTIONS:
                rows.append(
                    {
                        "split": split,
                        "clip_id": clip_dir.name,
                        "clip_path": str(clip_dir),
                        "action_class": info["action_class"],
                        "action_position": int(info.get("action_position", 375)),
                    }
                )
    return pd.DataFrame(rows)


def jersey_hsv(image_bgr: np.ndarray, bbox_xywh: np.ndarray) -> np.ndarray:
    """Extract mean HSV colour from a player's torso-band crop.

    Samples the central horizontal band of the bounding box (x: 25–75 %,
    y: 15–45 %) to target the jersey fabric while excluding shorts, boots,
    and background.

    Parameters
    ----------
    image_bgr : np.ndarray
        Full BGR frame as returned by cv2.imread.
    bbox_xywh : np.ndarray
        Bounding box in (x, y, width, height) format (pixel coordinates).

    Returns
    -------
    np.ndarray
        Shape (3,): mean [H, S, V] of the crop, or [nan, nan, nan] if the
        crop has zero area.
    """
    x, y, w, h = bbox_xywh
    x1 = int(x + 0.25 * w)
    x2 = int(x + 0.75 * w)
    y1 = int(y + 0.15 * h)
    y2 = int(y + 0.45 * h)
    x1, y1 = max(0, x1), max(0, y1)
    x2 = min(image_bgr.shape[1] - 1, x2)
    y2 = min(image_bgr.shape[0] - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return np.array([np.nan, np.nan, np.nan])
    crop = image_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return hsv.reshape(-1, 3).mean(axis=0)




def fit_global_kmeans(
    track_hsv_samples: dict[int, list[np.ndarray]],
) -> tuple[np.ndarray, dict]:
    """Fit KMeans(k=3) on track-mean HSV vectors from all fitting frames.

    Args:
        track_hsv_samples: {track_id: [hsv_vector_frame1, hsv_vector_frame2, ...]}
            Each hsv_vector is the output of jersey_hsv() for that track in that frame.

    Returns:
        centroids: np.ndarray of shape (3, D) — the 3 cluster centroids
        label_map: dict mapping {track_id: cluster_label} based on each track's mean HSV
    """
    # Compute mean HSV vector per track, skipping NaN samples
    track_ids: list[int] = []
    track_means: list[np.ndarray] = []
    for tid, samples in track_hsv_samples.items():
        if not samples:
            continue
        stacked = np.array(samples)
        # Filter out NaN rows (invalid jersey_hsv results)
        valid_mask = ~np.isnan(stacked).any(axis=1)
        if not valid_mask.any():
            continue
        mean_vec = stacked[valid_mask].mean(axis=0)
        track_ids.append(tid)
        track_means.append(mean_vec)

    if len(track_means) < 3:
        # Not enough tracks for k=3; return empty centroids and map
        n = len(track_means)
        if n == 0:
            return np.empty((0, 3), dtype=np.float64), {}
        # Fall back to k=n clusters
        X = np.array(track_means)
        km = KMeans(n_clusters=n, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        label_map = {tid: int(lbl) for tid, lbl in zip(track_ids, labels)}
        return km.cluster_centers_, label_map

    X = np.array(track_means)
    km = KMeans(n_clusters=3, n_init=10, random_state=42)
    labels = km.fit_predict(X)
    label_map = {tid: int(lbl) for tid, lbl in zip(track_ids, labels)}
    return km.cluster_centers_, label_map


def assign_teams_global_consensus(
    per_frame_labels: dict[int, dict[int, int]],
) -> dict[int, int]:
    """Compute mode label per track_id across all frames (cross-frame consensus).

    Args:
        per_frame_labels: {frame_idx: {track_id: cluster_label}}
            The cluster labels assigned to each track in each frame by the global
            KMeans model.

    Returns:
        consensus: {track_id: team_label}
            The most frequently occurring label for each track across all frames.
            Ties are broken by picking the smallest label (deterministic).
    """
    # Collect all labels per track across frames
    track_labels: dict[int, list[int]] = {}
    for _frame_idx, frame_map in per_frame_labels.items():
        for track_id, label in frame_map.items():
            track_labels.setdefault(track_id, []).append(label)

    # Compute mode per track; ties broken by smallest label
    consensus: dict[int, int] = {}
    for track_id, labels in track_labels.items():
        counts = Counter(labels)
        max_count = max(counts.values())
        # Among labels with max count, pick the smallest (deterministic tie-break)
        mode_label = min(lbl for lbl, cnt in counts.items() if cnt == max_count)
        consensus[track_id] = mode_label

    return consensus


def track_frame(
    yolo, image_bgr: np.ndarray, player_class: int = 0, referee_class: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Single tracking pass for players + referees.

    One yolo.track() call per frame keeps ByteTrack state intact.
    Returns:
        player_dets  — Nx6 [x, y, w, h, conf, track_id]
        referee_dets — Mx5 [x, y, w, h, conf]
    """
    # TTA (augment=True) kept: it raises real-player recall (position-matched to
    # GT: recall 0.94 with TTA vs 0.90 without), and Pitch Control is recall-
    # driven — missing real players removes legitimate PC mass and degrades GT
    # agreement. imgsz=1280 supplies the precision (fewer false positives) that
    # TTA alone lacked. Class-agnostic NMS merges overlapping player/referee boxes.
    res = yolo.track(
        source=image_bgr,
        conf=YOLO_CONF,
        imgsz=YOLO_IMGSZ,  # match the model's 1280 training resolution
        classes=[player_class, referee_class],
        tracker="bytetrack.yaml",
        persist=True,
        device=DEVICE,
        verbose=False,
        augment=True,  # TTA - boosts recall of real players (PC needs recall)
        agnostic_nms=True,  # class-agnostic NMS (merge player/referee overlaps)
    )[0]
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 6), dtype=np.float32), np.zeros((0, 5), dtype=np.float32)

    xyxy = res.boxes.xyxy.cpu().numpy()
    conf = res.boxes.conf.cpu().numpy()
    cls = res.boxes.cls.cpu().numpy().astype(int)
    ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else np.full(len(conf), -1, dtype=int)
    x = xyxy[:, 0]
    y = xyxy[:, 1]
    w = xyxy[:, 2] - xyxy[:, 0]
    h = xyxy[:, 3] - xyxy[:, 1]
    all_dets = np.column_stack([x, y, w, h, conf, ids]).astype(np.float32)

    player_dets = all_dets[cls == player_class]
    referee_dets = all_dets[cls == referee_class, :5]
    return player_dets, referee_dets


def detect_ball_frame(yolo_ball, image_bgr: np.ndarray) -> np.ndarray:
    """Detect ball using Soccana class=1 at conf=0.15 with ByteTrack.

    Args:
        yolo_ball: YOLO model instance configured for ball detection.
        image_bgr: BGR image frame as numpy array.

    Returns:
        np.ndarray of shape (N, 5): [x_center, y_center, w, h, conf]
        or empty (0, 5) array if no detections.
    """
    res = yolo_ball.track(
        source=image_bgr,
        conf=0.15,
        imgsz=YOLO_IMGSZ,  # match the model's 1280 training resolution
        classes=[1],
        tracker="bytetrack.yaml",
        persist=True,
        device=DEVICE,
        verbose=False,
    )[0]
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 5), dtype=np.float32)

    xyxy = res.boxes.xyxy.cpu().numpy()
    conf = res.boxes.conf.cpu().numpy()

    x_center = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
    y_center = (xyxy[:, 1] + xyxy[:, 3]) / 2.0
    w = xyxy[:, 2] - xyxy[:, 0]
    h = xyxy[:, 3] - xyxy[:, 1]

    return np.column_stack([x_center, y_center, w, h, conf]).astype(np.float32)


def interpolate_ball_gaps(ball_df: pd.DataFrame, max_gap: int = 5) -> pd.DataFrame:
    """Linear interpolation of ball position for gaps <= max_gap consecutive frames.

    Args:
        ball_df: DataFrame with columns: frame_idx, x_pitch, y_pitch.
            Rows represent frames where ball was detected. Missing frames = gaps.
        max_gap: Maximum gap size (in frames) to interpolate. Gaps > max_gap
            are left unfilled.

    Returns:
        DataFrame with same columns plus interpolated rows for gaps <= max_gap.
        An 'interpolated' boolean column marks which rows were filled.
    """
    if ball_df.empty:
        return ball_df.assign(interpolated=pd.Series(dtype=bool))

    df = ball_df.sort_values("frame_idx").reset_index(drop=True)
    df["interpolated"] = False

    interpolated_rows: list[dict] = []

    for i in range(len(df) - 1):
        frame_a = int(df.loc[i, "frame_idx"])
        frame_b = int(df.loc[i + 1, "frame_idx"])
        gap_size = frame_b - frame_a - 1

        if gap_size < 1 or gap_size > max_gap:
            continue

        x_a, y_a = df.loc[i, "x_pitch"], df.loc[i, "y_pitch"]
        x_b, y_b = df.loc[i + 1, "x_pitch"], df.loc[i + 1, "y_pitch"]

        for j in range(1, gap_size + 1):
            t = j / (gap_size + 1)
            interpolated_rows.append(
                {
                    "frame_idx": frame_a + j,
                    "x_pitch": x_a + t * (x_b - x_a),
                    "y_pitch": y_a + t * (y_b - y_a),
                    "interpolated": True,
                }
            )

    if interpolated_rows:
        interp_df = pd.DataFrame(interpolated_rows)
        df = pd.concat([df, interp_df], ignore_index=True)

    return df.sort_values("frame_idx").reset_index(drop=True)


def compute_setpiece_ball_position(
    ball_detections: pd.DataFrame,
) -> tuple[float, float]:
    """Compute set-piece ball position with frame-1 priority logic.

    Args:
        ball_detections: DataFrame with columns: frame_idx, x_pitch, y_pitch.
            Ball positions projected to pitch coordinates (after interpolation).
            Only rows within pitch bounds should be passed.

    Returns:
        (x_pitch, y_pitch) tuple representing the set-piece ball position.

    Logic:
        1. If frame_idx == 1 has a valid detection within pitch bounds, use it
           (resting ball at set-piece start).
        2. Otherwise, use the median of valid detections in frames 1–5.
        3. If no valid detections in frames 1–5, use median of all valid detections.

    Raises:
        ValueError: If ball_detections is empty (no valid detections at all).
    """
    if ball_detections.empty:
        raise ValueError("No valid ball detections to compute set-piece position.")

    # Priority 1: frame_idx == 1
    frame1 = ball_detections[ball_detections["frame_idx"] == 1]
    if not frame1.empty:
        row = frame1.iloc[0]
        return (float(row["x_pitch"]), float(row["y_pitch"]))

    # Priority 2: median of frames 1–5
    frames_1_to_5 = ball_detections[ball_detections["frame_idx"].between(1, 5)]
    if not frames_1_to_5.empty:
        return (
            float(frames_1_to_5["x_pitch"].median()),
            float(frames_1_to_5["y_pitch"].median()),
        )

    # Priority 3: median of all valid detections
    return (
        float(ball_detections["x_pitch"].median()),
        float(ball_detections["y_pitch"].median()),
    )


def project_points(H: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to an array of 2-D points.

    Parameters
    ----------
    H : np.ndarray
        Shape (3, 3) homography matrix (image pixels → pitch metres).
    pts_xy : np.ndarray
        Shape (N, 2) array of (x, y) coordinates to project.

    Returns
    -------
    np.ndarray
        Shape (N, 2) projected coordinates. Returns the input unchanged if
        pts_xy is empty.
    """
    if len(pts_xy) == 0:
        return pts_xy
    homo = np.column_stack([pts_xy, np.ones(len(pts_xy))])
    out = (H @ homo.T).T
    return out[:, :2] / out[:, 2:3]


def filter_pitch_bounds(coords: np.ndarray) -> np.ndarray:
    """Drop coordinates outside [0, 105] x [0, 68].

    Parameters
    ----------
    coords : np.ndarray
        Nx2 array of (x, y) pitch coordinates in metres.

    Returns
    -------
    np.ndarray
        Subset of *coords* where x ∈ [0, 105] and y ∈ [0, 68].
    """
    if len(coords) == 0:
        return coords
    mask = (
        (coords[:, 0] >= 0) & (coords[:, 0] <= PITCH_LENGTH_M) & (coords[:, 1] >= 0) & (coords[:, 1] <= PITCH_WIDTH_M)
    )
    return coords[mask]


def load_frame(clip_path: Path, frame_idx: int) -> np.ndarray | None:
    """Load a JPEG frame from the clip's img1/ directory. Returns None if missing."""
    fp = clip_path / "img1" / f"{frame_idx:06d}.jpg"
    if not fp.is_file():
        return None
    return cv2.imread(str(fp))


def reset_tracker(yolo) -> None:
    """Reset ByteTrack state to prevent track-ID leakage between clips."""
    if hasattr(yolo, "predictor") and yolo.predictor is not None:
        if hasattr(yolo.predictor, "trackers") and yolo.predictor.trackers:
            yolo.predictor.trackers[0].reset()


def build_detection_rows(
    clip: pd.Series,
    frame_detections: list[dict],
    track_team_map: dict[int, int],
) -> list[dict]:
    """Convert raw per-frame detection dicts to a flat list of row dicts.

    Projects player foot-points to pitch coordinates via the stored homography,
    applies pitch-bounds filtering, attaches team labels from track_team_map,
    and appends referee rows with team=-1. Only players with a valid team label
    (>= 0) and in-bounds pitch coordinates are included.

    Parameters
    ----------
    clip : pd.Series
        Clip metadata (split, clip_id, action_class).
    frame_detections : list[dict]
        Each dict has keys: frame_idx, H (3x3), dets (Nx6), hsv_batch (Nx3),
        ref_dets (Mx5).
    track_team_map : dict[int, int]
        Maps track_id → team label (0 or 1) from global KMeans consensus.

    Returns
    -------
    list[dict]
        One dict per valid detection, ready to be passed to pd.DataFrame().
    """
    rows = []
    for fd in frame_detections:
        H = fd["H"]
        fi = fd["frame_idx"]

        # --- players (tracked, participate in pitch control) ---
        dets = fd["dets"]
        hsv_batch = fd["hsv_batch"]
        if len(dets) > 0:
            feet = np.column_stack([dets[:, 0] + dets[:, 2] / 2, dets[:, 1] + dets[:, 3]])
            pitch_xy = project_points(H, feet)
            for k in range(len(dets)):
                tid = int(dets[k, 5])
                team_lbl = track_team_map.get(tid, -1)
                if team_lbl < 0:
                    continue
                x_m, y_m = float(pitch_xy[k, 0]), float(pitch_xy[k, 1])
                if not (0 <= x_m <= PITCH_LENGTH_M and 0 <= y_m <= PITCH_WIDTH_M):
                    continue
                rows.append(
                    {
                        "split": clip["split"],
                        "clip_id": clip["clip_id"],
                        "action_class": clip["action_class"],
                        "frame_idx": fi,
                        "track_id": tid,
                        "x_m": x_m,
                        "y_m": y_m,
                        "team_kmeans": team_lbl,
                        "is_referee": False,
                        "conf": float(dets[k, 4]),
                        "hsv_h": float(hsv_batch[k, 0]),
                        "hsv_s": float(hsv_batch[k, 1]),
                        "hsv_v": float(hsv_batch[k, 2]),
                        "x1_px": float(dets[k, 0]),
                        "y1_px": float(dets[k, 1]),
                        "x2_px": float(dets[k, 0] + dets[k, 2]),
                        "y2_px": float(dets[k, 1] + dets[k, 3]),
                    }
                )

        # --- referees (YOLO class 2, excluded from pitch control) ---
        ref_dets = fd.get("ref_dets")
        if ref_dets is not None and len(ref_dets) > 0:
            ref_feet = np.column_stack(
                [
                    ref_dets[:, 0] + ref_dets[:, 2] / 2,
                    ref_dets[:, 1] + ref_dets[:, 3],
                ]
            )
            ref_pitch_xy = project_points(H, ref_feet)
            for k in range(len(ref_dets)):
                x_m, y_m = float(ref_pitch_xy[k, 0]), float(ref_pitch_xy[k, 1])
                if not (0 <= x_m <= PITCH_LENGTH_M and 0 <= y_m <= PITCH_WIDTH_M):
                    continue
                rows.append(
                    {
                        "split": clip["split"],
                        "clip_id": clip["clip_id"],
                        "action_class": clip["action_class"],
                        "frame_idx": fi,
                        "track_id": -2,
                        "x_m": x_m,
                        "y_m": y_m,
                        "team_kmeans": -1,
                        "is_referee": True,
                        "conf": float(ref_dets[k, 4]),
                        "hsv_h": float("nan"),
                        "hsv_s": float("nan"),
                        "hsv_v": float("nan"),
                        "x1_px": float(ref_dets[k, 0]),
                        "y1_px": float(ref_dets[k, 1]),
                        "x2_px": float(ref_dets[k, 0] + ref_dets[k, 2]),
                        "y2_px": float(ref_dets[k, 1] + ref_dets[k, 3]),
                    }
                )
    return rows


# ---------- Pitch Control (Laurie Shaw / Spearman model) ----------

GRID_NX = 60
GRID_NY = 40
MAX_SPEED = 5.0
REACTION_TIME = 0.7
SIGMA = 0.45
TIME_TO_INTERCEPT_SIGMOID_K = np.pi / (np.sqrt(3.0) * SIGMA)

# Pre-computed grid and pitch-zone masks (static — do not recompute per frame)
_PC_XS = np.linspace(0.0, PITCH_LENGTH_M, GRID_NX)
_PC_YS = np.linspace(0.0, PITCH_WIDTH_M, GRID_NY)
_PC_XX, _PC_YY = np.meshgrid(_PC_XS, _PC_YS)
_PC_GRID = np.column_stack([_PC_XX.ravel(), _PC_YY.ravel()])  # (GRID_NX*GRID_NY, 2)
_PEN_LEFT = (_PC_XX <= 16.5) & (_PC_YY >= 13.84) & (_PC_YY <= 54.16)
_PEN_RIGHT = (_PC_XX >= PITCH_LENGTH_M - 16.5) & (_PC_YY >= 13.84) & (_PC_YY <= 54.16)
_THIRD_LEFT = _PC_XX <= PITCH_LENGTH_M / 3
_THIRD_RIGHT = _PC_XX >= 2 * PITCH_LENGTH_M / 3


def time_to_intercept(player_xy: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """Compute time-to-intercept under the zero-velocity (static) assumption.

    TTI = REACTION_TIME + distance / MAX_SPEED, following Shaw (2020).
    Under zero velocity, all players are treated as stationary.

    Parameters
    ----------
    player_xy : np.ndarray
        Shape (P, 2): player pitch coordinates in metres.
    target_xy : np.ndarray
        Shape (G, 2): grid cell centres in metres.

    Returns
    -------
    np.ndarray
        Shape (P, G): TTI in seconds for each player-cell pair.
    """
    dist = cdist(player_xy, target_xy)
    return REACTION_TIME + dist / MAX_SPEED


def pitch_control_surface(
    att_xy: np.ndarray, def_xy: np.ndarray, ball_xy: tuple, nx: int = GRID_NX, ny: int = GRID_NY
) -> np.ndarray:
    """Compute a Pitch Control surface using the Laurie Shaw TTI sigmoid model.

    For each grid cell the attacking control probability is the logistic sigmoid
    applied to (TTI_att - TTI_def), where TTI is the minimum time-to-intercept
    across all players of that team. Returns 0.5 everywhere if either team has
    no players.

    Parameters
    ----------
    att_xy : np.ndarray
        Shape (A, 2): attacking player positions in pitch metres.
    def_xy : np.ndarray
        Shape (D, 2): defending player positions in pitch metres.
    ball_xy : tuple
        (x, y) ball position in pitch metres (unused in the surface computation
        itself, present for interface consistency).
    nx : int
        Grid resolution along the pitch length (default GRID_NX=60).
    ny : int
        Grid resolution along the pitch width (default GRID_NY=40).

    Returns
    -------
    np.ndarray
        Shape (ny, nx): attacking team control probability per cell in [0, 1].
    """
    if len(att_xy) == 0 or len(def_xy) == 0:
        return np.full((ny, nx), 0.5)
    grid = _PC_GRID
    tti_att = time_to_intercept(att_xy, grid).min(axis=0)
    tti_def = time_to_intercept(def_xy, grid).min(axis=0)
    delta = tti_att - tti_def
    exponent = np.clip(TIME_TO_INTERCEPT_SIGMOID_K * delta, -500, 500)
    return (1.0 / (1.0 + np.exp(exponent))).reshape(ny, nx)


def split_attack_defend(
    players_xy: np.ndarray, team_labels: np.ndarray, ball_xy: tuple
) -> tuple[np.ndarray, np.ndarray, object]:
    """Split players into attacking and defending teams by nearest-to-ball rule.

    The attacking team is whichever team has the player with the smallest
    Euclidean distance to ball_xy. If fewer than two teams are present, all
    players are assigned to attack and defend is empty.

    Parameters
    ----------
    players_xy : np.ndarray
        Shape (N, 2): player pitch positions in metres.
    team_labels : np.ndarray
        Shape (N,): integer team label per player (-1 = referee, excluded).
    ball_xy : tuple
        (x, y) ball position in pitch metres.

    Returns
    -------
    att_xy : np.ndarray
        Positions of attacking players.
    def_xy : np.ndarray
        Positions of defending players.
    att_team : object
        Team label of the attacking team.
    """
    bx, by = ball_xy
    teams = [
        t for t in np.unique(team_labels) if t is not None and t != -1 and not (isinstance(t, float) and np.isnan(t))
    ]
    if len(teams) < 2:
        return players_xy, np.zeros((0, 2)), teams[0] if teams else None
    min_d: dict = {}
    for t in teams:
        mask = team_labels == t
        if mask.sum() == 0:
            continue
        d = np.linalg.norm(players_xy[mask] - np.array([bx, by]), axis=1)
        min_d[t] = d.min()
    att_team = min(min_d, key=min_d.get)
    def_team = [t for t in min_d if t != att_team][0]
    return players_xy[team_labels == att_team], players_xy[team_labels == def_team], att_team


def summarise_surface(pc: np.ndarray, ball_xy: tuple) -> dict:
    """Compute the five PC summary metrics from a Pitch Control surface.

    The attacking third and penalty box are determined by ball position:
    if ball_x < 52.5 m the attacking direction is left (x <= 35 m), otherwise
    right (x >= 70 m). The relevant penalty box is the one in the attacking
    direction (standard 16.5 m × 40.32 m box).

    Parameters
    ----------
    pc : np.ndarray
        Shape (ny, nx): attacking team control probability per cell.
    ball_xy : tuple
        (x, y) ball position in pitch metres (top-left origin).

    Returns
    -------
    dict
        Keys: pc_mean, pc_at_ball, pc_in_box, pc_in_third, pc_area_gt_0p5.
        pc_in_box and pc_in_third are NaN if no grid cells fall in the region.
    """
    bx, by = ball_xy
    ny, nx = pc.shape
    ix = int(np.clip(round((bx / PITCH_LENGTH_M) * (nx - 1)), 0, nx - 1))
    iy = int(np.clip(round((by / PITCH_WIDTH_M) * (ny - 1)), 0, ny - 1))
    pc_at_ball = float(pc[iy, ix])
    if (ny, nx) == _PC_XX.shape:
        pen_left, pen_right = _PEN_LEFT, _PEN_RIGHT
        third_left, third_right = _THIRD_LEFT, _THIRD_RIGHT
    else:
        # Non-default grid (e.g. a 1x1 cell): masks must match pc.shape, so
        # rebuild them for this resolution rather than index with the static masks.
        xs = np.linspace(0.0, PITCH_LENGTH_M, nx)
        ys = np.linspace(0.0, PITCH_WIDTH_M, ny)
        xx, yy = np.meshgrid(xs, ys)
        pen_left = (xx <= 16.5) & (yy >= 13.84) & (yy <= 54.16)
        pen_right = (xx >= PITCH_LENGTH_M - 16.5) & (yy >= 13.84) & (yy <= 54.16)
        third_left = xx <= PITCH_LENGTH_M / 3
        third_right = xx >= 2 * PITCH_LENGTH_M / 3
    if bx < PITCH_LENGTH_M / 2:
        att_third = third_left
        att_box = pen_left
    else:
        att_third = third_right
        att_box = pen_right
    return {
        "pc_mean": float(pc.mean()),
        "pc_at_ball": pc_at_ball,
        "pc_in_box": float(pc[att_box].mean()) if att_box.any() else np.nan,
        "pc_in_third": float(pc[att_third].mean()) if att_third.any() else np.nan,
        "pc_area_gt_0p5": float((pc > 0.5).mean()),
    }


def expand_balls_to_frames(balls: pd.DataFrame, det: pd.DataFrame) -> pd.DataFrame:
    """Expand per-clip ball positions to per-frame rows matching process_track schema.

    Handles both schemas:
    - Old: already has frame_idx + ball_x_m + ball_y_m columns → returned as-is.
    - New: one row per clip with x_pitch + y_pitch → broadcast to every frame in det.
    """
    if "frame_idx" in balls.columns and "ball_x_m" in balls.columns:
        return balls
    frames = det[["split", "clip_id", "frame_idx"]].drop_duplicates()
    renamed = balls.rename(columns={"x_pitch": "ball_x_m", "y_pitch": "ball_y_m"})
    renamed = renamed[["split", "clip_id", "ball_x_m", "ball_y_m"]]
    return frames.merge(renamed, on=["split", "clip_id"], how="inner")


def process_track(df: pd.DataFrame, track_name: str, team_col: str, balls: pd.DataFrame) -> pd.DataFrame:
    """Compute pitch control for each frame in a detection DataFrame."""
    out = []
    for (split, clip_id, frame_idx), g in df.groupby(["split", "clip_id", "frame_idx"]):
        ball_row = balls[(balls["split"] == split) & (balls["clip_id"] == clip_id) & (balls["frame_idx"] == frame_idx)]
        if ball_row.empty or ball_row["ball_x_m"].isna().any():
            continue
        ball_xy = (float(ball_row["ball_x_m"].iloc[0]), float(ball_row["ball_y_m"].iloc[0]))
        players_xy = g[["x_m", "y_m"]].to_numpy()
        teams = g[team_col].to_numpy()
        att_xy, def_xy, _ = split_attack_defend(players_xy, teams, ball_xy)
        if len(att_xy) == 0 or len(def_xy) == 0:
            continue
        pc = pitch_control_surface(att_xy, def_xy, ball_xy)
        m = summarise_surface(pc, ball_xy)
        action_class = g["action_class"].iloc[0] if "action_class" in g.columns else None
        out.append(
            {
                "split": split,
                "clip_id": clip_id,
                "frame_idx": int(frame_idx),
                "track": track_name,
                "action_class": action_class,
                "n_attackers": int(len(att_xy)),
                "n_defenders": int(len(def_xy)),
                "ball_x_m": ball_xy[0],
                "ball_y_m": ball_xy[1],
                **m,
            }
        )
    return pd.DataFrame(out)
