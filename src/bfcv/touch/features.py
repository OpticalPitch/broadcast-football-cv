"""B5: one row of features per frame for the touch classifier.

The signals are those of the B3 rule, given at every frame instead of only at the peaks
of the trajectory change, and the distance to the players as a number instead of a gate.
Trajectory features are in ball diameters per frame with the camera's motion taken out,
proximity features in player keypoint heights or box heights. No feature carries the
frame index, the place in the window or the clip: the set-piece kick sits at nearly the
same frame in every clip. NaN marks what cannot be measured on a frame. Frame indices
are 1-based.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.interfaces import FrameMotion
from bfcv.touch.ball_series import BallSeries
from bfcv.touch.config import ContactConfig, FeatureConfig, ProximityConfig
from bfcv.touch.contact import body_distances, velocity_pair
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchWindow
from bfcv.touch.pose import nearest_players

# Body points of ``bfcv.touch.contact.BODY_POINTS`` per body part of the features.
BODY_PARTS = {"foot": ("left_foot", "right_foot"), "head": ("head",)}


def _offset_name(k: int) -> str:
    return f"m{-k}" if k < 0 else f"p{k}"


def feature_groups(cfg: FeatureConfig) -> dict[str, list[str]]:
    """The feature columns of ``frame_features`` per group, in table order.

    ``trajectory`` needs the ball positions only, ``proximity`` also the player boxes
    and poses. ``pose`` and ``box`` are the two parts of ``proximity``: the columns that
    read the poses and the three that read only the boxes (L1 pose round). Groups name
    membership; the table is ``trajectory`` then ``proximity`` (``feature_columns``).
    """
    trajectory: list[str] = []
    for hw in cfg.half_windows:
        trajectory.append(f"change_w{hw}")
        for k in cfg.offsets:
            trajectory += [f"change_w{hw}_m{k}", f"change_w{hw}_p{k}"]
        trajectory.append(f"change_w{hw}_peak")
    trajectory += [
        "speed_before",
        "speed_after",
        "speed_balance",
        "turn_angle",
        "n_observed_before",
        "n_observed_after",
        "ball_observed",
        "frames_to_observed",
        "diameter_px",
    ]
    proximity: list[str] = []
    for part in BODY_PARTS:
        proximity.append(f"{part}_dist")
        proximity += [f"{part}_dist_r{r}" for r in cfg.proximity_radii]
        proximity.append(f"{part}_dist_2")
    proximity += [
        "foot_approach",
        "foot_depart",
        "box_dist",
        "box_dist_2",
        "ball_height_in_box",
        "pose_usable",
    ]
    box = ["box_dist", "box_dist_2", "ball_height_in_box"]
    return {
        "trajectory": trajectory,
        "proximity": proximity,
        "pose": [name for name in proximity if name not in box],
        "box": box,
    }


def feature_columns(cfg: FeatureConfig) -> list[str]:
    """All feature columns of ``frame_features``, in table order."""
    groups = feature_groups(cfg)
    return groups["trajectory"] + groups["proximity"]


def _shift(values: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    """(T,) the value ``k`` frames later (earlier for a negative ``k``), NaN past the ends."""
    out = np.full(len(values), np.nan)
    if k == 0:
        out[:] = values
    elif k > 0:
        out[: len(values) - k] = values[k:]
    else:
        out[-k:] = values[: len(values) + k]
    return out


def _nan_min(columns: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
    """(T,) smallest value per frame over the columns, NaN where all are NaN."""
    stacked = np.stack(columns, axis=1)
    return np.where(
        np.isnan(stacked).all(axis=1), np.nan, np.nanmin(np.nan_to_num(stacked, nan=np.inf), axis=1)
    )


def _nan_max(columns: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
    return -_nan_min([-c for c in columns])


def _trajectory_features(
    series: BallSeries, motion: FrameMotion | None, contact: ContactConfig, cfg: FeatureConfig
) -> dict[str, NDArray[np.float64]]:
    out: dict[str, NDArray[np.float64]] = {}
    pairs = [
        velocity_pair(series, motion, replace(contact, half_window=hw)) for hw in cfg.half_windows
    ]
    for hw, (before, after, diameter) in zip(cfg.half_windows, pairs, strict=True):
        dv = after - before
        change = np.hypot(dv[:, 0], dv[:, 1]) / diameter
        out[f"change_w{hw}"] = change
        for k in cfg.offsets:
            out[f"change_w{hw}_m{k}"] = _shift(change, -k)
            out[f"change_w{hw}_p{k}"] = _shift(change, k)
        around = [_shift(change, k) for k in range(-cfg.peak_radius, cfg.peak_radius + 1) if k]
        out[f"change_w{hw}_peak"] = change - _nan_max(around) if around else np.zeros(len(change))
    before, after, diameter = pairs[0]
    speed_before = np.hypot(before[:, 0], before[:, 1]) / diameter
    speed_after = np.hypot(after[:, 0], after[:, 1]) / diameter
    total = speed_before + speed_after
    norms = np.hypot(before[:, 0], before[:, 1]) * np.hypot(after[:, 0], after[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        balance = np.where(total > 0, (speed_after - speed_before) / total, np.nan)
        cosine = np.where(norms > 0, (before * after).sum(axis=1) / norms, np.nan)
    out["speed_before"] = speed_before
    out["speed_after"] = speed_after
    out["speed_balance"] = balance
    out["turn_angle"] = np.arccos(np.clip(cosine, -1.0, 1.0))

    hw = cfg.half_windows[0]
    observed = series.observed.astype(np.float64)
    out["n_observed_before"] = sum(np.nan_to_num(_shift(observed, -k)) for k in range(hw + 1))
    out["n_observed_after"] = sum(np.nan_to_num(_shift(observed, k)) for k in range(hw + 1))
    out["ball_observed"] = observed
    obs = np.flatnonzero(series.observed)
    rows = np.arange(len(series))
    if len(obs):
        right = np.clip(np.searchsorted(obs, rows), 0, len(obs) - 1)
        left = np.clip(right - 1, 0, len(obs) - 1)
        gap = np.minimum(np.abs(obs[right] - rows), np.abs(obs[left] - rows))
        out["frames_to_observed"] = gap.astype(np.float64)
    else:
        out["frames_to_observed"] = np.full(len(series), np.nan)
    out["diameter_px"] = diameter
    return out


def _proximity_features(
    series: BallSeries,
    pose: pd.DataFrame,
    boxes: Mapping[int, Sequence[GtBox]],
    proximity: ProximityConfig,
    cfg: FeatureConfig,
) -> dict[str, NDArray[np.float64]]:
    t = len(series)
    row_of = {int(f): i for i, f in enumerate(series.frame_idx)}
    out: dict[str, NDArray[np.float64]] = {}

    # Per body part the smallest and the second smallest distance over the posed players.
    dist = body_distances(series, pose, boxes, proximity)
    usable = np.zeros(t)
    usable[[row_of[f] for f in dist["frame_idx"].unique().tolist()]] = 1.0
    for part, points in BODY_PARTS.items():
        nearest, second = np.full(t, np.nan), np.full(t, np.nan)
        of_part = dist[dist["body_point"].isin(points)]
        per_player = of_part.groupby(["frame_idx", "track_id"], sort=True)["dist_norm"].min()
        for frame, values in per_player.groupby(level="frame_idx"):
            ranked = np.sort(values.to_numpy(dtype=np.float64))
            nearest[row_of[int(frame)]] = ranked[0]
            if len(ranked) > 1:
                second[row_of[int(frame)]] = ranked[1]
        out[f"{part}_dist"] = nearest
        for r in cfg.proximity_radii:
            out[f"{part}_dist_r{r}"] = _nan_min([_shift(nearest, k) for k in range(-r, r + 1)])
        out[f"{part}_dist_2"] = second
    # Positive where the foot is nearer the ball on the frame than before or after it.
    out["foot_approach"] = _shift(out["foot_dist"], -cfg.trend_offset) - out["foot_dist"]
    out["foot_depart"] = _shift(out["foot_dist"], cfg.trend_offset) - out["foot_dist"]

    box_dist, box_dist_2, height_in_box = (np.full(t, np.nan) for _ in range(3))
    for i, frame in enumerate(series.frame_idx.tolist()):
        x, y = series.xy_px[i]
        if np.isnan(x) or np.isnan(y):
            continue
        picked = nearest_players((float(x), float(y)), boxes.get(frame, ()), 2)
        for rank, (box, dist_px) in enumerate(picked):
            height = box.y2_px - box.y1_px
            if height <= 0:
                continue
            if rank == 0:
                box_dist[i] = dist_px / height
                height_in_box[i] = (float(y) - box.y1_px) / height
            else:
                box_dist_2[i] = dist_px / height
    out["box_dist"] = box_dist
    out["box_dist_2"] = box_dist_2
    out["ball_height_in_box"] = height_in_box
    out["pose_usable"] = usable
    return out


def frame_features(
    window: TouchWindow,
    series: BallSeries,
    motion: FrameMotion | None,
    pose: pd.DataFrame,
    boxes: Mapping[int, Sequence[GtBox]],
    contact: ContactConfig,
    proximity: ProximityConfig,
    cfg: FeatureConfig,
) -> pd.DataFrame:
    """Features of every frame of a clip's label window.

    The features are computed over the whole series, so a frame at the window's edge
    sees the padding around it, and then cut to the window.

    Trajectory group, per half window ``w`` of ``cfg.half_windows``:

    - ``change_w{w}``: ``trajectory_change`` in ball diameters per frame, and
      ``_m{k}`` / ``_p{k}`` the same ``k`` frames before and after.
    - ``change_w{w}_peak``: the change minus its largest value on the other frames
      within ``cfg.peak_radius``; positive on a local peak.

    Trajectory group, with the first half window:

    - ``speed_before``, ``speed_after``: ball diameters per frame.
    - ``speed_balance``: (after - before) / (after + before), -1 to 1.
    - ``turn_angle``: radians between the two velocities, 0 to pi.
    - ``n_observed_before``, ``n_observed_after``: observed positions in the two fits.
    - ``ball_observed``: 1 if the position is a measured box.
    - ``frames_to_observed``: frames to the nearest observed position, 0 if observed.
    - ``diameter_px``: median observed ball diameter of the fit window, pixels.

    Proximity group, per body part ``foot`` and ``head``, in player keypoint heights:

    - ``{part}_dist``: smallest distance from the ball centre over the posed players,
      ``_r{r}`` the smallest over ``r`` frames before and after as well.
    - ``{part}_dist_2``: the same for the second nearest posed player.

    Proximity group, other:

    - ``foot_approach``, ``foot_depart``: ``foot_dist`` ``cfg.trend_offset`` frames
      before and after, minus ``foot_dist``.
    - ``box_dist``, ``box_dist_2``: distance from the ball centre to the nearest and
      second nearest player box, in heights of that box; 0 inside it.
    - ``ball_height_in_box``: the ball centre between top (0) and bottom (1) of the
      nearest box.
    - ``pose_usable``: 1 if the frame has a ball position and a usable pose.

    Args:
        window: the clip's labelled frame window, inclusive.
        series: ball positions of the clip over consecutive frames, the window and its
            padding.
        motion: camera motion of the clip, None for image pixels.
        pose: the clip's rows of a pose table (``bfcv.touch.run.POSE_COLUMNS``).
        boxes: player boxes per frame.
        contact: trajectory change settings; its ``half_window`` is replaced by each of
            ``cfg.half_windows``.
        proximity: body distance settings (keypoint score, height bound).
        cfg: feature settings.

    Returns:
        ``frame_idx`` and ``feature_columns(cfg)``, float64, one row per frame of the
        series inside the window, ascending.
    """
    columns = {
        **_trajectory_features(series, motion, contact, cfg),
        **_proximity_features(series, pose, boxes, proximity, cfg),
    }
    table = pd.DataFrame({"frame_idx": series.frame_idx, **columns})
    inside = (series.frame_idx >= window.start_frame) & (series.frame_idx <= window.end_frame)
    return table.loc[inside, ["frame_idx", *feature_columns(cfg)]].reset_index(drop=True)


def frame_targets(
    frame_idx: NDArray[np.int64], label_frames: Sequence[int], radius: int
) -> NDArray[np.bool_]:
    """(T,) True for the frames within ``radius`` frames of a labelled touch."""
    labels = np.asarray(list(label_frames), dtype=np.int64)
    if len(labels) == 0:
        return np.zeros(len(frame_idx), dtype=bool)
    return (np.abs(frame_idx[:, None] - labels[None, :]) <= radius).any(axis=1)


def stack_window(x: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    """The feature rows of a clip with those of the frames around each row beside them.

    Args:
        x: (T, F) feature rows of consecutive frames.
        radius: frames taken before and after each row.

    Returns:
        (T, (2 * radius + 1) * F): for row t the rows t - radius to t + radius in that
        order, F columns each; NaN where the window leaves the clip.
    """
    if radius < 0:
        raise ValueError("radius must not be negative")
    n, f = x.shape
    out = np.full((n, 2 * radius + 1, f), np.nan)
    for k in range(-radius, radius + 1):
        lo, hi = max(0, -k), min(n, n - k)
        if lo < hi:
            out[lo:hi, k + radius] = x[lo + k : hi + k]
    return out.reshape(n, -1)
