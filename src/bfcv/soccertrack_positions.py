"""A5, SoccerTrack v2 step 2: detected players on the pitch against the GSR positions.

The match is filmed by one fixed stitched panorama per half. The dataset releases its
calibration: a fisheye model (``K``, ``D``, ``Knew``) that undistorts the video, and a
homography from the pitch to the undistorted image. That mapping is metres off on the
left of the pitch, so a second arm corrects it with a thin-plate spline fitted to its
residuals on the released keypoints, and a third (step 2b) with one fitted to MOT feet
against the GSR positions of the first minutes. Each arm takes the foot point of every
detected player to the pitch, where the feet are matched one to one to the GSR positions.
Step 3 adds teams to the detections and compares Pitch Control from the detections with
Pitch Control from the GSR players.

Pitch coordinates are metres with the origin at a pitch corner, 105 by 68 (the GSR files
use the centre spot: ``CENTRE`` is added on reading). Frames are 1-based video frames.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.optimize import linear_sum_assignment

from bfcv.pitch_control import PitchControlConfig, PitchGrid, control_surface
from bfcv.soccertrack import Half
from bfcv.tiling import TileConfig

PITCH_M = (105.0, 68.0)
CENTRE_M = (52.5, 34.0)
GSR_COLUMNS = ["half", "frame", "track_id", "role", "side", "x_m", "y_m"]
FEET_COLUMNS = ["half", "frame", "det_id", "x_px", "y_px", "score", "class_id", "team"]
PAIR_COLUMNS = [
    "kind", "half", "frame", "track_id", "side", "team", "gt_x_m", "gt_y_m", "x_m", "y_m",
    "error_m",
]  # fmt: skip
FIT_COLUMNS = ["mot_frame", "frame", "mot_track", "gsr_track", "x_px", "y_px", "gt_x_m", "gt_y_m"]
SIDES = ("left", "right")

# Image pixels (n, 2) to pitch metres (n, 2).
ToPitch = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class FisheyeCalibration:
    """The released calibration of a fixed camera.

    Attributes:
        camera: (3, 3) fisheye camera matrix ``K`` of the video.
        distortion: (4, 1) fisheye distortion coefficients ``D``.
        new_camera: (3, 3) camera matrix ``Knew`` of the undistorted image.
        homography: (3, 3) pitch metres (corner origin) to undistorted image pixels.
    """

    camera: np.ndarray
    distortion: np.ndarray
    new_camera: np.ndarray
    homography: np.ndarray

    def to_pitch(self, px: np.ndarray) -> np.ndarray:
        """(n, 2) video pixels to (n, 2) pitch metres: undistort, then the inverse
        homography."""
        points = np.asarray(px, dtype=np.float64).reshape(-1, 1, 2)
        if len(points) == 0:
            return np.zeros((0, 2))
        undistorted = cv2.fisheye.undistortPoints(
            points, self.camera, self.distortion, P=self.new_camera
        )
        pitch = cv2.perspectiveTransform(undistorted, np.linalg.inv(self.homography))
        return pitch.reshape(-1, 2)


def load_released(intrinsics: Path, homography: Path) -> FisheyeCalibration:
    """The released calibration. Only ``K``, ``D`` and ``Knew`` are read from the
    intrinsics archive; its pickled members are never loaded."""
    with np.load(intrinsics, allow_pickle=False) as z:
        camera, distortion, new_camera = (np.asarray(z[k], np.float64) for k in ("K", "D", "Knew"))
    h = np.asarray(np.load(homography, allow_pickle=False), np.float64)
    return FisheyeCalibration(camera, distortion.reshape(-1, 1), new_camera, h)


def load_keypoints(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(n, 2) pitch metres and (n, 2) video pixels of the released keypoints, whose file
    maps ``"(x,y)"`` in metres (corner origin) to ``[u, v]`` in pixels."""
    raw = json.loads(path.read_text())
    pitch = np.array([[float(v) for v in key.strip("()").split(",")] for key in raw])
    px = np.array([[float(u), float(v)] for u, v in raw.values()])
    if pitch.shape != px.shape or pitch.shape[1:] != (2,):
        raise ValueError(f"{path}: keypoints are not pairs of 2D points")
    return pitch, px


@dataclass(frozen=True)
class SplineCorrected:
    """A mapping corrected by a thin-plate spline fitted to its residuals on known points."""

    base: ToPitch
    correction: RBFInterpolator

    def to_pitch(self, px: np.ndarray) -> np.ndarray:
        points = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        if len(points) == 0:
            return np.zeros((0, 2))
        out = self.base(points) + self.correction(points)
        if not np.isfinite(out).all():
            raise ValueError("the keypoint correction gave a non-finite position")
        return out


def spline_corrected(
    base: ToPitch, px: np.ndarray, pitch: np.ndarray, smoothing: float
) -> SplineCorrected:
    """``base`` plus a thin-plate spline from the (n, 2) pixels to the residuals of
    ``base`` against their (n, 2) pitch points."""
    residual = pitch - base(px)
    spline = RBFInterpolator(px, residual, kernel="thin_plate_spline", smoothing=smoothing)
    return SplineCorrected(base, spline)


def keypoint_corrected(
    base: ToPitch, pitch: np.ndarray, px: np.ndarray, smoothing: float
) -> SplineCorrected:
    """``base`` plus a thin-plate spline from the pixels to the keypoints' residuals."""
    return spline_corrected(base, px, pitch, smoothing)


def calibration_arms(
    intrinsics: Path, homography: Path, keypoints: Path, smoothing: float
) -> dict[str, ToPitch]:
    """The two arms of step 2: ``released`` and ``keypoints``."""
    released = load_released(intrinsics, homography)
    pitch, px = load_keypoints(keypoints)
    corrected = keypoint_corrected(released.to_pitch, pitch, px, smoothing)
    return {"released": released.to_pitch, "keypoints": corrected.to_pitch}


def keypoint_errors(arms: Mapping[str, ToPitch], keypoints: Path) -> dict[str, np.ndarray]:
    """Per arm, (n,) distance in metres from each keypoint's pixel, mapped, to its pitch
    point (in sample for the ``keypoints`` arm)."""
    pitch, px = load_keypoints(keypoints)
    return {arm: np.linalg.norm(f(px) - pitch, axis=1) for arm, f in arms.items()}


def gsr_frame_count(labels: Mapping[str, Any]) -> int:
    """The last frame of a GSR file."""
    return max(int(Path(img["file_name"]).stem) for img in labels["images"])


def gsr_positions(
    labels: Mapping[str, Any], half: str, frames: Iterable[int], roles: Sequence[str]
) -> pd.DataFrame:
    """``GSR_COLUMNS``: the pitch position (bottom middle of ``bbox_pitch``, moved to the
    corner origin) of every GSR object of a role in ``roles`` on the given frames."""
    wanted = set(frames)
    frame_of = {img["image_id"]: int(Path(img["file_name"]).stem) for img in labels["images"]}
    rows = []
    for a in labels["annotations"]:
        if a.get("supercategory") != "object":
            continue
        frame = frame_of.get(a["image_id"])
        role = (a.get("attributes") or {}).get("role")
        pitch = a.get("bbox_pitch")
        if frame not in wanted or role not in roles or not pitch:
            continue
        rows.append(
            (
                half,
                frame,
                int(a["track_id"]),
                str(role),
                str((a.get("attributes") or {}).get("team")),
                float(pitch["x_bottom_middle"]) + CENTRE_M[0],
                float(pitch["y_bottom_middle"]) + CENTRE_M[1],
            )
        )
    return pd.DataFrame(rows, columns=GSR_COLUMNS)


def scored_frames(last_frame: int, every: int, span: int) -> list[int]:
    """Frames ``every``, ``2 * every``, ... up to ``last_frame - span``."""
    return list(range(every, last_frame - span + 1, every))


def foot_rows(
    half: str,
    frame: int,
    bbox: np.ndarray,
    score: np.ndarray,
    class_id: np.ndarray,
    team: np.ndarray | None = None,
) -> pd.DataFrame:
    """``FEET_COLUMNS``: the bottom centre of each box of one frame, with its team
    cluster (-1 for none)."""
    bbox = np.asarray(bbox, dtype=np.float64).reshape(-1, 4)
    return pd.DataFrame(
        {
            "half": half,
            "frame": frame,
            "det_id": np.arange(len(bbox)),
            "x_px": (bbox[:, 0] + bbox[:, 2]) / 2,
            "y_px": bbox[:, 3],
            "score": np.asarray(score, dtype=np.float64),
            "class_id": np.asarray(class_id, dtype=np.int64),
            "team": -1 if team is None else np.asarray(team, dtype=np.int64),
        }
    )[FEET_COLUMNS]


def feet_on_pitch(feet: pd.DataFrame, to_pitch: ToPitch) -> pd.DataFrame:
    """``feet`` with ``x_m``, ``y_m`` added."""
    xy = to_pitch(feet[["x_px", "y_px"]].to_numpy(float))
    return feet.assign(x_m=xy[:, 0], y_m=xy[:, 1])


def on_pitch(x_m: np.ndarray, y_m: np.ndarray, margin_m: float) -> np.ndarray:
    """(n,) bool: inside the pitch grown by ``margin_m`` on every side."""
    return (
        (x_m >= -margin_m)
        & (x_m <= PITCH_M[0] + margin_m)
        & (y_m >= -margin_m)
        & (y_m <= PITCH_M[1] + margin_m)
    )


def match_frame(det: np.ndarray, gt: np.ndarray, max_m: float) -> list[tuple[int, int, float]]:
    """One-to-one pairs ``(det row, gt row, distance)`` of least total pitch distance
    (Hungarian), pairs over ``max_m`` dropped."""
    if len(det) == 0 or len(gt) == 0:
        return []
    d = np.linalg.norm(det[:, None, :] - gt[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(np.where(d <= max_m, d, max_m * 1e3))
    return [
        (int(r), int(c), float(d[r, c]))
        for r, c in zip(rows, cols, strict=True)
        if d[r, c] <= max_m
    ]


def position_pairs(
    feet: pd.DataFrame, gsr: pd.DataFrame, max_m: float, margin_m: float
) -> pd.DataFrame:
    """``PAIR_COLUMNS``, one row per GSR player (``pair`` or ``missed``) and per unmatched
    detection on the pitch (``false``), over the frames of ``feet``'s halves and frames.

    Args:
        feet: one arm's detections with ``x_m``, ``y_m``.
        gsr: ``GSR_COLUMNS``.
    """
    rows: list[tuple] = []
    gsr_by = {k: g for k, g in gsr.groupby(["half", "frame"])}
    feet = feet[on_pitch(feet["x_m"].to_numpy(), feet["y_m"].to_numpy(), margin_m)]
    feet_by = {k: f for k, f in feet.groupby(["half", "frame"])}
    for key in sorted(set(gsr_by) | set(feet_by)):
        half, frame = key
        g = gsr_by.get(key, pd.DataFrame(columns=GSR_COLUMNS))
        f = feet_by.get(key, pd.DataFrame(columns=["x_m", "y_m", "team"]))
        gt = g[["x_m", "y_m"]].to_numpy(float).reshape(-1, 2)
        det = f[["x_m", "y_m"]].to_numpy(float).reshape(-1, 2)
        team = f["team"].to_numpy(np.int64) if "team" in f else np.full(len(f), -1)
        pairs = match_frame(det, gt, max_m)
        det_of = {c: (r, dist) for r, c, dist in pairs}
        tracks, sides = g["track_id"].to_numpy(), g["side"].to_numpy()
        for j in range(len(gt)):
            head = (half, frame, int(tracks[j]), sides[j])
            if j in det_of:
                r, dist = det_of[j]
                rows.append(("pair", *head, int(team[r]), *gt[j], *det[r], dist))
            else:
                rows.append(("missed", *head, -1, *gt[j], np.nan, np.nan, np.nan))
        taken = {r for r, _, _ in pairs}
        for r in range(len(det)):
            if r not in taken:
                rows.append(
                    ("false", half, frame, -1, None, int(team[r]), np.nan, np.nan, *det[r], np.nan)
                )
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def gsr_velocity(gsr: pd.DataFrame, frames: Iterable[tuple[str, int]], span: int) -> pd.DataFrame:
    """``half, frame, track_id, vx_m, vy_m``: each GSR player's velocity in metres per
    frame between frames ``f - span`` and ``f + span`` (players without both are left
    out)."""
    at = gsr.set_index(["half", "frame", "track_id"])[["x_m", "y_m"]]
    rows = []
    for half, frame in frames:
        for track in gsr[(gsr["half"] == half) & (gsr["frame"] == frame)]["track_id"]:
            before, after = (half, frame - span, track), (half, frame + span, track)
            if before not in at.index or after not in at.index:
                continue
            v = (at.loc[after].to_numpy(float) - at.loc[before].to_numpy(float)) / (2 * span)
            rows.append((half, frame, int(track), v[0], v[1]))
    return pd.DataFrame(rows, columns=["half", "frame", "track_id", "vx_m", "vy_m"])


def timing_gaps(pairs: pd.DataFrame, velocity: pd.DataFrame, min_speed_m: float) -> pd.DataFrame:
    """``gap_m, speed_m``: for each matched pair of a player faster than ``min_speed_m``
    per frame, the gap from GSR position to detection along the player's direction of
    motion, and the speed."""
    p = pairs[pairs["kind"] == "pair"].merge(velocity, on=["half", "frame", "track_id"])
    speed = np.hypot(p["vx_m"], p["vy_m"]).to_numpy()
    fast = speed > min_speed_m
    gap = ((p["x_m"] - p["gt_x_m"]) * p["vx_m"] + (p["y_m"] - p["gt_y_m"]) * p["vy_m"]).to_numpy()
    return pd.DataFrame({"gap_m": gap[fast] / speed[fast], "speed_m": speed[fast]})


def third_labels(x_m: np.ndarray, cuts: tuple[float, float]) -> np.ndarray:
    """(n,) labels of the pitch third in x: ``x<a``, ``xa-b``, ``x>=b``."""
    a, b = cuts
    return np.where(x_m < a, f"x<{a:g}", np.where(x_m < b, f"x{a:g}-{b:g}", f"x>={b:g}"))


def position_score_rows(
    pairs_of: Mapping[str, pd.DataFrame], within_m: Sequence[float], thirds_m: tuple[float, float]
) -> list[dict[str, object]]:
    """Results rows (``check``, ``variant``, ``metric``, ``value``) per arm: GSR players,
    detections, matched and false, precision, recall within each distance, the error of
    the matched pairs; recall, error and false detections also per pitch third."""
    rows: list[dict[str, object]] = []
    labels = list(dict.fromkeys(third_labels(np.array([0.0, thirds_m[0], thirds_m[1]]), thirds_m)))
    for arm, p in pairs_of.items():
        players = p[p["kind"] != "false"]
        matched = p[p["kind"] == "pair"]
        false = p[p["kind"] == "false"]
        error = players["error_m"].to_numpy(float)
        values: list[tuple[str, float]] = [
            ("gsr_players", len(players)),
            ("detections", len(matched) + len(false)),
            ("matched", len(matched)),
            ("false", len(false)),
            ("precision", len(matched) / max(len(matched) + len(false), 1)),
            *(
                (f"recall_{t:g}m", float(np.mean(error <= t)) if len(error) else np.nan)
                for t in within_m
            ),
            ("error_median_m", float(matched["error_m"].median())),
            ("error_p90_m", float(matched["error_m"].quantile(0.9))),
        ]
        player_third = third_labels(players["gt_x_m"].to_numpy(float), thirds_m)
        false_third = third_labels(false["x_m"].to_numpy(float), thirds_m)
        for label in labels:
            own = error[player_third == label]
            hit = own[np.isfinite(own)]
            values += [
                *(
                    (f"recall_{t:g}m_{label}", float(np.mean(own <= t)) if len(own) else np.nan)
                    for t in within_m
                ),
                (f"error_median_m_{label}", float(np.median(hit)) if len(hit) else np.nan),
                (f"false_{label}", int(np.sum(false_third == label))),
            ]
        rows += [
            {"check": "position", "variant": arm, "metric": m, "value": float(v)} for m, v in values
        ]
    return rows


def mot_feet(mot: pd.DataFrame, mot_frames: Iterable[int]) -> pd.DataFrame:
    """``mot_frame, mot_track, x_px, y_px``: the bottom centre of each MOT box of the
    given MOT frames."""
    own = mot[mot["mot_frame"].isin(set(mot_frames))]
    return pd.DataFrame(
        {
            "mot_frame": own["mot_frame"].to_numpy(),
            "mot_track": own["track_id"].to_numpy(),
            "x_px": ((own["x1_px"] + own["x2_px"]) / 2).to_numpy(),
            "y_px": own["y2_px"].to_numpy(),
        }
    )


def tie_tracks(feet: pd.DataFrame, gsr: pd.DataFrame) -> dict[int, int]:
    """MOT track to GSR track, once for all frames: Hungarian on the median pitch
    distance of the two tracks over the frames they share.

    Args:
        feet: ``frame, mot_track, x_m, y_m`` (``frame`` the GSR frame).
        gsr: ``frame, track_id, x_m, y_m``.
    """
    both = feet.merge(gsr[["frame", "track_id", "x_m", "y_m"]], on="frame", suffixes=("", "_g"))
    both["d"] = np.hypot(both["x_m"] - both["x_m_g"], both["y_m"] - both["y_m_g"])
    median = both.groupby(["mot_track", "track_id"])["d"].median().unstack()
    cost = median.to_numpy(float)
    rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
    return {
        int(median.index[r]): int(median.columns[c])
        for r, c in zip(rows, cols, strict=True)
        if np.isfinite(cost[r, c])
    }


def fit_pairs(
    mot: pd.DataFrame,
    gsr: pd.DataFrame,
    mot_frames: Iterable[int],
    offset: int,
    to_pitch: ToPitch,
) -> tuple[pd.DataFrame, dict[int, int]]:
    """``FIT_COLUMNS``: each MOT foot of the given MOT frames with the GSR position of its
    tied GSR track at frame ``mot_frame + 1 + offset``, and the ties.

    Args:
        mot: ``bfcv.soccertrack.load_mot`` boxes.
        gsr: ``GSR_COLUMNS`` of the half the MOT boxes belong to.
        to_pitch: the mapping the tracks are tied by.
    """
    feet = mot_feet(mot, mot_frames)
    feet["frame"] = feet["mot_frame"] + 1 + offset
    xy = to_pitch(feet[["x_px", "y_px"]].to_numpy(float))
    ties = tie_tracks(feet.assign(x_m=xy[:, 0], y_m=xy[:, 1]), gsr)
    feet["gsr_track"] = feet["mot_track"].map(ties)
    feet = feet.dropna(subset=["gsr_track"]).astype({"gsr_track": np.int64})
    target = gsr[["frame", "track_id", "x_m", "y_m"]].rename(
        columns={"track_id": "gsr_track", "x_m": "gt_x_m", "y_m": "gt_y_m"}
    )
    return feet.merge(target, on=["frame", "gsr_track"])[FIT_COLUMNS], ties


def choose_smoothing(
    pairs: pd.DataFrame, base: ToPitch, smoothings: Sequence[float], folds: int
) -> tuple[float, pd.DataFrame]:
    """The smoothing of the fitted spline with the least median held-out distance, ties to
    the larger, by ``folds``-fold cross-validation over contiguous blocks of frames.

    Returns:
        the smoothing, and ``smoothing, fold, n, median_m`` per smoothing and fold, plus a
        row with fold -1 for all held-out pairs of that smoothing.
    """
    frames = np.sort(pairs["frame"].unique())
    blocks = np.array_split(frames, folds)
    px = pairs[["x_px", "y_px"]].to_numpy(float)
    pitch = pairs[["gt_x_m", "gt_y_m"]].to_numpy(float)
    rows = []
    for s in smoothings:
        held: list[np.ndarray] = []
        for k, block in enumerate(blocks):
            test = pairs["frame"].isin(block).to_numpy()
            fitted = spline_corrected(base, px[~test], pitch[~test], float(s))
            d = np.linalg.norm(fitted.to_pitch(px[test]) - pitch[test], axis=1)
            held.append(d)
            rows.append((float(s), k, len(d), float(np.median(d))))
        d = np.concatenate(held)
        rows.append((float(s), -1, len(d), float(np.median(d))))
    table = pd.DataFrame(rows, columns=["smoothing", "fold", "n", "median_m"])
    overall = table[table["fold"] == -1]
    best = overall[overall["median_m"] == overall["median_m"].min()]["smoothing"].max()
    return float(best), table


def name_teams(pairs: pd.DataFrame) -> dict[tuple[str, int], str]:
    """Per half, the naming of clusters 0 and 1 after the GSR sides that agrees with more
    of the matched pairs (cluster 0 is ``left`` on a tie)."""
    names: dict[tuple[str, int], str] = {}
    matched = pairs[(pairs["kind"] == "pair") & (pairs["team"] >= 0)]
    for half in pairs["half"].unique():
        own = matched[matched["half"] == half]
        straight = int(((own["team"] == 0) == (own["side"] == SIDES[0])).sum())
        flip = len(own) - straight
        first, second = SIDES if straight >= flip else SIDES[::-1]
        names[(str(half), 0)], names[(str(half), 1)] = first, second
    return names


def team_purity(pairs: pd.DataFrame, names: Mapping[tuple[str, int], str]) -> float:
    """Share of matched pairs with a team whose named cluster is the player's GSR side."""
    matched = pairs[(pairs["kind"] == "pair") & (pairs["team"] >= 0)]
    named = [names[(str(h), int(t))] for h, t in zip(matched["half"], matched["team"], strict=True)]
    return float(np.mean(np.array(named) == matched["side"].to_numpy())) if named else np.nan


def pitch_control_rows(
    feet: pd.DataFrame,
    gsr: pd.DataFrame,
    names: Mapping[tuple[str, int], str],
    grid: PitchGrid,
    cfg: PitchControlConfig,
    margin_m: float,
) -> pd.DataFrame:
    """Per frame, the control of side ``left`` from the detections against the one from
    the GSR players: ``half, frame, mae_grid, mae_box_left, mae_box_right, share_diff``
    (absolute differences; the share is the mean control over the grid).

    Args:
        feet: one arm's detections with ``x_m``, ``y_m`` and ``team``; players only.
        gsr: ``GSR_COLUMNS`` of the frames to score.
    """
    rows = []
    feet = feet[
        on_pitch(feet["x_m"].to_numpy(), feet["y_m"].to_numpy(), margin_m) & (feet["team"] >= 0)
    ]
    feet_by = {k: f for k, f in feet.groupby(["half", "frame"])}
    for (half, frame), g in gsr.groupby(["half", "frame"]):
        ref = control_surface(
            g.loc[g["side"] == SIDES[0], ["x_m", "y_m"]].to_numpy(float),
            g.loc[g["side"] == SIDES[1], ["x_m", "y_m"]].to_numpy(float),
            grid,
            cfg,
        )
        f = feet_by.get((half, frame), pd.DataFrame(columns=["x_m", "y_m", "team"]))
        side = np.array([names[(str(half), int(t))] for t in f["team"]], dtype=object)
        xy = f[["x_m", "y_m"]].to_numpy(float).reshape(-1, 2)
        own = control_surface(xy[side == SIDES[0]], xy[side == SIDES[1]], grid, cfg)
        diff = np.abs(own - ref)
        rows.append(
            (
                half,
                int(frame),
                float(diff.mean()),
                float(diff[grid.box_left].mean()),
                float(diff[grid.box_right].mean()),
                float(abs(own.mean() - ref.mean())),
            )
        )
    return pd.DataFrame(
        rows, columns=["half", "frame", "mae_grid", "mae_box_left", "mae_box_right", "share_diff"]
    )


def team_score_rows(
    purity_of: Mapping[str, float], control_of: Mapping[str, pd.DataFrame]
) -> list[dict[str, object]]:
    """Results rows per arm: team purity, and the median and 90th percentile over the
    frames of each Pitch Control difference."""
    rows: list[dict[str, object]] = []
    for arm, purity in purity_of.items():
        rows.append({"check": "teams", "variant": arm, "metric": "purity", "value": purity})
        frames = control_of[arm]
        for column in ("mae_grid", "mae_box_left", "mae_box_right", "share_diff"):
            for label, q in (("median", 0.5), ("p90", 0.9)):
                rows.append(
                    {
                        "check": "pitch_control",
                        "variant": arm,
                        "metric": f"pc_{column}_{label}",
                        "value": float(frames[column].quantile(q)),
                    }
                )
    return rows


@dataclass(frozen=True)
class GsrFit:
    """Step 2b: a spline fitted to MOT feet against the GSR positions (``calibration.gsr_fit``).

    Attributes:
        mot: MOT file, relative to the match directory.
        half: the half the MOT boxes belong to.
        offset: MOT frame ``m`` is video and GSR frame ``m + 1 + offset`` (step 1b).
        every: every this many MOT frames are fitted on.
        smoothings: candidates of the cross-validation.
        folds: contiguous blocks of fit frames held out in turn.
        score_after_frame: frames of ``half`` up to this one are not scored.
    """

    mot: Path
    half: str
    offset: int
    every: int
    smoothings: tuple[float, ...]
    folds: int
    score_after_frame: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> GsrFit:
        return cls(
            mot=Path(d["mot"]),
            half=str(d["half"]),
            offset=int(d["offset"]),
            every=int(d["every"]),
            smoothings=tuple(float(s) for s in d["smoothings"]),
            folds=int(d["folds"]),
            score_after_frame=int(d["score_after_frame"]),
        )


@dataclass(frozen=True)
class PanoramaPositionsConfig:
    """The ``panorama_positions`` section and its scoring.

    Attributes:
        name: config name.
        match_dir: the match directory, relative to ``VIDEO_LOCAL_DIR``.
        halves: both halves; every one is scored.
        roles: GSR roles scored.
        every: a frame every this many frames of each half.
        intrinsics, homography, keypoints: released calibration files, relative to the
            match directory.
        smoothing: smoothing of the keypoint correction's thin-plate spline.
        timing_arm: arm whose matched pairs check the GSR timing.
        span: GSR velocity between frames ``f - span`` and ``f + span``.
        min_speed_m: players slower than this, in metres per frame, are left out of the
            timing check.
        max_slope_frames: the run stops if the timing slope is larger in size.
        pipeline_config: pipeline config whose player detector is run, relative to the repo.
        device: torch device of the detector.
        tiles: tile layout of the detector.
        player_class: pipeline class id of players.
        out_dir: outputs, relative to the repo root.
        margin_m: detections outside the pitch grown by this are left out.
        max_match_m: pairs farther apart are not matched.
        within_m: recall is reported within each of these distances.
        thirds_m: the two cuts of the pitch thirds in x.
        results_dir: directory of the eval results tables.
        gsr_fit: step 2b's arm, or None.
        teams: step 3: teams of the detections and Pitch Control, by the team stage and
            the Pitch Control model of ``pipeline_config``.
    """

    name: str
    match_dir: Path
    halves: tuple[Half, ...]
    roles: tuple[str, ...]
    every: int
    intrinsics: Path
    homography: Path
    keypoints: Path
    smoothing: float
    timing_arm: str
    span: int
    min_speed_m: float
    max_slope_frames: float
    pipeline_config: Path
    device: str
    tiles: TileConfig
    player_class: int
    out_dir: Path
    margin_m: float
    max_match_m: float
    within_m: tuple[float, ...]
    thirds_m: tuple[float, float]
    results_dir: Path
    gsr_fit: GsrFit | None = None
    teams: bool = False

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PanoramaPositionsConfig:
        p, score = d["panorama_positions"], d["score"]
        c, t = p["calibration"], p["timing"]
        low, high = (float(v) for v in score["thirds_m"])
        cfg = cls(
            name=name,
            match_dir=Path(p["match_dir"]),
            halves=tuple(
                Half(str(h["name"]), Path(h["video"]), Path(h["gsr"])) for h in p["halves"]
            ),
            roles=tuple(str(r) for r in p["roles"]),
            every=int(p["frames"]["every"]),
            intrinsics=Path(c["intrinsics"]),
            homography=Path(c["homography"]),
            keypoints=Path(c["keypoints"]),
            smoothing=float(c["smoothing"]),
            timing_arm=str(t["arm"]),
            span=int(t["span"]),
            min_speed_m=float(t["min_speed_m"]),
            max_slope_frames=float(t["max_slope_frames"]),
            pipeline_config=Path(p["pipeline_config"]),
            device=str(p["device"]),
            tiles=TileConfig.from_dict(p["tiles"]),
            player_class=int(p["player_class"]),
            out_dir=Path(p["out_dir"]),
            margin_m=float(score["pitch_margin_m"]),
            max_match_m=float(score["max_match_m"]),
            within_m=tuple(float(v) for v in score["within_m"]),
            thirds_m=(low, high),
            results_dir=Path(score["results_dir"]),
            gsr_fit=GsrFit.from_dict(c["gsr_fit"]) if "gsr_fit" in c else None,
            teams=bool(p.get("teams", False)),
        )
        if not cfg.halves or cfg.every < 1 or cfg.span < 1 or low >= high:
            raise ValueError("panorama_positions: halves, frames, timing and thirds must be set")
        if cfg.timing_arm not in ("released", "keypoints"):
            raise ValueError(f"panorama_positions: no arm {cfg.timing_arm!r}")
        return cfg

    @property
    def feet(self) -> Path:
        return self.out_dir / "feet.parquet"

    @property
    def gsr(self) -> Path:
        return self.out_dir / "gsr.parquet"

    @property
    def timing(self) -> Path:
        return self.out_dir / "timing.json"

    @property
    def fit_pairs(self) -> Path:
        return self.out_dir / "gsr_fit_pairs.parquet"

    @property
    def fit_card(self) -> Path:
        return self.out_dir / "gsr_fit.json"

    def frames_of(self, half: str, last_frame: int) -> list[int]:
        """The scored frames of a half."""
        frames = scored_frames(last_frame, self.every, self.span)
        if self.gsr_fit is not None and half == self.gsr_fit.half:
            frames = [f for f in frames if f > self.gsr_fit.score_after_frame]
        return frames
