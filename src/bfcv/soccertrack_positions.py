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

from bfcv.interfaces import Image, TeamLabels, Tracks
from bfcv.pitch_control import EmptyTeamError, PitchControlConfig, PitchGrid, surface
from bfcv.soccertrack import Half
from bfcv.team import HsvCrop, HsvKMeansConfig, KMeansParams, jersey_hsv, thesis_xywh
from bfcv.tiling import TileConfig

PITCH_M = (105.0, 68.0)
CENTRE_M = (52.5, 34.0)
GSR_COLUMNS = ["half", "frame", "track_id", "role", "side", "x_m", "y_m"]
FEET_COLUMNS = [
    "half", "frame", "det_id", "x_px", "y_px", "score", "class_id", "team", "goalkeeper",
]  # fmt: skip
# Step 3d: the class the detector's goalkeepers get while they are kept apart; their rows
# are written as players with ``goalkeeper`` set.
GOALKEEPER_CLASS = 4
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
    goalkeeper: np.ndarray | None = None,
) -> pd.DataFrame:
    """``FEET_COLUMNS``: the bottom centre of each box of one frame, with its team
    cluster (-1 for none) and whether the detector called it a goalkeeper."""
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
            "goalkeeper": False if goalkeeper is None else np.asarray(goalkeeper, dtype=bool),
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


NAMINGS = ("swap", "majority")


def name_teams(pairs: pd.DataFrame, naming: str = "swap") -> dict[tuple[str, int], str]:
    """Per half, the GSR side each team cluster stands for.

    ``swap`` (step 3, two clusters): the naming of clusters 0 and 1 that agrees with more
    of the matched pairs (cluster 0 is ``left`` on a tie). ``majority`` (step 3b, any
    number of clusters): each cluster after the side most of its matched pairs have
    (``left`` on a tie); clusters without a matched pair get no name.
    """
    names: dict[tuple[str, int], str] = {}
    matched = pairs[(pairs["kind"] == "pair") & (pairs["team"] >= 0)]
    if naming == "majority":
        for (half, team), own in matched.groupby(["half", "team"]):
            left = int((own["side"] == SIDES[0]).sum())
            names[(str(half), int(team))] = SIDES[0] if left >= len(own) - left else SIDES[1]
        return names
    if naming != "swap":
        raise ValueError(f"naming must be one of {NAMINGS}: {naming!r}")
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
    named = np.array(
        [
            names.get((str(h), int(t)))
            for h, t in zip(matched["half"], matched["team"], strict=True)
        ],
        dtype=object,
    )
    keep = np.array([n is not None for n in named], dtype=bool)
    if not keep.any():
        return np.nan
    return float(np.mean(named[keep] == matched["side"].to_numpy()[keep]))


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
    (absolute differences; the share is the mean control over the grid) and
    ``empty_team``. A frame where the detections leave a side empty is flagged there and
    its differences are NaN (W3: it was scored as an even 0.5 before).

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
        ref = surface(
            g.loc[g["side"] == SIDES[0], ["x_m", "y_m"]].to_numpy(float),
            g.loc[g["side"] == SIDES[1], ["x_m", "y_m"]].to_numpy(float),
            grid,
            cfg,
        )
        f = feet_by.get((half, frame), pd.DataFrame(columns=["x_m", "y_m", "team"]))
        side = np.array([names.get((str(half), int(t))) for t in f["team"]], dtype=object)
        xy = f[["x_m", "y_m"]].to_numpy(float).reshape(-1, 2)
        try:
            own = surface(xy[side == SIDES[0]], xy[side == SIDES[1]], grid, cfg)
        except EmptyTeamError:
            rows.append((half, int(frame), np.nan, np.nan, np.nan, np.nan, True))
            continue
        diff = np.abs(own - ref)
        rows.append(
            (
                half,
                int(frame),
                float(diff.mean()),
                float(diff[grid.box_left].mean()),
                float(diff[grid.box_right].mean()),
                float(abs(own.mean() - ref.mean())),
                False,
            )
        )
    return pd.DataFrame(
        rows,
        columns=["half", "frame", "mae_grid", "mae_box_left", "mae_box_right", "share_diff",
                 "empty_team"],
    )  # fmt: skip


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
        if "empty_team" in frames.columns:
            rows.append({"check": "pitch_control", "variant": arm,
                         "metric": "pc_frames_empty_team",
                         "value": float(frames["empty_team"].sum())})  # fmt: skip
    return rows


def torso_lab(image_bgr: Image, bbox_xywh: np.ndarray, crop: HsvCrop) -> np.ndarray:
    """(3,) mean CIE Lab (OpenCV 8-bit ranges) of a box's torso band, cut exactly as
    ``bfcv.team.jersey_hsv`` cuts it; NaN if the band has no area."""
    x, y, w, h = bbox_xywh
    x1, x2 = int(x + crop.x_lo * w), int(x + crop.x_hi * w)
    y1, y2 = int(y + crop.y_lo * h), int(y + crop.y_hi * h)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image_bgr.shape[1] - 1, x2), min(image_bgr.shape[0] - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return np.full(3, np.nan)
    band = image_bgr[y1:y2, x1:x2]
    return cv2.cvtColor(band, cv2.COLOR_BGR2LAB).reshape(-1, 3).mean(axis=0)


class LabKMeansTeams:
    """Step 3b's ``lab`` arm: KMeans on the mean Lab colour of each row's torso band.

    Every row is clustered on its own (the rows of step 3b are one box per track); rows
    without a band get -1.
    """

    def __init__(self, crop: HsvCrop, kmeans: KMeansParams) -> None:
        self._crop = crop
        self._kmeans = kmeans

    def assign(self, tracks: Tracks, images: Mapping[int, Image]) -> TeamLabels:
        xywh = thesis_xywh(tracks.detections.bbox_xyxy_px)
        frames = tracks.detections.frame_idx
        features = np.array(
            [torso_lab(images[int(f)], xywh[k], self._crop) for k, f in enumerate(frames)]
        ).reshape(-1, 3)
        team = np.full(len(tracks), -1, dtype=np.int64)
        valid = ~np.isnan(features).any(axis=1)
        if valid.any():
            km = self._kmeans.build(min(int(valid.sum()), self._kmeans.n_clusters))
            team[valid] = km.fit_predict(features[valid])
        return TeamLabels(team=team, features=features)


TEAM_STAGES = ("pipeline", "hsv", "lab", "gsr")


def goalkeeper_clusters(
    field_x: np.ndarray, field_team: np.ndarray, keeper_x: np.ndarray, width: float
) -> np.ndarray:
    """Step 3d: the cluster of each goalkeeper box of a half.

    The cluster whose field players stand farther left in the image on average defends
    the left goal; a goalkeeper whose foot is in the left half of the image takes it,
    any other the other cluster.

    Args:
        field_x: (n,) image x of the field players' feet over the half's scored frames.
        field_team: (n,) their clusters, 0 or 1 (-1 rows are left out).
        keeper_x: (m,) image x of the goalkeepers' feet.
        width: frame width in pixels.

    Returns:
        (m,) cluster per goalkeeper; -1 if the half has not both clusters.
    """
    known = field_team >= 0
    means = {
        int(c): float(field_x[known & (field_team == c)].mean())
        for c in np.unique(field_team[known])
    }
    if sorted(means) != [0, 1]:
        return np.full(len(keeper_x), -1, dtype=np.int64)
    left = min(means, key=lambda c: means[c])
    return np.where(np.asarray(keeper_x) < width / 2, left, 1 - left).astype(np.int64)


@dataclass(frozen=True)
class KeeperArea:
    """Step 3e: the area in front of each goal where the rule looks for its goalkeeper.

    Attributes:
        depth_m: from the goal line into the pitch.
        width_m: about the pitch's middle in y.
    """

    depth_m: float
    width_m: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> KeeperArea:
        area = cls(float(d["depth_m"]), float(d["width_m"]))
        if not (0 < area.depth_m < PITCH_M[0] / 2 and 0 < area.width_m <= PITCH_M[1]):
            raise ValueError(f"teams.goalkeepers.by_position out of the pitch: {area}")
        return area


def goalkeepers_by_position(feet: pd.DataFrame, area: KeeperArea, behind_m: float) -> pd.DataFrame:
    """Step 3e: one arm's player boxes with each goal's goalkeeper given the cluster
    defending that goal.

    Per frame and goal, the box in the goal's ``area`` (its foot up to ``behind_m``
    behind the goal line) nearest the goal line is the goalkeeper. Its cluster comes
    from ``goalkeeper_clusters`` on pitch x, per half, with every box of the half that
    has a cluster as the field boxes; where that gives none, the box keeps its own.

    Args:
        feet: ``half``, ``frame``, ``x_m``, ``y_m``, ``team`` (cluster, -1 for none).

    Returns:
        ``feet`` with ``team`` rewritten on the picked rows and ``keeper`` (bool) added.
    """
    x = feet["x_m"].to_numpy(float)
    y = feet["y_m"].to_numpy(float)
    team = feet["team"].to_numpy(np.int64).copy()
    keeper = np.zeros(len(feet), dtype=bool)
    in_y = np.abs(y - PITCH_M[1] / 2) <= area.width_m / 2
    to_line = (x, PITCH_M[0] - x)  # the goal at x = 0, the goal at x = 105
    for rows in feet.groupby("half", sort=False).indices.values():
        picked = []
        for idx in feet.iloc[rows].groupby("frame", sort=False).indices.values():
            idx = rows[idx]
            for d in to_line:
                cand = idx[in_y[idx] & (d[idx] >= -behind_m) & (d[idx] <= area.depth_m)]
                if len(cand):
                    picked.append(int(cand[np.argmin(d[cand])]))
        at = np.array(picked, dtype=np.int64)
        cluster = goalkeeper_clusters(x[rows], team[rows], x[at], PITCH_M[0])
        team[at] = np.where(cluster >= 0, cluster, team[at])
        keeper[at] = True
    return feet.assign(team=team, keeper=keeper)


def gsr_teams(feet: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Teams from GSR: one arm's boxes with ``team`` the index in ``SIDES`` of the side of
    the GSR player each is matched to, -1 for a box with no match.

    Args:
        feet: the arm's boxes with ``x_m``, ``y_m``.
        pairs: the arm's ``PAIR_COLUMNS`` from those boxes.
    """
    key = ["half", "frame", "x_m", "y_m"]
    matched = pairs.loc[pairs["kind"] == "pair", [*key, "side"]]
    side = feet[key].merge(matched, on=key, how="left", validate="many_to_one")["side"]
    team = np.array([SIDES.index(s) if s in SIDES else -1 for s in side], dtype=np.int64)
    return feet.assign(team=team)


def defender_right(
    card: Mapping[str, Any], gsr: pd.DataFrame, names: Mapping[tuple[str, int], str]
) -> dict[str, float]:
    """Step 7: per half, 1 if the cluster voted defender of the goal at x = 0 is named
    the side whose GSR goalkeeper stands nearer that goal on average, else 0; NaN without
    both GSR goalkeepers or a vote."""
    out = {}
    keepers = gsr[gsr["role"] == "goalkeeper"]
    for half, info in card.items():
        by_side = keepers[keepers["half"] == half].groupby("side")["x_m"].mean()
        voted = info.get("defender", {}).get("0")
        if len(by_side) != 2 or voted is None:
            out[half] = float("nan")
            continue
        out[half] = float(names.get((half, int(voted))) == by_side.idxmin())
    return out


def kit_pass_rows(
    rows: Sequence[Mapping[str, Any]], rule: Mapping[str, Any]
) -> list[dict[str, object]]:
    """Step 7's pass rule on one arm: field and goalkeeper purity, and Pitch Control over
    the grid (median) at most ``pc_grid_above_gsr_max`` above the same boxes with GSR's
    teams. A missing number is not met."""
    arm = str(rule["arm"])
    value = {(r["check"], r["variant"], r["metric"]): float(r["value"]) for r in rows}
    nan = float("nan")
    player = value.get(("teams", arm, "purity_player"), nan)
    keeper = value.get(("teams", arm, "purity_goalkeeper"), nan)
    above = value.get(("pitch_control", arm, "pc_mae_grid_median"), nan) - value.get(
        ("pitch_control", f"{arm}_gsr_teams", "pc_mae_grid_median"), nan
    )
    lines = [
        ("purity_player", player, player >= float(rule["purity_player_min"]) - 1e-9),
        ("purity_goalkeeper", keeper, keeper >= float(rule["purity_goalkeeper_min"]) - 1e-9),
        ("pc_grid_above_gsr", above, above <= float(rule["pc_grid_above_gsr_max"]) + 1e-9),
    ]
    out: list[dict[str, object]] = []
    for metric, v, ok in lines:
        out += [
            {"check": "pass_rule", "variant": arm, "metric": metric, "value": v},
            {"check": "pass_rule", "variant": arm, "metric": f"{metric}_met",
             "value": float(bool(ok) and not np.isnan(v))},
        ]  # fmt: skip
    met = all(r["value"] == 1.0 for r in out if str(r["metric"]).endswith("_met"))
    out.append({"check": "pass_rule", "variant": arm, "metric": "met", "value": float(met)})
    return out


def keeper_score_rows(
    arm: str, feet: pd.DataFrame, pairs: pd.DataFrame, roles: pd.DataFrame
) -> list[dict[str, object]]:
    """Results rows of step 3e's rule for one arm: boxes picked, the share of picked
    boxes matched to a GSR player that are a goalkeeper, and the share of matched GSR
    goalkeepers whose box was picked.

    Args:
        feet: the arm's boxes after ``goalkeepers_by_position``.
        pairs: the arm's ``PAIR_COLUMNS`` from those boxes.
        roles: ``half``, ``frame``, ``track_id``, ``role`` of the GSR players.
    """
    key = ["half", "frame", "x_m", "y_m"]
    picked = feet.loc[feet["keeper"], key].assign(picked=True)
    matched = pairs[pairs["kind"] == "pair"].merge(
        roles, on=["half", "frame", "track_id"], how="left"
    )
    matched = matched.merge(picked, on=key, how="left", validate="many_to_one")
    hit = matched["picked"].eq(True).to_numpy()
    is_keeper = (matched["role"] == "goalkeeper").to_numpy()
    values = {
        "keeper_picked": float(len(picked)),
        "keeper_precision": float(is_keeper[hit].mean()) if hit.any() else float("nan"),
        "keeper_recall": float(hit[is_keeper].mean()) if is_keeper.any() else float("nan"),
    }
    return [{"check": "teams", "variant": arm, "metric": m, "value": v} for m, v in values.items()]


@dataclass(frozen=True)
class KeeperKit:
    """Step 7: each goal's goalkeeper picked per window by kit and position.

    Attributes:
        thirds_m: a track whose mean foot lies under the first (goal at x = 0) or from the
            second (goal at x = 105) pitch x is a candidate for that goal.
        percentile: the candidate farthest in colour from both team centres is the
            goalkeeper if that distance exceeds this percentile of the field tracks'
            distances to their own centre in the half.
        refit: fit the team clusters again without the goalkeeper tracks.
    """

    thirds_m: tuple[float, float]
    percentile: float
    refit: bool

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> KeeperKit:
        low, high = (float(v) for v in d["thirds_m"])
        kit = cls((low, high), float(d["percentile"]), bool(d["refit"]))
        if not (0 < low < high < PITCH_M[0] and 0 < kit.percentile < 100):
            raise ValueError(
                f"teams.goalkeepers.by_kit: thirds within the pitch, percentile in (0, 100): {kit}"
            )
        return kit


@dataclass(frozen=True)
class KeeperFeature:
    """Step 8, decision (c): each goal's goalkeeper picked per window by the learned team
    feature of a ``team_feature`` config (passes 1 and 2 of ``team_feature.pick_keepers``),
    the field teams staying HSV's.

    Attributes:
        config: the ``team_feature`` config whose final model is used.
        sha256: the model's checksum, pinned; the run refuses another file.
        tau: the goalkeeper threshold, pinned; it must equal the one in the model's card.
        thirds_m: a track whose mean foot lies under the first (goal at x = 0) or from the
            second (goal at x = 105) pitch x is a candidate for that goal.
        refit: fit the HSV team clusters again without the goalkeeper tracks.
    """

    config: Path
    sha256: str
    tau: float
    thirds_m: tuple[float, float]
    refit: bool

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> KeeperFeature:
        low, high = (float(v) for v in d["thirds_m"])
        out = cls(Path(d["config"]), str(d["sha256"]), float(d["tau"]), (low, high),
                  bool(d["refit"]))  # fmt: skip
        if not (0 < low < high < PITCH_M[0]) or len(out.sha256) != 64 or out.tau < 0:
            raise ValueError(f"teams.goalkeepers.by_feature: thirds, sha256 or tau: {out}")
        return out


def track_means(samples: Mapping[int, Sequence[np.ndarray]]) -> dict[int, np.ndarray]:
    """Track id -> (3,) mean of its valid HSV samples; tracks without one are left out."""
    out = {}
    for uid, rows in samples.items():
        stacked = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
        valid = ~np.isnan(stacked).any(axis=1)
        if valid.any():
            out[int(uid)] = stacked[valid].mean(axis=0)
    return out


def kit_keepers(
    means: Mapping[int, np.ndarray],
    centroids: np.ndarray,
    labels: Mapping[int, int],
    windows: Mapping[int, Mapping[int, float]],
    kit: KeeperKit,
) -> tuple[dict[int, dict[int, int]], float]:
    """Step 7: per window and goal, the goalkeeper track by kit and position.

    Args:
        means: track id -> mean HSV.
        centroids: (2, 3) team centres of the half.
        labels: track id -> team cluster of the half's fit.
        windows: scored frame -> {track id: mean foot pitch x of the track in the window}.
        kit: the rule's values.

    Returns:
        scored frame -> {goal (0 at x = 0, 1 at x = 105): track id}, and the colour
        threshold (the field tracks' percentile); a goal without a pick is absent.
    """
    own = [
        float(np.linalg.norm(means[u] - centroids[c]))
        for u, c in labels.items()
        if u in means and 0 <= c < len(centroids)
    ]
    if len(centroids) < 2 or not own:
        return {}, float("nan")
    threshold = float(np.percentile(own, kit.percentile))
    picked: dict[int, dict[int, int]] = {}
    for frame, xs in windows.items():
        for goal in (0, 1):
            cand = [
                u
                for u, x in xs.items()
                if u in means and (x < kit.thirds_m[0] if goal == 0 else x >= kit.thirds_m[1])
            ]
            if not cand:
                continue
            far = [float(np.linalg.norm(centroids - means[u], axis=1).min()) for u in cand]
            best = int(np.argmax(far))
            if far[best] > threshold:
                picked.setdefault(frame, {})[goal] = cand[best]
    return picked, threshold


def defending_clusters(rows: pd.DataFrame) -> dict[str, Any]:
    """Step 7: which cluster defends which goal in a half, by vote.

    In every frame the outfield box nearest each goal line votes for its cluster as that
    goal's defender; the majority decides. If both goals come out the same cluster, the
    goal with the clearer majority keeps it and the other goal takes the other cluster.

    Args:
        rows: ``frame``, ``x_m`` (pitch x) and ``team`` (0 or 1; other rows are left
            out) of the outfield boxes of a half.

    Returns:
        ``defender`` ({goal: cluster}), the vote shares per goal and whether the two
        votes agreed (``consistent``); ``defender`` is empty without votes.
    """
    known = rows[rows["team"].isin([0, 1])]
    votes: dict[int, np.ndarray] = {0: np.zeros(2), 1: np.zeros(2)}
    for _, g in known.groupby("frame", sort=False):
        x = g["x_m"].to_numpy(float)
        team = g["team"].to_numpy(np.int64)
        votes[0][team[int(np.argmin(x))]] += 1
        votes[1][team[int(np.argmax(x))]] += 1
    if votes[0].sum() == 0:
        return {"defender": {}, "share": {}, "consistent": False}
    share = {g: float(v.max() / v.sum()) for g, v in votes.items()}
    choice = {g: int(np.argmax(v)) for g, v in votes.items()}
    consistent = choice[0] != choice[1]
    if not consistent:
        keep = 0 if share[0] >= share[1] else 1
        choice[1 - keep] = 1 - choice[keep]
    return {"defender": choice, "share": share, "consistent": consistent}


@dataclass(frozen=True)
class ByTrack:
    """Step 3c: teams by track over a window around each scored frame.

    Attributes:
        half_window: the window runs from ``f - half_window`` to ``f + half_window``.
        step: every this many frames of the window are detected and tracked.
        frame_rate: ByteTrack's ``frame_rate`` for the sampled frames.
    """

    half_window: int
    step: int
    frame_rate: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ByTrack:
        out = cls(int(d["half_window"]), int(d["step"]), float(d["frame_rate"]))
        if out.step < 1 or out.half_window < 0 or out.half_window % out.step:
            raise ValueError("teams.by_track: half_window must be a multiple of step")
        return out

    def frames(self, frame: int, last_frame: int) -> list[int]:
        """The window frames of a scored frame that lie in the half, ascending."""
        lo, hi = frame - self.half_window, frame + self.half_window
        return [f for f in range(lo, hi + 1, self.step) if 1 <= f <= last_frame]


def window_samples(
    tracked: Sequence[tuple[int, Tracks]],
    images: Mapping[int, Image],
    crop: HsvCrop,
    player_class: int,
    scored_frame: int,
    first_uid: int,
    feet: dict[int, list[tuple[int, float, float]]] | None = None,
    uids_out: dict[int, np.ndarray] | None = None,
) -> tuple[dict[int, list[np.ndarray]], Tracks, np.ndarray, int]:
    """One window's torso HSV samples per track, and the scored frame's rows.

    Track ids of the window are renumbered from ``first_uid`` so they stay unique over a
    half; a row without a track (-1) is a track of its own. Only rows of
    ``player_class`` give samples. With ``feet``, each such row's foot (frame, x px,
    y px) is appended to its track's list there (step 7). With ``uids_out``, each window
    frame's (n,) uid per row goes there (step 8).

    Returns:
        samples (uid -> HSV samples in frame order), the scored frame's ``Tracks``, (n,)
        uid per row of it, and the next free uid.
    """
    uid_of: dict[int, int] = {}
    samples: dict[int, list[np.ndarray]] = {}
    scored: tuple[Tracks, np.ndarray] | None = None
    next_uid = first_uid
    for frame, tracks in tracked:
        uids = np.empty(len(tracks), dtype=np.int64)
        for k, tid in enumerate(tracks.track_id.tolist()):
            if tid < 0:
                uids[k], next_uid = next_uid, next_uid + 1
            else:
                if tid not in uid_of:
                    uid_of[tid], next_uid = next_uid, next_uid + 1
                uids[k] = uid_of[tid]
        if uids_out is not None:
            uids_out[int(frame)] = uids
        xywh = thesis_xywh(tracks.detections.bbox_xyxy_px)
        boxes = tracks.detections.bbox_xyxy_px
        for k in np.flatnonzero(tracks.detections.class_id == player_class):
            hsv = jersey_hsv(images[frame], xywh[k], crop)
            if not np.isnan(hsv).any():
                samples.setdefault(int(uids[k]), []).append(hsv)
            if feet is not None:
                foot = (int(frame), float((boxes[k, 0] + boxes[k, 2]) / 2), float(boxes[k, 3]))
                feet.setdefault(int(uids[k]), []).append(foot)
        if frame == scored_frame:
            scored = (tracks, uids)
    if scored is None:
        raise ValueError(f"frame {scored_frame} is not in its window")
    return samples, scored[0], scored[1], next_uid


@dataclass(frozen=True)
class TeamStage:
    """The ``teams`` section: which team stage labels the detections, and how its
    clusters are named after the GSR sides.

    Attributes:
        stage: ``pipeline`` (step 3: the team section of ``pipeline_config``), ``hsv``
            (step 3b: the team section of ``team_config``, an ``hsv_kmeans`` one),
            ``lab`` (step 3b: ``LabKMeansTeams`` with the crop and KMeans of
            ``team_config``'s team section) or ``gsr`` (scored only: each matched
            detection takes its GSR player's side, ``gsr_teams``).
        team_config: pipeline config whose team section is used; None for ``pipeline``
            and ``gsr``.
        naming: ``swap`` for ``pipeline``, ``majority`` otherwise (``name_teams``).
        by_track: step 3c, or None for one box per track (steps 3 and 3b).
        n_clusters: k in place of ``team_config``'s, or None for its own.
        goalkeeper_model_class: step 3d: the detector's goalkeeper class, kept apart and
            given a cluster by ``goalkeeper_clusters``; None merges it into players.
        keeper_area: step 3e: each goal's goalkeeper picked by position on the pitch
            (``goalkeepers_by_position``) before scoring; None for no such rule.
        keeper_kit: step 7: each goal's goalkeeper picked per window by kit and position
            in the run (``kit_keepers``), its side from ``defending_clusters``; None for
            no such rule.
        keeper_feature: step 8 (c): the same with the learned feature in place of kit;
            None for no such rule.
    """

    stage: str
    team_config: Path | None
    naming: str
    by_track: ByTrack | None = None
    n_clusters: int | None = None
    goalkeeper_model_class: int | None = None
    keeper_area: KeeperArea | None = None
    keeper_kit: KeeperKit | None = None
    keeper_feature: KeeperFeature | None = None

    @property
    def picks_keepers(self) -> bool:
        """Goalkeepers picked per window in the run and sided by vote (steps 7 and 8)."""
        return self.keeper_kit is not None or self.keeper_feature is not None

    @classmethod
    def from_value(cls, value: Any) -> TeamStage | None:
        """``false``/absent: no teams; ``true``: step 3; a mapping: step 3b."""
        if value is None or value is False:
            return None
        if value is True:
            return cls("pipeline", None, "swap")
        stage = str(value["stage"])
        if stage not in TEAM_STAGES[1:]:
            raise ValueError(f"teams.stage must be one of {TEAM_STAGES[1:]}: {stage!r}")
        if stage == "gsr":
            if set(value) != {"stage"}:
                raise ValueError("teams.stage gsr takes no other key")
            return cls("gsr", None, "majority")
        by_track = ByTrack.from_dict(value["by_track"]) if "by_track" in value else None
        if by_track is not None and stage != "hsv":
            raise ValueError("teams.by_track needs stage hsv")
        keepers = value.get("goalkeepers")
        n_clusters = value.get("n_clusters")
        if keepers is not None and (by_track is None or n_clusters != 2):
            raise ValueError("teams.goalkeepers needs by_track and n_clusters 2")
        if keepers is not None and "by_kit" in keepers and set(keepers) != {"by_kit"}:
            raise ValueError("teams.goalkeepers.by_kit takes no model_class or by_position")
        if keepers is not None and "by_feature" in keepers and set(keepers) != {"by_feature"}:
            raise ValueError("teams.goalkeepers.by_feature takes no other rule")
        return cls(
            stage,
            Path(value["team_config"]),
            "majority",
            by_track,
            None if n_clusters is None else int(n_clusters),
            None
            if keepers is None or "model_class" not in keepers
            else int(keepers["model_class"]),
            None
            if keepers is None or "by_position" not in keepers
            else KeeperArea.from_dict(keepers["by_position"]),
            None
            if keepers is None or "by_kit" not in keepers
            else KeeperKit.from_dict(keepers["by_kit"]),
            None
            if keepers is None or "by_feature" not in keepers
            else KeeperFeature.from_dict(keepers["by_feature"]),
        )

    def build(self, team: HsvKMeansConfig | Any) -> Any:
        """The assigner of the ``lab`` stage from an ``hsv_kmeans`` team section."""
        if self.stage != "lab" or not isinstance(team, HsvKMeansConfig):
            raise ValueError("the lab stage needs an hsv_kmeans team section")
        return LabKMeansTeams(team.crop, team.kmeans)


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
        teams: steps 3 and 3b: the team stage of the detections (``TeamStage``); with it,
            team purity and Pitch Control by the model of ``pipeline_config``.
        pass_rule: step 7 (``score.pass_rule``): ``arm``, ``purity_player_min``,
            ``purity_goalkeeper_min``, ``pc_grid_above_gsr_max``; None for none.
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
    teams: TeamStage | None = None
    pass_rule: Mapping[str, Any] | None = None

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
            teams=TeamStage.from_value(p.get("teams")),
            pass_rule=score.get("pass_rule"),
        )
        if cfg.pass_rule is not None:
            keys = {"arm", "purity_player_min", "purity_goalkeeper_min", "pc_grid_above_gsr_max"}
            if set(cfg.pass_rule) != keys:
                raise ValueError(f"score.pass_rule takes exactly {sorted(keys)}")
            if cfg.teams is None or not cfg.teams.picks_keepers:
                raise ValueError(
                    "score.pass_rule is step 7's: it needs teams.goalkeepers.by_kit or by_feature"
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
    def teams_card(self) -> Path:
        """Step 7: the goalkeeper rule's threshold, picks and defender vote per half."""
        return self.out_dir / "teams_card.json"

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
