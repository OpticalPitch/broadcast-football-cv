"""A5, SoccerTrack v2 step 4: a calibration from the keypoints alone.

A fixed rig is calibrated once per installation, from points an installer can click. The
dataset gives 65 such keypoints per match. ``refit`` fits the fisheye camera (``K``, ``D``)
and the homography from the pitch to the undistorted image together on them; ``refit_tps``
adds a thin-plate spline on its keypoint residuals. Both are scored on MOT feet against the
GSR positions of the tied tracks, so no detector takes part, and on the keypoints by
leave-one-out. The keypoints and GSR disagree by about 2 m in the middle (step 2), so the
signed error per keypoint group is reported next to the distances.

Pitch coordinates are metres with the origin at a pitch corner, 105 by 68; y = 0 is the far
touch line, at the top of the picture. Frames are 1-based video frames; MOT frames are the
MOT file's own (``mot_frame + 1 + offset`` is the video frame).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from bfcv.soccertrack_positions import (
    PITCH_M,
    FisheyeCalibration,
    ToPitch,
    keypoint_corrected,
    third_labels,
)

ARMS = ("released", "keypoints", "refit", "refit_tps", "gsr_fit", "marks")
# Arms fitted on the keypoints, whose keypoint errors are in sample.
KEYPOINT_FITTED = ("keypoints", "refit", "refit_tps", "marks")
GROUPS = ("far_line", "near_line", "left_goal", "right_goal", "middle")
POSITION_COLUMNS = [
    "match", "arm", "frame", "gsr_track", "x_px", "y_px", "gt_x_m", "gt_y_m", "x_m", "y_m",
]  # fmt: skip
KEYPOINT_COLUMNS = [
    "match", "arm", "group", "kp_x_m", "kp_y_m", "x_m", "y_m", "error_m", "loo_m",
]  # fmt: skip


def to_video(cal: FisheyeCalibration, pitch: np.ndarray) -> np.ndarray:
    """(n, 2) pitch metres to (n, 2) video pixels: the homography to the undistorted image,
    ``Knew``'s inverse to normalised coordinates, then the fisheye distortion."""
    points = np.asarray(pitch, dtype=np.float64).reshape(-1, 1, 2)
    if len(points) == 0:
        return np.zeros((0, 2))
    undistorted = cv2.perspectiveTransform(points, cal.homography)
    normalised = cv2.perspectiveTransform(undistorted, np.linalg.inv(cal.new_camera))
    return cv2.fisheye.distortPoints(normalised, cal.camera, cal.distortion).reshape(-1, 2)


def _pack(cal: FisheyeCalibration) -> np.ndarray:
    k, d, h = cal.camera, cal.distortion.reshape(-1), cal.homography / cal.homography[2, 2]
    return np.concatenate([[k[0, 0], k[1, 1], k[0, 2], k[1, 2]], d, h.reshape(-1)[:8]])


def _unpack(x: np.ndarray, base: FisheyeCalibration) -> FisheyeCalibration:
    camera = np.array([[x[0], 0.0, x[2]], [0.0, x[1], x[3]], [0.0, 0.0, 1.0]])
    homography = np.append(x[8:16], 1.0).reshape(3, 3)
    return replace(base, camera=camera, distortion=x[4:8].reshape(4, 1), homography=homography)


@dataclass(frozen=True)
class Prior:
    """W4: a Gaussian prior that holds ``refit`` near the camera it starts from. With about
    19 marks the 16 parameters are partly degenerate (the focal lengths trade against
    the homography's scale, the distortion against both), and an unheld fit runs off
    to a camera that fits the marks but not the pitch between and beyond them.

    Attributes:
        focal_rel: sigma of ``fx`` and ``fy`` as a share of the start's.
        principal_px: sigma of ``cx`` and ``cy`` in pixels.
        distortion: sigma of ``k1`` to ``k4``.
    """

    focal_rel: float
    principal_px: float
    distortion: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Prior:
        if unknown := sorted(set(d) - {"focal_rel", "principal_px", "distortion"}):
            raise ValueError(f"refit.prior: unknown keys {unknown}")
        cfg = cls(float(d["focal_rel"]), float(d["principal_px"]), float(d["distortion"]))
        if not (cfg.focal_rel > 0 and cfg.principal_px > 0 and cfg.distortion > 0):
            raise ValueError("refit.prior: every sigma over 0")
        return cfg

    def sigmas(self, base: FisheyeCalibration) -> np.ndarray:
        """(8,) sigma of ``fx, fy, cx, cy, k1..k4`` (the first eight of ``_pack``)."""
        f = np.array([base.camera[0, 0], base.camera[1, 1]]) * self.focal_rel
        return np.concatenate([f, [self.principal_px] * 2, [self.distortion] * 4])


@dataclass(frozen=True)
class Refit:
    """How ``refit`` is fitted: ``scipy.optimize.least_squares`` settings, and the prior
    toward the start camera (None: none, the fit before W4)."""

    loss: str
    f_scale_px: float
    max_nfev: int
    prior: Prior | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Refit:
        if unknown := sorted(set(d) - {"loss", "f_scale_px", "max_nfev", "prior"}):
            raise ValueError(f"refit: unknown keys {unknown}")
        prior = None if d.get("prior") is None else Prior.from_dict(d["prior"])
        return cls(str(d["loss"]), float(d["f_scale_px"]), int(d["max_nfev"]), prior)


def refit(
    base: FisheyeCalibration, pitch: np.ndarray, px: np.ndarray, settings: Refit
) -> FisheyeCalibration:
    """``K``, ``D`` and the homography fitted together on keypoints, from ``base``.

    Minimises the (n, 2) reprojection residuals in video pixels; ``Knew`` stays ``base``'s.
    The skew of ``K`` is 0. With ``settings.prior`` the camera's eight parameters are
    held toward ``base``'s: each adds ``(x - x0) / sigma`` residual, scaled by
    ``f_scale_px`` so that one sigma off costs as much as a mark ``f_scale_px`` pixels off
    (a Gaussian prior with pixel noise ``f_scale_px``; the robust loss applies to it as
    to the marks). Raises if the fit does not converge.
    """
    pitch = np.asarray(pitch, dtype=np.float64)
    px = np.asarray(px, dtype=np.float64)
    x0 = _pack(base)
    held = None if settings.prior is None else settings.prior.sigmas(base)

    def residual(x: np.ndarray) -> np.ndarray:
        r = (to_video(_unpack(x, base), pitch) - px).reshape(-1)
        if held is None:
            return r
        return np.concatenate([r, (x[:8] - x0[:8]) / held * settings.f_scale_px])

    result = least_squares(
        residual,
        x0,
        loss=settings.loss,
        f_scale=settings.f_scale_px,
        x_scale="jac",
        max_nfev=settings.max_nfev,
    )
    if not result.success:
        raise RuntimeError(f"refit did not converge: {result.message}")
    return _unpack(result.x, base)


def keypoint_groups(pitch: np.ndarray) -> np.ndarray:
    """(n,) group of each keypoint (``GROUPS``), first rule that applies: far touch line
    (y = 0), near touch line (y = 68), left goal (x up to 16.5 m), right goal (x from 88.5
    m), middle."""
    x, y = np.asarray(pitch, dtype=np.float64).T
    return np.select(
        [y <= 0.01, y >= PITCH_M[1] - 0.01, x <= 16.5, x >= PITCH_M[0] - 16.5],
        list(GROUPS[:4]),
        default=GROUPS[4],
    )


def leave_one_out(
    fit: Callable[[np.ndarray, np.ndarray], ToPitch], pitch: np.ndarray, px: np.ndarray
) -> np.ndarray:
    """(n,) distance in metres of each keypoint, held out, from where the arm fitted on the
    others puts its pixel."""
    out = np.empty(len(pitch))
    for i in range(len(pitch)):
        keep = np.arange(len(pitch)) != i
        out[i] = np.linalg.norm(fit(pitch[keep], px[keep])(px[i : i + 1])[0] - pitch[i])
    return out


def refit_arms(
    released: FisheyeCalibration,
    pitch: np.ndarray,
    px: np.ndarray,
    settings: Refit,
    keypoint_smoothing: float,
    tps_smoothings: Sequence[float],
) -> tuple[dict[str, ToPitch], dict[str, np.ndarray], dict[str, Any]]:
    """The keypoint arms of one match, their leave-one-out errors and a card.

    Returns:
        ``released``, ``keypoints``, ``refit``, ``refit_tps`` as mappings; per keypoint
        arm, (n,) leave-one-out distances; the refit's values and the smoothing chosen.
    """

    def keypoints_arm(p: np.ndarray, q: np.ndarray) -> ToPitch:
        return keypoint_corrected(released.to_pitch, p, q, keypoint_smoothing).to_pitch

    fitted = refit(released, pitch, px, settings)
    loo_refits = []
    for i in range(len(pitch)):
        keep = np.arange(len(pitch)) != i
        loo_refits.append(refit(released, pitch[keep], px[keep], settings))
    loo: dict[str, np.ndarray] = {
        "keypoints": leave_one_out(keypoints_arm, pitch, px),
        "refit": np.array(
            [
                np.linalg.norm(c.to_pitch(px[i : i + 1])[0] - pitch[i])
                for i, c in enumerate(loo_refits)
            ]
        ),
    }
    by_smoothing = {}
    for s in tps_smoothings:
        d = np.empty(len(pitch))
        for i, c in enumerate(loo_refits):
            keep = np.arange(len(pitch)) != i
            arm = keypoint_corrected(c.to_pitch, pitch[keep], px[keep], float(s))
            d[i] = np.linalg.norm(arm.to_pitch(px[i : i + 1])[0] - pitch[i])
        by_smoothing[float(s)] = d
    medians = {s: float(np.median(d)) for s, d in by_smoothing.items()}
    best = max(s for s, m in medians.items() if m == min(medians.values()))
    loo["refit_tps"] = by_smoothing[best]
    arms: dict[str, ToPitch] = {
        "released": released.to_pitch,
        "keypoints": keypoints_arm(pitch, px),
        "refit": fitted.to_pitch,
        "refit_tps": keypoint_corrected(fitted.to_pitch, pitch, px, best).to_pitch,
    }
    reprojection = np.linalg.norm(to_video(fitted, pitch) - px, axis=1)
    released_px = np.linalg.norm(to_video(released, pitch) - px, axis=1)
    card = {
        "camera": fitted.camera.tolist(),
        "distortion": fitted.distortion.reshape(-1).tolist(),
        "homography": fitted.homography.tolist(),
        "reprojection_px_median": float(np.median(reprojection)),
        "reprojection_px_max": float(reprojection.max()),
        "released_reprojection_px_median": float(np.median(released_px)),
        "released_reprojection_px_max": float(released_px.max()),
        "tps_smoothing": best,
        "tps_loo_median_m": medians,
    }
    return arms, loo, card


def keypoint_rows(
    match: str,
    arms: Mapping[str, ToPitch],
    loo: Mapping[str, np.ndarray],
    pitch: np.ndarray,
    px: np.ndarray,
) -> pd.DataFrame:
    """``KEYPOINT_COLUMNS``: each keypoint as each arm maps its pixel, its distance and,
    for the keypoint arms, its leave-one-out distance."""
    groups = keypoint_groups(pitch)
    parts = []
    for arm, f in arms.items():
        xy = f(px)
        parts.append(
            pd.DataFrame(
                {
                    "match": match,
                    "arm": arm,
                    "group": groups,
                    "kp_x_m": pitch[:, 0],
                    "kp_y_m": pitch[:, 1],
                    "x_m": xy[:, 0],
                    "y_m": xy[:, 1],
                    "error_m": np.linalg.norm(xy - pitch, axis=1),
                    "loo_m": loo.get(arm, np.full(len(pitch), np.nan)),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)[KEYPOINT_COLUMNS]


def position_rows(match: str, arms: Mapping[str, ToPitch], pairs: pd.DataFrame) -> pd.DataFrame:
    """``POSITION_COLUMNS``: each MOT foot of ``pairs`` (``FIT_COLUMNS``) as each arm puts
    it on the pitch, next to its tied GSR position."""
    px = pairs[["x_px", "y_px"]].to_numpy(float)
    parts = []
    for arm, f in arms.items():
        xy = f(px)
        parts.append(
            pairs[["frame", "gsr_track", "x_px", "y_px", "gt_x_m", "gt_y_m"]].assign(
                match=match, arm=arm, x_m=xy[:, 0], y_m=xy[:, 1]
            )
        )
    return pd.concat(parts, ignore_index=True)[POSITION_COLUMNS]


def position_score_rows(
    positions: pd.DataFrame, within_m: Sequence[float], thirds_m: tuple[float, float]
) -> list[dict[str, object]]:
    """Results rows per match and arm, over all feet and per third of the GSR x: error
    median and 90th percentile, share within each distance, median signed error in x and
    y (calibration minus GSR)."""
    rows: list[dict[str, object]] = []
    p = positions.assign(
        dx=positions["x_m"] - positions["gt_x_m"],
        dy=positions["y_m"] - positions["gt_y_m"],
        third=third_labels(positions["gt_x_m"].to_numpy(float), thirds_m),
    )
    p["error"] = np.hypot(p["dx"], p["dy"])
    for (match, arm), g in p.groupby(["match", "arm"], sort=False):
        for third, h in [("", g), *[(f"_{t}", h) for t, h in g.groupby("third", sort=False)]]:
            values = {
                "error_median_m": h["error"].median(),
                "error_p90_m": h["error"].quantile(0.9),
                "dx_median_m": h["dx"].median(),
                "dy_median_m": h["dy"].median(),
                **{f"within_{w:g}m": (h["error"] <= w).mean() for w in within_m},
            }
            rows += [
                {
                    "check": "positions",
                    "variant": f"{match}/{arm}",
                    "metric": f"{m}{third}",
                    "value": float(v),
                }
                for m, v in values.items()
            ]
    return rows


def keypoint_score_rows(keypoints: pd.DataFrame) -> list[dict[str, object]]:
    """Results rows per match, arm and keypoint group: median distance, median signed error
    in x and y, and the median leave-one-out distance where there is one."""
    rows: list[dict[str, object]] = []
    k = keypoints.assign(
        dx=keypoints["x_m"] - keypoints["kp_x_m"], dy=keypoints["y_m"] - keypoints["kp_y_m"]
    )
    for (match, arm), g in k.groupby(["match", "arm"], sort=False):
        for group, h in [("all", g), *list(g.groupby("group", sort=False))]:
            values = {
                "error_median_m": h["error_m"].median(),
                "dx_median_m": h["dx"].median(),
                "dy_median_m": h["dy"].median(),
                "loo_median_m": h["loo_m"].median(),
            }
            rows += [
                {
                    "check": "keypoints",
                    "variant": f"{match}/{arm}",
                    "metric": f"{m}_{group}",
                    "value": float(v),
                }
                for m, v in values.items()
                if np.isfinite(v)
            ]
    return rows


@dataclass(frozen=True)
class Bound:
    """The step's bound: a keypoint arm puts at least ``share`` of the MOT feet within
    ``within_m`` of GSR in every third, on the median match."""

    arms: tuple[str, ...]
    within_m: float
    share: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Bound:
        return cls(tuple(str(a) for a in d["arms"]), float(d["within_m"]), float(d["share"]))

    def worst_thirds(self, positions: pd.DataFrame, thirds_m: tuple[float, float]) -> pd.Series:
        """Per arm of ``arms``: the median over matches of the match's worst third."""
        p = positions[positions["arm"].isin(self.arms)]
        p = p.assign(
            ok=np.hypot(p["x_m"] - p["gt_x_m"], p["y_m"] - p["gt_y_m"]) <= self.within_m,
            third=third_labels(p["gt_x_m"].to_numpy(float), thirds_m),
        )
        share = p.groupby(["arm", "match", "third"])["ok"].mean()
        return share.groupby(["arm", "match"]).min().groupby("arm").median()


CLICK_ROW_COLUMNS = ["match", "arm", "mark", "group", "held_out", "error_m", "dx_m", "dy_m"]


def mark_groups(pitch: np.ndarray) -> np.ndarray:
    """(n,) group of each clicked mark: the keypoint groups, the penalty spots (11 m from
    a goal line on y = 34) their own."""
    pitch = np.asarray(pitch, dtype=np.float64).reshape(-1, 2)
    spot = (np.abs(pitch[:, 1] - 34.0) < 0.01) & (
        (np.abs(pitch[:, 0] - 11.0) < 0.01) | (np.abs(pitch[:, 0] - (PITCH_M[0] - 11.0)) < 0.01)
    )
    return np.where(spot, "penalty_spot", keypoint_groups(pitch))


def held_out_arms(
    released: FisheyeCalibration,
    pitch: np.ndarray,
    px: np.ndarray,
    settings: Refit,
    keypoint_smoothing: float,
    tps_smoothing: float,
) -> dict[str, list[ToPitch]]:
    """Per keypoint arm, (n,) mappings: the arm fitted on every keypoint but the i-th.
    ``refit_tps`` keeps the smoothing chosen on all keypoints."""
    out: dict[str, list[ToPitch]] = {"keypoints": [], "refit": [], "refit_tps": []}
    for i in range(len(pitch)):
        keep = np.arange(len(pitch)) != i
        p, q = pitch[keep], px[keep]
        fitted = refit(released, p, q, settings)
        out["keypoints"].append(
            keypoint_corrected(released.to_pitch, p, q, keypoint_smoothing).to_pitch
        )
        out["refit"].append(fitted.to_pitch)
        out["refit_tps"].append(keypoint_corrected(fitted.to_pitch, p, q, tps_smoothing).to_pitch)
    return out


def click_rows(
    match: str,
    clicks: pd.DataFrame,
    keypoints_pitch: np.ndarray,
    arms: Mapping[str, ToPitch],
    held_out: Mapping[str, Sequence[ToPitch]],
) -> pd.DataFrame:
    """``CLICK_ROW_COLUMNS``: each clicked mark (``mark, x_m, y_m, x_px, y_px``) as each arm
    puts it on the pitch. A mark that is a keypoint is taken by the arm fitted without
    that keypoint where ``held_out`` has the arm; otherwise by the arm itself, and
    ``held_out`` says which."""
    pitch = clicks[["x_m", "y_m"]].to_numpy(float)
    px = clicks[["x_px", "y_px"]].to_numpy(float)
    groups = mark_groups(pitch)
    index = []
    for p in pitch:
        same = np.flatnonzero(np.linalg.norm(keypoints_pitch - p, axis=1) < 0.02)
        index.append(int(same[0]) if len(same) else -1)
    rows = []
    for arm, f in arms.items():
        for k, (i, q) in enumerate(zip(index, px, strict=True)):
            held = arm in held_out and i >= 0
            xy = (held_out[arm][i] if held else f)(q.reshape(1, 2))[0]
            d = xy - pitch[k]
            rows.append(
                (match, arm, clicks["mark"].iloc[k], groups[k], held, float(np.hypot(*d)), *d)
            )
    return pd.DataFrame(rows, columns=CLICK_ROW_COLUMNS)


def click_score_rows(clicks: pd.DataFrame) -> list[dict[str, object]]:
    """Results rows per match and arm, over all clicked marks and per group: the median
    distance and signed errors."""
    rows: list[dict[str, object]] = []
    for (match, arm), g in clicks.groupby(["match", "arm"], sort=False):
        for group, h in [("all", g), *list(g.groupby("group", sort=False))]:
            for metric in ("error_m", "dx_m", "dy_m"):
                rows.append(
                    {
                        "check": "clicks",
                        "variant": f"{match}/{arm}",
                        "metric": f"{metric}_median_{group}",
                        "value": float(h[metric].median()),
                    }
                )
    return rows


@dataclass(frozen=True)
class ClickBound:
    """The step's bound against the owner's clicks (owner, 2026-11-26): an arm of ``arms``
    has a median distance of at most ``max_median_m`` over the held-out clicked marks of a
    match, on the median match."""

    arms: tuple[str, ...]
    max_median_m: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ClickBound:
        return cls(tuple(str(a) for a in d["arms"]), float(d["max_median_m"]))

    def medians(self, clicks: pd.DataFrame) -> pd.Series:
        """Per arm of ``arms``: the median over matches of the match's median distance."""
        c = clicks[clicks["arm"].isin(self.arms)]
        return c.groupby(["arm", "match"])["error_m"].median().groupby("arm").median()


@dataclass(frozen=True)
class MarksFit:
    """The product's calibration (roadmap B1): the fisheye camera and homography fitted on
    every mark in hand (the dataset's keypoints and the clicked marks), then a thin-plate
    spline on the residuals, smoothed hard so the two sources of marks, a few pixels apart,
    do not make it wiggle.

    Attributes:
        start: ``other`` starts the fit from another match's released calibration, as at
            a new venue without a calibration of its own (the previous match of the
            config, cyclically); ``own`` from the match's own.
        smoothing: the spline's smoothing.
    """

    start: str
    smoothing: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MarksFit:
        cfg = cls(str(d["start"]), float(d["smoothing"]))
        if cfg.start not in ("other", "own"):
            raise ValueError("panorama_calibration.marks.start: other or own")
        if not cfg.smoothing > 0:
            raise ValueError("panorama_calibration.marks.smoothing: over 0")
        return cfg


def marks_fit(
    start: FisheyeCalibration,
    pitch: np.ndarray,
    px: np.ndarray,
    settings: Refit,
    smoothing: float,
) -> ToPitch:
    """Video pixels to pitch metres from (n, 2) marks in metres and their (n, 2) pixels:
    ``refit`` from ``start``, then the spline on its residuals."""
    fitted = refit(start, pitch, px, settings)
    return keypoint_corrected(fitted.to_pitch, pitch, px, smoothing).to_pitch


@dataclass(frozen=True)
class MarkCheck:
    """W4: a calibration fitted on clicked marks is refused when the marks, each held out
    in turn (``leave_one_out`` of ``marks_fit``), land too far from where they are.

    Attributes:
        median_m: refused when the median held-out error is above this.
        max_m: refused when any mark's held-out error is above this.
    """

    median_m: float
    max_m: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MarkCheck:
        if unknown := sorted(set(d) - {"median_m", "max_m"}):
            raise ValueError(f"calibration.marks.check: unknown keys {unknown}")
        cfg = cls(float(d["median_m"]), float(d["max_m"]))
        if not 0 < cfg.median_m <= cfg.max_m:
            raise ValueError("calibration.marks.check: 0 < median_m <= max_m")
        return cfg


class CalibrationRefused(ValueError):
    """The held-out marks of a calibration are over its ``MarkCheck``."""


def mark_check_rows(
    means: pd.DataFrame,
    start: FisheyeCalibration,
    settings: Refit,
    smoothing: float,
    fit: Callable[..., ToPitch] | None = None,
) -> pd.DataFrame:
    """Per clicked mark (``mark_means`` rows): ``mark, group, x_m, y_m, loo_m``, its
    distance in metres from where ``marks_fit`` on the other marks puts its pixel."""
    fit = fit or marks_fit
    pitch = means[["x_m", "y_m"]].to_numpy(float)
    px = means[["x_px", "y_px"]].to_numpy(float)
    loo = leave_one_out(lambda p, q: fit(start, p, q, settings, smoothing), pitch, px)
    return pd.DataFrame({"mark": means["mark"].to_numpy(), "group": mark_groups(pitch),
                         "x_m": pitch[:, 0], "y_m": pitch[:, 1], "loo_m": loo})  # fmt: skip


def check_marks(rows: pd.DataFrame, check: MarkCheck) -> None:
    """Raise ``CalibrationRefused`` if ``mark_check_rows`` are over ``check``."""
    median, worst = float(rows["loo_m"].median()), rows.loc[rows["loo_m"].idxmax()]
    if median > check.median_m or float(worst["loo_m"]) > check.max_m:
        raise CalibrationRefused(
            f"calibration refused: marks held out land {median:.2f} m off in the median "
            f"(at most {check.median_m}) and {worst['loo_m']:.2f} m at {worst['mark']} (at "
            f"most {check.max_m}); click the marks again or add marks near the worst one"
        )


@dataclass(frozen=True)
class DriftCheck:
    """W4: whether the camera moved between the frame its marks were clicked on and a set
    piece. Each mark's surroundings in the reference frame are looked for near the same
    place in the set piece's frame; how far the marks moved, taken onto the pitch, is
    the drift.

    Attributes:
        reference_video: the video the marks were clicked on, relative to the match
            folder; the clicks' ``frame`` is the reference frame.
        patch_px: half side of the square around a mark that is looked for.
        search_px: how far from its place a mark is looked for.
        min_score: normalised correlation from which a mark counts as found (a player on
            the mark hides it).
        min_marks: fewer marks found leave the drift unknown.
        max_m: a set piece whose marks moved more than this (median, on the pitch) is
            flagged.
    """

    reference_video: str
    patch_px: int = 24
    search_px: int = 24
    min_score: float = 0.6
    min_marks: int = 4
    max_m: float = 0.5

    KEYS = frozenset({"reference_video", "patch_px", "search_px", "min_score", "min_marks",
                      "max_m"})  # fmt: skip

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DriftCheck:
        if unknown := sorted(set(d) - cls.KEYS):
            raise ValueError(f"calibration.marks.drift: unknown keys {unknown}")
        cfg = cls(
            reference_video=str(d["reference_video"]),
            patch_px=int(d.get("patch_px", 24)),
            search_px=int(d.get("search_px", 24)),
            min_score=float(d.get("min_score", 0.6)),
            min_marks=int(d.get("min_marks", 4)),
            max_m=float(d.get("max_m", 0.5)),
        )
        if cfg.patch_px < 4 or cfg.search_px < 1 or cfg.min_marks < 1 or cfg.max_m <= 0:
            raise ValueError("calibration.marks.drift: patch_px >= 4, search_px >= 1, "
                             "min_marks >= 1, max_m > 0")  # fmt: skip
        if not -1 < cfg.min_score <= 1:
            raise ValueError("calibration.marks.drift.min_score: in (-1, 1]")
        return cfg


def mark_shifts(
    reference: np.ndarray, frame: np.ndarray, marks_px: np.ndarray, patch_px: int, search_px: int
) -> tuple[np.ndarray, np.ndarray]:
    """(n, 2) pixel shift of each mark from ``reference`` to ``frame`` (BGR or grey, the
    same size) and (n,) its normalised correlation; a mark too near the image edge for
    its patch and search gets NaN."""

    def grey(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    ref, cur = grey(reference), grey(frame)
    h, w = ref.shape
    shift = np.full((len(marks_px), 2), np.nan)
    score = np.full(len(marks_px), np.nan)
    reach = patch_px + search_px
    for i, (x, y) in enumerate(np.rint(np.asarray(marks_px, dtype=float)).astype(int)):
        if not (reach <= x < w - reach and reach <= y < h - reach):
            continue
        tpl = ref[y - patch_px : y + patch_px + 1, x - patch_px : x + patch_px + 1]
        area = cur[y - reach : y + reach + 1, x - reach : x + reach + 1]
        if float(tpl.std()) < 1e-6:
            continue  # a flat patch has no correlation
        res = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
        _, best, _, (bx, by) = cv2.minMaxLoc(res)
        shift[i] = (bx - search_px, by - search_px)
        score[i] = best
    return shift, score


def drift_m(
    to_pitch: ToPitch,
    marks_px: np.ndarray,
    shift: np.ndarray,
    score: np.ndarray,
    check: DriftCheck,
) -> tuple[float, int]:
    """The median distance on the pitch that the found marks moved (``mark_shifts``) and
    how many were found; NaN when fewer than ``check.min_marks`` were."""
    found = np.isfinite(score) & (score >= check.min_score)
    n = int(found.sum())
    if n < check.min_marks:
        return float("nan"), n
    px = np.asarray(marks_px, dtype=float)[found]
    moved = np.linalg.norm(to_pitch(px + shift[found]) - to_pitch(px), axis=1)
    return float(np.median(moved)), n


def mark_means(clicks: pd.DataFrame) -> pd.DataFrame:
    """One row per clicked mark (``mark, x_m, y_m, x_px, y_px``): its pixel averaged over
    the frames it was clicked on."""
    return clicks.groupby("mark", sort=True)[["x_m", "y_m", "x_px", "y_px"]].mean().reset_index()


def marks_click_rows(
    match: str,
    clicks: pd.DataFrame,
    keypoints_pitch: np.ndarray,
    keypoints_px: np.ndarray,
    start: FisheyeCalibration,
    settings: Refit,
    smoothing: float,
) -> pd.DataFrame:
    """``CLICK_ROW_COLUMNS`` for the ``marks`` arm: each clicked mark held out, the arm
    fitted on the keypoints (but one at that mark) and the other marks, and every click of
    the held-out mark mapped by that fit."""
    means = mark_means(clicks)
    mp = means[["x_m", "y_m"]].to_numpy(float)
    mq = means[["x_px", "y_px"]].to_numpy(float)
    rows = []
    for i, mark in enumerate(means["mark"]):
        kp_keep = np.linalg.norm(keypoints_pitch - mp[i], axis=1) > 0.02
        others = np.arange(len(means)) != i
        f = marks_fit(
            start,
            np.vstack([keypoints_pitch[kp_keep], mp[others]]),
            np.vstack([keypoints_px[kp_keep], mq[others]]),
            settings,
            smoothing,
        )
        own = clicks[clicks["mark"] == mark]
        pitch = own[["x_m", "y_m"]].to_numpy(float)
        xy = f(own[["x_px", "y_px"]].to_numpy(float))
        group = mark_groups(pitch[:1])[0]
        for d in xy - pitch:
            rows.append((match, "marks", mark, group, True, float(np.hypot(*d)), *d))
    return pd.DataFrame(rows, columns=CLICK_ROW_COLUMNS)


@dataclass(frozen=True)
class CalibrationMatch:
    """One match of step 4: its MOT minutes, GSR half and released calibration, relative
    to its directory. ``gsr_fit`` also fits step 2b's arm (a ceiling, not a candidate).
    ``clicks``: the owner's clicked marks, relative to the repo root, or None."""

    match_dir: Path
    half: str
    gsr: Path
    mot: Path
    offset: int
    intrinsics: Path
    homography: Path
    keypoints: Path
    gsr_fit: bool
    clicks: Path | None = None

    @property
    def name(self) -> str:
        return self.match_dir.name

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CalibrationMatch:
        return cls(
            match_dir=Path(d["match_dir"]),
            half=str(d["half"]),
            gsr=Path(d["gsr"]),
            mot=Path(d["mot"]),
            offset=int(d["offset"]),
            intrinsics=Path(d["intrinsics"]),
            homography=Path(d["homography"]),
            keypoints=Path(d["keypoints"]),
            gsr_fit=bool(d.get("gsr_fit", False)),
            clicks=Path(d["clicks"]) if d.get("clicks") else None,
        )


@dataclass(frozen=True)
class PanoramaCalibrationConfig:
    """The ``panorama_calibration`` section and its scoring.

    Attributes:
        name: config name.
        matches: the matches, each fitted and scored on its own.
        roles: GSR roles the MOT tracks are tied to.
        every: every this many MOT frames are scored.
        keypoint_smoothing: smoothing of the ``keypoints`` arm's spline (step 2).
        refit: settings of ``refit``.
        tps_smoothings: candidates of ``refit_tps``, chosen by leave-one-out.
        gsr_smoothings, gsr_folds: step 2b's cross-validation for ``gsr_fit``.
        out_dir: outputs, relative to the repo root.
        within_m: shares within each of these distances are reported.
        thirds_m: the two cuts of the pitch thirds in x.
        bound: the bound against GSR (the step's until 2026-11-26; reported since).
        click_bound: the step's bound against the owner's clicks, or None.
        results_dir: directory of the eval results tables.
        marks: the ``marks`` arm (roadmap B1), or None for none.
    """

    name: str
    matches: tuple[CalibrationMatch, ...]
    roles: tuple[str, ...]
    every: int
    keypoint_smoothing: float
    refit: Refit
    tps_smoothings: tuple[float, ...]
    gsr_smoothings: tuple[float, ...]
    gsr_folds: int
    out_dir: Path
    within_m: tuple[float, ...]
    thirds_m: tuple[float, float]
    bound: Bound
    results_dir: Path
    click_bound: ClickBound | None = None
    marks: MarksFit | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PanoramaCalibrationConfig:
        p, score = d["panorama_calibration"], d["score"]
        low, high = (float(v) for v in score["thirds_m"])
        cfg = cls(
            name=name,
            matches=tuple(CalibrationMatch.from_dict(m) for m in p["matches"]),
            roles=tuple(str(r) for r in p["roles"]),
            every=int(p["every"]),
            keypoint_smoothing=float(p["keypoint_smoothing"]),
            refit=Refit.from_dict(p["refit"]),
            tps_smoothings=tuple(float(s) for s in p["tps_smoothings"]),
            gsr_smoothings=tuple(float(s) for s in p["gsr_fit"]["smoothings"]),
            gsr_folds=int(p["gsr_fit"]["folds"]),
            out_dir=Path(p["out_dir"]),
            within_m=tuple(float(w) for w in score["within_m"]),
            thirds_m=(low, high),
            bound=Bound.from_dict(score["bound"]),
            results_dir=Path(score["results_dir"]),
            click_bound=ClickBound.from_dict(score["click_bound"])
            if "click_bound" in score
            else None,
            marks=MarksFit.from_dict(p["marks"]) if p.get("marks") else None,
        )
        names = [m.name for m in cfg.matches]
        if not names or len(set(names)) != len(names):
            raise ValueError("panorama_calibration.matches: none, or a match twice")
        if any(a not in ARMS for a in cfg.bound.arms):
            raise ValueError(f"score.bound.arms must be among {ARMS}")
        if cfg.marks is not None and cfg.marks.start == "other" and len(names) < 2:
            raise ValueError("panorama_calibration.marks.start other needs two matches")
        if cfg.click_bound is not None:
            if any(a not in KEYPOINT_FITTED for a in cfg.click_bound.arms):
                raise ValueError(f"score.click_bound.arms must be among {KEYPOINT_FITTED}")
            if any(m.clicks is None for m in cfg.matches):
                raise ValueError("score.click_bound needs a clicks file for every match")
        return cfg

    @property
    def positions(self) -> Path:
        return self.out_dir / "positions.parquet"

    @property
    def keypoints(self) -> Path:
        return self.out_dir / "keypoints.parquet"

    @property
    def clicks(self) -> Path:
        return self.out_dir / "clicks.parquet"

    @property
    def card(self) -> Path:
        return self.out_dir / "calibration.json"
