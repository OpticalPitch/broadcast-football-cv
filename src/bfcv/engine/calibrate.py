"""Calibration stage: image pixels to pitch metres on every processed frame
(``docs/plans/ACTIVE.md``, step 1.7 and section 5.6).

TVCalib fits key frames; every other frame takes an accepted key frame's fit carried by
the camera motion (the ``camera_motion`` table of the motion stage). Shot first: key
frames are chosen per shot and nothing is carried across a cut.

1. Key frames, per shot of a type in ``shot_types``: the shot's first frame and every
   ``key_every_s`` after it (rounded to processed frames). Frames of other shots get no
   homography (reason ``not_main_camera``).
2. TVCalib (``bfcv.calibration.calibrate_images``, an external checkout run as a
   subprocess) fits the key frames. Each fit (centred world to image) becomes image
   pixels to corner-origin pitch metres. Fits are cached per key frame under
   ``<run_dir>/.cache/calibrate/`` by a content key: video fingerprint, TVCalib
   settings, segmenter SHA-256 and JPEG quality.
3. Guards. A key frame is ``failed`` without a finite, invertible fit; ``loss_guard``
   when TVCalib's ``loss_ndc_total`` is over ``max_loss``; ``consistency_guard`` when,
   with ``max_disagree_m`` set, it disagrees by more than that with every neighbouring
   candidate key frame carried to it, having been compared with at least two. Candidates
   are key frames neither failed nor over the loss; the neighbours are the two nearest
   candidates on each side in the same motion segment. Disagreement is the median
   distance in metres over nine image points (``GRID_X`` by ``GRID_Y``, the grass part of
   a broadcast frame; H1d). A key frame compared with fewer than two is accepted.
   With ``motion_check`` (step 1.8, M1), such a key frame is rejected only when the
   motion around it is corroborated: its nearest candidate on each side, compared with
   each other through the motion, agree within ``max_disagree_m`` (at a shot's or
   segment's end, its two nearest candidates on the one side). Otherwise the motion is
   suspect, not the fit: the key frame is accepted, and every frame strictly between two
   consecutive accepted key frames that disagree through the motion by more than
   ``max_disagree_m`` is invalid (``motion_suspect``).
4. Propagation from accepted key frames inside a motion segment (frames joined by valid
   motion), at most ``max_carry_s`` from the key frame: ``forward`` (the previous key
   frame, NC2), ``nearest`` (the nearer one, forward or backward) or ``blend`` (both
   neighbours carried, the nine points' pitch positions interpolated linearly in time
   and the homography fitted to them). A frame no carry reaches is invalid:
   ``no_key_frame`` (its shot has no accepted key frame), ``motion_break`` (an accepted
   key frame lies within ``max_carry_s`` in an allowed direction but the motion breaks
   in between) or ``carry_limit``.
5. ``jump_m``: the median distance over the nine points between a frame's homography
   and the previous frame's carried to it by the motion: the step a static pitch point
   makes that the camera does not explain. Null on a segment's first frame and next to
   an invalid frame.

Units: carry limits in seconds, guards in pitch metres. TVCalib's pitch model is 105 by
68 m; a pitch of another size gets metres scaled to it. Module-level imports are core
dependencies only; TVCalib runs in its own environment.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv import registry
from bfcv.engine import motion as motion_stage
from bfcv.engine import schema
from bfcv.engine.detect import read_frames, shot_of_frames
from bfcv.engine.run import EngineError, Stage, StageContext
from bfcv.interfaces import FrameMotion

PROPAGATIONS = ("forward", "nearest", "blend")
RULE_KEYS = frozenset({"key_every_s", "propagation", "max_loss", "max_disagree_m", "max_carry_s"})
# Optional for ``RuleParams`` (off when absent, as version 1); required of the stage.
MOTION_CHECK = "motion_check"
TVCALIB_KEYS = frozenset({"optim_steps", "batch_size_seg", "batch_size_calib", "device"})
SEGMENTER_KEYS = frozenset({"path", "sha256"})
KEYS = RULE_KEYS | {MOTION_CHECK, "shot_types", "tvcalib", "segmenter", "jpeg_quality", "reader"}
# H1d's nine image points: shares of the width and height (the grass of a broadcast frame).
GRID_X = (0.25, 0.5, 0.75)
GRID_Y = (0.6, 0.75, 0.9)
CACHE_DIR = Path(".cache") / "calibrate"
# The consistency guard compares a key frame with up to this many candidates on each side
# and rejects it only when it was compared with at least MIN_COMPARED of them and agrees
# with none: with one neighbour, which of the two is wrong cannot be told.
NEIGHBOURS = 2
MIN_COMPARED = 2
_EPS_S = 1e-6


# ---------------------------------------------------------------------------------------
# Parameters


@dataclass(frozen=True)
class RuleParams:
    """Key frame interval, guards and propagation: what the benchmark varies."""

    key_every_s: float
    propagation: str
    max_loss: float | None
    max_disagree_m: float | None
    max_carry_s: float
    motion_check: bool = False

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> RuleParams:
        """Raises ``EngineError`` on a missing or bad value (other keys are ignored;
        ``motion_check`` is off when absent)."""
        if missing := sorted(RULE_KEYS - set(d)):
            raise EngineError(f"calibrate: missing keys {missing}")
        loss, disagree = d["max_loss"], d["max_disagree_m"]
        p = cls(
            key_every_s=float(d["key_every_s"]),
            propagation=str(d["propagation"]),
            max_loss=None if loss is None else float(loss),
            max_disagree_m=None if disagree is None else float(disagree),
            max_carry_s=float(d["max_carry_s"]),
            motion_check=d.get(MOTION_CHECK, False),
        )
        if not isinstance(p.motion_check, bool):
            raise EngineError("calibrate: motion_check must be true or false")
        if p.motion_check and p.max_disagree_m is None:
            raise EngineError("calibrate: motion_check needs max_disagree_m")
        if p.propagation not in PROPAGATIONS:
            raise EngineError(f"calibrate: propagation must be one of {PROPAGATIONS}")
        if p.key_every_s <= 0 or p.max_carry_s < 0:
            raise EngineError("calibrate: key_every_s over 0, max_carry_s at least 0")
        if (p.max_loss is not None and p.max_loss <= 0) or (
            p.max_disagree_m is not None and p.max_disagree_m <= 0
        ):
            raise EngineError("calibrate: max_loss and max_disagree_m over 0, or null")
        return p

    def key_step(self, fps: float) -> int:
        """The key frame interval in processed frames (at least 1)."""
        return max(1, round(self.key_every_s * fps))


@dataclass(frozen=True)
class CalibParams:
    """The stage's parameters (module docstring)."""

    rule: RuleParams
    shot_types: tuple[str, ...]
    tvcalib: Mapping[str, Any]
    segmenter_path: str
    segmenter_sha256: str
    jpeg_quality: int

    @classmethod
    def from_dict(cls, d: Any) -> CalibParams:
        """Raises ``EngineError`` on a missing, unknown or bad key (``reader`` aside)."""
        if not isinstance(d, Mapping):
            raise EngineError("calibrate: parameters must be a mapping")
        keys, need = set(d) - {"reader"}, KEYS - {"reader"}
        missing, unknown = sorted(need - keys), sorted(keys - need)
        if missing or unknown:
            raise EngineError(f"calibrate: missing keys {missing}, unknown keys {unknown}")
        tv, seg = d["tvcalib"], d["segmenter"]
        if not isinstance(tv, Mapping) or set(tv) != TVCALIB_KEYS:
            raise EngineError(f"calibrate: tvcalib must have exactly {sorted(TVCALIB_KEYS)}")
        if not isinstance(seg, Mapping) or set(seg) != SEGMENTER_KEYS:
            raise EngineError(f"calibrate: segmenter must have exactly {sorted(SEGMENTER_KEYS)}")
        shot_types = tuple(str(t) for t in d["shot_types"])
        if not shot_types or set(shot_types) - set(schema.SHOT_TYPES):
            raise EngineError(f"calibrate: shot_types must be some of {schema.SHOT_TYPES}")
        p = cls(
            rule=RuleParams.from_dict(d),
            shot_types=shot_types,
            tvcalib={k: tv[k] for k in sorted(TVCALIB_KEYS)},
            segmenter_path=str(seg["path"]),
            segmenter_sha256=str(seg["sha256"]).lower(),
            jpeg_quality=int(d["jpeg_quality"]),
        )
        p.run_config()
        if not 50 <= p.jpeg_quality <= 100:
            raise EngineError("calibrate: jpeg_quality in [50, 100]")
        return p

    def run_config(self) -> Any:
        """TVCalib's run settings (``bfcv.calibration.TVCalibRunConfig``)."""
        from bfcv.calibration import TVCalibRunConfig

        try:
            return TVCalibRunConfig.from_dict({"max_frame": 1, **self.tvcalib})
        except (KeyError, TypeError, ValueError) as err:
            raise EngineError(f"calibrate: tvcalib: {err}") from err

    def segmenter(self) -> Path:
        """The segmenter's weight file, its hash checked.

        Raises:
            EngineError: if a variable in the path is unset.
            registry.RegistryError: if the file is missing or has another hash.
        """
        expanded = os.path.expandvars(os.path.expanduser(self.segmenter_path))
        if "$" in expanded:
            raise EngineError(f"calibrate: segmenter path has an unset variable: {expanded}")
        return registry.pinned_weights(Path(expanded), self.segmenter_sha256)


def check_params(params: Mapping[str, Any]) -> None:
    CalibParams.from_dict(params)


def weights(params: Mapping[str, Any]) -> tuple[str, ...]:
    return (CalibParams.from_dict(params).segmenter_sha256,)


# ---------------------------------------------------------------------------------------
# Geometry


def grid_points(width_px: float, height_px: float) -> NDArray[np.float64]:
    """H1d's nine image points (9, 2) for a frame of this size."""
    return np.array(
        [[x * width_px, y * height_px] for y in GRID_Y for x in GRID_X], dtype=np.float64
    )


def project(h: NDArray[np.float64], pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Points (P, 2) mapped by one homography (3, 3) or many (N, 3, 3): (P, 2) or
    (N, P, 2)."""
    homo = np.column_stack([pts, np.ones(len(pts))])
    out = homo @ np.swapaxes(h, -1, -2)
    return out[..., :2] / out[..., 2:3]


def point_distance(
    ha: NDArray[np.float64], hb: NDArray[np.float64], pts: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Median over ``pts`` of the distance between their images under ``ha`` and ``hb``
    (both (3, 3) or both (N, 3, 3)): a float or (N,)."""
    d = np.linalg.norm(project(ha, pts) - project(hb, pts), axis=-1)
    return np.median(d, axis=-1)


def _normaliser(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """(..., 3, 3) similarity moving points (..., P, 2) to centroid 0, mean distance
    sqrt 2 (Hartley)."""
    c = pts.mean(axis=-2)
    d = np.linalg.norm(pts - c[..., None, :], axis=-1).mean(axis=-1)
    s = np.sqrt(2.0) / np.maximum(d, 1e-12)
    t = np.zeros((*pts.shape[:-2], 3, 3))
    t[..., 0, 0] = s
    t[..., 1, 1] = s
    t[..., 0, 2] = -s * c[..., 0]
    t[..., 1, 2] = -s * c[..., 1]
    t[..., 2, 2] = 1.0
    return t


def fit_homographies(src: NDArray[np.float64], dst: NDArray[np.float64]) -> NDArray[np.float64]:
    """Least-squares homographies (N, 3, 3) mapping ``src`` (P, 2) to each ``dst``
    (N, P, 2), by the normalised direct linear transform; P at least 4."""
    n, p = dst.shape[0], src.shape[0]
    ts, td = _normaliser(src), _normaliser(dst)
    s = project(ts, src)
    homo = np.concatenate([dst, np.ones((n, p, 1))], axis=-1)
    d3 = np.einsum("nij,npj->npi", td, homo)
    d = d3[..., :2] / d3[..., 2:3]
    x, y = np.broadcast_to(s[:, 0], (n, p)), np.broadcast_to(s[:, 1], (n, p))
    u, v = d[..., 0], d[..., 1]
    zero, one = np.zeros((n, p)), np.ones((n, p))
    r1 = np.stack([-x, -y, -one, zero, zero, zero, u * x, u * y, u], axis=-1)
    r2 = np.stack([zero, zero, zero, -x, -y, -one, v * x, v * y, v], axis=-1)
    a = np.concatenate([r1, r2], axis=1)
    _, _, vt = np.linalg.svd(a)
    hn = vt[:, -1, :].reshape(n, 3, 3)
    h = np.linalg.inv(td) @ hn @ ts
    return h / h[:, 2:3, 2:3]


@dataclass(frozen=True)
class ShotMotion:
    """The camera motion of one shot, frame by frame (index 0 is the shot's first frame).

    Attributes:
        t_s: (T,) seconds.
        segment: (T,) motion segment (frames joined by valid motion).
        ref: (T, 3, 3) a frame's pixels to its segment's first frame's pixels.
        step: (T, 3, 3) the motion into a frame from the previous one (NaN when invalid).
        valid: (T,) valid motion into the frame.
    """

    t_s: NDArray[np.float64]
    segment: NDArray[np.int64]
    ref: NDArray[np.float64]
    step: NDArray[np.float64]
    valid: NDArray[np.bool_]

    def __len__(self) -> int:
        return len(self.t_s)


def shot_motion(
    t_s: Sequence[float], step: NDArray[np.float64], valid: Sequence[bool]
) -> ShotMotion:
    """``ShotMotion`` of one shot's frames in time order; the first frame never has
    motion into it."""
    valid_arr = np.asarray(valid, dtype=bool).copy()
    if len(valid_arr):
        valid_arr[0] = False
    step = np.asarray(step, dtype=np.float64).reshape(-1, 3, 3)
    fm = FrameMotion(clip_id="", frame_idx=np.arange(len(valid_arr)), H=step, valid=valid_arr)
    segment, ref = motion_stage.reference_transforms(fm)
    return ShotMotion(np.asarray(t_s, dtype=np.float64), segment, ref, step, valid_arr)


def carry(
    h_key: NDArray[np.float64], ref_key: NDArray[np.float64], ref_to: NDArray[np.float64]
) -> NDArray[np.float64]:
    """A key frame's image-to-pitch homography moved to another frame of its segment:
    that frame's pixels to the segment's reference, back to the key frame's pixels, then
    the key frame's homography. Works forward and backward; broadcasts over a leading
    axis."""
    h = h_key @ np.linalg.inv(ref_key) @ ref_to
    return h / h[..., 2:3, 2:3]


# ---------------------------------------------------------------------------------------
# Guards and propagation


def guard_key_frames(
    key_idx: Sequence[int],
    fits: NDArray[np.float64],
    losses: Sequence[float],
    sm: ShotMotion,
    pts: NDArray[np.float64],
    max_loss: float | None,
    max_disagree_m: float | None,
    motion_check: bool = False,
) -> tuple[list[str], list[float]]:
    """Status of each key frame (``schema.KEY_STATUSES``) and its disagreement with the
    nearer comparable neighbour (NaN when not compared).

    Args:
        key_idx: key frames as indices into the shot, ascending.
        fits: (K, 3, 3) image-to-pitch fits; NaN where TVCalib returned none.
        losses: (K,) ``loss_ndc_total``; NaN when unknown (never over the guard).
        sm: the shot's motion.
        pts: the nine image points.
        max_loss, max_disagree_m: the guards; None turns one off.
        motion_check: reject an outlier only when the motion around it is corroborated
            (module docstring, point 3).
    """
    k = len(key_idx)
    fits = np.asarray(fits, dtype=np.float64).reshape(k, 3, 3)
    loss = np.asarray(losses, dtype=np.float64)
    ok = np.array([np.isfinite(f).all() and abs(np.linalg.det(f)) > 0 for f in fits], bool)
    over = np.zeros(k, bool) if max_loss is None else ~np.isnan(loss) & (loss > max_loss)
    candidate = ok & ~over
    status = ["failed" if not ok[i] else "loss_guard" if over[i] else "accepted" for i in range(k)]
    dis = [np.nan] * k
    if max_disagree_m is None:
        return status, dis
    cand = [i for i in range(k) if candidate[i]]
    for pos, i in enumerate(cand):
        neighbours = cand[max(0, pos - NEIGHBOURS) : pos] + cand[pos + 1 : pos + 1 + NEIGHBOURS]
        a = key_idx[i]
        d = [
            key_disagreement(key_idx, fits, sm, pts, j, i)
            for j in neighbours
            if sm.segment[key_idx[j]] == sm.segment[a]
        ]
        if d:
            dis[i] = min(d)
            if len(d) >= MIN_COMPARED and min(d) > max_disagree_m:
                if not motion_check or _corroborated(key_idx, fits, sm, pts, cand, pos,
                                                     max_disagree_m):  # fmt: skip
                    status[i] = "consistency_guard"
    return status, dis


def key_disagreement(
    key_idx: Sequence[int],
    fits: NDArray[np.float64],
    sm: ShotMotion,
    pts: NDArray[np.float64],
    j: int,
    i: int,
) -> float:
    """Median distance over ``pts`` between key frame ``i``'s fit and key frame ``j``'s
    carried to it through the motion (same segment assumed)."""
    a, b = key_idx[i], key_idx[j]
    return float(point_distance(fits[i], carry(fits[j], sm.ref[b], sm.ref[a]), pts))


def _corroborated(
    key_idx: Sequence[int],
    fits: NDArray[np.float64],
    sm: ShotMotion,
    pts: NDArray[np.float64],
    cand: Sequence[int],
    pos: int,
    max_disagree_m: float,
) -> bool:
    """Whether the motion around candidate ``cand[pos]`` is corroborated: its nearest
    candidate on each side of its segment agree with each other through the motion, or,
    with candidates on one side only, its two nearest there do. False when no such pair
    exists."""
    seg = sm.segment[key_idx[cand[pos]]]
    left = [j for j in reversed(cand[:pos]) if sm.segment[key_idx[j]] == seg]
    right = [j for j in cand[pos + 1 :] if sm.segment[key_idx[j]] == seg]
    if left and right:
        pair = (left[0], right[0])
    elif len(left) >= 2:
        pair = (left[1], left[0])
    elif len(right) >= 2:
        pair = (right[1], right[0])
    else:
        return False
    return key_disagreement(key_idx, fits, sm, pts, pair[0], pair[1]) <= max_disagree_m


@dataclass(frozen=True)
class ShotCalibration:
    """One shot's calibration, frame by frame (``calibration`` columns as arrays).

    ``key_frame`` is an index into the shot (-1 when invalid); ``key_status`` and
    ``loss`` are None and NaN on frames that are not key frames.
    """

    h: NDArray[np.float64]
    valid: NDArray[np.bool_]
    source: list[str]
    reason: list[str]
    key_frame: NDArray[np.int64]
    carry_s: NDArray[np.float64]
    key_status: list[str | None]
    loss: NDArray[np.float64]
    jump_m: NDArray[np.float64]


def _neighbours(
    acc: NDArray[np.int64], sm: ShotMotion, max_carry_s: float
) -> tuple[NDArray[np.int64], NDArray[np.bool_], NDArray[np.int64], NDArray[np.bool_]]:
    """Per frame, the previous and next accepted key frame (-1 if none; ``acc`` not
    empty), each with two flags: within ``max_carry_s``, and reachable (also in the same
    motion segment)."""
    n = len(sm)
    t = np.arange(n)
    ip = np.searchsorted(acc, t, side="right") - 1
    inx = np.searchsorted(acc, t, side="left")
    kp = np.where(ip >= 0, acc[np.clip(ip, 0, None)], -1)
    kn = np.where(inx < len(acc), acc[np.clip(inx, None, len(acc) - 1)], -1)
    near_p = (kp >= 0) & (sm.t_s - sm.t_s[np.clip(kp, 0, None)] <= max_carry_s + _EPS_S)
    near_n = (kn >= 0) & (sm.t_s[np.clip(kn, 0, None)] - sm.t_s <= max_carry_s + _EPS_S)
    seg = sm.segment
    reach_p = near_p & (seg[np.clip(kp, 0, None)] == seg)
    reach_n = near_n & (seg[np.clip(kn, 0, None)] == seg)
    return kp, np.stack([near_p, reach_p]), kn, np.stack([near_n, reach_n])


def calibrate_shot(
    sm: ShotMotion,
    key_idx: Sequence[int],
    fits: NDArray[np.float64],
    losses: Sequence[float],
    rule: RuleParams,
    pts: NDArray[np.float64],
) -> ShotCalibration:
    """Guards, propagation and jumps over one shot (module docstring, points 3 to 5).

    Args:
        sm: the shot's motion.
        key_idx: the key frames, indices into the shot, ascending.
        fits: (K, 3, 3) TVCalib's image-to-pitch fits of the key frames (NaN if none).
        losses: (K,) their ``loss_ndc_total``.
        rule: interval (already applied in ``key_idx``), guards and propagation.
        pts: the nine image points.
    """
    n = len(sm)
    key_idx = np.asarray(key_idx, dtype=np.int64)
    fits = np.asarray(fits, dtype=np.float64).reshape(-1, 3, 3)
    status, _ = guard_key_frames(
        key_idx, fits, losses, sm, pts, rule.max_loss, rule.max_disagree_m, rule.motion_check
    )
    key_status: list[str | None] = [None] * n
    loss = np.full(n, np.nan)
    for i, k in enumerate(key_idx):
        key_status[int(k)] = status[i]
        loss[int(k)] = float(np.asarray(losses, dtype=np.float64)[i])
    accepted = np.array([s == "accepted" for s in status], bool)
    acc = key_idx[accepted]
    fit_of = {int(k): fits[i] for i, k in enumerate(key_idx) if accepted[i]}

    h = np.full((n, 3, 3), np.nan)
    key_frame = np.full(n, -1, dtype=np.int64)
    carry_s = np.full(n, np.nan)
    reason = ["no_key_frame"] * n
    if len(acc):
        kp, (near_p, reach_p), kn, (near_n, reach_n) = _neighbours(acc, sm, rule.max_carry_s)
        if rule.propagation == "forward":
            reach_n = np.zeros(n, bool)
            near_n = np.zeros(n, bool)
        dp = sm.t_s - sm.t_s[np.clip(kp, 0, None)]
        dn = sm.t_s[np.clip(kn, 0, None)] - sm.t_s
        both = reach_p & reach_n
        use_p = reach_p & (~reach_n | (dp <= dn))
        use_n = reach_n & ~use_p
        chosen = np.where(use_p, kp, np.where(use_n, kn, -1))
        valid = chosen >= 0
        idx = np.flatnonzero(valid)
        if len(idx):
            src = np.stack([fit_of[int(k)] for k in chosen[idx]])
            h[idx] = carry(src, sm.ref[chosen[idx]], sm.ref[idx])
        if rule.propagation == "blend":
            bl = np.flatnonzero(both & (kp != kn))
            if len(bl):
                hp = carry(np.stack([fit_of[int(k)] for k in kp[bl]]), sm.ref[kp[bl]], sm.ref[bl])
                hn = carry(np.stack([fit_of[int(k)] for k in kn[bl]]), sm.ref[kn[bl]], sm.ref[bl])
                w = (dp[bl] / (dp[bl] + dn[bl]))[:, None, None]
                target = (1 - w) * project(hp, pts) + w * project(hn, pts)
                h[bl] = fit_homographies(pts, target)
        key_frame[valid] = chosen[valid]
        carry_s[valid] = np.abs(sm.t_s[valid] - sm.t_s[chosen[valid]])
        for i in np.flatnonzero(~valid):
            reason[i] = "motion_break" if (near_p[i] or near_n[i]) else "carry_limit"
        for i in idx:
            reason[i] = "ok"
        if rule.motion_check:
            assert rule.max_disagree_m is not None
            pos_of = {int(kk): p for p, kk in enumerate(key_idx)}
            for a, b in zip(acc[:-1], acc[1:], strict=True):
                if sm.segment[a] != sm.segment[b] or b - a < 2:
                    continue
                d = key_disagreement(key_idx, fits, sm, pts, pos_of[int(a)], pos_of[int(b)])
                if d > rule.max_disagree_m:
                    h[a + 1 : b] = np.nan
                    key_frame[a + 1 : b] = -1
                    carry_s[a + 1 : b] = np.nan
                    for i in range(a + 1, b):
                        reason[i] = "motion_suspect"
    valid = key_frame >= 0
    source = [
        "none" if not valid[i] else "keyframe" if key_frame[i] == i else "propagated"
        for i in range(n)
    ]
    return ShotCalibration(
        h=h,
        valid=valid,
        source=source,
        reason=reason,
        key_frame=key_frame,
        carry_s=carry_s,
        key_status=key_status,
        loss=loss,
        jump_m=jumps(sm, h, valid, pts),
    )


def jumps(
    sm: ShotMotion, h: NDArray[np.float64], valid: NDArray[np.bool_], pts: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Per frame, ``jump_m`` (module docstring, point 5); NaN where undefined."""
    n = len(sm)
    out = np.full(n, np.nan)
    if n < 2:
        return out
    t = np.flatnonzero(sm.valid[1:] & valid[1:] & valid[:-1]) + 1
    if len(t):
        prev = h[t - 1] @ np.linalg.inv(sm.step[t])
        out[t] = point_distance(h[t], prev / prev[:, 2:3, 2:3], pts)
    return out


def key_frames(n_frames: int, step: int) -> NDArray[np.int64]:
    """Key frames of a shot of ``n_frames``: indices 0, ``step``, 2 ``step`` and so on."""
    return np.arange(0, n_frames, max(1, int(step)), dtype=np.int64)


# ---------------------------------------------------------------------------------------
# TVCalib fits, cached per key frame


def fit_key(fingerprint: str, params: CalibParams) -> str:
    """Content key of the fits of one video under one TVCalib setup."""
    text = json.dumps(
        {
            "video": fingerprint,
            "tvcalib": dict(params.tvcalib),
            "segmenter": params.segmenter_sha256,
            "jpeg_quality": params.jpeg_quality,
        },
        sort_keys=True,
    )
    return hashlib.sha256(text.encode()).hexdigest()


FIT_COLUMNS = ["source_frame", *schema.H_COLUMNS, "loss", "fitted"]


def read_fit_cache(path: Path) -> pd.DataFrame:
    """The cached fits (``FIT_COLUMNS``); empty when the file does not exist."""
    if not path.is_file():
        return pd.DataFrame({c: pd.Series(dtype=float) for c in FIT_COLUMNS})
    return pd.read_parquet(path)


def fits_from_tvcalib(rows: pd.DataFrame, source_frames: Sequence[int]) -> pd.DataFrame:
    """TVCalib's cache rows (``bfcv.calibration.CACHE_COLUMNS``, ``frame_idx`` the source
    frame) as fit rows: image-to-pitch at the corner origin, NaN where TVCalib returned
    none or a singular matrix. ``fitted`` is True on every row (the frame was tried)."""
    from bfcv.calibration import image_to_pitch

    by_frame = {int(r.frame_idx): r for r in rows.itertuples(index=False)}
    out = []
    for s in source_frames:
        r = by_frame.get(int(s))
        h = None
        loss = np.nan
        if r is not None:
            raw = np.array([getattr(r, c) for c in schema.H_COLUMNS], dtype=np.float64)
            h = image_to_pitch(raw.reshape(3, 3))
            loss = float(r.loss_ndc_total)
        flat = np.full(9, np.nan) if h is None else (h / h[2, 2]).ravel()
        out.append([int(s), *flat.tolist(), loss, True])
    return pd.DataFrame(out, columns=FIT_COLUMNS)


TvcalibRunner = Callable[[Sequence[int]], pd.DataFrame]


def cached_fits(
    cache_path: Path, source_frames: Sequence[int], run_tvcalib: TvcalibRunner
) -> pd.DataFrame:
    """Fits of ``source_frames``: from the cache, TVCalib run on the rest (one call), the
    cache updated. Returns ``FIT_COLUMNS`` rows of exactly those frames."""
    cache = read_fit_cache(cache_path)
    have = set(cache["source_frame"].astype(int).tolist())
    todo = sorted({int(s) for s in source_frames} - have)
    if todo:
        new = fits_from_tvcalib(run_tvcalib(todo), todo)
        cache = pd.concat([cache, new], ignore_index=True) if len(cache) else new
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache.sort_values("source_frame").to_parquet(cache_path, index=False)
    cache = cache.drop_duplicates("source_frame", keep="last").set_index("source_frame")
    return cache.loc[[int(s) for s in source_frames]].reset_index()


# ---------------------------------------------------------------------------------------
# The stage


def calibration_table(
    run_id: str,
    frames: pd.DataFrame,
    shot_ids: NDArray[np.int64],
    per_shot: Mapping[int, ShotCalibration | None],
) -> pd.DataFrame:
    """The ``calibration`` table: one row per ``frames`` row (sorted by frame); a shot
    mapped to None is not calibrated (reason ``not_main_camera``)."""
    parts = []
    for shot in sorted(set(shot_ids.tolist())):
        rows = frames[shot_ids == shot]
        n = len(rows)
        c = per_shot.get(shot)
        frame_no = rows["frame"].to_numpy(np.int64)
        if c is None:
            h = np.full((n, 9), np.nan)
            key = pd.array([pd.NA] * n, dtype="Int64")
            extra = {
                "source": ["none"] * n,
                "valid": np.zeros(n, bool),
                "reason": ["not_main_camera"] * n,
                "key_frame": key,
                "carry_s": np.full(n, np.nan),
                "key_status": [None] * n,
                "loss": np.full(n, np.nan),
                "jump_m": np.full(n, np.nan),
            }
        else:
            h = c.h.reshape(n, 9)
            key = pd.array(
                [int(frame_no[k]) if k >= 0 else pd.NA for k in c.key_frame], dtype="Int64"
            )
            extra = {
                "source": c.source,
                "valid": c.valid,
                "reason": c.reason,
                "key_frame": key,
                "carry_s": c.carry_s,
                "key_status": c.key_status,
                "loss": c.loss,
                "jump_m": c.jump_m,
            }
        parts.append(
            pd.DataFrame(
                {
                    "run_id": run_id,
                    "frame": frame_no,
                    "source_frame": rows["source_frame"].to_numpy(np.int64),
                    "t_s": rows["t_s"].to_numpy(np.float64),
                    "shot_id": np.full(n, shot, dtype=np.int64),
                    **{name: h[:, i] for i, name in enumerate(schema.H_COLUMNS)},
                    **extra,
                }
            )
        )
    if not parts:
        return schema.empty_table("calibration")
    out = pd.concat(parts, ignore_index=True).sort_values("frame", ignore_index=True)
    out["key_status"] = out["key_status"].astype(object).where(out["key_status"].notna(), None)
    return out


def _decoded(
    ctx: StageContext, source_frames: Sequence[int]
) -> Iterator[tuple[str, int, np.ndarray]]:
    images = read_frames(ctx.video, list(source_frames), ctx.params.get("reader", "seek"))
    for s, image in zip(source_frames, images, strict=True):
        yield "key", int(s), image


def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    from bfcv.calibration import calibrate_images, tvcalib_root

    params = CalibParams.from_dict(ctx.params)
    frames = ctx.table("frames").sort_values("frame", ignore_index=True)
    shots = ctx.table("shots")
    shot_ids = shot_of_frames(frames, shots)
    cm = ctx.table("camera_motion").set_index("frame").loc[frames["frame"]]
    m_h = cm[list(schema.M_COLUMNS)].to_numpy(np.float64).reshape(-1, 3, 3)
    m_valid = cm["valid"].to_numpy(bool)
    shot_type = dict(zip(shots["shot_id"], shots["shot_type"], strict=True))
    step = params.rule.key_step(ctx.source.processed_fps)
    pts = grid_points(ctx.source.width_px, ctx.source.height_px)

    plan: dict[int, NDArray[np.int64]] = {}
    for shot in sorted(set(shot_ids.tolist())):
        if shot_type.get(shot) in params.shot_types:
            plan[shot] = key_frames(int((shot_ids == shot).sum()), step)
    source_frames = frames["source_frame"].to_numpy(np.int64)
    wanted = sorted(
        {int(source_frames[shot_ids == shot][k]) for shot, ks in plan.items() for k in ks}
    )

    def run_tvcalib(todo: Sequence[int]) -> pd.DataFrame:
        segmenter = params.segmenter()
        root = tvcalib_root()
        assert ctx.run_dir is not None
        work = ctx.run_dir / CACHE_DIR / "work"
        rows = calibrate_images(
            _decoded(ctx, todo),
            (ctx.source.width_px, ctx.source.height_px),
            root,
            work,
            params.run_config(),
            checkpoint=segmenter,
            jpeg_quality=params.jpeg_quality,
        )
        return rows.assign(frame_idx=rows["frame_idx"].astype(int))

    if ctx.run_dir is None:
        raise EngineError("calibrate: the stage needs its run folder for the fit cache")
    key = fit_key(ctx.source.fingerprint, params)
    fits = cached_fits(
        ctx.run_dir / CACHE_DIR / f"fits__{key[:16]}.parquet", wanted, run_tvcalib
    ).set_index("source_frame")

    per_shot: dict[int, ShotCalibration | None] = {}
    for shot in sorted(set(shot_ids.tolist())):
        if shot not in plan:
            per_shot[shot] = None
            continue
        sel = shot_ids == shot
        sm = shot_motion(frames.loc[sel, "t_s"].to_numpy(np.float64), m_h[sel], m_valid[sel])
        ks = plan[shot]
        rows = fits.loc[source_frames[sel][ks]]
        per_shot[shot] = calibrate_shot(
            sm,
            ks,
            rows[list(schema.H_COLUMNS)].to_numpy(np.float64).reshape(-1, 3, 3),
            rows["loss"].to_numpy(np.float64),
            params.rule,
            pts,
        )
    return {"calibration": calibration_table(ctx.run_id, frames, shot_ids, per_shot)}


CALIBRATE = Stage(
    name="calibrate",
    version="2",
    outputs=("calibration",),
    run=run,
    needs=("ingest", "shots", "motion"),
    keys=KEYS,
    weights=weights,
    check=check_params,
)
