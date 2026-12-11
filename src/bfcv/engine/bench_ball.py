"""Camera motion and ball benchmark on SoccerNet GSR (``docs/plans/ACTIVE.md``, section
5.3, step 1.5).

The motion and ball stages' own functions (``bfcv.engine.motion.estimate_motion``,
``bfcv.engine.ball.ball_shot``) run on every frame of every clip of one GSR split, on
the detections cached by the tracking benchmark (step 1.4, the detection stage's code).
Each clip is one shot: no GSR valid clip has a cut at the shots stage's settings.

Arms, fixed before the run:

- Motion ``C*``: the motion stage at its parameters; a mask takes its boxes from one
  detector's cached people and ball boxes (``motion.mask_input``).
- Ball ``B0``: the top ball box of each frame from a threshold, no tracking: what
  possession gets without a ball stage. ``B*`` chain arms: the ball stage with
  ``compensation`` ``none``, ``static`` or ``full``; arms that use motion take the
  motion arm with the lower pooled median carry error at the second ``carry_frames``
  value (1 s), the earlier arm of a tie.
- Inputs: each detector's ball boxes.

Protocol:

- Leave one game out. Chain arms: for each game, among the grid points whose off-ball
  share on the other games (pooled counts) is at most ``max_off``, the one with the
  highest hit share; if none, the lowest off-ball share; the earlier point of a tie.
  ``B0``: the threshold with the highest F1 on the other games (a hit is a true
  positive; a position off the ball or on a frame without a labelled ball a false
  positive; a labelled frame without a hit a false negative).
- Valid has three games: per-game numbers are reported next to the pooled ones.

Metrics (pooled and per game; denominators named):

- Ball, over labelled frames (``n_gt``, a frame with at least one GSR ball): ``hit``
  (the position within one diameter, the longer side of the GSR box, of a labelled
  ball), ``off`` (a position that is not a hit), ``none`` (no position); ``hit_observed``
  over observed labelled frames, ``hit_bridged`` over bridged ones; ``bridged_share``
  of labelled frames; ``median_error_px`` to the nearest labelled ball on labelled
  frames with a position; ``hit_size_*`` by the nearest ball's diameter in pixels;
  ``hit_cam_*`` by the camera's speed on that frame (the image centre's shift under the
  first motion arm, pixels per frame; a covariate, not ground truth); over all frames:
  ``lost_run_share`` (frames in runs without a position longer than ``lost_run_s``,
  where possession turns unknown), ``positions_unlabelled`` (positions on frames GSR did
  not label, over those frames; a diagnostic, GSR may leave a visible ball unlabelled);
  ``fast_step_share``: steps between consecutive positions faster than the stage's
  ``max_speed_diamps`` in the row's diameters, over steps; ``s_per_frame``.
- Motion: per GSR frame with at least ``oracle_min_people`` people with a pitch
  position, the image-to-pitch homography fitted to them (RANSAC, the tracking
  benchmark's oracle). Carried ``k`` frames forward by the estimated motion (every
  ``carry_stride``-th frame, ``k`` in ``carry_frames``, valid motion on every frame in
  between), it maps the people's foot points of frame ``t + k``; the error is the
  distance in metres to their GSR positions: ``carry_<k>_median_m`` and ``_p90_m``.
  The same for no motion (``identity``) and for the oracle on its own frame
  (``oracle``: the fit's residual, the floor). ``valid_share``, ``inliers_median``,
  ``s_per_frame`` (decoding the JPEG included).

Leakage: GSR is Soccana's (S0) home ground and S2's labels came from Soccana; Project 2
chose the chain's design after seeing its numbers on 33 GSR set-piece windows, 10 of
them valid clips. The test split is not read here. Results go to
``<results_dir>/<config>__<commit>.parquet``; motion and tracks are cached by content key.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv import registry
from bfcv.engine import ball, bench_detection, bench_tracking, motion, schema
from bfcv.engine.run import ENGINE_VERSION, EngineError, peak_rss_mib
from bfcv.eval.results import Revision, machine_id, results_table, write_results
from bfcv.interfaces import FrameMotion

KIND = "engine_bench_ball"
POOLED = "pooled"
COMPENSATIONS = ball.COMPENSATIONS
BOX = ["x1_px", "y1_px", "x2_px", "y2_px"]

BENCH_KEYS = frozenset(
    {
        "dataset",
        "registry_dir",
        "detections_dir",
        "out_dir",
        "results_dir",
        "device",
        "fps",
        "workers",
        "detectors",
        "motion",
        "ball",
        "top_box_thresholds",
        "max_off",
        "size_bins_px",
        "camera_speed_bins_px",
        "lost_run_s",
        "oracle_min_people",
        "carry_frames",
        "carry_stride",
    }
)


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_ball`` config (module docstring).

    Attributes:
        motion_arms: name to the motion stage's parameters.
        mask_input: the detector whose boxes masks take.
        ball_points: the chain grid points (stage parameters without ``compensation``),
            in config order; the first holds the starting values.
        ball_arms: arm name to its ``compensation``.
    """

    name: str
    dataset: str
    registry_dir: str
    detections_dir: str
    out_dir: str
    results_dir: str
    device: str
    fps: float
    workers: int
    detectors: Mapping[str, Mapping[str, Any]]
    motion_arms: Mapping[str, Mapping[str, Any]]
    mask_input: str
    ball_points: tuple[dict[str, Any], ...]
    ball_arms: Mapping[str, str]
    top_box_thresholds: tuple[float, ...]
    max_off: float
    size_bins_px: tuple[float, ...]
    camera_speed_bins_px: tuple[float, ...]
    lost_run_s: float
    oracle_min_people: int
    carry_frames: tuple[int, ...]
    carry_stride: int

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(BENCH_KEYS - set(d)), sorted(set(d) - BENCH_KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        detectors = d["detectors"]
        if not isinstance(detectors, Mapping) or not detectors:
            raise EngineError(f"{name}: detectors must name at least one detector")
        for params in detectors.values():
            bench_detection.detect.Arm.from_dict(params)
        mo = d["motion"]
        if not isinstance(mo, Mapping) or set(mo) != {"mask_input", "arms"} or not mo["arms"]:
            raise EngineError(f"{name}: motion needs exactly mask_input and arms")
        if mo["mask_input"] not in detectors:
            raise EngineError(f"{name}: motion.mask_input must be a detector")
        for params in mo["arms"].values():
            motion.MotionParams.from_dict(params)
        bl = d["ball"]
        if not isinstance(bl, Mapping) or set(bl) != {"base", "grid", "arms"}:
            raise EngineError(f"{name}: ball needs exactly base, grid and arms")
        _, points = bench_tracking._grid(f"{name}: ball", {"base": bl["base"], "grid": bl["grid"]})
        arms = dict(bl["arms"])
        if not arms or any(c not in COMPENSATIONS for c in arms.values()):
            raise EngineError(f"{name}: ball.arms map names to one of {COMPENSATIONS}")
        for p in points:
            if "compensation" in p:
                raise EngineError(f"{name}: compensation is set per arm, not in base or grid")
            for c in set(arms.values()):
                ball.BallParams.from_dict({**p, "compensation": c})
        cfg = cls(
            name=name,
            dataset=str(d["dataset"]),
            registry_dir=str(d["registry_dir"]),
            detections_dir=str(d["detections_dir"]),
            out_dir=str(d["out_dir"]),
            results_dir=str(d["results_dir"]),
            device=str(d["device"]),
            fps=float(d["fps"]),
            workers=int(d["workers"]),
            detectors={str(k): dict(v) for k, v in detectors.items()},
            motion_arms={str(k): dict(v) for k, v in mo["arms"].items()},
            mask_input=str(mo["mask_input"]),
            ball_points=tuple(points),
            ball_arms={str(k): str(v) for k, v in arms.items()},
            top_box_thresholds=tuple(float(t) for t in d["top_box_thresholds"]),
            max_off=float(d["max_off"]),
            size_bins_px=tuple(float(b) for b in d["size_bins_px"]),
            camera_speed_bins_px=tuple(float(b) for b in d["camera_speed_bins_px"]),
            lost_run_s=float(d["lost_run_s"]),
            oracle_min_people=int(d["oracle_min_people"]),
            carry_frames=tuple(int(k) for k in d["carry_frames"]),
            carry_stride=int(d["carry_stride"]),
        )
        if cfg.fps <= 0 or cfg.workers < 1 or cfg.lost_run_s <= 0 or cfg.carry_stride < 1:
            raise EngineError(f"{name}: fps, lost_run_s over 0; workers, carry_stride at least 1")
        if not 0 < cfg.max_off <= 1 or not cfg.top_box_thresholds:
            raise EngineError(f"{name}: max_off in (0, 1]; top_box_thresholds not empty")
        if len(cfg.carry_frames) < 2 or min(cfg.carry_frames) < 1 or cfg.oracle_min_people < 4:
            raise EngineError(f"{name}: two carry_frames from 1 up; oracle_min_people >= 4")
        for bins in (cfg.size_bins_px, cfg.camera_speed_bins_px):
            if list(bins) != sorted(set(bins)):
                raise EngineError(f"{name}: bins must be increasing")
        return cfg


# ---------------------------------------------------------------------------------------
# Ground truth and inputs


@dataclass(frozen=True)
class Gsr:
    """One GSR split: ``frames`` (``clip``, ``game``, ``frame``, ``path``), ``balls``
    (``clip``, ``frame``, ``cx``, ``cy``, ``d``: every labelled ball) and ``people``
    (``bench_tracking.Labels.people``)."""

    frames: pd.DataFrame
    balls: pd.DataFrame
    people: pd.DataFrame


def load_gsr(split_dir: Path) -> tuple[Gsr, str]:
    """The split's frames, balls and people, and its frame list's content address."""
    truth = bench_detection.load_truth(split_dir, 1)
    b = truth.of([bench_detection.BALL])
    balls = pd.DataFrame(
        {
            "clip": b["clip"].to_numpy(),
            "frame": b["frame"].to_numpy(np.int64),
            "cx": ((b["x1_px"] + b["x2_px"]) / 2).to_numpy(np.float64),
            "cy": ((b["y1_px"] + b["y2_px"]) / 2).to_numpy(np.float64),
            "d": np.maximum(b["x2_px"] - b["x1_px"], b["y2_px"] - b["y1_px"]).to_numpy(np.float64),
        }
    )
    labels = bench_tracking.load_labels(split_dir)
    frames = truth.frames[["clip", "game", "frame", "path"]].sort_values(
        ["clip", "frame"], ignore_index=True
    )
    return Gsr(frames, balls, labels.people), bench_detection.frames_sha256(truth)


def split_image(pred: pd.DataFrame) -> pd.DataFrame:
    clip_frame = pred["image"].str.split("/", n=1, expand=True)
    return pred.assign(clip=clip_frame[0].to_numpy(), frame=clip_frame[1].astype(np.int64))


def ball_input(pred: pd.DataFrame) -> pd.DataFrame:
    """Cached predictions as the ball stage's input: ``clip``, ``frame``, ``det_id`` (by
    falling score within the frame), box, ``score_raw``; ball boxes only."""
    p = split_image(pred[pred["class"] == bench_detection.BALL])
    out = pd.DataFrame(
        {
            "clip": p["clip"].to_numpy(),
            "frame": p["frame"].to_numpy(np.int64),
            **{c: p[c].to_numpy(np.float64) for c in BOX},
            "score_raw": p["score"].to_numpy(np.float64),
        }
    ).sort_values(["clip", "frame", "score_raw"], ascending=[True, True, False], ignore_index=True)
    out["det_id"] = out.groupby(["clip", "frame"]).cumcount().astype(np.int64)
    return out


def mask_input(pred: pd.DataFrame) -> pd.DataFrame:
    """Cached predictions as the motion stage's mask input: ``clip``, ``frame``, ``cls``,
    box, ``score_raw``."""
    p = split_image(pred)
    return pd.DataFrame(
        {
            "clip": p["clip"].to_numpy(),
            "frame": p["frame"].to_numpy(np.int64),
            "cls": p["class"].to_numpy(),
            **{c: p[c].to_numpy(np.float64) for c in BOX},
            "score_raw": p["score"].to_numpy(np.float64),
        }
    )


def _key(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------------------
# Motion


@dataclass(frozen=True)
class MotionTask:
    clip: str
    frames: tuple[int, ...]
    paths: tuple[str, ...]
    params: Mapping[str, Any]
    boxes: Mapping[int, np.ndarray] | None


def _motion_task(task: MotionTask) -> tuple[pd.DataFrame, float, tuple[int, int]]:
    import cv2

    p = motion.MotionParams.from_dict(task.params)
    shape: list[tuple[int, int]] = []

    def images():
        for path in task.paths:
            image = cv2.imread(path)
            if image is None:
                raise EngineError(f"cannot read {path}")
            shape.append(image.shape[:2])
            yield image

    start = time.perf_counter()
    starts = [True] + [False] * (len(task.frames) - 1)
    hs, valid, inliers = motion.estimate_motion(
        task.frames,
        starts,
        images(),
        motion.LkCameraMotion(p.lk),
        task.boxes if p.mask_floor is not None else None,
        p.mask_margin,
    )
    seconds = time.perf_counter() - start
    flat = hs.reshape(-1, 9)
    df = pd.DataFrame(
        {
            "clip": task.clip,
            "frame": np.asarray(task.frames, dtype=np.int64),
            **{name: flat[:, i] for i, name in enumerate(schema.M_COLUMNS)},
            "valid": valid,
            "n_inliers": inliers,
        }
    )
    h, w = shape[0] if shape else (0, 0)
    return df, seconds, (int(w), int(h))


def cached_motion(
    name: str,
    params: Mapping[str, Any],
    gsr: Gsr,
    frames_sha: str,
    masks: pd.DataFrame | None,
    mask_key: str,
    out_dir: Path,
    pool: Any,
    log: Callable[[str], None] = print,
) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    """One motion arm on every clip, from the cache under ``out_dir`` when its key
    matches. Returns the rows (``clip``, ``frame``, motion columns, ``valid``,
    ``n_inliers``) and a card with the seconds and image sizes."""
    p = motion.MotionParams.from_dict(params)
    key = _key(
        {
            "params": dict(params),
            "frames": frames_sha,
            "mask": mask_key if p.mask_floor is not None else None,
            "stage_version": motion.MOTION.version,
            "engine_version": ENGINE_VERSION,
        }
    )
    path, card_path = out_dir / f"{name}__{key[:12]}.parquet", out_dir / f"{name}__{key[:12]}.json"
    if path.is_file() and card_path.is_file():
        return pd.read_parquet(path), json.loads(card_path.read_text())
    log(f"motion {name}: estimating on {gsr.frames['clip'].nunique()} clips")
    tasks = []
    by_clip = {c: g for c, g in masks.groupby("clip", sort=False)} if masks is not None else {}
    for clip, g in gsr.frames.groupby("clip", sort=True):
        boxes = None
        if p.mask_floor is not None:
            m = by_clip.get(clip)
            boxes = {} if m is None else motion.mask_boxes(m, p.mask_floor)
        tasks.append(
            MotionTask(clip, tuple(g["frame"].tolist()), tuple(g["path"].tolist()), params, boxes)
        )
    results = list(pool.map(_motion_task, tasks)) if pool else [_motion_task(t) for t in tasks]
    rows = pd.concat([r[0] for r in results], ignore_index=True)
    card = {
        "key": key,
        "params": dict(params),
        "seconds": float(sum(r[1] for r in results)),
        "size": {t.clip: r[2] for t, r in zip(tasks, results, strict=True)},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(path, index=False)
    card_path.write_text(json.dumps(card) + "\n")
    return rows, card


def motion_for(
    config: str, arm: str, workspace: Path, gsr_dir: Path, log: Callable[[str], None] = print
) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    """One motion arm of a ball benchmark config on its split, from the cache (estimated
    when missing), for another benchmark: the rows and the card (``cached_motion``)."""
    import yaml

    from bfcv.workspace import config_path

    path = config_path(config, workspace)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, Mapping) or set(raw) != {KIND}:
        raise EngineError(f"{path}: not an {KIND} config")
    cfg = BenchConfig.from_dict(path.stem, raw[KIND])
    if arm not in cfg.motion_arms:
        raise EngineError(f"{config}: no motion arm {arm!r}; known: {sorted(cfg.motion_arms)}")
    gsr, frames_sha = load_gsr(gsr_dir / cfg.dataset)
    det = cfg.detectors[cfg.mask_input]
    key = bench_detection.arm_key(det, frames_sha)
    pred_path, _ = bench_detection.cache_paths(workspace / cfg.detections_dir, cfg.mask_input, key)
    if not pred_path.is_file():
        raise EngineError(f"no cached predictions of {cfg.mask_input} at {pred_path}")
    masks = mask_input(pd.read_parquet(pred_path))
    with ProcessPoolExecutor(cfg.workers) if cfg.workers > 1 else bench_tracking._NoPool() as pool:
        rows, card = cached_motion(
            arm,
            cfg.motion_arms[arm],
            gsr,
            frames_sha,
            masks,
            key,
            workspace / cfg.out_dir / "motion",
            pool,
            log,
        )
    return rows, card


def clip_motion(rows: pd.DataFrame, clip: str) -> FrameMotion:
    return motion.frame_motion(rows[rows["clip"] == clip], clip)


def camera_speed(m: FrameMotion, size: tuple[int, int]) -> dict[int, float]:
    """Per frame, how far the image centre moved from the previous frame, pixels; NaN
    without valid motion."""
    c = np.array([[size[0] / 2, size[1] / 2]])
    out = {}
    for f, h, ok in zip(m.frame_idx.tolist(), m.H, m.valid, strict=True):
        out[int(f)] = float(np.hypot(*(motion.apply(h, c)[0] - c[0]))) if ok else math.nan
    return out


def oracle(people: pd.DataFrame, min_people: int) -> dict[int, np.ndarray]:
    """Per frame with at least ``min_people`` people with a pitch position, the
    homography fitted to their foot points (``bench_tracking.oracle_homographies``)."""
    ok = people.dropna(subset=["pitch_x", "pitch_y"])
    n = ok.groupby("frame")["frame"].transform("size")
    return bench_tracking.oracle_homographies(ok[n >= min_people])


def _feet(people: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    ok = people.dropna(subset=["pitch_x", "pitch_y"])
    out = {}
    for f, g in ok.groupby("frame", sort=False):
        feet = np.column_stack([(g["x1_px"] + g["x2_px"]) / 2, g["y2_px"]]).astype(np.float64)
        out[int(f)] = (feet, g[["pitch_x", "pitch_y"]].to_numpy(np.float64))
    return out


def forward_chain(m: FrameMotion) -> tuple[np.ndarray, np.ndarray]:
    """Per frame, its run of consecutive valid motion and the homography from the run's
    first frame's pixels to its own (so ``C[u] @ inv(C[t])`` maps frame t to u)."""
    run = np.zeros(len(m), dtype=np.int64)
    chain = np.empty((len(m), 3, 3))
    r = -1
    for i in range(len(m)):
        if i == 0 or not m.valid[i]:
            r += 1
            chain[i] = np.eye(3)
        else:
            chain[i] = m.H[i] @ chain[i - 1]
            chain[i] /= chain[i][2, 2]
        run[i] = r
    return run, chain


def motion_errors(
    people: pd.DataFrame,
    m: FrameMotion | None,
    oracles: Mapping[int, np.ndarray],
    carry_frames: Sequence[int],
    stride: int,
) -> dict[str, list[float]]:
    """Per error kind, the errors in metres of one clip (module docstring): ``arm_<k>``
    (needs ``m``), ``identity_<k>`` and ``oracle``."""
    feet = _feet(people)
    out: dict[str, list[float]] = {"oracle": []}
    for f, h in oracles.items():
        if f in feet:
            pts, pitch = feet[f]
            out["oracle"] += np.hypot(*(bench_tracking.project(h, pts) - pitch).T).tolist()
    row_of: dict[int, int] = {}
    run = chain = None
    if m is not None:
        row_of = {int(f): i for i, f in enumerate(m.frame_idx)}
        run, chain = forward_chain(m)
    for k in carry_frames:
        out[f"identity_{k}"], out[f"arm_{k}"] = [], []
        for t in sorted(oracles)[::stride]:
            u = t + k
            if u not in feet:
                continue
            pts, pitch = feet[u]
            h = oracles[t]
            out[f"identity_{k}"] += np.hypot(*(bench_tracking.project(h, pts) - pitch).T).tolist()
            if m is None or t not in row_of or u not in row_of:
                continue
            i, j = row_of[t], row_of[u]
            if run[i] != run[j]:  # type: ignore[index]
                continue
            moved = chain[j] @ np.linalg.inv(chain[i])  # type: ignore[index]
            carried = h @ np.linalg.inv(moved)
            out[f"arm_{k}"] += np.hypot(*(bench_tracking.project(carried, pts) - pitch).T).tolist()
    return out


def _err_stats(prefix: str, errors: Sequence[float]) -> dict[str, float]:
    e = np.asarray(errors, dtype=np.float64)
    if not len(e):
        return {f"{prefix}_median_m": math.nan, f"{prefix}_p90_m": math.nan, f"n_{prefix}": 0.0}
    return {
        f"{prefix}_median_m": float(np.median(e)),
        f"{prefix}_p90_m": float(np.percentile(e, 90)),
        f"n_{prefix}": float(len(e)),
    }


# ---------------------------------------------------------------------------------------
# Ball scoring


@dataclass
class BallCounts:
    """Counts of one clip, or pooled (module docstring)."""

    n_frames: int = 0
    n_gt: int = 0
    hit: int = 0
    off: int = 0
    none: int = 0
    n_observed: int = 0
    hit_observed: int = 0
    n_bridged: int = 0
    hit_bridged: int = 0
    lost_run_frames: int = 0
    n_unlabelled: int = 0
    positions_unlabelled: int = 0
    n_steps: int = 0
    fast_steps: int = 0
    by_size: Counter[str] = field(default_factory=Counter)
    hit_by_size: Counter[str] = field(default_factory=Counter)
    by_cam: Counter[str] = field(default_factory=Counter)
    hit_by_cam: Counter[str] = field(default_factory=Counter)
    errors: list[float] = field(default_factory=list)

    def add(self, other: BallCounts) -> None:
        for name, value in vars(other).items():
            mine = getattr(self, name)
            if isinstance(value, Counter):
                mine.update(value)
            elif isinstance(value, list):
                mine.extend(value)
            else:
                setattr(self, name, mine + value)


def bin_label(value: float, edges: Sequence[float], unit: str) -> str:
    if math.isnan(value):
        return "unknown"
    for i, e in enumerate(edges):
        if value < e:
            return f"lt{e:g}{unit}" if i == 0 else f"{edges[i - 1]:g}to{e:g}{unit}"
    return f"ge{edges[-1]:g}{unit}"


def score_ball(
    rows: pd.DataFrame,
    balls: pd.DataFrame,
    frames: Sequence[int],
    speed: Mapping[int, float],
    cfg: BenchConfig,
    max_speed_diamps: float,
) -> BallCounts:
    """Counts of one clip. ``rows``: ``frame``, ``x_px``, ``y_px``, ``diameter_px``,
    ``ball_state`` (one row per frame at most); ``balls``: the clip's labelled balls."""
    frames = np.asarray(frames, dtype=np.int64)
    pos = rows.set_index("frame").reindex(frames)
    state = pos["ball_state"].fillna("missing").to_numpy()
    x, y = pos["x_px"].to_numpy(np.float64), pos["y_px"].to_numpy(np.float64)
    have = (state != "missing") & np.isfinite(x)
    c = BallCounts(n_frames=len(frames))

    # Every labelled ball against its frame's position; per frame, the nearest ball.
    row_of = {int(f): i for i, f in enumerate(frames)}
    b = balls[balls["frame"].isin(row_of)]
    i = b["frame"].map(row_of).to_numpy(np.int64)
    dist = np.hypot(b["cx"].to_numpy() - x[i], b["cy"].to_numpy() - y[i])
    per = pd.DataFrame(
        {"i": i, "dist": dist, "d": b["d"].to_numpy(np.float64), "hit": dist <= b["d"].to_numpy()}
    )
    hit_any = per.groupby("i")["hit"].any()
    nearest = per.sort_values(["i", "dist"], na_position="last").drop_duplicates("i")
    nearest = nearest.set_index("i").assign(hit=hit_any)
    labelled = np.zeros(len(frames), bool)
    labelled[nearest.index.to_numpy()] = True
    c.n_unlabelled = int((~labelled).sum())
    c.positions_unlabelled = int((have & ~labelled).sum())
    c.n_gt = int(labelled.sum())
    li = nearest.index.to_numpy()
    lhave, lhit = have[li], nearest["hit"].to_numpy(bool) & have[li]
    lstate = state[li]
    c.hit, c.off, c.none = int(lhit.sum()), int((lhave & ~lhit).sum()), int((~lhave).sum())
    obs, bri = lhave & (lstate == "observed"), lhave & (lstate == "bridged")
    c.n_observed, c.hit_observed = int(obs.sum()), int((obs & lhit).sum())
    c.n_bridged, c.hit_bridged = int(bri.sum()), int((bri & lhit).sum())
    c.errors = nearest["dist"].to_numpy()[lhave].tolist()
    size = [bin_label(v, cfg.size_bins_px, "px") for v in nearest["d"].to_numpy()]
    cam = [
        bin_label(speed.get(int(frames[k]), math.nan), cfg.camera_speed_bins_px, "pxpf") for k in li
    ]
    for sz, cm, h in zip(size, cam, lhit.tolist(), strict=True):
        c.by_size[sz] += 1
        c.hit_by_size[sz] += h
        c.by_cam[cm] += 1
        c.hit_by_cam[cm] += h

    limit = cfg.lost_run_s * cfg.fps
    run = 0
    for h in [*have.tolist(), True]:
        if not h:
            run += 1
            continue
        if run > limit:
            c.lost_run_frames += run
        run = 0
    seen = np.flatnonzero(have)
    if len(seen) > 1:
        xy = np.column_stack([x[seen], y[seen]])
        d = pos["diameter_px"].to_numpy(np.float64)[seen]
        step = np.diff(frames[seen]) == 1
        dist = np.hypot(*np.diff(xy, axis=0).T)
        diam = (d[1:] + d[:-1]) / 2
        ok = step & np.isfinite(diam)
        c.n_steps = int(ok.sum())
        c.fast_steps = int((dist[ok] > max_speed_diamps / cfg.fps * diam[ok]).sum())
    return c


def _ratio(a: float, b: float) -> float:
    return a / b if b else math.nan


def ball_metrics(c: BallCounts) -> dict[str, float]:
    out = {
        "n_gt": float(c.n_gt),
        "n_frames": float(c.n_frames),
        "hit": _ratio(c.hit, c.n_gt),
        "off": _ratio(c.off, c.n_gt),
        "none": _ratio(c.none, c.n_gt),
        "hit_observed": _ratio(c.hit_observed, c.n_observed),
        "hit_bridged": _ratio(c.hit_bridged, c.n_bridged),
        "observed_share": _ratio(c.n_observed, c.n_gt),
        "bridged_share": _ratio(c.n_bridged, c.n_gt),
        "median_error_px": float(np.median(c.errors)) if c.errors else math.nan,
        "lost_run_share": _ratio(c.lost_run_frames, c.n_frames),
        "positions_unlabelled": _ratio(c.positions_unlabelled, c.n_unlabelled),
        "fast_step_share": _ratio(c.fast_steps, c.n_steps),
    }
    for label, n in sorted(c.by_size.items()):
        out[f"hit_size_{label}"] = _ratio(c.hit_by_size[label], n)
        out[f"n_size_{label}"] = float(n)
    for label, n in sorted(c.by_cam.items()):
        out[f"hit_cam_{label}"] = _ratio(c.hit_by_cam[label], n)
        out[f"n_cam_{label}"] = float(n)
    return out


def f1_counts(c: BallCounts) -> float:
    fp = c.off + c.positions_unlabelled
    fn = c.n_gt - c.hit
    total = 2 * c.hit + fp + fn
    return 2 * c.hit / total if total else 0.0


# ---------------------------------------------------------------------------------------
# Ball runs


@dataclass(frozen=True)
class BallTask:
    clip: str
    frames: tuple[int, ...]
    boxes: pd.DataFrame
    params: Mapping[str, Any]
    fps: float
    motion: FrameMotion | None


def _ball_task(task: BallTask) -> tuple[pd.DataFrame, float]:
    p = ball.BallParams.from_dict(task.params)
    start = time.perf_counter()
    rows = ball.ball_shot(np.asarray(task.frames), task.boxes, p, task.fps, task.motion)
    return rows.assign(clip=task.clip), time.perf_counter() - start


def cached_ball(
    params: Mapping[str, Any],
    boxes: pd.DataFrame,
    gsr: Gsr,
    motion_rows: pd.DataFrame | None,
    key_in: str,
    out_dir: Path,
    fps: float,
    pool: Any,
) -> tuple[pd.DataFrame, float]:
    """The ball stage on every clip, from the cache when its key matches. Returns the
    rows (``clip`` and the stage's columns) and the stage's seconds."""
    key = _key(
        {
            "input": key_in,
            "params": dict(params),
            "fps": fps,
            "stage_version": ball.BALL.version,
            "engine_version": ENGINE_VERSION,
        }
    )
    path, card = out_dir / f"ball__{key[:16]}.parquet", out_dir / f"ball__{key[:16]}.json"
    if path.is_file() and card.is_file():
        return pd.read_parquet(path), float(json.loads(card.read_text())["seconds"])
    p = ball.BallParams.from_dict(params)
    boxes = boxes[boxes["score_raw"] >= p.min_score]
    by_clip = {c: g for c, g in boxes.groupby("clip", sort=False)}
    tasks = []
    for clip, g in gsr.frames.groupby("clip", sort=True):
        m = clip_motion(motion_rows, clip) if motion_rows is not None else None
        b = by_clip.get(clip, boxes.iloc[:0]).drop(columns="clip")
        tasks.append(BallTask(clip, tuple(g["frame"].tolist()), b, params, fps, m))
    results = list(pool.map(_ball_task, tasks)) if pool else [_ball_task(t) for t in tasks]
    rows = pd.concat([r[0] for r in results], ignore_index=True)
    seconds = float(sum(r[1] for r in results))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(path, index=False)
    card.write_text(json.dumps({"key": key, "params": dict(params), "seconds": seconds}) + "\n")
    return rows, seconds


def top_box_rows(boxes: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """``B0``: the best-scored ball box of each frame from ``threshold`` up, as observed
    rows (``clip`` and the stage's columns)."""
    b = boxes[boxes["score_raw"] >= threshold].sort_values(
        ["clip", "frame", "score_raw"], ascending=[True, True, False]
    )
    top = b.drop_duplicates(["clip", "frame"])
    return pd.DataFrame(
        {
            "clip": top["clip"].to_numpy(),
            "frame": top["frame"].to_numpy(np.int64),
            "x_px": ((top["x1_px"] + top["x2_px"]) / 2).to_numpy(),
            "y_px": ((top["y1_px"] + top["y2_px"]) / 2).to_numpy(),
            "diameter_px": np.maximum(
                top["x2_px"] - top["x1_px"], top["y2_px"] - top["y1_px"]
            ).to_numpy(),
            "ball_state": "observed",
        }
    )


# ---------------------------------------------------------------------------------------
# Selection


def games_of(gsr: Gsr) -> dict[str, list[str]]:
    g = gsr.frames.drop_duplicates("clip")
    return {str(k): sorted(v["clip"]) for k, v in g.groupby("game")}


def _pool(per_clip: Mapping[str, BallCounts], clips: Sequence[str]) -> BallCounts:
    out = BallCounts()
    for c in clips:
        out.add(per_clip[c])
    return out


def logo_chain(
    per_point: Sequence[Mapping[str, BallCounts]],
    games: Mapping[str, Sequence[str]],
    max_off: float,
) -> dict[str, int]:
    """Per game, the chain grid point chosen on the other games (module docstring)."""
    if len(games) < 2:
        raise EngineError("leave one game out needs at least two games")
    out = {}
    for game in games:
        others = [c for g, clips in games.items() if g != game for c in clips]
        pooled = [_pool(p, others) for p in per_point]
        hit = [_ratio(c.hit, c.n_gt) for c in pooled]
        off = [_ratio(c.off, c.n_gt) for c in pooled]
        meets = [i for i, o in enumerate(off) if o <= max_off + 1e-12]
        if meets:
            out[game] = max(meets, key=lambda i: (hit[i], -i))
        else:
            out[game] = min(range(len(off)), key=lambda i: (off[i], i))
    return out


def logo_f1(
    per_point: Sequence[Mapping[str, BallCounts]], games: Mapping[str, Sequence[str]]
) -> dict[str, int]:
    """Per game, the threshold with the highest F1 on the other games."""
    out = {}
    for game in games:
        others = [c for g, clips in games.items() if g != game for c in clips]
        f1 = [f1_counts(_pool(p, others)) for p in per_point]
        out[game] = max(range(len(f1)), key=lambda i: (f1[i], -i))
    return out


def held_out(
    per_point: Sequence[Mapping[str, BallCounts]],
    choice: Mapping[str, int],
    games: Mapping[str, Sequence[str]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    pooled = BallCounts()
    for game, clips in games.items():
        c = _pool(per_point[choice[game]], clips)
        pooled.add(c)
        out[game] = {**ball_metrics(c), "grid_point": float(choice[game]), "f1": f1_counts(c)}
    out[POOLED] = {**ball_metrics(pooled), "f1": f1_counts(pooled)}
    return out


# ---------------------------------------------------------------------------------------
# The run


@dataclass(frozen=True)
class BenchResult:
    """What ``run_bench`` did: the results file and the result rows."""

    results: Path
    rows: tuple[dict[str, Any], ...]


def gate(cfg: BenchConfig, workspace: Path, gsr_dir: Path) -> dict[str, Any]:
    """The registry gate (as ``bench_detection.gate``). Returns the provenance."""
    reg = registry.load_registry(workspace / cfg.registry_dir)
    row = registry.footage_for(gsr_dir / cfg.dataset, gsr_dir, reg, bench_detection.GSR_ROOT)
    registry.require_analysis(row)
    weights = [registry.weights_for(str(p["sha256"]).lower(), reg) for p in cfg.detectors.values()]
    return registry.provenance([row], weights)


def _rows(variant: str, values: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {"check": "ball", "variant": variant, "metric": k, "value": float(v)}
        for k, v in values.items()
    ]


def score_rows(
    rows: pd.DataFrame,
    gsr: Gsr,
    speeds: Mapping[str, Mapping[int, float]],
    cfg: BenchConfig,
    max_speed_diamps: float,
) -> dict[str, BallCounts]:
    """Per clip, the counts of one arm's rows."""
    by_clip = {c: g for c, g in rows.groupby("clip", sort=False)}
    balls = {c: g for c, g in gsr.balls.groupby("clip", sort=False)}
    out = {}
    for clip, g in gsr.frames.groupby("clip", sort=True):
        out[clip] = score_ball(
            by_clip.get(clip, rows.iloc[:0]),
            balls.get(clip, gsr.balls.iloc[:0]),
            g["frame"].tolist(),
            speeds.get(clip, {}),
            cfg,
            max_speed_diamps,
        )
    return out


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    gsr_dir: Path,
    revision: Revision,
    log: Callable[[str], None] = print,
) -> BenchResult:
    """Gate, then score every motion arm and every ball arm on every input.

    Raises:
        EngineError: if a detector's cached predictions are missing (run the tracking
            benchmark's ``--arm`` first) or the dataset is bad.
        registry.RegistryError: if the gate refuses.
    """
    provenance = gate(cfg, workspace, gsr_dir)
    split = gsr_dir / cfg.dataset
    gsr, frames_sha = load_gsr(split)
    det_dir = workspace / cfg.detections_dir
    preds: dict[str, pd.DataFrame] = {}
    keys_in: dict[str, str] = {}
    for name, params in cfg.detectors.items():
        key = bench_detection.arm_key(params, frames_sha)
        pred_path, _ = bench_detection.cache_paths(det_dir, name, key)
        if not pred_path.is_file():
            raise EngineError(f"no cached predictions of {name} at {pred_path}")
        preds[name], keys_in[name] = pd.read_parquet(pred_path), key
    games = games_of(gsr)
    out_dir = workspace / cfg.out_dir
    n_frames = len(gsr.frames)
    rows: list[dict[str, Any]] = []
    card: dict[str, Any] = {"motion": {}, "ball": {}}
    people = {c: g for c, g in gsr.people.groupby("clip", sort=False)}
    clips = sorted(gsr.frames["clip"].unique())
    oracles = {c: oracle(people.get(c, gsr.people.iloc[:0]), cfg.oracle_min_people) for c in clips}

    with ProcessPoolExecutor(cfg.workers) if cfg.workers > 1 else bench_tracking._NoPool() as pool:
        # Motion arms.
        masks = mask_input(preds[cfg.mask_input])
        motions: dict[str, pd.DataFrame] = {}
        sizes: dict[str, Any] = {}
        carry_key = f"carry_{cfg.carry_frames[1]}_median_m"
        carry: dict[str, float] = {}
        for i, (name, params) in enumerate(cfg.motion_arms.items()):
            m_rows, m_card = cached_motion(
                name,
                params,
                gsr,
                frames_sha,
                masks,
                keys_in[cfg.mask_input],
                out_dir / "motion",
                pool,
                log,
            )
            motions[name], sizes = m_rows, m_card["size"]
            errors: dict[str, dict[str, list[float]]] = {}
            for c in clips:
                errs = motion_errors(
                    people.get(c, gsr.people.iloc[:0]),
                    clip_motion(m_rows, c),
                    oracles[c],
                    cfg.carry_frames,
                    cfg.carry_stride,
                )
                errors[c] = errs
            for scope, scope_clips in [*games.items(), (POOLED, clips)]:
                values: dict[str, float] = {}
                for k in cfg.carry_frames:
                    errs = [e for c in scope_clips for e in errors[c][f"arm_{k}"]]
                    values.update(_err_stats(f"carry_{k}", errs))
                valid = m_rows[m_rows["clip"].isin(scope_clips)]
                inner = valid["frame"] > valid.groupby("clip")["frame"].transform("min")
                values["valid_share"] = float(valid.loc[inner, "valid"].mean())
                values["inliers_median"] = float(valid.loc[valid["valid"], "n_inliers"].median())
                if scope == POOLED:
                    values["s_per_frame"] = m_card["seconds"] / n_frames
                    carry[name] = values[carry_key]
                rows += _rows(f"motion/{name}/{scope}", values)
                if i == 0:
                    ref: dict[str, float] = {}
                    for k in cfg.carry_frames:
                        errs = [e for c in scope_clips for e in errors[c][f"identity_{k}"]]
                        ref.update(_err_stats(f"carry_{k}", errs))
                    rows += _rows(f"motion/identity/{scope}", ref)
                    oracle_errs = [e for c in scope_clips for e in errors[c]["oracle"]]
                    rows += _rows(f"motion/oracle/{scope}", _err_stats("residual", oracle_errs))
            card["motion"][name] = {"params": dict(params), "key": m_card["key"]}
        first = next(iter(cfg.motion_arms))
        best = min(cfg.motion_arms, key=lambda n: (carry[n], list(cfg.motion_arms).index(n)))
        card["motion_chosen"] = best
        log(f"motion for the ball arms: {best} ({carry_key} {carry})")
        speeds = {
            c: camera_speed(clip_motion(motions[first], c), tuple(sizes[c]))  # type: ignore[arg-type]
            for c in clips
        }

        # Ball arms, per input.
        max_speed = float(cfg.ball_points[0]["max_speed_diamps"])
        for inp in cfg.detectors:
            boxes = ball_input(preds[inp])
            per_t = []
            for t in cfg.top_box_thresholds:
                per_t.append(score_rows(top_box_rows(boxes, t), gsr, speeds, cfg, max_speed))
            choice = logo_f1(per_t, games)
            result = held_out(per_t, choice, games)
            for scope, values in result.items():
                rows += _rows(f"{inp}/B0/{scope}", values)
            card["ball"].setdefault(inp, {})["B0"] = {
                g: cfg.top_box_thresholds[i] for g, i in choice.items()
            }
            for arm, compensation in cfg.ball_arms.items():
                m_rows = motions[best] if compensation != "none" else None
                per_point, secs = [], []
                for i, point in enumerate(cfg.ball_points):
                    log(f"{inp} {arm} point {i + 1}/{len(cfg.ball_points)}")
                    params = {**point, "compensation": compensation}
                    key_in = keys_in[inp] + (
                        f"/motion:{best}:{card['motion'][best]['key']}"
                        if m_rows is not None
                        else ""
                    )
                    b_rows, seconds = cached_ball(
                        params, boxes, gsr, m_rows, key_in, out_dir / "tracks", cfg.fps, pool
                    )
                    per_point.append(
                        score_rows(b_rows, gsr, speeds, cfg, float(point["max_speed_diamps"]))
                    )
                    secs.append(seconds)
                    rows += _rows(
                        f"{inp}/{arm}/grid{i}/{POOLED}",
                        ball_metrics(_pool(per_point[-1], clips)),
                    )
                choice = logo_chain(per_point, games, cfg.max_off)
                result = held_out(per_point, choice, games)
                result[POOLED]["s_per_frame"] = float(
                    np.mean([secs[choice[g]] for g in games]) / n_frames
                )
                for scope, values in result.items():
                    rows += _rows(f"{inp}/{arm}/{scope}", values)
                card["ball"][inp][arm] = {
                    "compensation": compensation,
                    "chosen": {g: cfg.ball_points[i] for g, i in choice.items()},
                }
    rows += _rows(
        "run",
        {
            "peak_rss_mib": peak_rss_mib(),
            "n_frames": float(n_frames),
            "n_clips": float(len(clips)),
            "n_games": float(len(games)),
            "n_gt_frames": float(gsr.balls.drop_duplicates(["clip", "frame"]).shape[0]),
        },
    )
    results = write_results(
        results_table(rows, cfg.name, revision), workspace / cfg.results_dir, cfg.name, revision
    )
    card.update(
        {
            "config": cfg.name,
            "commit": revision.commit,
            "dirty": revision.dirty,
            "machine": machine_id(),
            "frames_sha256": frames_sha,
            "registry": provenance,
            "results": str(results.relative_to(workspace)),
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench.json").write_text(json.dumps(card, indent=2, default=str) + "\n")
    return BenchResult(results, tuple(rows))


SUMMARY_METRICS = (
    "hit",
    "off",
    "none",
    "hit_observed",
    "hit_bridged",
    "bridged_share",
    "median_error_px",
    "lost_run_share",
    "positions_unlabelled",
    "fast_step_share",
    "f1",
    "s_per_frame",
)
MOTION_METRICS = (
    "carry_1_median_m",
    "carry_25_median_m",
    "carry_25_p90_m",
    "carry_125_median_m",
    "carry_125_p90_m",
    "residual_median_m",
    "residual_p90_m",
    "valid_share",
    "s_per_frame",
)


def summary_table(rows: Sequence[Mapping[str, Any]], scope: str = POOLED) -> pd.DataFrame:
    """Ball arms by input with the headline metrics, then the motion arms, for one scope."""
    df = pd.DataFrame(list(rows))
    parts = df["variant"].str.split("/")
    keep = parts.str.len().eq(3) & parts.str[2].eq(scope)
    df = df[keep].assign(arm=df["variant"].str.rsplit("/", n=1).str[0])
    table = df.pivot_table(index="arm", columns="metric", values="value", aggfunc="first")
    cols = [m for m in (*SUMMARY_METRICS, *MOTION_METRICS) if m in table.columns]
    return table[list(dict.fromkeys(cols))]
