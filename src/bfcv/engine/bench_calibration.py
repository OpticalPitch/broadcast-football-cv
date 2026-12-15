"""Calibration benchmark on SoccerNet GSR (``docs/plans/ACTIVE.md``, section 5.6, step 1.7).

The calibration stage's own functions (``bfcv.engine.calibrate``: key frames, guards,
propagation, jumps) run on every frame of every clip of one GSR split. Each clip is one
main-camera shot (GSR valid has no cut). Inputs, both cached by content key:

- TVCalib fits (``bfcv.calibration.calibrate`` on GSR's JPEG frames, the stage's TVCalib
  settings and segmenter): every ``fit_every``-th frame of every clip (frames 1, 1 +
  ``fit_every`` and so on), which holds the key frames of every interval of the grid; and
  every frame of the ``every_frame_clips`` (arm F). One TVCalib call per clip and set.
- Camera motion: the motion arm of the ball benchmark (``motion.config``, ``motion.arm``;
  C1, the engine's motion stage on GSR valid).

Error. Each GSR person (player, goalkeeper, referee) with a pitch position: the bottom
middle of its image box projected by the frame's homography, against its ``bbox_pitch``
bottom middle at the corner origin, metres. Frame error: the median over its people; a
frame is judged with at least ``min_people`` of them. A valid judged frame is good up to
``good_m``, wrong up to ``failed_m``, failed beyond. ``U_cal`` = (good -
``wrong_weight`` (wrong + failed)) over judged frames.

Arms, fixed before any result:

- ``P*`` (``arms``): the stage with propagation ``forward``, ``nearest`` or ``blend`` on
  the grid of ``key_every_s`` by ``max_loss`` by ``max_disagree_m`` by ``max_carry_s``.
- ``F``: TVCalib on every frame of the subset, no propagation: the stage at a key frame
  on every frame and ``max_carry_s`` 0, so a rejected frame stays invalid; its grid is
  ``max_loss`` by ``max_disagree_m``.
- ``D-oracle``, ``D-tvcalib``: drift. Seeds every ``drift.seed_every_s`` from a clip's
  first frame: GSR's oracle homography (fitted to the people's pitch positions) or the
  TVCalib fit there if accepted on its own (not failed, loss within the grid's
  ``max_loss``; section 5.6: "an accepted TVCalib fit"). Carried forward and backward by
  the motion without refresh to the ends of the motion segment; errors by time carried
  (``drift.buckets_s``).

Selection (``rule``), fixed before any result:

1. Within an arm and interval, per game: the grid point with the highest ``U_cal`` on the
   other games pooled; ties go to the earlier point.
2. Interval, per arm: the highest pooled held-out ``U_cal``, unless a longer interval
   (more than ``cost_ratio`` times longer) is less than ``interval_gain`` lower; then the
   best such longer interval.
3. Propagation: P0 stays unless P1 or P2 is at least ``propagation_gain`` higher pooled
   and higher in at least 2 of 3 games. Then, if the selected arm is not P2, P2 replaces
   it when at most ``blend_tolerance`` lower pooled and lower in ``jump_m`` p99.
4. F is a reference only.

Leakage: TVCalib's segmenter was trained on SoccerNet-Calibration (images from SoccerNet
games); the loss threshold 0.024 was set on H1's GSR frames of every split; C1 was chosen
on GSR valid. The test split is not read here. Results go to
``<results_dir>/<config>__<commit>.parquet``, the card to ``<out_dir>/bench.json``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv import registry
from bfcv.engine import bench_ball, bench_detection, bench_tracking, calibrate, schema
from bfcv.engine.run import EngineError, peak_rss_mib
from bfcv.eval.results import Revision, machine_id, results_table, write_results

KIND = "engine_bench_calibration"
POOLED = "pooled"
FITS_ARM = "tvcalib"
PITCH_HALF = (52.5, 34.0)  # GSR's centre origin to the corner origin
GSR_SIZE = (1920, 1080)  # every GSR frame (H1d)

BENCH_KEYS = frozenset(
    {
        "dataset",
        "registry_dir",
        "out_dir",
        "results_dir",
        "fps",
        "workers",
        "motion",
        "tvcalib",
        "min_people",
        "good_m",
        "failed_m",
        "wrong_weight",
        "arms",
        "grid",
        "drift",
        "jump_over_m",
        "coverage_line",
        "rule",
    }
)
TVCALIB_KEYS = frozenset({"run", "segmenter", "fit_every", "every_frame_clips", "parallel"})
GRID_KEYS = ("max_loss", "max_disagree_m", "max_carry_s")
RULE_KEYS = frozenset({"cost_ratio", "interval_gain", "propagation_gain", "blend_tolerance"})


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_calibration`` config (module docstring)."""

    name: str
    dataset: str
    registry_dir: str
    out_dir: str
    results_dir: str
    fps: float
    workers: int
    motion_config: str
    motion_arm: str
    tvcalib_run: Mapping[str, Any]
    segmenter: Mapping[str, str]
    fit_every: int
    every_frame_clips: tuple[str, ...]
    parallel: int
    min_people: int
    good_m: float
    failed_m: float
    wrong_weight: float
    arms: Mapping[str, str]
    intervals: tuple[float, ...]
    points: tuple[dict[str, Any], ...]
    seed_every_s: float
    buckets_s: tuple[float, ...]
    jump_over_m: float
    coverage_line: float
    rule: Mapping[str, float]

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(BENCH_KEYS - set(d)), sorted(set(d) - BENCH_KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        mo, tv, grid, drift, rule = d["motion"], d["tvcalib"], d["grid"], d["drift"], d["rule"]
        if not isinstance(mo, Mapping) or set(mo) != {"config", "arm"}:
            raise EngineError(f"{name}: motion needs exactly config and arm")
        if not isinstance(tv, Mapping) or set(tv) != TVCALIB_KEYS:
            raise EngineError(f"{name}: tvcalib needs exactly {sorted(TVCALIB_KEYS)}")
        if not isinstance(grid, Mapping) or set(grid) != {"key_every_s", *GRID_KEYS}:
            raise EngineError(f"{name}: grid needs exactly key_every_s and {list(GRID_KEYS)}")
        if not isinstance(drift, Mapping) or set(drift) != {"seed_every_s", "buckets_s"}:
            raise EngineError(f"{name}: drift needs exactly seed_every_s and buckets_s")
        if not isinstance(rule, Mapping) or set(rule) != RULE_KEYS:
            raise EngineError(f"{name}: rule needs exactly {sorted(RULE_KEYS)}")
        arms = {str(k): str(v) for k, v in dict(d["arms"]).items()}
        if not arms or set(arms.values()) - set(calibrate.PROPAGATIONS):
            raise EngineError(f"{name}: arms map names to one of {calibrate.PROPAGATIONS}")
        points = tuple(
            dict(zip(GRID_KEYS, values, strict=True))
            for values in itertools.product(*(list(grid[k]) for k in GRID_KEYS))
        )
        intervals = tuple(float(v) for v in grid["key_every_s"])
        cfg = cls(
            name=name,
            dataset=str(d["dataset"]),
            registry_dir=str(d["registry_dir"]),
            out_dir=str(d["out_dir"]),
            results_dir=str(d["results_dir"]),
            fps=float(d["fps"]),
            workers=int(d["workers"]),
            motion_config=str(mo["config"]),
            motion_arm=str(mo["arm"]),
            tvcalib_run=dict(tv["run"]),
            segmenter={str(k): str(v) for k, v in dict(tv["segmenter"]).items()},
            fit_every=int(tv["fit_every"]),
            every_frame_clips=tuple(str(c) for c in tv["every_frame_clips"]),
            parallel=int(tv["parallel"]),
            min_people=int(d["min_people"]),
            good_m=float(d["good_m"]),
            failed_m=float(d["failed_m"]),
            wrong_weight=float(d["wrong_weight"]),
            arms=arms,
            intervals=intervals,
            points=points,
            seed_every_s=float(drift["seed_every_s"]),
            buckets_s=tuple(float(b) for b in drift["buckets_s"]),
            jump_over_m=float(d["jump_over_m"]),
            coverage_line=float(d["coverage_line"]),
            rule={k: float(v) for k, v in rule.items()},
        )
        cfg.stage_params(next(iter(arms.values())), intervals[0], points[0])
        for k in intervals:
            if abs(k * cfg.fps / cfg.fit_every - round(k * cfg.fps / cfg.fit_every)) > 1e-9:
                raise EngineError(f"{name}: key_every_s {k} is not a multiple of fit_every")
        if cfg.fps <= 0 or cfg.workers < 1 or cfg.parallel < 1 or cfg.fit_every < 1:
            raise EngineError(f"{name}: fps over 0; workers, parallel, fit_every at least 1")
        if cfg.min_people < 4 or not 0 < cfg.good_m < cfg.failed_m:
            raise EngineError(f"{name}: min_people at least 4; 0 < good_m < failed_m")
        if list(cfg.buckets_s) != sorted(set(cfg.buckets_s)) or cfg.buckets_s[0] != 0:
            raise EngineError(f"{name}: drift.buckets_s increasing from 0")
        return cfg

    def stage_params(self, propagation: str, key_every_s: float, point: Mapping[str, Any]):
        """The calibration stage's rule at one arm, interval and grid point."""
        return calibrate.RuleParams.from_dict(
            {"key_every_s": key_every_s, "propagation": propagation, **point}
        )

    def tvcalib_key(self) -> dict[str, Any]:
        return {"run": dict(self.tvcalib_run), "segmenter": self.segmenter["sha256"].lower()}


# ---------------------------------------------------------------------------------------
# Ground truth


@dataclass(frozen=True)
class ClipTruth:
    """One clip's GSR people with a pitch position: frame index (0-based), foot point in
    pixels, pitch position at the corner origin; and the judged frames."""

    clip: str
    game: str
    n_frames: int
    idx: np.ndarray
    feet: np.ndarray
    pitch: np.ndarray
    judged: np.ndarray


def clip_truths(labels: bench_tracking.Labels, min_people: int) -> dict[str, ClipTruth]:
    """``ClipTruth`` of every clip of a split's labels."""
    out = {}
    people = labels.people.dropna(subset=["pitch_x", "pitch_y"])
    by_clip = {c: g for c, g in people.groupby("clip", sort=False)}
    for clip, f in labels.frames.groupby("clip", sort=True):
        n = int(f["frame"].max())
        g = by_clip.get(clip, people.iloc[:0])
        idx = g["frame"].to_numpy(np.int64) - 1
        feet = np.column_stack([(g["x1_px"] + g["x2_px"]) / 2, g["y2_px"]]).astype(np.float64)
        pitch = g[["pitch_x", "pitch_y"]].to_numpy(np.float64) + np.array(PITCH_HALF)
        counts = np.bincount(idx, minlength=n)
        out[str(clip)] = ClipTruth(
            str(clip), str(f["game"].iloc[0]), n, idx, feet, pitch, counts >= min_people
        )
    return out


def row_errors(h: np.ndarray, truth: ClipTruth) -> np.ndarray:
    """(R,) metres of every person row under the per-frame homographies ``h`` (T, 3, 3);
    NaN where the frame has none."""
    hh = h[truth.idx]
    p = np.einsum("rij,rj->ri", hh, np.column_stack([truth.feet, np.ones(len(truth.feet))]))
    xy = p[:, :2] / p[:, 2:3]
    return np.linalg.norm(xy - truth.pitch, axis=1)


def frame_errors(errors: np.ndarray, truth: ClipTruth) -> np.ndarray:
    """(T,) median row error per frame; NaN on frames that are not judged or without a
    homography."""
    out = np.full(truth.n_frames, np.nan)
    if len(errors):
        s = pd.Series(errors).groupby(truth.idx).median()
        out[s.index.to_numpy()] = s.to_numpy()
    out[~truth.judged] = np.nan
    return out


# ---------------------------------------------------------------------------------------
# TVCalib fits


def fits_path(out_dir: Path, kind: str, clip: str, key: str) -> Path:
    return out_dir / "fits" / kind / f"{clip}__{key[:16]}.parquet"


def fit_set_key(cfg: BenchConfig, kind: str, clip: str, frames: Sequence[int]) -> str:
    text = json.dumps(
        {"clip": clip, "kind": kind, "frames": list(frames), **cfg.tvcalib_key()}, sort_keys=True
    )
    return hashlib.sha256(text.encode()).hexdigest()


def fit_sets(cfg: BenchConfig, truths: Mapping[str, ClipTruth]) -> list[tuple[str, str, list[int]]]:
    """``(kind, clip, frames)`` of every TVCalib call: ``every`` on all clips, ``all`` on
    the subset; frames 1-based."""
    sets = []
    for clip, t in truths.items():
        sets.append(("every", clip, list(range(1, t.n_frames + 1, cfg.fit_every))))
    for clip in cfg.every_frame_clips:
        if clip not in truths:
            raise EngineError(f"{cfg.name}: every_frame_clips: no clip {clip}")
        sets.append(("all", clip, list(range(1, truths[clip].n_frames + 1))))
    return sets


def run_fits(
    cfg: BenchConfig,
    workspace: Path,
    split_dir: Path,
    truths: Mapping[str, ClipTruth],
    log: Callable[[str], None] = print,
) -> dict[tuple[str, str], pd.DataFrame]:
    """Every TVCalib fit set, from the cache or run (``parallel`` calls at a time).
    Returns ``(kind, clip)`` to ``calibrate.FIT_COLUMNS`` rows (``source_frame`` the GSR
    frame)."""
    from bfcv.calibration import ClipInfo, TVCalibRunConfig, tvcalib_root
    from bfcv.calibration import calibrate as tvcalibrate

    out_dir = workspace / cfg.out_dir
    sets = fit_sets(cfg, truths)
    run_cfg = TVCalibRunConfig.from_dict({"max_frame": 1, **cfg.tvcalib_run})
    todo = [s for s in sets if not fits_path(out_dir, s[0], s[1], fit_set_key(cfg, *s)).is_file()]
    if todo:
        import os

        segmenter = registry.pinned_weights(
            Path(os.path.expandvars(os.path.expanduser(cfg.segmenter["path"]))),
            cfg.segmenter["sha256"],
        )
        root = tvcalib_root()
        log(f"TVCalib: {len(todo)} of {len(sets)} fit sets to run")

        def one(s: tuple[str, str, list[int]]) -> None:
            kind, clip, frames = s
            info = ClipInfo(split_dir.name, clip, split_dir / clip, "", 0)
            work = out_dir / "work" / f"{kind}__{clip}"
            start = time.perf_counter()

            def runner(todo_frames: Sequence[int]) -> pd.DataFrame:
                return tvcalibrate(
                    info,
                    GSR_SIZE,
                    root,
                    work,
                    run_cfg,
                    frames=list(todo_frames),
                    checkpoint=segmenter,
                )

            path = fits_path(out_dir, kind, clip, fit_set_key(cfg, *s))
            tmp = path.with_suffix(".partial.parquet")
            tmp.unlink(missing_ok=True)
            calibrate.cached_fits(tmp, frames, runner)
            seconds = time.perf_counter() - start
            tmp.rename(path)
            path.with_suffix(".json").write_text(
                json.dumps({"frames": len(frames), "seconds": seconds}) + "\n"
            )
            import shutil

            shutil.rmtree(work, ignore_errors=True)
            log(f"TVCalib {kind} {clip}: {len(frames)} frames in {seconds:.0f} s")

        with ThreadPoolExecutor(cfg.parallel) as pool:
            list(pool.map(one, todo))
    return {
        (k, c): pd.read_parquet(fits_path(out_dir, k, c, fit_set_key(cfg, k, c, f)))
        for k, c, f in sets
    }


def tvcalib_seconds_per_frame(cfg: BenchConfig, workspace: Path, sets: Sequence[tuple]) -> float:
    """Mean TVCalib wall seconds per frame over the ``every`` fit sets run so far (each
    call alone; ``parallel`` calls ran side by side, so this is per call)."""
    out_dir = workspace / cfg.out_dir
    frames = seconds = 0.0
    for kind, clip, f in sets:
        if kind != "every":
            continue
        card = fits_path(out_dir, kind, clip, fit_set_key(cfg, kind, clip, f)).with_suffix(".json")
        if card.is_file():
            c = json.loads(card.read_text())
            frames += c["frames"]
            seconds += c["seconds"]
    return seconds / frames if frames else math.nan


# ---------------------------------------------------------------------------------------
# Scoring one clip


@dataclass(frozen=True)
class ClipInput:
    truth: ClipTruth
    sm: calibrate.ShotMotion
    fits: np.ndarray  # (T, 3, 3) every-th frame fit (NaN where not fitted or failed)
    losses: np.ndarray  # (T,)
    fitted: np.ndarray  # (T,) bool: a TVCalib fit was tried here
    pts: np.ndarray


def clip_input(
    truth: ClipTruth,
    motion_rows: pd.DataFrame,
    fits: pd.DataFrame,
    size: Sequence[int],
    fps: float,
) -> ClipInput:
    m = motion_rows.sort_values("frame")
    if len(m) != truth.n_frames:
        raise EngineError(f"{truth.clip}: {len(m)} motion rows for {truth.n_frames} frames")
    step = m[list(schema.M_COLUMNS)].to_numpy(np.float64).reshape(-1, 3, 3)
    sm = calibrate.shot_motion(
        (m["frame"].to_numpy(np.float64) - 1) / fps, step, m["valid"].to_numpy(bool)
    )
    n = truth.n_frames
    h = np.full((n, 3, 3), np.nan)
    loss = np.full(n, np.nan)
    fitted = np.zeros(n, bool)
    idx = fits["source_frame"].to_numpy(np.int64) - 1
    h[idx] = fits[list(schema.H_COLUMNS)].to_numpy(np.float64).reshape(-1, 3, 3)
    loss[idx] = fits["loss"].to_numpy(np.float64)
    fitted[idx] = True
    return ClipInput(truth, sm, h, loss, fitted, calibrate.grid_points(*size))


@dataclass
class Counts:
    """Frame counts of one clip under one configuration."""

    frames: int = 0
    valid: int = 0
    judged: int = 0
    valid_judged: int = 0
    good: int = 0
    wrong: int = 0
    failed: int = 0

    def __add__(self, o: Counts) -> Counts:
        return Counts(*(a + b for a, b in zip(self.astuple(), o.astuple(), strict=True)))

    def astuple(self) -> tuple[int, ...]:
        return (
            self.frames,
            self.valid,
            self.judged,
            self.valid_judged,
            self.good,
            self.wrong,
            self.failed,
        )

    def u_cal(self, weight: float) -> float:
        if not self.judged:
            return math.nan
        return (self.good - weight * (self.wrong + self.failed)) / self.judged


@dataclass(frozen=True)
class Detail:
    """Arrays of one clip under one configuration, for the detailed metrics."""

    rows: np.ndarray  # row errors on valid frames
    frame_err: np.ndarray  # (T,) NaN where not judged or invalid
    valid: np.ndarray
    carry_s: np.ndarray
    jump_m: np.ndarray
    key_status: list[str]  # of the key frames
    key_err: np.ndarray  # frame error of each key frame's own fit (NaN if failed or unjudged)
    reasons: list[str]


def run_config(ci: ClipInput, rule: calibrate.RuleParams, step: int) -> calibrate.ShotCalibration:
    keys = calibrate.key_frames(ci.truth.n_frames, step)
    if not ci.fitted[keys].all():
        raise EngineError(f"{ci.truth.clip}: key frames without a TVCalib fit")
    return calibrate.calibrate_shot(ci.sm, keys, ci.fits[keys], ci.losses[keys], rule, ci.pts)


def counts_of(frame_err: np.ndarray, valid: np.ndarray, judged: np.ndarray, cfg) -> Counts:
    vj = valid & judged
    e = frame_err[vj]
    return Counts(
        frames=len(valid),
        valid=int(valid.sum()),
        judged=int(judged.sum()),
        valid_judged=int(vj.sum()),
        good=int((e <= cfg.good_m).sum()),
        wrong=int(((e > cfg.good_m) & (e <= cfg.failed_m)).sum()),
        failed=int((e > cfg.failed_m).sum()),
    )


def score(ci: ClipInput, c: calibrate.ShotCalibration, cfg: BenchConfig) -> tuple[Counts, Detail]:
    errs = row_errors(c.h, ci.truth)
    fe = frame_errors(errs, ci.truth)
    counts = counts_of(fe, c.valid, ci.truth.judged, cfg)
    keys = [i for i, s in enumerate(c.key_status) if s is not None]
    own = row_errors(ci.fits, ci.truth)
    own_fe = frame_errors(own, ci.truth)
    detail = Detail(
        rows=errs[c.valid[ci.truth.idx]],
        frame_err=fe,
        valid=c.valid,
        carry_s=c.carry_s,
        jump_m=c.jump_m,
        key_status=[str(c.key_status[i]) for i in keys],
        key_err=own_fe[keys],
        reasons=list(c.reason),
    )
    return counts, detail


@dataclass(frozen=True)
class GridTask:
    ci: ClipInput
    cfg: BenchConfig


def _grid_task(task: GridTask) -> dict[tuple[str, float, int], Counts]:
    """Counts of every arm, interval and grid point on one clip."""
    out = {}
    cfg = task.cfg
    for arm, prop in cfg.arms.items():
        for k in cfg.intervals:
            step = round(k * cfg.fps)
            for i, point in enumerate(cfg.points):
                c = run_config(task.ci, cfg.stage_params(prop, k, point), step)
                fe = frame_errors(row_errors(c.h, task.ci.truth), task.ci.truth)
                out[(arm, k, i)] = counts_of(fe, c.valid, task.ci.truth.judged, cfg)
    return out


def f_points(cfg: BenchConfig) -> list[dict[str, Any]]:
    """Arm F's grid: ``max_loss`` by ``max_disagree_m``, carry 0."""
    seen, out = set(), []
    for p in cfg.points:
        q = {"max_loss": p["max_loss"], "max_disagree_m": p["max_disagree_m"], "max_carry_s": 0.0}
        key = (q["max_loss"], q["max_disagree_m"])
        if key not in seen:
            seen.add(key)
            out.append(q)
    return out


def f_rule(point: Mapping[str, Any], fps: float) -> calibrate.RuleParams:
    return calibrate.RuleParams.from_dict(
        {"key_every_s": 1.0 / fps, "propagation": "forward", **point}
    )


# ---------------------------------------------------------------------------------------
# Drift


def drift_errors(
    ci: ClipInput, seeds: Mapping[int, np.ndarray], buckets: Sequence[float]
) -> dict[int, list[np.ndarray]]:
    """Row errors by bucket of time carried, for homographies seeded at frames
    (index to (3, 3)) and carried without refresh through their motion segment, both
    ways. Bucket ``b`` holds carries in ``(buckets[b-1], buckets[b]]`` (bucket 0: the
    seed frame itself); beyond the last edge, the last bucket."""
    out: dict[int, list[np.ndarray]] = {b: [] for b in range(len(buckets))}
    sm = ci.sm
    n = len(sm)
    for s, h in seeds.items():
        same = np.flatnonzero(sm.segment == sm.segment[s])
        hs = np.full((n, 3, 3), np.nan)
        hs[same] = calibrate.carry(np.broadcast_to(h, (len(same), 3, 3)), sm.ref[s], sm.ref[same])
        errs = row_errors(hs, ci.truth)
        dt = np.abs(sm.t_s[ci.truth.idx] - sm.t_s[s])
        ok = ~np.isnan(errs)
        b = np.searchsorted(np.asarray(buckets), dt, side="left")
        b = np.clip(b, 0, len(buckets) - 1)
        for j in range(len(buckets)):
            sel = ok & (b == j)
            if sel.any():
                out[j].append(errs[sel])
    return out


def seed_max_loss(cfg: BenchConfig) -> float:
    """The loss a D-tvcalib seed must stay within: the grid's loss guard (the largest
    ``max_loss`` set), or no limit when the grid has none."""
    losses = [p["max_loss"] for p in cfg.points if p["max_loss"] is not None]
    return float(max(losses)) if losses else math.inf


def oracle_seed(ci: ClipInput, s: int) -> np.ndarray | None:
    """GSR's oracle homography at frame index ``s`` (corner origin), or None."""
    t = ci.truth
    sel = t.idx == s
    if sel.sum() < 4:
        return None
    people = pd.DataFrame(
        {
            "frame": np.full(int(sel.sum()), s),
            "x1_px": t.feet[sel, 0],
            "x2_px": t.feet[sel, 0],
            "y2_px": t.feet[sel, 1],
            "pitch_x": t.pitch[sel, 0],
            "pitch_y": t.pitch[sel, 1],
        }
    )
    return bench_tracking.oracle_homographies(people).get(s)


# ---------------------------------------------------------------------------------------
# Metrics and selection


def _q(x: np.ndarray, q: float) -> float:
    return float(np.quantile(x, q)) if len(x) else math.nan


def detail_metrics(
    counts: Counts, details: Sequence[Detail], cfg: BenchConfig, fps: float
) -> dict[str, float]:
    rows = np.concatenate([d.rows for d in details]) if details else np.zeros(0)
    jump = np.concatenate([d.jump_m[~np.isnan(d.jump_m)] for d in details]) if details else []
    jump = np.asarray(jump)
    status = [s for d in details for s in d.key_status]
    kerr = np.concatenate([d.key_err for d in details]) if details else np.zeros(0)
    status_arr = np.asarray(status)
    rejected = np.isin(status_arr, ["loss_guard", "consistency_guard"])
    bad = kerr > cfg.good_m
    m = {
        "u_cal": counts.u_cal(cfg.wrong_weight),
        "coverage": counts.valid / counts.frames if counts.frames else math.nan,
        "coverage_judged": counts.valid_judged / counts.judged if counts.judged else math.nan,
        "good": counts.good / counts.judged if counts.judged else math.nan,
        "wrong": counts.wrong / counts.judged if counts.judged else math.nan,
        "failed": counts.failed / counts.judged if counts.judged else math.nan,
        "failed_of_valid": counts.failed / counts.valid_judged if counts.valid_judged else math.nan,
        "over2_of_valid": (counts.wrong + counts.failed) / counts.valid_judged
        if counts.valid_judged
        else math.nan,
        "error_median_m": _q(rows, 0.5),
        "error_p90_m": _q(rows, 0.9),
        "error_p99_m": _q(rows, 0.99),
        "rows_over2": float((rows > 2).mean()) if len(rows) else math.nan,
        "rows_over5": float((rows > 5).mean()) if len(rows) else math.nan,
        "jump_median_m": _q(jump, 0.5),
        "jump_p95_m": _q(jump, 0.95),
        "jump_p99_m": _q(jump, 0.99),
        "jump_over_share": float((jump > cfg.jump_over_m).mean()) if len(jump) else math.nan,
        "key_frames": float(len(status)),
    }
    for s in schema.KEY_STATUSES:
        m[f"key_{s}"] = float((status_arr == s).mean()) if len(status) else math.nan
    judged_keys = ~np.isnan(kerr)
    n_bad = int((bad & judged_keys).sum())
    n_rej = int((rejected & judged_keys).sum())
    m["bad_keys_rejected"] = (
        float((rejected & bad & judged_keys).sum() / n_bad) if n_bad else math.nan
    )
    m["rejected_keys_good"] = (
        float((rejected & ~bad & judged_keys).sum() / n_rej) if n_rej else math.nan
    )
    m["bad_keys"] = float(n_bad / judged_keys.sum()) if judged_keys.sum() else math.nan
    reasons = [r for d in details for r in d.reasons]
    for r in schema.CALIBRATION_REASONS[1:]:
        m[f"reason_{r}"] = float(np.mean([x == r for x in reasons])) if reasons else math.nan
    return m


def carry_metrics(details: Sequence[Detail], buckets: Sequence[float], truths) -> dict[str, float]:
    """Row errors of valid frames by the time their homography was carried."""
    out: dict[str, float] = {}
    errs, carries = [], []
    for d, t in zip(details, truths, strict=True):
        e = row_errors_from(d, t)
        errs.append(e[0])
        carries.append(e[1])
    e = np.concatenate(errs) if errs else np.zeros(0)
    c = np.concatenate(carries) if carries else np.zeros(0)
    b = np.clip(np.searchsorted(np.asarray(buckets), c, side="left"), 0, len(buckets) - 1)
    for j, edge in enumerate(buckets):
        sel = b == j
        out[f"carry_{edge:g}_median_m"] = _q(e[sel], 0.5)
        out[f"carry_{edge:g}_p90_m"] = _q(e[sel], 0.9)
        out[f"carry_{edge:g}_share"] = float(sel.mean()) if len(sel) else math.nan
    return out


def row_errors_from(d: Detail, t: ClipTruth) -> tuple[np.ndarray, np.ndarray]:
    valid_rows = d.valid[t.idx]
    return d.rows, d.carry_s[t.idx[valid_rows]]


def drift_metrics(per_bucket: Mapping[int, list[np.ndarray]], buckets) -> dict[str, float]:
    out = {}
    for j, edge in enumerate(buckets):
        e = np.concatenate(per_bucket[j]) if per_bucket[j] else np.zeros(0)
        out[f"drift_{edge:g}_median_m"] = _q(e, 0.5)
        out[f"drift_{edge:g}_p90_m"] = _q(e, 0.9)
        out[f"drift_{edge:g}_p99_m"] = _q(e, 0.99)
        out[f"drift_{edge:g}_over2"] = float((e > 2).mean()) if len(e) else math.nan
        out[f"drift_{edge:g}_rows"] = float(len(e))
    return out


def logo_choice(
    per_point: Sequence[Mapping[str, Counts]], games: Mapping[str, Sequence[str]], weight: float
) -> dict[str, int]:
    """Per game, the point with the highest U_cal on the other games pooled; ties go to
    the earlier point."""
    out = {}
    for g in games:
        others = [c for h, cs in games.items() if h != g for c in cs]
        best, best_u = 0, -math.inf
        for i, pc in enumerate(per_point):
            u = sum((pc[c] for c in others), Counts()).u_cal(weight)
            if u > best_u + 1e-12:
                best, best_u = i, u
        out[g] = best
    return out


def choose_interval(
    pooled_u: Mapping[float, float], cost_ratio: float, gain: float
) -> tuple[float, str]:
    """Section 5's runtime rule over intervals (module docstring, rule 2)."""
    best = max(pooled_u, key=lambda k: (pooled_u[k], k))
    cheaper = [k for k in pooled_u if k > cost_ratio * best and pooled_u[best] - pooled_u[k] < gain]
    if cheaper:
        pick = max(cheaper, key=lambda k: (pooled_u[k], k))
        return pick, f"best {best:g} s; {pick:g} s is over {cost_ratio:g}x cheaper within gain"
    return best, f"best {best:g} s"


def choose_propagation(
    arms: Mapping[str, str],
    u: Mapping[str, Mapping[str, float]],
    jump_p99: Mapping[str, float],
    rule: Mapping[str, float],
) -> tuple[str, str]:
    """Rule 3: ``u[arm]`` holds the pooled and per-game held-out U_cal."""
    by_prop = {p: a for a, p in arms.items()}
    base = by_prop["forward"]
    games = [g for g in u[base] if g != POOLED]
    chosen, why = base, "P0 stays"
    best_gain = 0.0
    for prop in ("nearest", "blend"):
        a = by_prop.get(prop)
        if a is None:
            continue
        gain = u[a][POOLED] - u[base][POOLED]
        wins = sum(u[a][g] > u[base][g] for g in games)
        if gain >= rule["propagation_gain"] and wins >= 2 and gain > best_gain:
            chosen, why, best_gain = a, f"{a} +{gain:.4f} pooled, higher in {wins} games", gain
    blend = by_prop.get("blend")
    if blend and chosen != blend:
        drop = u[chosen][POOLED] - u[blend][POOLED]
        if drop <= rule["blend_tolerance"] and jump_p99[blend] < jump_p99[chosen]:
            why += f"; {blend} within {drop:.4f} with lower jump p99"
            chosen = blend
    return chosen, why


# ---------------------------------------------------------------------------------------
# The run


@dataclass(frozen=True)
class BenchResult:
    results: Path | None
    rows: tuple[dict[str, Any], ...]
    recommended: Mapping[str, Any]


def gate(cfg: BenchConfig, workspace: Path, gsr_dir: Path) -> dict[str, Any]:
    """The registry gate: the GSR split and the segmenter. Returns the provenance."""
    reg = registry.load_registry(workspace / cfg.registry_dir)
    row = registry.footage_for(gsr_dir / cfg.dataset, gsr_dir, reg, bench_detection.GSR_ROOT)
    registry.require_analysis(row)
    weights = [registry.weights_for(cfg.segmenter["sha256"].lower(), reg)]
    return registry.provenance([row], weights)


def _rows(variant: str, values: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {"check": "calibration", "variant": variant, "metric": k, "value": float(v)}
        for k, v in values.items()
    ]


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    gsr_dir: Path,
    revision: Revision,
    only: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> BenchResult:
    """Gate, TVCalib fits (cached), then every arm scored. With ``only`` ==
    ``["tvcalib"]`` the run stops after the fits.

    Raises:
        EngineError: on a bad dataset or a missing input.
        registry.RegistryError: if the gate refuses.
    """
    provenance = gate(cfg, workspace, gsr_dir)
    split = gsr_dir / cfg.dataset
    labels = bench_tracking.load_labels(split)
    truths = clip_truths(labels, cfg.min_people)
    fits = run_fits(cfg, workspace, split, truths, log)
    if only:
        if set(only) != {FITS_ARM}:
            raise EngineError(f"--arm takes only {FITS_ARM!r} here")
        return BenchResult(None, (), {})
    m_rows, m_card = bench_ball.motion_for(cfg.motion_config, cfg.motion_arm, workspace, gsr_dir)
    by_clip = {c: g for c, g in m_rows.groupby("clip", sort=False)}
    clips = sorted(truths)
    games: dict[str, list[str]] = {}
    for c in clips:
        games.setdefault(truths[c].game, []).append(c)
    inputs = {
        c: clip_input(truths[c], by_clip[c], fits[("every", c)], m_card["size"][c], cfg.fps)
        for c in clips
    }
    sub = [c for c in clips if c in cfg.every_frame_clips]
    f_inputs = {
        c: clip_input(truths[c], by_clip[c], fits[("all", c)], m_card["size"][c], cfg.fps)
        for c in sub
    }
    rows: list[dict[str, Any]] = []
    card: dict[str, Any] = {"chosen": {}}
    weight = cfg.wrong_weight
    scopes = [*games.items(), (POOLED, clips)]

    # Grid counts, one process per clip.
    start = time.perf_counter()
    tasks = [GridTask(inputs[c], cfg) for c in clips]
    with ProcessPoolExecutor(cfg.workers) if cfg.workers > 1 else bench_tracking._NoPool() as pool:
        grid = dict(zip(clips, pool.map(_grid_task, tasks), strict=True))
    log(
        f"grid: {len(cfg.arms) * len(cfg.intervals) * len(cfg.points)} points per clip in "
        f"{time.perf_counter() - start:.0f} s"
    )
    for arm in cfg.arms:
        for k in cfg.intervals:
            for i in range(len(cfg.points)):
                total = sum((grid[c][(arm, k, i)] for c in clips), Counts())
                rows += _rows(
                    f"{arm}/{k:g}/grid{i}/{POOLED}",
                    {"u_cal": total.u_cal(weight), "coverage": total.valid / total.frames},
                )

    # Held-out selection and detailed metrics per arm and interval.
    held: dict[str, dict[float, dict[str, float]]] = {}
    details_of: dict[tuple[str, float], dict[str, tuple[Counts, Detail]]] = {}
    sec_per_fit = tvcalib_seconds_per_frame(cfg, workspace, fit_sets(cfg, truths))
    for arm, prop in cfg.arms.items():
        held[arm] = {}
        for k in cfg.intervals:
            per_point = [{c: grid[c][(arm, k, i)] for c in clips} for i in range(len(cfg.points))]
            choice = logo_choice(per_point, games, weight)
            step = round(k * cfg.fps)
            res = {}
            for g, cs in games.items():
                rule = cfg.stage_params(prop, k, cfg.points[choice[g]])
                for c in cs:
                    res[c] = score(inputs[c], run_config(inputs[c], rule, step), cfg)
            details_of[(arm, k)] = res
            held[arm][k] = {}
            for scope, cs in scopes:
                counts = sum((res[c][0] for c in cs), Counts())
                values = detail_metrics(counts, [res[c][1] for c in cs], cfg, cfg.fps)
                if scope == POOLED:
                    values["tvcalib_min_per_10min"] = sec_per_fit * 600 / k / 60
                    values.update(
                        carry_metrics(
                            [res[c][1] for c in cs], cfg.buckets_s, [truths[c] for c in cs]
                        )
                    )
                held[arm][k][scope] = values["u_cal"]
                rows += _rows(f"{arm}/{k:g}/{scope}", values)
            card["chosen"].setdefault(arm, {})[f"{k:g}"] = {
                g: cfg.points[i] for g, i in choice.items()
            }

    # Rule 2 then rule 3.
    interval_of: dict[str, float] = {}
    why: dict[str, str] = {}
    for arm in cfg.arms:
        pooled = {k: held[arm][k][POOLED] for k in cfg.intervals}
        interval_of[arm], why[arm] = choose_interval(
            pooled, cfg.rule["cost_ratio"], cfg.rule["interval_gain"]
        )
    jump99 = {}
    for arm in cfg.arms:
        res = details_of[(arm, interval_of[arm])]
        jumps = np.concatenate([r[1].jump_m[~np.isnan(r[1].jump_m)] for r in res.values()])
        jump99[arm] = _q(jumps, 0.99)
    u_sel = {a: held[a][interval_of[a]] for a in cfg.arms}
    chosen, why_prop = choose_propagation(cfg.arms, u_sel, jump99, cfg.rule)
    k_sel = interval_of[chosen]
    recommended = {
        "arm": chosen,
        "propagation": cfg.arms[chosen],
        "key_every_s": k_sel,
        "intervals": interval_of,
        "why_interval": why,
        "why_propagation": why_prop,
        "jump_p99": jump99,
    }
    # In-sample point for the engine configs: rule 1 on all of valid.
    per_point = [{c: grid[c][(chosen, k_sel, i)] for c in clips} for i in range(len(cfg.points))]
    all_u = [sum(p.values(), Counts()).u_cal(weight) for p in per_point]
    best = int(np.argmax(np.asarray(all_u) - 1e-12 * np.arange(len(all_u))))
    recommended["point_all_valid"] = cfg.points[best]
    recommended["u_cal_all_valid"] = all_u[best]
    card["recommended"] = recommended

    # Per clip, the selected configuration (held out).
    res = details_of[(chosen, k_sel)]
    for c in clips:
        counts, d = res[c]
        rows += _rows(
            f"clip/{c}",
            {
                "frame_error_median_m": float(np.nanmedian(d.frame_err))
                if np.isfinite(d.frame_err).any()
                else math.nan,
                "coverage": counts.valid / counts.frames,
                "u_cal": counts.u_cal(weight),
            },
        )

    # Drift.
    seed_step = round(cfg.seed_every_s * cfg.fps)
    seed_loss = seed_max_loss(cfg)
    for name in ("D-oracle", "D-tvcalib"):
        per_scope: dict[str, dict[int, list[np.ndarray]]] = {}
        for c in clips:
            ci = inputs[c]
            seeds = {}
            for s in range(0, ci.truth.n_frames, seed_step):
                if name == "D-oracle":
                    h = oracle_seed(ci, s)
                else:
                    h = ci.fits[s] if ci.losses[s] <= seed_loss else None
                if h is not None and np.isfinite(h).all():
                    seeds[s] = h
            errs = drift_errors(ci, seeds, cfg.buckets_s)
            for scope in (ci.truth.game, POOLED):
                acc = per_scope.setdefault(scope, {j: [] for j in range(len(cfg.buckets_s))})
                for j, e in errs.items():
                    acc[j] += e
        for scope, acc in per_scope.items():
            rows += _rows(f"{name}/{scope}", drift_metrics(acc, cfg.buckets_s))

    # F (every frame, subset) next to the selected configuration on the same clips.
    if sub:
        sub_games: dict[str, list[str]] = {}
        for c in sub:
            sub_games.setdefault(truths[c].game, []).append(c)
        fp = f_points(cfg)
        per_point = []
        for p in fp:
            r = f_rule(p, cfg.fps)
            per_point.append(
                {c: score(f_inputs[c], run_config(f_inputs[c], r, 1), cfg)[0] for c in sub}
            )
        choice = logo_choice(per_point, sub_games, weight)
        f_res = {}
        for g, cs in sub_games.items():
            r = f_rule(fp[choice[g]], cfg.fps)
            for c in cs:
                f_res[c] = score(f_inputs[c], run_config(f_inputs[c], r, 1), cfg)
        card["chosen"]["F"] = {g: fp[i] for g, i in choice.items()}
        for name, src in (("F", f_res), ("selected-on-F-clips", res)):
            counts = sum((src[c][0] for c in sub), Counts())
            rows += _rows(
                f"{name}/{POOLED}", detail_metrics(counts, [src[c][1] for c in sub], cfg, cfg.fps)
            )

    rows += _rows(
        "run",
        {
            "peak_rss_mib": peak_rss_mib(),
            "n_frames": float(sum(t.n_frames for t in truths.values())),
            "n_judged": float(sum(int(t.judged.sum()) for t in truths.values())),
            "n_clips": float(len(clips)),
            "n_games": float(len(games)),
            "tvcalib_s_per_frame": sec_per_fit,
        },
    )
    results = write_results(
        results_table(rows, cfg.name, revision), workspace / cfg.results_dir, cfg.name, revision
    )
    out_dir = workspace / cfg.out_dir
    card.update(
        {
            "config": cfg.name,
            "commit": revision.commit,
            "dirty": revision.dirty,
            "machine": machine_id(),
            "registry": provenance,
            "motion": {"config": cfg.motion_config, "arm": cfg.motion_arm, "key": m_card["key"]},
            "results": str(results.relative_to(workspace)),
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench.json").write_text(json.dumps(card, indent=2, default=str) + "\n")
    return BenchResult(results, tuple(rows), recommended)


SUMMARY_METRICS = (
    "u_cal",
    "coverage",
    "good",
    "wrong",
    "failed",
    "failed_of_valid",
    "error_median_m",
    "error_p90_m",
    "error_p99_m",
    "jump_p99_m",
    "key_accepted",
    "bad_keys_rejected",
    "rejected_keys_good",
    "tvcalib_min_per_10min",
)


def summary_table(rows: Sequence[Mapping[str, Any]], scope: str = POOLED) -> pd.DataFrame:
    """Held-out arms by interval with the headline metrics, for one scope."""
    df = pd.DataFrame(list(rows))
    parts = df["variant"].str.split("/")
    keep = parts.str.len().eq(3) & parts.str[2].eq(scope) & parts.str[0].str.startswith("P")
    df = df[keep].assign(arm=df["variant"].str.rsplit("/", n=1).str[0])
    table = df.pivot_table(index="arm", columns="metric", values="value", aggfunc="first")
    return table[[m for m in SUMMARY_METRICS if m in table.columns]]
