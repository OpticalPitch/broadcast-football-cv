"""End-to-end pipeline benchmark on SoccerNet GSR (``docs/plans/ACTIVE.md``, section 5.8,
step 1.8, Part A).

One pseudo-run per GSR game (its clips in match time order, each clip one shot, as
sections 5.5 and 5.7) runs every stage's own code from cached detections to the
assembled ``tracks`` and ``ball``, at the engine configuration (``engine_config``'s
``teams``, ``calibrate``, ``ball`` and ``assemble`` blocks), once per arm:

- Detector: the cached boxes of each name in ``detectors`` (``bench_tracking``'s cache;
  no detector call). The motion stage's mask, the ball stage and the tracker read them.
- Tracker: each point of each arm in ``trackers`` (the first arm, with one point, is the
  incumbent K0; ``bench_tracking.cached_tracklets``). Teams crop features of tracklets
  not seen before are computed once on CPU (``bench_teams.cached_features``).
- Motion check: the calibration stage with ``motion_check`` off (M0) and on (M1) on the
  cached TVCalib fits (``bench_calibration``) and the detector's own C1 motion.

Measures, per game and pooled:

- ``U_pt``: over GSR player rows (role player, a known side) on frames with a valid own
  calibration, a row is good when its matched own row (per frame, one to one at IoU
  ``match_iou``, most overlap) is within ``good_m`` of GSR's position with the right team
  (A and B oriented per game by majority); wrong when that row is farther, or has the
  other team or referee; zero otherwise. (good - ``wrong_weight`` wrong) / rows.
- Ball U: on frames with a labelled GSR ball, hit (within one GSR diameter of any ball)
  minus ``wrong_weight`` times off (a position that is no hit), over those frames.
- For reference: section 5.5's team U, accuracy and coverage, the impurity ceiling,
  section 5.7's U_pos and errors, section 5.2's IDF1, in-view switches and cross-team
  transfers; section 8's team purity median and share of shots under 0.8 (shots with at
  least the teams bench's ``min_shot_rows``); per stage seconds.
- Calibration (motion check, per detector): section 5.6's U_cal, coverage, error median
  and p90, section 8's share over 5 m among valid frames, and the share of frames
  ``motion_suspect``.

Selection (section 5.8, fixed before any result): grid points LOGO on U_pt; a tracker
replaces K0 with at least ``tracker_u_gain`` of U_pt pooled and in every game and
cross-team transfers at most ``transfer_factor`` times K0's; the faster detector replaces
the incumbent unless the incumbent leads by ``detector_gain`` on U_pt or ball U pooled;
M1 passes GSR's bar when pooled U_cal falls by at most ``cal_u_cost`` and coverage by at
most ``cal_coverage_cost``. The real-footage part of rule 4 is judged by eye outside the
benchmark and recorded in ``arms_motion_check``: the arms run with M1 only when it is
true and GSR's bar is passed, else with M0.

Leakage: every input was chosen on GSR valid; GSR's positions come from GSR's own
calibration. The test split is not read here.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.engine import (
    assemble,
    bench_assembly,
    bench_ball,
    bench_calibration,
    bench_detection,
    bench_teams,
    bench_tracking,
    calibrate,
    teams,
    track,
)
from bfcv.engine.run import EngineError, peak_rss_mib
from bfcv.eval.results import Revision, machine_id, results_table, write_results

KIND = "engine_bench_pipeline"
POOLED = "pooled"
PITCH_HALF = bench_calibration.PITCH_HALF
BENCH_KEYS = frozenset(
    {
        "dataset",
        "registry_dir",
        "out_dir",
        "results_dir",
        "fps",
        "workers",
        "upstream",
        "engine_config",
        "detectors",
        "detector_s_per_frame",
        "trackers",
        "motion_check",
        "arms_motion_check",
        "match_iou",
        "good_m",
        "wrong_weight",
        "selection",
    }
)
UPSTREAM = frozenset({"teams", "calibration", "ball", "assembly"})
SELECTION_KEYS = frozenset(
    {"tracker_u_gain", "transfer_factor", "detector_gain", "cal_u_cost", "cal_coverage_cost"}
)


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_pipeline`` config (module docstring)."""

    name: str
    dataset: str
    registry_dir: str
    out_dir: str
    results_dir: str
    fps: float
    workers: int
    upstream: Mapping[str, str]
    engine_config: str
    detectors: tuple[str, ...]
    detector_s_per_frame: Mapping[str, float]
    trackers: Mapping[str, tuple[dict[str, Any], ...]]
    motion_check: tuple[bool, ...]
    arms_motion_check: bool
    match_iou: float
    good_m: float
    wrong_weight: float
    selection: Mapping[str, float]

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(BENCH_KEYS - set(d)), sorted(set(d) - BENCH_KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        up = {str(k): str(v) for k, v in dict(d["upstream"]).items()}
        if set(up) != UPSTREAM:
            raise EngineError(f"{name}: upstream needs exactly {sorted(UPSTREAM)}")
        trackers: dict[str, tuple[dict[str, Any], ...]] = {}
        for arm, spec in dict(d["trackers"]).items():
            if not isinstance(spec, Mapping) or set(spec) != {"base", "grid"}:
                raise EngineError(f"{name}: tracker {arm} needs exactly base and grid")
            grid = dict(spec["grid"] or {})
            keys = list(grid)
            points = tuple(
                {**dict(spec["base"]), **dict(zip(keys, combo, strict=True))}
                for combo in itertools.product(*(grid[k] for k in keys))
            )
            for p in points:
                track.TrackerParams.from_dict(p)
            trackers[str(arm)] = points
        if not trackers or len(next(iter(trackers.values()))) != 1:
            raise EngineError(f"{name}: the first tracker arm is the incumbent, one point")
        sel = {str(k): float(v) for k, v in dict(d["selection"]).items()}
        if set(sel) != SELECTION_KEYS:
            raise EngineError(f"{name}: selection needs exactly {sorted(SELECTION_KEYS)}")
        dets = tuple(str(x) for x in d["detectors"])
        speed = {str(k): float(v) for k, v in dict(d["detector_s_per_frame"]).items()}
        if not dets or set(speed) != set(dets):
            raise EngineError(f"{name}: detector_s_per_frame needs every detector")
        mc = tuple(d["motion_check"])
        if mc != (False, True):
            raise EngineError(f"{name}: motion_check must be [false, true] (M0, then M1)")
        cfg = cls(
            name=name,
            dataset=str(d["dataset"]),
            registry_dir=str(d["registry_dir"]),
            out_dir=str(d["out_dir"]),
            results_dir=str(d["results_dir"]),
            fps=float(d["fps"]),
            workers=int(d["workers"]),
            upstream=up,
            engine_config=str(d["engine_config"]),
            detectors=dets,
            detector_s_per_frame=speed,
            trackers=trackers,
            motion_check=mc,
            arms_motion_check=d["arms_motion_check"],
            match_iou=float(d["match_iou"]),
            good_m=float(d["good_m"]),
            wrong_weight=float(d["wrong_weight"]),
            selection=sel,
        )
        if not isinstance(cfg.arms_motion_check, bool):
            raise EngineError(f"{name}: arms_motion_check must be true or false")
        if cfg.fps <= 0 or cfg.workers < 1 or cfg.good_m <= 0 or not 0 < cfg.match_iou <= 1:
            raise EngineError(f"{name}: fps, good_m over 0; workers at least 1; 0 < IoU <= 1")
        return cfg

    @property
    def incumbent(self) -> str:
        return next(iter(self.trackers))


# ---------------------------------------------------------------------------------------
# Scores


@dataclass
class Score:
    """What one arm gives on one game, in a form that pools."""

    pt: Counter = field(default_factory=Counter)
    assembly: bench_assembly.Score = field(default_factory=bench_assembly.Score)
    impurity: Counter = field(default_factory=Counter)
    ball: Counter = field(default_factory=Counter)
    seconds: Counter = field(default_factory=Counter)
    purity: list[float] = field(default_factory=list)  # per shot (section 5.5), large ones


def pool_scores(scores: Sequence[Score]) -> Score:
    out = Score()
    out.assembly = bench_assembly.pool_scores([s.assembly for s in scores])
    for s in scores:
        out.pt.update(s.pt)
        out.impurity.update(s.impurity)
        out.ball.update(s.ball)
        out.seconds.update(s.seconds)
        out.purity += s.purity
    return out


TEAM_CODE = {"A": 0, "B": 1, "referee": -2}
ASSEMBLY_METRICS = (
    "U",
    "accuracy",
    "coverage",
    "U_pos",
    "pos_coverage",
    "pos_error_median_m",
    "pos_error_p90_m",
    "speed_over_share",
    "IDF1",
    "HOTA",
    "transfers_cross_team_per_min",
    "switches_in_view_per_min",
    "ids_per_person",
)


def score_pt(gt: pd.DataFrame, own: pd.DataFrame, match_iou: float, good_m: float) -> Counter:
    """``U_pt``'s counts (module docstring).

    Args:
        gt: GSR player rows on frames with a valid own calibration: ``gframe``, box,
            ``gx``, ``gy`` (corner origin), ``gt_code`` (0 or 1).
        own: assembled people rows with metres: ``gframe``, box, ``pitch_x_m``,
            ``pitch_y_m``, ``team``.
    """
    gt, own = gt.reset_index(drop=True), own.reset_index(drop=True)
    gi, oi = bench_assembly.match_frames(gt, own, match_iou)
    err = np.hypot(
        own["pitch_x_m"].to_numpy()[oi] - gt["gx"].to_numpy()[gi],
        own["pitch_y_m"].to_numpy()[oi] - gt["gy"].to_numpy()[gi],
    )
    team = own["team"].to_numpy()[oi]
    code = np.array([TEAM_CODE.get(t, -1) for t in team], dtype=np.int64)
    truth = gt["gt_code"].to_numpy(np.int64)[gi]
    ab = code >= 0
    s = 0 if int((ab & (code == truth)).sum()) >= int((ab & ((code ^ 1) == truth)).sum()) else 1
    right = ab & ((code ^ s) == truth)
    near = err <= good_m
    good = near & right
    wrong = ~near | (ab & ~right) | (code == -2)
    return Counter(
        n=len(gt),
        matched=len(gi),
        good=int(good.sum()),
        wrong=int(wrong.sum()),
        far=int((~near).sum()),
        team_wrong=int((near & ((ab & ~right) | (code == -2))).sum()),
        near_unknown=int((near & (code == -1)).sum()),
    )


def score_ball(rows: pd.DataFrame, balls: pd.DataFrame) -> Counter:
    """Hit and off on frames with a labelled ball. ``rows``: ``gframe``, ``x_px``,
    ``y_px``, ``ball_state``; ``balls``: ``gframe``, ``cx``, ``cy``, ``d`` (every
    labelled ball)."""
    pos = rows[rows["ball_state"] != "missing"].set_index("gframe")[["x_px", "y_px"]]
    b = balls.join(pos, on="gframe")
    have = b["x_px"].notna()
    hit = have & (np.hypot(b["x_px"] - b["cx"], b["y_px"] - b["cy"]) <= b["d"])
    per = pd.DataFrame({"gframe": b["gframe"], "have": have, "hit": hit})
    f = per.groupby("gframe").agg(have=("have", "any"), hit=("hit", "any"))
    return Counter(
        n_gt=len(f),
        hit=int(f["hit"].sum()),
        off=int((f["have"] & ~f["hit"]).sum()),
        none=int((~f["have"]).sum()),
    )


def _ratio(a: float, b: float) -> float:
    return a / b if b else math.nan


def metrics(s: Score, cfg: BenchConfig, acfg: bench_assembly.BenchConfig) -> dict[str, float]:
    w = cfg.wrong_weight
    p, b = s.pt, s.ball
    out = {
        "U_pt": _ratio(p["good"] - w * p["wrong"], p["n"]),
        "pt_good": _ratio(p["good"], p["n"]),
        "pt_wrong": _ratio(p["wrong"], p["n"]),
        "pt_matched": _ratio(p["matched"], p["n"]),
        "pt_far": _ratio(p["far"], p["n"]),
        "pt_team_wrong": _ratio(p["team_wrong"], p["n"]),
        "pt_near_unknown": _ratio(p["near_unknown"], p["n"]),
        "pt_rows": float(p["n"]),
        "impurity_ceiling": _ratio(s.impurity["impure_rows"], s.impurity["impure_of"]),
    }
    if s.purity:
        pur = np.asarray(s.purity)
        out["purity_median"] = float(np.median(pur))
        out["shots_under_0p8"] = float((pur < 0.8).mean())
    if b["n_gt"]:
        out.update(
            {
                "ball_U": _ratio(b["hit"] - w * b["off"], b["n_gt"]),
                "ball_hit": _ratio(b["hit"], b["n_gt"]),
                "ball_off": _ratio(b["off"], b["n_gt"]),
            }
        )
    a = bench_assembly.metrics(s.assembly, acfg, cfg.fps)
    for k in ASSEMBLY_METRICS:
        if k in a:
            out[k] = a[k]
    frames = s.seconds.get("frames", 0.0)
    for k, v in s.seconds.items():
        if k != "frames":
            out[f"s_per_frame_{k}"] = _ratio(v, frames)
    return out


# ---------------------------------------------------------------------------------------
# Inputs


@dataclass
class Shared:
    """Inputs every arm shares."""

    split: Path
    labels: bench_tracking.Labels
    info: pd.DataFrame
    ident: bench_teams.Identity
    frames_sha: str
    tcfg: bench_teams.BenchConfig
    ccfg: bench_calibration.BenchConfig
    acfg: bench_assembly.BenchConfig
    stages: Mapping[str, Any]
    truths: Mapping[str, bench_calibration.ClipTruth]
    fits: Mapping[Any, Any]
    gsr: bench_ball.Gsr
    clip_idx: Mapping[str, int]
    shot_of: Mapping[str, int]
    games: Mapping[str, list[str]]
    people: pd.DataFrame  # GSR players with a side code and a position: gframe, gx, gy


@dataclass
class DetectorInput:
    """One detector's inputs: per motion check, per clip calibration; ball rows."""

    name: str
    key_in: str
    calibration: dict[bool, dict[str, pd.DataFrame]]
    cal_scores: dict[bool, dict[str, Any]]
    ball: pd.DataFrame  # gframe, x_px, ..., ball_state, det_id, score_raw, clip, frame
    seconds: dict[str, float]


def _load_yaml(config: str, workspace: Path, kind: str) -> tuple[str, Mapping[str, Any]]:
    return bench_assembly._load_yaml(config, workspace, kind)


def load_shared(
    cfg: BenchConfig, workspace: Path, gsr_dir: Path, log: Callable[[str], None]
) -> Shared:
    name, raw = _load_yaml(cfg.upstream["teams"], workspace, bench_teams.KIND)
    tcfg = bench_teams.BenchConfig.from_dict(name, raw)
    name, raw = _load_yaml(cfg.upstream["calibration"], workspace, bench_calibration.KIND)
    ccfg = bench_calibration.BenchConfig.from_dict(name, raw)
    name, raw = _load_yaml(cfg.upstream["assembly"], workspace, bench_assembly.KIND)
    acfg = bench_assembly.BenchConfig.from_dict(name, raw)
    acfg = dataclasses.replace(
        acfg, match_iou=cfg.match_iou, good_m=cfg.good_m, wrong_weight=cfg.wrong_weight
    )
    if {tcfg.dataset, ccfg.dataset, acfg.dataset} != {cfg.dataset}:
        raise EngineError(f"{cfg.name}: an upstream benchmark reads another dataset")
    for det in cfg.detectors:
        if det not in tcfg.detectors:
            raise EngineError(f"{cfg.name}: detector {det} not in {cfg.upstream['teams']}")
    _, raw_e = _load_yaml(cfg.engine_config, workspace, "engine_run")
    stages = raw_e["stages"]
    for s in ("track", "teams", "calibrate", "ball", "assemble"):
        if s not in stages:
            raise EngineError(f"{cfg.engine_config}: no {s} stage")
    k0 = cfg.trackers[cfg.incumbent][0]
    if dict(k0) != dict(stages["track"]):
        raise EngineError(f"{cfg.name}: {cfg.incumbent} is not {cfg.engine_config}'s track block")
    split = gsr_dir / cfg.dataset
    truth = bench_detection.load_truth(split, 1)
    frames_sha = bench_detection.frames_sha256(truth)
    labels = bench_tracking.load_labels(split)
    info = bench_teams.clip_info(split)
    ident = bench_teams.team_identity(split, labels, info, tcfg.frames_per_clip, tcfg.checked)
    truths = bench_calibration.clip_truths(labels, ccfg.min_people)
    log("calibration: TVCalib fits (cached)")
    fits = bench_calibration.run_fits(ccfg, workspace, split, truths, log)
    gsr, _ = bench_ball.load_gsr(split)
    clip_idx = {c: i for i, c in enumerate(sorted(info["clip"]))}
    games = {
        str(g): grp["clip"].tolist()
        for g, grp in info.sort_values(["game", "half", "start_s"]).groupby("game", sort=True)
    }
    p = labels.people.dropna(subset=["pitch_x", "pitch_y"])
    p = p[p["cls"] == "player"]
    code = [ident.code.get((c, s), -1) for c, s in zip(p["clip"], p["team"], strict=True)]
    p = p.assign(
        gt_code=np.asarray(code, dtype=np.int64),
        gframe=p["clip"].map(clip_idx).to_numpy(np.int64) * 1_000_000 + p["frame"].to_numpy(),
        gx=p["pitch_x"].to_numpy() + PITCH_HALF[0],
        gy=p["pitch_y"].to_numpy() + PITCH_HALF[1],
    )
    p = p[p["gt_code"] >= 0]
    return Shared(
        split, labels, info, ident, frames_sha, tcfg, ccfg, acfg, stages, truths, fits, gsr,
        clip_idx, bench_teams.game_shots(info), games, p,
    )  # fmt: skip


def _gframe(sh: Shared, clip: pd.Series, frame: pd.Series) -> np.ndarray:
    return clip.map(sh.clip_idx).to_numpy(np.int64) * 1_000_000 + frame.to_numpy(np.int64)


def _motion(
    sh: Shared, det: str, key_in: str, workspace: Path, pool: Any, log: Callable[[str], None]
) -> tuple[pd.DataFrame, Mapping[str, Any]]:
    """The calibration benchmark's motion arm (C1) with this detector's boxes as the
    mask, from the ball benchmark's motion cache."""
    name, raw = _load_yaml(sh.ccfg.motion_config, workspace, bench_ball.KIND)
    bcfg = bench_ball.BenchConfig.from_dict(name, raw)
    arm = sh.ccfg.motion_arm
    pred_path, _ = bench_detection.cache_paths(workspace / bcfg.detections_dir, det, key_in)
    masks = bench_ball.mask_input(pd.read_parquet(pred_path))
    return bench_ball.cached_motion(
        arm, bcfg.motion_arms[arm], sh.gsr, sh.frames_sha, masks, key_in,
        workspace / bcfg.out_dir / "motion", pool, log,
    )  # fmt: skip


def _cal_counts(parts: Sequence[tuple[Any, Any]], ccfg: bench_calibration.BenchConfig) -> dict:
    c = Counter()
    rows: list[np.ndarray] = []
    suspect = frames = 0
    for counts, detail in parts:
        for k in ("frames", "valid", "judged", "valid_judged", "good", "wrong", "failed"):
            c[k] += getattr(counts, k)
        rows.append(detail.rows)
        suspect += sum(r == "motion_suspect" for r in detail.reasons)
        frames += len(detail.reasons)
    err = np.concatenate(rows) if rows else np.zeros(0)
    w = ccfg.wrong_weight
    return {
        "U_cal": _ratio(c["good"] - w * (c["wrong"] + c["failed"]), c["judged"]),
        "cal_coverage": _ratio(c["valid_judged"], c["judged"]),
        "cal_error_median_m": float(np.median(err)) if len(err) else math.nan,
        "cal_error_p90_m": float(np.quantile(err, 0.9)) if len(err) else math.nan,
        "cal_valid_share": _ratio(c["valid"], c["frames"]),
        "cal_over5_share": float((err > 5).mean()) if len(err) else math.nan,
        "motion_suspect_share": _ratio(suspect, frames),
    }


def load_detector(
    cfg: BenchConfig,
    sh: Shared,
    det: str,
    workspace: Path,
    pool: Any,
    log: Callable[[str], None],
) -> DetectorInput:
    key_in = bench_detection.arm_key(sh.tcfg.detectors[det], sh.frames_sha)
    pred_path, _ = bench_detection.cache_paths(workspace / sh.tcfg.detections_dir, det, key_in)
    if not pred_path.is_file():
        raise EngineError(f"{det}: no cached detections at {pred_path}; run bench_tracking")
    log(f"{det}: motion")
    m_rows, m_card = _motion(sh, det, key_in, workspace, pool, log)
    m_by_clip = {c: g for c, g in m_rows.groupby("clip", sort=False)}
    calib: dict[bool, dict[str, pd.DataFrame]] = {}
    cal_scores: dict[bool, dict[str, Any]] = {}
    for mc in cfg.motion_check:
        rule = calibrate.RuleParams.from_dict({**dict(sh.stages["calibrate"]), "motion_check": mc})
        per_clip, parts = {}, {}
        for c in sorted(sh.truths):
            ci = bench_calibration.clip_input(
                sh.truths[c], m_by_clip[c], sh.fits[("every", c)], m_card["size"][c], cfg.fps
            )
            shot = bench_calibration.run_config(ci, rule, rule.key_step(cfg.fps))
            parts[c] = bench_calibration.score(ci, shot, sh.ccfg)
            h = shot.h.reshape(-1, 9)
            df = pd.DataFrame(h, columns=list(calibrate.schema.H_COLUMNS))
            df.insert(0, "frame", np.arange(1, len(h) + 1))
            df.insert(1, "valid", shot.valid)
            per_clip[c] = df
        calib[mc] = per_clip
        scores = {g: _cal_counts([parts[c] for c in clips if c in parts], sh.ccfg)
                  for g, clips in sh.games.items()}  # fmt: skip
        scores[POOLED] = _cal_counts(list(parts.values()), sh.ccfg)
        cal_scores[mc] = scores
    log(f"{det}: ball")
    ball_rows, ball_s = bench_ball.cached_ball(
        dict(sh.stages["ball"]), bench_ball.ball_input(pd.read_parquet(pred_path)), sh.gsr,
        None, key_in, workspace / cfg.out_dir / "ball", cfg.fps, pool,
    )  # fmt: skip
    ball_rows = ball_rows.assign(gframe=_gframe(sh, ball_rows["clip"], ball_rows["frame"]))
    frames = float(len(sh.labels.frames))
    return DetectorInput(det, key_in, calib, cal_scores, ball_rows,
                         {"ball": ball_s, "frames": frames})  # fmt: skip


# ---------------------------------------------------------------------------------------
# One arm


def _game_input(
    sh: Shared, data: bench_teams.InputData, di: DetectorInput, game: str, mc: bool,
    fps: float, balls: pd.DataFrame | None = None,
) -> bench_assembly.Game:  # fmt: skip
    """One game's assembly input; ``balls`` (``bench_assembly.gsr_balls`` with ``gframe``)
    scores the ball in metres, none leaves it out (Part A)."""
    clips = sh.games[game]
    rows = data.rows[data.rows["game"] == game]
    tl = pd.DataFrame(
        {
            "frame": rows["gframe"].to_numpy(np.int64),
            "shot_id": rows["clip"].map(sh.shot_of).to_numpy(np.int64),
            "track_id": rows["track_id"].to_numpy(np.int64),
            "det_id": rows["det_id"].to_numpy(np.int64),
            **{c: rows[c].to_numpy(np.float64) for c in bench_assembly.BOX},
            "foot_x_px": ((rows["x1_px"] + rows["x2_px"]) / 2).to_numpy(np.float64),
            "foot_y_px": rows["y2_px"].to_numpy(np.float64),
            "score_raw": rows["score_raw"].to_numpy(np.float64),
        }
    )
    tparams = teams.TeamParams.from_dict(sh.stages["teams"])
    fit, extra = bench_teams.fit_run(data, game, tparams)
    lab = bench_teams.label_run(data, game, fit, extra, tparams)
    cal = pd.concat(
        [
            di.calibration[mc][c].assign(
                frame=sh.clip_idx[c] * 1_000_000 + di.calibration[mc][c]["frame"]
            )
            for c in clips
        ],
        ignore_index=True,
    )
    b = di.ball[di.ball["clip"].isin(clips)]
    bi = pd.DataFrame(
        {
            "frame": b["gframe"].to_numpy(np.int64),
            "source_frame": b["frame"].to_numpy(np.int64) - 1,
            "t_s": (b["frame"].to_numpy(np.float64) - 1) / fps,
            "shot_id": b["clip"].map(sh.shot_of).to_numpy(np.int64),
            "x_px": b["x_px"].to_numpy(np.float64),
            "y_px": b["y_px"].to_numpy(np.float64),
            "diameter_px": b["diameter_px"].to_numpy(np.float64),
            "ball_state": b["ball_state"].astype(str).to_numpy(),
            "det_id": b["det_id"].astype("Int64").to_numpy(),
            "score_raw": b["score_raw"].to_numpy(np.float64),
        }
    )
    people = sh.labels.people.dropna(subset=["pitch_x", "pitch_y"])
    people = people[people["clip"].isin(clips)]
    gp = people.assign(
        gframe=_gframe(sh, people["clip"], people["frame"]),
        gx=people["pitch_x"].to_numpy() + PITCH_HALF[0],
        gy=people["pitch_y"].to_numpy() + PITCH_HALF[1],
    )
    gb = sh.gsr.balls.iloc[:0] if balls is None else balls[balls["clip"].isin(clips)]
    return bench_assembly.Game(game, clips, rows, tl, lab, cal, bi, gp, gb)


def score_game(
    cfg: BenchConfig,
    sh: Shared,
    di: DetectorInput,
    g: bench_assembly.Game,
    params: assemble.AssembleParams,
    tc: bench_teams._TrackCfg,
    pool: Any,
    ball_metres: bool = False,
) -> Score:
    """One game assembled and scored, without seconds. ``ball_metres``: score the ball in
    metres too, which needs GSR's balls (Part B; Part A ran without them)."""
    s = Score()
    a, ppl = bench_assembly.run_game(g, params, sh.acfg, ball_metres)
    a.ident = bench_assembly.identity_scores(g, ppl, sh.labels, tc, pool, False)
    s.assembly = a
    s.impurity = bench_teams.impurity(g.rows)
    shots = bench_teams.score_run(g.rows, bench_assembly.tracklet_labels(ppl)).shots
    s.purity = [x["purity"] for x in shots if x["n"] >= sh.tcfg.min_shot_rows]
    valid = set(g.calibration.loc[g.calibration["valid"], "frame"].astype(int))
    gt = sh.people[sh.people["clip"].isin(g.clips) & sh.people["gframe"].isin(valid)]
    own = ppl[ppl["pitch_x_m"].notna()].rename(columns={"frame": "gframe"})
    s.pt = score_pt(gt, own, cfg.match_iou, cfg.good_m)
    balls = sh.gsr.balls[sh.gsr.balls["clip"].isin(g.clips)]
    balls = balls.assign(gframe=_gframe(sh, balls["clip"], balls["frame"]))
    s.ball = score_ball(di.ball[di.ball["clip"].isin(g.clips)], balls)
    return s


def run_arm(
    cfg: BenchConfig,
    sh: Shared,
    di: DetectorInput,
    point: Mapping[str, Any],
    mc: bool,
    workspace: Path,
    pool: Any,
    log: Callable[[str], None],
    balls: pd.DataFrame | None = None,
) -> dict[str, Score]:
    """One detector and tracker point, per game; ``balls`` as ``_game_input``'s."""
    tcfg = dataclasses.replace(sh.tcfg, tracker=dict(point))
    tparams = teams.TeamParams.from_dict(sh.stages["teams"])
    data = bench_teams.load_input(
        di.name, tcfg, workspace, sh.split, sh.labels, sh.info, sh.ident, sh.frames_sha,
        list(tparams.kinds), pool, log,
    )  # fmt: skip
    t_key = bench_tracking.tracklets_key(di.key_in, dict(point))
    t_card = workspace / tcfg.tracklets_dir / f"tracklets__{t_key[:16]}.json"
    track_s = float(json.loads(t_card.read_text())["seconds"]) if t_card.is_file() else math.nan
    params = assemble.AssembleParams.from_dict(sh.stages["assemble"])
    tc = bench_teams._TrackCfg(cfg.fps, sh.tcfg.nominal_height_m, cfg.match_iou,
                               sh.tcfg.ignore_min_share)  # fmt: skip
    feat_s = sum(v for k, v in data.seconds.items() if k not in ("tracklets", "frames"))
    out: dict[str, Score] = {}
    frames_all = float(len(sh.labels.frames))
    for game in sh.games:
        g = _game_input(sh, data, di, game, mc, cfg.fps, balls)
        s = score_game(cfg, sh, di, g, params, tc, pool, balls is not None)
        share = sh.labels.frames["clip"].isin(g.clips).sum() / frames_all
        s.seconds = Counter(
            frames=float(sh.labels.frames["clip"].isin(g.clips).sum()),
            detect=cfg.detector_s_per_frame[di.name]
            * float(sh.labels.frames["clip"].isin(g.clips).sum()),
            track=track_s * share,
            teams_features=feat_s * share,
            assemble=s.assembly.seconds,
        )
        out[game] = s
    out[POOLED] = pool_scores([out[g] for g in sh.games])
    return out


# ---------------------------------------------------------------------------------------
# Selection


def logo(per_point: Sequence[Mapping[str, Score]], games: Sequence[str],
         measure: Callable[[Score], float]) -> dict[str, int]:  # fmt: skip
    """Per game, the point with the highest ``measure`` on the other games pooled; the
    earlier point on a tie."""
    out = {}
    for game in games:
        others = [g for g in games if g != game]
        values = [measure(pool_scores([p[g] for g in others])) for p in per_point]
        best = 0
        for i, v in enumerate(values):
            if v > values[best] + 1e-12:
                best = i
        out[game] = best
    return out


def held_out(per_point: Sequence[Mapping[str, Score]], choice: Mapping[str, int]) -> dict:
    out = {g: per_point[i][g] for g, i in choice.items()}
    out[POOLED] = pool_scores(list(out.values()))
    return out


def tracker_adopted(
    base: Mapping[str, Mapping[str, float]],
    arm: Mapping[str, Mapping[str, float]],
    games: Sequence[str],
    sel: Mapping[str, float],
) -> dict[str, Any]:
    """Rule 2: U_pt gain pooled and in every game, transfers bounded."""
    need = sel["tracker_u_gain"] - 1e-12
    gain = arm[POOLED]["U_pt"] - base[POOLED]["U_pt"]
    per_game = {g: arm[g]["U_pt"] - base[g]["U_pt"] for g in games}
    transfers_ok = (
        arm[POOLED]["transfers_cross_team_per_min"]
        <= sel["transfer_factor"] * base[POOLED]["transfers_cross_team_per_min"]
    )
    ok = gain >= need and all(v >= need for v in per_game.values()) and transfers_ok
    return {"gain": gain, "per_game": per_game, "transfers_ok": bool(transfers_ok),
            "adopted": bool(ok)}  # fmt: skip


def choose_tracker(
    incumbent: str, decisions: Mapping[str, Mapping[str, Any]],
    pooled_u: Mapping[str, float],
) -> str:  # fmt: skip
    """Rule 2's choice: the incumbent unless an arm is adopted; of adopted arms the higher
    pooled U_pt, a tie going to the later arm in config order (K0d, the incumbent's
    tracker, is listed after K0b)."""
    adopted = [a for a, d in decisions.items() if d["adopted"]]
    if not adopted:
        return incumbent
    best = max(pooled_u[a] for a in adopted)
    tied = [a for a in adopted if pooled_u[a] >= best - 1e-12]
    return tied[-1]


def detector_choice(
    incumbent: Mapping[str, float], other: Mapping[str, float], sel: Mapping[str, float]
) -> dict[str, Any]:
    """Rule 3: the incumbent detector stays only with ``detector_gain`` on U_pt or ball U."""
    du = incumbent["U_pt"] - other["U_pt"]
    db = incumbent.get("ball_U", math.nan) - other.get("ball_U", math.nan)
    need = sel["detector_gain"] - 1e-12
    keep = du >= need or (not math.isnan(db) and db >= need)
    return {"u_pt_gain": du, "ball_u_gain": db, "incumbent_stays": bool(keep)}


def motion_check_passes(m0: Mapping[str, float], m1: Mapping[str, float],
                        sel: Mapping[str, float]) -> dict[str, Any]:  # fmt: skip
    """Rule 4's GSR bar (the real-footage part is judged by eye)."""
    du = m0["U_cal"] - m1["U_cal"]
    dc = m0["cal_coverage"] - m1["cal_coverage"]
    ok = du <= sel["cal_u_cost"] + 1e-12 and dc <= sel["cal_coverage_cost"] + 1e-12
    return {"u_cal_cost": du, "coverage_cost": dc, "gsr_bar_passed": bool(ok)}


# ---------------------------------------------------------------------------------------
# The benchmark


@dataclass(frozen=True)
class BenchResult:
    results: Path
    decisions: Mapping[str, Any]
    rows: tuple[dict[str, Any], ...]


def _rows(variant: str, values: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {"check": "pipeline", "variant": variant, "metric": k, "value": float(v)}
        for k, v in values.items()
    ]


def gate(cfg: BenchConfig, workspace: Path, gsr_dir: Path) -> dict[str, Any]:
    from bfcv import registry

    reg = registry.load_registry(workspace / cfg.registry_dir)
    row = registry.footage_for(gsr_dir / cfg.dataset, gsr_dir, reg, bench_detection.GSR_ROOT)
    registry.require_analysis(row)
    return registry.provenance([row], [])


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    gsr_dir: Path,
    revision: Revision,
    log: Callable[[str], None] = print,
) -> BenchResult:
    """Motion check, then every detector and tracker arm; the selection; results."""
    provenance = gate(cfg, workspace, gsr_dir)
    rows: list[dict[str, Any]] = []
    decisions: dict[str, Any] = {}
    with ProcessPoolExecutor(cfg.workers) if cfg.workers > 1 else bench_tracking._NoPool() as pool:
        sh = load_shared(cfg, workspace, gsr_dir, log)
        games = list(sh.games)
        inputs = {d: load_detector(cfg, sh, d, workspace, pool, log) for d in cfg.detectors}
        # Rule 4 first, on the incumbent detector: the arms run on the chosen check.
        for d, di in inputs.items():
            for mc, sc in di.cal_scores.items():
                for scope, m in sc.items():
                    rows += _rows(f"{d}/M{int(mc)}/{scope}", m)
        first = inputs[cfg.detectors[0]]
        mcheck = motion_check_passes(first.cal_scores[False][POOLED],
                                     first.cal_scores[True][POOLED], cfg.selection)  # fmt: skip
        decisions["motion_check"] = mcheck
        mc = bool(mcheck["gsr_bar_passed"]) and cfg.arms_motion_check
        decisions["arms_run_with_motion_check"] = mc

        per_det: dict[str, dict[str, Any]] = {}
        for d, di in inputs.items():
            arm_res: dict[str, dict[str, Score]] = {}
            choice_of: dict[str, dict[str, int]] = {}
            for arm, points in cfg.trackers.items():
                per = []
                for i, p in enumerate(points):
                    log(f"{d}/{arm}: point {i + 1}/{len(points)}")
                    per.append(run_arm(cfg, sh, di, p, mc, workspace, pool, log))
                    pooled = metrics(per[-1][POOLED], cfg, sh.acfg)
                    rows += _rows(f"{d}/{arm}/grid{i}/{POOLED}", pooled)
                    log(f"  U_pt {pooled['U_pt']:.4f}, transfers "
                        f"{pooled.get('transfers_cross_team_per_min', math.nan):.3f}")  # fmt: skip
                choice = logo(per, games, lambda s: metrics(s, cfg, sh.acfg)["U_pt"])
                choice_of[arm] = choice
                arm_res[arm] = held_out(per, choice)
                for scope, s in arm_res[arm].items():
                    extra = {"grid_point": float(choice[scope])} if scope in choice else {}
                    rows += _rows(f"{d}/{arm}/{scope}", {**metrics(s, cfg, sh.acfg), **extra})
            m = {a: {k: metrics(v, cfg, sh.acfg) for k, v in r.items()} for a, r in arm_res.items()}
            adopt = {
                a: tracker_adopted(m[cfg.incumbent], m[a], games, cfg.selection)
                for a in cfg.trackers
                if a != cfg.incumbent
            }
            chosen = choose_tracker(cfg.incumbent, adopt, {a: m[a][POOLED]["U_pt"] for a in m})
            per_det[d] = {"adoption": adopt, "tracker": chosen, "metrics": m[chosen],
                          "points": {g: cfg.trackers[chosen][i]
                                     for g, i in choice_of[chosen].items()}}  # fmt: skip
        decisions["trackers"] = {
            d: {"tracker": v["tracker"], "adoption": v["adoption"], "points": v["points"]}
            for d, v in per_det.items()
        }
        inc, others = cfg.detectors[0], cfg.detectors[1:]
        det_dec = {
            o: detector_choice(
                per_det[inc]["metrics"][POOLED], per_det[o]["metrics"][POOLED], cfg.selection
            )  # fmt: skip
            for o in others
        }
        decisions["detector"] = det_dec
        stays = all(v["incumbent_stays"] for v in det_dec.values())
        faster = min(others, key=lambda o: cfg.detector_s_per_frame[o]) if others else inc
        decisions["detector_selected"] = inc if stays else faster
    rows += _rows("run", {"peak_rss_mib": peak_rss_mib(), "n_frames": float(len(sh.labels.frames)),
                          "n_games": float(len(games))})  # fmt: skip
    results = write_results(
        results_table(rows, cfg.name, revision), workspace / cfg.results_dir, cfg.name, revision
    )
    out_dir = workspace / cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    card = {
        "config": cfg.name,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "registry": provenance,
        "decisions": decisions,
        "results": str(results.relative_to(workspace)),
    }
    (out_dir / "bench.json").write_text(json.dumps(card, indent=2, default=str) + "\n")
    return BenchResult(results, decisions, tuple(rows))


SUMMARY_METRICS = (
    "U_pt",
    "pt_good",
    "pt_wrong",
    "ball_U",
    "ball_hit",
    "ball_off",
    "U",
    "coverage",
    "impurity_ceiling",
    "U_pos",
    "IDF1",
    "transfers_cross_team_per_min",
    "switches_in_view_per_min",
    "U_cal",
    "cal_coverage",
    "motion_suspect_share",
)


def summary_table(rows: Sequence[Mapping[str, Any]], scope: str = POOLED) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df = df[df["variant"].str.endswith(f"/{scope}") & ~df["variant"].str.contains("/grid")]
    df = df[df["metric"].isin(SUMMARY_METRICS)]
    table = df.pivot_table(index="variant", columns="metric", values="value", aggfunc="first")
    return table[[m for m in SUMMARY_METRICS if m in table.columns]]
