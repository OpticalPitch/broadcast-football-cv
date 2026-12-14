"""The frozen configuration on one GSR split: section 8's rows (``docs/plans/ACTIVE.md``,
section 5.8, step 1.8, Part B).

One ``engine_bench_pipeline`` config (``pipeline``) names the split, the upstream
benchmarks and the one detector and tracker point Part A selected; this runs that arm
alone, with the motion check off (M0), as ``bench_pipeline.run_arm`` does, and adds:

- Detection (section 5.1's lines, every ``frame_step``-th frame): person recall and
  precision and player recall at the person threshold with the best F1 on all of the
  split named by ``threshold_from`` (GSR valid; ``bench_detection.best_threshold``), the
  ball's centre-rule recall and precision at its own threshold chosen the same way. The
  boxes are the full-frame cache the pipeline reads; the detector runs on ``device`` only
  when that cache is missing.
- The ball (section 5.4's hit and off) also without ``ball_exclude_clips`` (Project 2's
  test clips, which its chain was designed on).
- The ball in metres and velocities against section 5.7's reference convention (the
  assembly benchmark's lines, with GSR's balls).
- ``targets``: section 8's GSR rows, each judged met or missed on the pooled value.

Run the same config kind on GSR valid for valid's number next to each line. Nothing is
selected here.

Leakage: every setting was chosen on GSR valid. On test, Project 2 designed the ball chain
on 11 clips (reported without them too), the teams stage's features were read on test in
2026-10, TVCalib's loss guard used every split and its segmenter may have seen test
games, and GSR is S0's home ground, whose labels trained S2 (section 5.8).
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from bfcv.engine import (
    bench_assembly,
    bench_detection,
    bench_pipeline,
    bench_tracking,
)
from bfcv.engine.run import EngineError, peak_rss_mib
from bfcv.eval.detection import Ignore, count_matches
from bfcv.eval.results import Revision, machine_id, results_table, write_results

KIND = "engine_bench_frozen"
POOLED = bench_pipeline.POOLED
BENCH_KEYS = frozenset(
    {"pipeline", "device", "detection", "ball_exclude_clips", "targets", "out_dir", "results_dir"}
)
DETECTION_KEYS = frozenset({"config", "threshold_from", "frame_step"})
OPS = {">=": lambda v, t: v >= t, "<=": lambda v, t: v <= t}


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_frozen`` config (module docstring)."""

    name: str
    pipeline: str
    device: str
    detection_config: str
    threshold_from: str
    frame_step: int
    ball_exclude_clips: tuple[str, ...]
    targets: Mapping[str, tuple[str, float]]
    out_dir: str
    results_dir: str

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(BENCH_KEYS - set(d)), sorted(set(d) - BENCH_KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        det = d["detection"]
        if not isinstance(det, Mapping) or set(det) != DETECTION_KEYS:
            raise EngineError(f"{name}: detection needs exactly {sorted(DETECTION_KEYS)}")
        targets: dict[str, tuple[str, float]] = {}
        for metric, spec in dict(d["targets"] or {}).items():
            if not isinstance(spec, Sequence) or len(spec) != 2 or spec[0] not in OPS:
                raise EngineError(f"{name}: target {metric} must be [>= or <=, value]")
            targets[str(metric)] = (str(spec[0]), float(spec[1]))
        cfg = cls(
            name=name,
            pipeline=str(d["pipeline"]),
            device=str(d["device"]),
            detection_config=str(det["config"]),
            threshold_from=str(det["threshold_from"]),
            frame_step=int(det["frame_step"]),
            ball_exclude_clips=tuple(str(c) for c in d["ball_exclude_clips"] or ()),
            targets=targets,
            out_dir=str(d["out_dir"]),
            results_dir=str(d["results_dir"]),
        )
        if cfg.frame_step < 1:
            raise EngineError(f"{name}: frame_step at least 1")
        return cfg


def load_pipeline(config: str, workspace: Path) -> bench_pipeline.BenchConfig:
    """An ``engine_bench_pipeline`` config with one detector and one tracker point.

    Raises:
        EngineError: if it names more than one arm.
    """
    name, raw = bench_pipeline._load_yaml(config, workspace, bench_pipeline.KIND)
    cfg = bench_pipeline.BenchConfig.from_dict(name, raw)
    if len(cfg.detectors) != 1 or len(cfg.trackers) != 1:
        raise EngineError(f"{name}: the frozen configuration is one detector and one tracker")
    return cfg


def _load_detection(config: str, workspace: Path) -> bench_detection.BenchConfig:
    name, raw = bench_pipeline._load_yaml(config, workspace, bench_detection.KIND)
    return bench_detection.BenchConfig.from_dict(name, raw)


# ---------------------------------------------------------------------------------------
# Detection


def split_boxes(
    pcfg: bench_pipeline.BenchConfig,
    workspace: Path,
    gsr_dir: Path,
    device: str | None,
    log: Callable[[str], None],
) -> tuple[bench_detection.Truth, pd.DataFrame]:
    """The pipeline's detector boxes on every frame of its split, from the cache it reads
    (run on ``device`` when missing; ``None`` refuses)."""
    from bfcv.engine import bench_teams

    name, raw = bench_pipeline._load_yaml(pcfg.upstream["teams"], workspace, bench_teams.KIND)
    tcfg = bench_teams.BenchConfig.from_dict(name, raw)
    det = pcfg.detectors[0]
    truth = bench_detection.load_truth(gsr_dir / pcfg.dataset, 1)
    key = bench_detection.arm_key(tcfg.detectors[det], bench_detection.frames_sha256(truth))
    pred_path, card_path = bench_detection.cache_paths(workspace / tcfg.detections_dir, det, key)
    if not (pred_path.is_file() and card_path.is_file()) and device is None:
        raise EngineError(f"{det}: no cached boxes on {pcfg.dataset} at {pred_path}")
    pred, _ = bench_detection.cached_predictions(
        det, tcfg.detectors[det], device or "cpu", truth, workspace / tcfg.detections_dir, log
    )
    return truth, pred


def sampled(truth: bench_detection.Truth, step: int) -> bench_detection.Truth:
    """Frames ``1, 1 + step, ...`` of each clip (``bench_detection.clip_truth``'s rule)."""
    f = truth.frames
    return truth.subset(set(f.loc[(f["frame"] - 1) % step == 0, "image"]))


def operating_thresholds(
    dcfg: bench_detection.BenchConfig, truth: bench_detection.Truth, pred: pd.DataFrame
) -> dict[str, float]:
    """Per line, the grid threshold with the best F1 on all of ``truth``."""
    return {
        line: bench_detection.best_threshold(dcfg, line, truth, pred)
        for line in (bench_detection.PERSON, bench_detection.BALL)
    }


def detection_lines(
    dcfg: bench_detection.BenchConfig,
    truth: bench_detection.Truth,
    pred: pd.DataFrame,
    thresholds: Mapping[str, float],
) -> dict[str, dict[str, float]]:
    """Section 5.1's lines at fixed thresholds, per game and pooled."""
    person_t, ball_t = thresholds[bench_detection.PERSON], thresholds[bench_detection.BALL]
    out: dict[str, dict[str, float]] = {}
    games = sorted(truth.frames["game"].unique())
    for scope in [*games, POOLED]:
        sub = truth
        if scope != POOLED:
            sub = truth.subset(set(truth.frames.loc[truth.frames["game"] == scope, "image"]))
        mine = pred[pred["image"].isin(set(sub.frames["image"]))]
        person = bench_detection.line_counts(dcfg, bench_detection.PERSON, sub, mine, person_t)
        ball = bench_detection.line_counts(dcfg, bench_detection.BALL, sub, mine, ball_t)
        player = count_matches(
            sub.of(bench_detection.PLAYER_CLASSES),
            mine[mine["class"].isin(bench_detection.PERSON_CLASSES)],
            dcfg.match_iou,
            person_t,
            Ignore(sub.regions(), dcfg.ignore_min_share),
        )
        out[str(scope)] = {
            "det_frames": float(len(sub.frames)),
            "threshold_person": person_t,
            "threshold_ball": ball_t,
            "person_recall": person.recall,
            "person_precision": person.precision,
            "player_recall": player.recall,
            "det_ball_recall": ball.recall,
            "det_ball_precision": ball.precision,
        }
    return out


# ---------------------------------------------------------------------------------------
# The benchmark


def judge(values: Mapping[str, float], targets: Mapping[str, tuple[str, float]]) -> dict:
    """Each target met or missed on its pooled value (missing values are missed)."""
    out = {}
    for metric, (op, target) in targets.items():
        v = values.get(metric, math.nan)
        met = not math.isnan(v) and OPS[op](v, target)
        out[metric] = {"value": v, "target": f"{op} {target:g}", "met": bool(met)}
    return out


@dataclass(frozen=True)
class BenchResult:
    results: Path
    pooled: Mapping[str, float]
    judged: Mapping[str, Any]
    rows: tuple[dict[str, Any], ...]


def _rows(variant: str, values: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {"check": "frozen", "variant": variant, "metric": k, "value": float(v)}
        for k, v in values.items()
    ]


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    gsr_dir: Path,
    revision: Revision,
    log: Callable[[str], None] = print,
) -> BenchResult:
    """Detection lines, then the frozen arm end to end; the targets judged; results."""
    pcfg = load_pipeline(cfg.pipeline, workspace)
    ref = load_pipeline(cfg.threshold_from, workspace)
    if ref.detectors != pcfg.detectors:
        raise EngineError(f"{cfg.name}: threshold_from names another detector")
    dcfg = _load_detection(cfg.detection_config, workspace)
    provenance = bench_pipeline.gate(pcfg, workspace, gsr_dir)
    if ref.dataset != pcfg.dataset:
        bench_pipeline.gate(ref, workspace, gsr_dir)

    log(f"detection: boxes on {pcfg.dataset}")
    truth, pred = split_boxes(pcfg, workspace, gsr_dir, cfg.device, log)
    ref_truth, ref_pred = (truth, pred)
    if ref.dataset != pcfg.dataset:
        ref_truth, ref_pred = split_boxes(ref, workspace, gsr_dir, None, log)
    thresholds = operating_thresholds(dcfg, sampled(ref_truth, cfg.frame_step), ref_pred)
    log(f"detection: thresholds {thresholds} (all of {ref.dataset})")
    det_lines = detection_lines(dcfg, sampled(truth, cfg.frame_step), pred, thresholds)

    one = dataclasses.replace(pcfg, motion_check=(False,))
    det = pcfg.detectors[0]
    point = pcfg.trackers[pcfg.incumbent][0]
    pool_cm = ProcessPoolExecutor(pcfg.workers) if pcfg.workers > 1 else bench_tracking._NoPool()
    with pool_cm as pool:
        sh = bench_pipeline.load_shared(pcfg, workspace, gsr_dir, log)
        di = bench_pipeline.load_detector(one, sh, det, workspace, pool, log)
        balls = bench_assembly.gsr_balls(sh.split, sorted(sh.clip_idx))
        balls = balls.assign(gframe=bench_pipeline._gframe(sh, balls["clip"], balls["frame"]))
        log(f"{det}/{pcfg.incumbent}: the frozen arm")
        scores = bench_pipeline.run_arm(one, sh, di, point, False, workspace, pool, log, balls)
    gb = sh.gsr.balls.assign(
        gframe=bench_pipeline._gframe(sh, sh.gsr.balls["clip"], sh.gsr.balls["frame"])
    )
    gb = gb[~gb["clip"].isin(cfg.ball_exclude_clips)]
    kept_ball = di.ball[~di.ball["clip"].isin(cfg.ball_exclude_clips)]

    rows: list[dict[str, Any]] = []
    per: dict[str, dict[str, float]] = {}
    for scope, s in scores.items():
        clips = list(sh.clip_idx) if scope == POOLED else sh.games[scope]
        m = bench_pipeline.metrics(s, pcfg, sh.acfg)
        for k, v in bench_assembly.metrics(s.assembly, sh.acfg, pcfg.fps).items():
            if k not in m and k not in bench_pipeline.ASSEMBLY_METRICS:
                m[f"asm_{k}"] = v
        ex = bench_pipeline.score_ball(
            kept_ball[kept_ball["clip"].isin(clips)], gb[gb["clip"].isin(clips)]
        )
        w = pcfg.wrong_weight
        m.update(
            {
                "ball_ex_frames": float(ex["n_gt"]),
                "ball_U_ex": bench_pipeline._ratio(ex["hit"] - w * ex["off"], ex["n_gt"]),
                "ball_hit_ex": bench_pipeline._ratio(ex["hit"], ex["n_gt"]),
                "ball_off_ex": bench_pipeline._ratio(ex["off"], ex["n_gt"]),
            }
        )
        m.update(di.cal_scores[False][scope])
        m.update(det_lines[scope])
        per[scope] = m
        rows += _rows(scope, m)
    judged = judge(per[POOLED], cfg.targets)
    rows += _rows(
        "run",
        {
            "peak_rss_mib": peak_rss_mib(),
            "n_frames": float(len(sh.labels.frames)),
            "n_games": float(len(sh.games)),
            "n_clips": float(len(sh.clip_idx)),
        },
    )
    results = write_results(
        results_table(rows, cfg.name, revision), workspace / cfg.results_dir, cfg.name, revision
    )
    out_dir = workspace / cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    card = {
        "config": cfg.name,
        "pipeline": cfg.pipeline,
        "dataset": pcfg.dataset,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "registry": provenance,
        "detector": det,
        "tracker": dict(point),
        "thresholds": thresholds,
        "ball_exclude_clips": list(cfg.ball_exclude_clips),
        "targets": judged,
        "results": str(results.relative_to(workspace)),
    }
    (out_dir / "bench.json").write_text(json.dumps(card, indent=2, default=str) + "\n")
    return BenchResult(results, per[POOLED], judged, tuple(rows))


SUMMARY_METRICS = (
    "player_recall",
    "person_precision",
    "ball_hit",
    "ball_off",
    "ball_hit_ex",
    "ball_off_ex",
    "IDF1",
    "switches_in_view_per_min",
    "transfers_cross_team_per_min",
    "purity_median",
    "shots_under_0p8",
    "cal_error_median_m",
    "cal_error_p90_m",
    "cal_coverage",
    "cal_over5_share",
    "U_pt",
    "U_pos",
)


def summary_table(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df = df[(df["variant"] != "run") & df["metric"].isin(SUMMARY_METRICS)]
    table = df.pivot_table(index="variant", columns="metric", values="value", aggfunc="first")
    return table[[m for m in SUMMARY_METRICS if m in table.columns]]
