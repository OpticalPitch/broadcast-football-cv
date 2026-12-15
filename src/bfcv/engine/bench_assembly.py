"""Assembly benchmark on SoccerNet GSR (``docs/plans/ACTIVE.md``, section 5.7, step 1.7a).

The assembly stage's own functions (``bfcv.engine.assemble``) run on one pseudo-run per
GSR valid game (its clips in match time order, each clip one shot, as section 5.5). Every
input comes from an earlier benchmark's cache, at the engine configuration
(``engine_config``'s ``teams``, ``calibrate`` and ``ball`` blocks); no detector, TVCalib
or DINOv2 call is expected:

- S2 boxes, K0 tracklets, their GSR matches and the teams stage's crop features: the
  teams benchmark (``upstream.teams``), which also gives GSR's team identity per clip.
- Calibration: the calibration stage's functions on the cached TVCalib fits and C1 motion
  of the calibration benchmark (``upstream.calibration``).
- Ball: the ball stage on the cached S2 ball boxes (``bench_ball.cached_ball``).

Metrics, per game and pooled:

- Teams on ``tracks`` rows (observed rows matched to GSR, as section 5.5): U, accuracy,
  coverage; keepers (role goalkeeper, team correct, wrong, unknown) and false keepers
  (field rows with role goalkeeper).
- Identity on observed rows (section 5.2): IDF1, cross-team transfers per person-minute.
- Positions, over GSR person rows with a pitch position on frames with a valid
  calibration: own rows with metres matched one-to-one at IoU ``match_iou`` (most
  overlap); error to GSR's position; ``U_pos`` = (good - ``wrong_weight`` wrong) / rows,
  good up to ``good_m``.
- Velocity: GSR's positions per GSR person (ball: per clip) through the same estimator at
  ``reference`` windows, a convention; own error on matched rows (speed and vector);
  own rows over ``implausible_mps``.
- Ball, on frames with a GSR ball: own position within one GSR diameter in the image (a
  hit); hits' pitch error; ``size_ratio``; unreliable share.

Arms and selection (section 5.7, fixed before any result): linking L0 (none), L1
(image), L2 (pitch) on ``linking_grid``, LOGO on field-row team U, adopted only with
``link_u_gain`` and at most ``link_transfer_factor`` times L0's cross-team transfers;
gap fill on the selected linking, LOGO on U_pos; velocity windows, LOGO on the p90 speed
error; keepers G0 against G3 on ``keeper_share``, LOGO on keeper U (correct -
``wrong_weight`` wrong over keeper rows), adopted at section 5.5's bar.

Leakage: every input was chosen on GSR valid; GSR's positions come from GSR's own
calibration. The test split is not read here.
"""

from __future__ import annotations

import itertools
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
from scipy.optimize import linear_sum_assignment

from bfcv.engine import (
    assemble,
    bench_ball,
    bench_calibration,
    bench_detection,
    bench_teams,
    bench_tracking,
    calibrate,
    teams,
)
from bfcv.engine.run import EngineError, peak_rss_mib
from bfcv.eval.results import Revision, machine_id, results_table, write_results

KIND = "engine_bench_assembly"
POOLED = "pooled"
BOX = bench_tracking.BOX
PITCH_HALF = bench_calibration.PITCH_HALF
PITCH = (105.0, 68.0)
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
        "assemble",
        "match_iou",
        "good_m",
        "wrong_weight",
        "reference",
        "implausible_mps",
        "linking_grid",
        "gap_fill_max_s",
        "velocity_window_s",
        "ball_window_s",
        "keeper_share",
        "selection",
    }
)
SELECTION_KEYS = frozenset(
    {"link_u_gain", "link_transfer_factor", "keeper_accuracy_min", "false_keeper_max",
     "keeper_u_cost"}
)  # fmt: skip


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_assembly`` config (module docstring)."""

    name: str
    dataset: str
    registry_dir: str
    out_dir: str
    results_dir: str
    fps: float
    workers: int
    upstream: Mapping[str, str]
    engine_config: str
    assemble: Mapping[str, Any]
    match_iou: float
    good_m: float
    wrong_weight: float
    reference: Mapping[str, float]
    implausible_mps: Mapping[str, float]
    linking_points: tuple[dict[str, Any], ...]
    gap_fill_max_s: tuple[float, ...]
    velocity_window_s: tuple[float, ...]
    ball_window_s: tuple[float, ...]
    keeper_share: tuple[float, ...]
    selection: Mapping[str, float]

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(BENCH_KEYS - set(d)), sorted(set(d) - BENCH_KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        up = dict(d["upstream"])
        if set(up) != {"teams", "calibration"}:
            raise EngineError(f"{name}: upstream needs exactly teams and calibration")
        grid = d["linking_grid"]
        if not isinstance(grid, Mapping) or set(grid) != {"mode", "max_gap_s", "radius_m",
                                                          "inherit"}:  # fmt: skip
            raise EngineError(f"{name}: linking_grid needs mode, max_gap_s, radius_m, inherit")
        keys = ("max_gap_s", "radius_m", "inherit")
        points = tuple(
            {"mode": str(m), **dict(zip(keys, combo, strict=True))}
            for m in grid["mode"]
            for combo in itertools.product(*(grid[k] for k in keys))
        )
        sel = dict(d["selection"])
        if set(sel) != SELECTION_KEYS:
            raise EngineError(f"{name}: selection needs exactly {sorted(SELECTION_KEYS)}")
        cfg = cls(
            name=name,
            dataset=str(d["dataset"]),
            registry_dir=str(d["registry_dir"]),
            out_dir=str(d["out_dir"]),
            results_dir=str(d["results_dir"]),
            fps=float(d["fps"]),
            workers=int(d["workers"]),
            upstream={k: str(v) for k, v in up.items()},
            engine_config=str(d["engine_config"]),
            assemble=dict(d["assemble"]),
            match_iou=float(d["match_iou"]),
            good_m=float(d["good_m"]),
            wrong_weight=float(d["wrong_weight"]),
            reference={str(k): float(v) for k, v in dict(d["reference"]).items()},
            implausible_mps={str(k): float(v) for k, v in dict(d["implausible_mps"]).items()},
            linking_points=points,
            gap_fill_max_s=tuple(float(v) for v in d["gap_fill_max_s"]),
            velocity_window_s=tuple(float(v) for v in d["velocity_window_s"]),
            ball_window_s=tuple(float(v) for v in d["ball_window_s"]),
            keeper_share=tuple(float(v) for v in d["keeper_share"]),
            selection={k: float(v) for k, v in sel.items()},
        )
        base = cfg.params()
        if base.linking.mode != "none" or base.keeper.rule != "none":
            raise EngineError(f"{name}: assemble must be the incumbent: no linking, G0 keepers")
        if base.gap_fill_max_s != 0:
            raise EngineError(f"{name}: assemble.gap_fill_max_s must be 0 (the incumbent)")
        for p in points:
            cfg.params(linking=p)
        if set(cfg.reference) != {"people", "ball"} or set(cfg.implausible_mps) != {
            "people",
            "ball",
        }:
            raise EngineError(f"{name}: reference and implausible_mps need people and ball")
        if cfg.fps <= 0 or cfg.workers < 1 or not 0 < cfg.good_m:
            raise EngineError(f"{name}: fps and good_m over 0, workers at least 1")
        return cfg

    def params(self, **change: Any) -> assemble.AssembleParams:
        """The stage's parameters with nested changes (a mapping updates a block)."""
        d = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in self.assemble.items()}
        for key, value in change.items():
            if isinstance(value, Mapping):
                d[key] = {**d[key], **value}
            else:
                d[key] = value
        return assemble.AssembleParams.from_dict(d)


# ---------------------------------------------------------------------------------------
# Inputs


@dataclass
class Game:
    """One pseudo-run: inputs in run frames (``gframe``: clip index times 10^6 plus the
    clip's frame) and the truth."""

    name: str
    clips: list[str]
    rows: pd.DataFrame  # bench_teams InputData rows of the game
    tracklets: pd.DataFrame
    teams: pd.DataFrame
    calibration: pd.DataFrame
    ball_image: pd.DataFrame
    people: pd.DataFrame  # GSR people with a pitch position (corner origin), gframe
    balls: pd.DataFrame  # GSR balls: gframe, cx, cy, d, pitch_x, pitch_y


def _load_yaml(config: str, workspace: Path, kind: str) -> tuple[str, Mapping[str, Any]]:
    import yaml

    from bfcv.workspace import config_path

    path = config_path(config, workspace)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, Mapping) or set(raw) != {kind}:
        raise EngineError(f"{path}: not an {kind} config")
    return path.stem, raw[kind]


def engine_stages(cfg: BenchConfig, workspace: Path) -> Mapping[str, Any]:
    _, raw = _load_yaml(cfg.engine_config, workspace, "engine_run")
    stages = raw["stages"]
    for s in ("teams", "calibrate", "ball"):
        if s not in stages:
            raise EngineError(f"{cfg.engine_config}: no {s} stage")
    return stages


def gsr_balls(split_dir: Path, clips: Sequence[str]) -> pd.DataFrame:
    """Every labelled GSR ball: ``clip``, ``frame``, image centre and size, and its
    ``bbox_pitch`` bottom middle at the corner origin."""
    out = []
    for clip in clips:
        labels = json.loads((split_dir / clip / bench_detection.LABELS_FILE).read_text())
        frame_of = {
            str(im["image_id"]): int(Path(im["file_name"]).stem)
            for im in labels["images"]
            if im.get("is_labeled", False)
        }
        for a in labels["annotations"]:
            if bench_detection.GSR_CLASSES.get(a.get("category_id")) != bench_detection.BALL:
                continue
            f, box, p = (
                frame_of.get(str(a.get("image_id"))),
                a.get("bbox_image"),
                a.get("bbox_pitch") or {},
            )
            if f is None or not box:
                continue
            px, py = p.get("x_bottom_middle"), p.get("y_bottom_middle")
            out.append(
                [clip, f, box["x"] + box["w"] / 2, box["y"] + box["h"] / 2,
                 max(box["w"], box["h"]),
                 math.nan if px is None else px + PITCH_HALF[0],
                 math.nan if py is None else py + PITCH_HALF[1]]
            )  # fmt: skip
    cols = ["clip", "frame", "cx", "cy", "d", "pitch_x", "pitch_y"]
    return pd.DataFrame(out, columns=cols).drop_duplicates(["clip", "frame"])


def clip_calibration(
    ci: bench_calibration.ClipInput, rule: calibrate.RuleParams, fps: float
) -> pd.DataFrame:
    """The calibration stage on one GSR clip: ``frame`` (the clip's), ``valid``, H."""
    c = bench_calibration.run_config(ci, rule, rule.key_step(fps))
    h = c.h.reshape(-1, 9)
    out = pd.DataFrame(h, columns=list(calibrate.schema.H_COLUMNS))
    out.insert(0, "frame", np.arange(1, len(h) + 1))
    out.insert(1, "valid", c.valid)
    return out


def load_games(
    cfg: BenchConfig, workspace: Path, gsr_dir: Path, pool: Any, log: Callable[[str], None]
) -> tuple[list[Game], Mapping[str, Any], bench_tracking.Labels]:
    """Every input of every game (module docstring); the card's input part."""
    _, raw_t = _load_yaml(cfg.upstream["teams"], workspace, bench_teams.KIND)
    tcfg = bench_teams.BenchConfig.from_dict(cfg.upstream["teams"], raw_t)
    _, raw_c = _load_yaml(cfg.upstream["calibration"], workspace, bench_calibration.KIND)
    ccfg = bench_calibration.BenchConfig.from_dict(cfg.upstream["calibration"], raw_c)
    if tcfg.dataset != cfg.dataset or ccfg.dataset != cfg.dataset:
        raise EngineError(f"{cfg.name}: the upstream benchmarks read another dataset")
    stages = engine_stages(cfg, workspace)
    split = gsr_dir / cfg.dataset
    truth = bench_detection.load_truth(split, 1)
    frames_sha = bench_detection.frames_sha256(truth)
    labels = bench_tracking.load_labels(split)
    info = bench_teams.clip_info(split)
    ident = bench_teams.team_identity(split, labels, info, tcfg.frames_per_clip, tcfg.checked)
    tparams = teams.TeamParams.from_dict(stages["teams"])
    data = bench_teams.load_input(
        tcfg.primary, tcfg, workspace, split, labels, info, ident, frames_sha,
        list(tparams.kinds), pool, log,
    )  # fmt: skip
    # Calibration per clip.
    truths = bench_calibration.clip_truths(labels, ccfg.min_people)
    fits = bench_calibration.run_fits(ccfg, workspace, split, truths, log)
    m_rows, m_card = bench_ball.motion_for(ccfg.motion_config, ccfg.motion_arm, workspace,
                                           gsr_dir, log)  # fmt: skip
    m_by_clip = {c: g for c, g in m_rows.groupby("clip", sort=False)}
    rule = calibrate.RuleParams.from_dict(stages["calibrate"])
    calib = {
        c: clip_calibration(
            bench_calibration.clip_input(
                truths[c], m_by_clip[c], fits[("every", c)], m_card["size"][c], cfg.fps
            ),
            rule,
            cfg.fps,
        )
        for c in sorted(truths)
    }
    # Ball per clip, the engine's ball block on S2's cached ball boxes.
    det = tcfg.detectors[tcfg.primary]
    key_in = bench_detection.arm_key(det, frames_sha)
    pred_path, _ = bench_detection.cache_paths(
        workspace / tcfg.detections_dir, tcfg.primary, key_in
    )
    gsr, _ = bench_ball.load_gsr(split)
    ball_rows, ball_s = bench_ball.cached_ball(
        dict(stages["ball"]), bench_ball.ball_input(pd.read_parquet(pred_path)), gsr, None,
        key_in, workspace / cfg.out_dir / "ball", cfg.fps, pool,
    )  # fmt: skip
    balls = gsr_balls(split, sorted(truths))
    clip_idx = {c: i for i, c in enumerate(sorted(info["clip"]))}
    shot_of = bench_teams.game_shots(info)

    def gframe(clip: pd.Series, frame: pd.Series) -> np.ndarray:
        return clip.map(clip_idx).to_numpy(np.int64) * 1_000_000 + frame.to_numpy(np.int64)

    games = []
    people = labels.people.dropna(subset=["pitch_x", "pitch_y"])
    for game, g in info.sort_values(["game", "half", "start_s"]).groupby("game", sort=True):
        clips = g["clip"].tolist()
        rows = data.rows[data.rows["game"] == game]
        tl = pd.DataFrame(
            {
                "frame": rows["gframe"].to_numpy(np.int64),
                "shot_id": rows["clip"].map(shot_of).to_numpy(np.int64),
                "track_id": rows["track_id"].to_numpy(np.int64),
                "det_id": rows["det_id"].to_numpy(np.int64),
                **{c: rows[c].to_numpy(np.float64) for c in BOX},
                "foot_x_px": ((rows["x1_px"] + rows["x2_px"]) / 2).to_numpy(np.float64),
                "foot_y_px": rows["y2_px"].to_numpy(np.float64),
                "score_raw": rows["score_raw"].to_numpy(np.float64),
            }
        )
        fit, extra = bench_teams.fit_run(data, game, tparams)
        lab = bench_teams.label_run(data, game, fit, extra, tparams)
        cal = pd.concat(
            [calib[c].assign(frame=clip_idx[c] * 1_000_000 + calib[c]["frame"]) for c in clips],
            ignore_index=True,
        )
        b = ball_rows[ball_rows["clip"].isin(clips)]
        bi = pd.DataFrame(
            {
                "frame": gframe(b["clip"], b["frame"]),
                "source_frame": b["frame"].to_numpy(np.int64) - 1,
                "t_s": (b["frame"].to_numpy(np.float64) - 1) / cfg.fps,
                "shot_id": b["clip"].map(shot_of).to_numpy(np.int64),
                "x_px": b["x_px"].to_numpy(np.float64),
                "y_px": b["y_px"].to_numpy(np.float64),
                "diameter_px": b["diameter_px"].to_numpy(np.float64),
                "ball_state": b["ball_state"].astype(str).to_numpy(),
                "det_id": b["det_id"].astype("Int64").to_numpy(),
                "score_raw": b["score_raw"].to_numpy(np.float64),
            }
        )
        p = people[people["clip"].isin(clips)]
        gp = p.assign(
            gframe=gframe(p["clip"], p["frame"]),
            gx=p["pitch_x"].to_numpy() + PITCH_HALF[0],
            gy=p["pitch_y"].to_numpy() + PITCH_HALF[1],
        )
        gb = balls[balls["clip"].isin(clips)]
        gb = gb.assign(gframe=gframe(gb["clip"], gb["frame"]))
        games.append(Game(str(game), clips, rows, tl, lab, cal, bi, gp, gb))
    card = {
        "features_key": data.key,
        "ball_seconds": ball_s,
        "tracklets": int(data.rows["track_id"].nunique()),
        "frames": int(len(labels.frames)),
    }
    return games, card, labels


# ---------------------------------------------------------------------------------------
# One configuration on one game


@dataclass
class Score:
    """What one configuration gives on one game, in a form that pools."""

    team: Counter = field(default_factory=Counter)
    pos: Counter = field(default_factory=Counter)
    err: dict[str, list[float]] = field(default_factory=lambda: {"observed": [],
                                                                 "interpolated": []})  # fmt: skip
    speed_err: list[float] = field(default_factory=list)
    vec_err: list[float] = field(default_factory=list)
    ball: Counter = field(default_factory=Counter)
    ball_err: dict[str, list[float]] = field(default_factory=lambda: {"observed": [],
                                                                      "bridged": []})  # fmt: skip
    ball_speed_err: list[float] = field(default_factory=list)
    size_ratio: list[float] = field(default_factory=list)
    ident: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0


def pool_scores(scores: Sequence[Score]) -> Score:
    out = Score()
    for s in scores:
        out.team.update(s.team)
        out.pos.update(s.pos)
        out.ball.update(s.ball)
        for k in out.err:
            out.err[k] += s.err[k]
        for k in out.ball_err:
            out.ball_err[k] += s.ball_err[k]
        out.speed_err += s.speed_err
        out.vec_err += s.vec_err
        out.ball_speed_err += s.ball_speed_err
        out.size_ratio += s.size_ratio
        out.ident += s.ident
        out.seconds += s.seconds
    return out


def tracklet_labels(people: pd.DataFrame) -> pd.DataFrame:
    """Per tracklet, its team, role and reason in the assembled rows (as ``tracklet_teams``
    for ``bench_teams.score_run``)."""
    obs = people[people["pos_source"] == "observed"]
    g = obs.groupby("track_id", sort=True)
    return pd.DataFrame(
        {
            "team": g["team"].first(),
            "role": g["role"].first(),
            "reason": g["team_reason"].first(),
        }
    ).reset_index()


def match_frames(gt: pd.DataFrame, own: pd.DataFrame, iou: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matches per ``gframe`` at IoU ``iou`` (most overlap): indices into
    ``gt`` and ``own`` (positional)."""
    gi_all, oi_all = [], []
    g_box, o_box = gt[BOX].to_numpy(np.float64), own[BOX].to_numpy(np.float64)
    o_at = {int(f): idx for f, idx in own.groupby("gframe", sort=False).indices.items()}
    for f, gi in gt.groupby("gframe", sort=False).indices.items():
        oi = o_at.get(int(f))
        if oi is None:
            continue
        sim = bench_tracking.iou_matrix(g_box[gi], o_box[oi])
        r, c = linear_sum_assignment(-sim)
        ok = sim[r, c] >= iou - 1e-9
        gi_all.append(gi[r[ok]])
        oi_all.append(oi[c[ok]])
    if not gi_all:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(gi_all), np.concatenate(oi_all)


def reference_velocity(
    df: pd.DataFrame, key: Sequence[str], x: str, y: str, window_s: float, fps: float
) -> np.ndarray:
    """(N, 2) m/s per row by the stage's estimator over ``key`` groups (no speed cap)."""
    out = np.full((len(df), 2), np.nan)
    half = max(1, round(window_s * fps / 2))
    frame = df["frame"].to_numpy(np.int64)
    xy = df[[x, y]].to_numpy(np.float64)
    for _, idx in df.groupby(list(key), sort=False).indices.items():
        out[idx] = assemble.window_velocity(frame[idx], xy[idx], fps, half, 3, math.inf)
    return out


def score_people(game: Game, people: pd.DataFrame, cfg: BenchConfig) -> Score:
    s = Score()
    lab = tracklet_labels(people)
    c = bench_teams.score_run(game.rows, lab)
    s.team.update(c.counts)
    # False keepers: field rows matched to a GSR player whose tracklet has role goalkeeper.
    r = game.rows[game.rows["kept"]]
    role = r["track_id"].map(lab.set_index("track_id")["role"]).to_numpy()
    field_ = (r["gt_id"].to_numpy() >= 0) & (r["gt_cls"].to_numpy() == "player")
    field_ &= r["gt_team"].to_numpy() >= 0
    s.team["false_keeper"] = int((field_ & (role == "goalkeeper")).sum())
    # Positions over GSR rows on frames with a valid calibration.
    valid = set(game.calibration.loc[game.calibration["valid"], "frame"].astype(int))
    gt = game.people[game.people["gframe"].isin(valid)].reset_index(drop=True)
    own = people[people["pitch_x_m"].notna()].rename(columns={"frame": "gframe"})
    own = own.reset_index(drop=True)
    gi, oi = match_frames(gt, own, cfg.match_iou)
    err = np.hypot(
        own["pitch_x_m"].to_numpy()[oi] - gt["gx"].to_numpy()[gi],
        own["pitch_y_m"].to_numpy()[oi] - gt["gy"].to_numpy()[gi],
    )
    src = own["pos_source"].to_numpy()[oi]
    s.pos.update(
        n=len(gt),
        n_all=int(len(game.people)),
        matched=len(gi),
        good=int((err <= cfg.good_m).sum()),
        wrong=int((err > cfg.good_m).sum()),
        own_rows=len(own),
        own_interpolated=int((own["pos_source"] == "interpolated").sum()),
    )
    for k in s.err:
        s.err[k] = err[src == k].tolist()
    # Velocity on matched rows against GSR's reference.
    ref = reference_velocity(
        gt.assign(frame=gt["gframe"]), ["clip", "gt_id"], "gx", "gy",
        cfg.reference["people"], cfg.fps,
    )  # fmt: skip
    vo = own[["vx_mps", "vy_mps"]].to_numpy(np.float64)[oi]
    vr = ref[gi]
    ok = np.isfinite(vo).all(axis=1) & np.isfinite(vr).all(axis=1)
    s.speed_err = np.abs(np.hypot(*vo[ok].T) - np.hypot(*vr[ok].T)).tolist()
    s.vec_err = np.hypot(*(vo[ok] - vr[ok]).T).tolist()
    speed = np.hypot(own["vx_mps"], own["vy_mps"]).to_numpy()
    s.pos["vel_rows"] = int(np.isfinite(speed).sum())
    s.pos["vel_over"] = int((speed > cfg.implausible_mps["people"]).sum())
    return s


def score_ball(game: Game, ball: pd.DataFrame, cfg: BenchConfig) -> Score:
    s = Score()
    b = ball.rename(columns={"frame": "gframe"}).merge(
        game.balls[["gframe", "cx", "cy", "d", "pitch_x", "pitch_y", "clip"]],
        on="gframe", how="inner",
    )  # fmt: skip
    have = b["ball_state"] != "missing"
    dist = np.hypot(b["x_px"] - b["cx"], b["y_px"] - b["cy"])
    hit = have & (dist <= b["d"])
    metres = hit & b["pitch_x_m"].notna() & b["pitch_x"].notna()
    err = np.hypot(b["pitch_x_m"] - b["pitch_x"], b["pitch_y_m"] - b["pitch_y"])
    s.ball.update(
        n_gt=len(b),
        have=int(have.sum()),
        hit=int(hit.sum()),
        hit_metres=int(metres.sum()),
        reliable_hits=int((metres & b["projection_reliable"]).sum()),
        off_metres=int((have & ~hit & b["pitch_x_m"].notna()).sum()),
    )
    for k in s.ball_err:
        s.ball_err[k] = err[metres & (b["ball_state"] == k)].tolist()
    s.size_ratio = b.loc[metres, "size_ratio"].dropna().tolist()
    # Velocity against GSR's ball per clip (frames with a ball position only).
    gb = game.balls.dropna(subset=["pitch_x"]).reset_index(drop=True)
    ref = reference_velocity(
        gb.assign(frame=gb["gframe"]), ["clip"], "pitch_x", "pitch_y", cfg.reference["ball"],
        cfg.fps,
    )  # fmt: skip
    rv = pd.DataFrame({"gframe": gb["gframe"], "rvx": ref[:, 0], "rvy": ref[:, 1]})
    m = b[metres].merge(rv, on="gframe")
    vo, vr = m[["vx_mps", "vy_mps"]].to_numpy(np.float64), m[["rvx", "rvy"]].to_numpy(np.float64)
    ok = np.isfinite(vo).all(axis=1) & np.isfinite(vr).all(axis=1)
    s.ball_speed_err = np.abs(np.hypot(*vo[ok].T) - np.hypot(*vr[ok].T)).tolist()
    # Implausible ball speed over all rows with metres, uncapped.
    allb = ball[ball["pitch_x_m"].notna()]
    v = reference_velocity(allb, ["shot_id"], "pitch_x_m", "pitch_y_m", cfg.reference["ball"],
                           cfg.fps)  # fmt: skip
    speed = np.hypot(*v.T)
    s.ball["metres_rows"] = len(allb)
    s.ball["speed_rows"] = int(np.isfinite(speed).sum())
    s.ball["speed_over"] = int((speed > cfg.implausible_mps["ball"]).sum())
    s.ball["unreliable_rows"] = int((~allb["projection_reliable"]).sum())
    return s


def run_game(
    game: Game, params: assemble.AssembleParams, cfg: BenchConfig, ball: bool
) -> tuple[Score, pd.DataFrame]:
    start = time.perf_counter()
    shot_type = dict.fromkeys(game.tracklets["shot_id"].unique().tolist(), "main_wide")
    people = assemble.assemble_people(
        game.tracklets, game.teams, game.calibration, shot_type, params, cfg.fps, PITCH
    )
    seconds = time.perf_counter() - start
    s = score_people(game, people, cfg)
    if ball:
        start = time.perf_counter()
        b = assemble.ball_table("bench", game.ball_image, game.calibration, params, cfg.fps)
        seconds += time.perf_counter() - start
        bs = score_ball(game, b, cfg)
        s.ball, s.ball_err, s.ball_speed_err, s.size_ratio = (
            bs.ball, bs.ball_err, bs.ball_speed_err, bs.size_ratio,
        )  # fmt: skip
    s.seconds = seconds
    return s, people


# ---------------------------------------------------------------------------------------
# Identity (section 5.2's scoring on observed rows)


@dataclass(frozen=True)
class _IdentTask:
    labels: bench_tracking.Labels
    pred: pd.DataFrame
    ids: Mapping[int, int] | None
    tc: Any


def _ident_task(task: _IdentTask) -> dict[str, Any]:
    data = bench_tracking.prepare_clip(task.labels, task.pred, task.ids, task.tc)
    return bench_tracking.score_clip(data, task.tc.match_iou)


def identity_scores(
    game: Game,
    people: pd.DataFrame,
    labels: bench_tracking.Labels,
    tc: Any,
    pool: Any,
    linked: bool,
) -> list[dict[str, Any]]:
    rows = game.rows
    ids = None
    if linked:
        obs = people[people["pos_source"] == "observed"]
        ids = dict(zip(obs["track_id"].astype(int), obs["assembled"].astype(int), strict=False))
    tasks = []
    for clip in game.clips:
        r = rows[rows["clip"] == clip][["frame", "track_id", *BOX]]
        own = None if ids is None else {t: ids[t] for t in r["track_id"].unique().tolist()}
        tasks.append(_IdentTask(labels.clip(clip), r, own, tc))
    return list(pool.map(_ident_task, tasks)) if pool else [_ident_task(t) for t in tasks]


# ---------------------------------------------------------------------------------------
# Metrics and selection


def _ratio(a: float, b: float) -> float:
    return a / b if b else math.nan


def _q(x: Sequence[float], q: float) -> float:
    return float(np.quantile(x, q)) if len(x) else math.nan


def metrics(s: Score, cfg: BenchConfig, fps: float) -> dict[str, float]:
    t, p, b = s.team, s.pos, s.ball
    w = cfg.wrong_weight
    n = t["n_field"]
    correct, assigned = t["field_correct"], t["field_assigned"]
    kc, ka, nk = t["keeper_correct"], t["keeper_assigned"], t["n_keeper"]
    err_all = s.err["observed"] + s.err["interpolated"]
    out = {
        "U": _ratio(correct - w * (assigned - correct), n),
        "accuracy": _ratio(correct, assigned),
        "coverage": _ratio(assigned, n),
        "unknown": _ratio(t["field_unknown"], n),
        "keeper_rows": float(nk),
        "keeper_role": _ratio(t["keeper_role"], nk),
        "keeper_correct": _ratio(kc, nk),
        "keeper_wrong": _ratio(ka - kc, nk),
        "keeper_unknown": _ratio(t["keeper_unknown"], nk),
        "keeper_accuracy": _ratio(kc, ka),
        "keeper_U": _ratio(kc - w * (ka - kc), nk),
        "false_keeper": _ratio(t["false_keeper"], n),
        "U_pos": _ratio(p["good"] - w * p["wrong"], p["n"]),
        "pos_coverage": _ratio(p["matched"], p["n"]),
        "pos_valid_share": _ratio(p["n"], p["n_all"]),
        "pos_error_median_m": float(np.median(err_all)) if err_all else math.nan,
        "pos_error_p90_m": _q(err_all, 0.9),
        "pos_over2": _ratio(sum(e > cfg.good_m for e in err_all), len(err_all)),
        "pos_interpolated_matched": float(len(s.err["interpolated"])),
        "pos_interpolated_median_m": float(np.median(s.err["interpolated"]))
        if s.err["interpolated"]
        else math.nan,
        "pos_interpolated_p90_m": _q(s.err["interpolated"], 0.9),
        "own_interpolated_share": _ratio(p["own_interpolated"], p["own_rows"]),
        "speed_err_median_mps": float(np.median(s.speed_err)) if s.speed_err else math.nan,
        "speed_err_p90_mps": _q(s.speed_err, 0.9),
        "vec_err_median_mps": float(np.median(s.vec_err)) if s.vec_err else math.nan,
        "speed_over_share": _ratio(p["vel_over"], p["vel_rows"]),
        "seconds": s.seconds,
    }
    if b:
        be = s.ball_err["observed"] + s.ball_err["bridged"]
        out.update(
            {
                "ball_hit": _ratio(b["hit"], b["n_gt"]),
                "ball_hit_metres": _ratio(b["hit_metres"], b["n_gt"]),
                "ball_err_median_m": float(np.median(be)) if be else math.nan,
                "ball_err_p90_m": _q(be, 0.9),
                "ball_within1": _ratio(sum(e <= 1.0 for e in be), len(be)),
                "ball_within2": _ratio(sum(e <= 2.0 for e in be), len(be)),
                "ball_err_bridged_median_m": float(np.median(s.ball_err["bridged"]))
                if s.ball_err["bridged"]
                else math.nan,
                "ball_bridged_hits": float(len(s.ball_err["bridged"])),
                "ball_speed_err_median_mps": float(np.median(s.ball_speed_err))
                if s.ball_speed_err
                else math.nan,
                "ball_speed_err_p90_mps": _q(s.ball_speed_err, 0.9),
                "ball_speed_over_share": _ratio(b["speed_over"], b["speed_rows"]),
                "ball_unreliable_share": _ratio(b["unreliable_rows"], b["metres_rows"]),
                "ball_reliable_of_hits": _ratio(b["reliable_hits"], b["hit_metres"]),
                "size_ratio_median": float(np.median(s.size_ratio)) if s.size_ratio else math.nan,
                "size_ratio_p90": _q(s.size_ratio, 0.9),
                "size_ratio_over_1p5": _ratio(
                    sum(r > 1.5 for r in s.size_ratio), len(s.size_ratio)
                ),  # fmt: skip
            }
        )
    if s.ident:
        a = bench_tracking.aggregate(s.ident, fps)
        out.update(
            {
                "IDF1": a["IDF1"],
                "HOTA": a["HOTA"],
                "transfers_cross_team_per_min": a["transfers_cross_team_per_min"],
                "transfers_cross_team": a["transfers_cross_team"],
                "switches_in_view_per_min": a["switches_in_view_per_min"],
                "ids_per_person": a["ids_per_person"],
            }
        )
    return out


def logo(
    per_point: Sequence[Mapping[str, Score]],
    games: Sequence[str],
    measure: Callable[[Score], float],
) -> dict[str, int]:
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


def held_out(
    per_point: Sequence[Mapping[str, Score]], choice: Mapping[str, int]
) -> dict[str, Score]:
    out = {g: per_point[i][g] for g, i in choice.items()}
    out[POOLED] = pool_scores(list(out.values()))
    return out


def _rows(variant: str, values: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {"check": "assembly", "variant": variant, "metric": k, "value": float(v)}
        for k, v in values.items()
    ]


def arm_rows(name: str, res: Mapping[str, Score], cfg: BenchConfig,
             choice: Mapping[str, int] | None = None) -> list[dict[str, Any]]:  # fmt: skip
    out = []
    for scope, s in res.items():
        extra = {"grid_point": float(choice[scope])} if choice and scope in choice else {}
        out += _rows(f"{name}/{scope}", {**metrics(s, cfg, cfg.fps), **extra})
    return out


@dataclass(frozen=True)
class BenchResult:
    results: Path
    decisions: Mapping[str, Any]
    rows: tuple[dict[str, Any], ...]


def gate(cfg: BenchConfig, workspace: Path, gsr_dir: Path) -> dict[str, Any]:
    """The registry gate: GSR's footage row (weights are gated by the upstream caches)."""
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
    """Every arm, the selection, results and the card."""
    provenance = gate(cfg, workspace, gsr_dir)
    rows: list[dict[str, Any]] = []
    decisions: dict[str, Any] = {}
    w = cfg.workers
    with ProcessPoolExecutor(w) if w > 1 else bench_tracking._NoPool() as pool:
        games, card, labels = load_games(cfg, workspace, gsr_dir, pool, log)
        names = [g.name for g in games]
        _, raw_t = _load_yaml(cfg.upstream["teams"], workspace, bench_teams.KIND)
        tcfg = bench_teams.BenchConfig.from_dict(cfg.upstream["teams"], raw_t)
        tc = bench_teams._TrackCfg(cfg.fps, tcfg.nominal_height_m, cfg.match_iou,
                                   tcfg.ignore_min_share)  # fmt: skip

        def evaluate(
            change: Mapping[str, Any], ident: bool = False, ball: bool = False
        ) -> tuple[dict[str, Score], dict[str, pd.DataFrame]]:
            p = cfg.params(**change)
            out, people = {}, {}
            for g in games:
                s, ppl = run_game(g, p, cfg, ball)
                if ident:
                    s.ident = identity_scores(g, ppl, labels, tc, pool,
                                              p.linking.mode != "none")  # fmt: skip
                out[g.name], people[g.name] = s, ppl
            return out, people

        def team_u(s: Score) -> float:
            return metrics(s, cfg, cfg.fps)["U"]

        # 1. Linking: L0, then L1 and L2 on their grids, LOGO on team U.
        log("linking: L0")
        l0, _ = evaluate({}, ident=True, ball=True)
        l0_res = held_out([l0], dict.fromkeys(names, 0))
        rows += arm_rows("L0", l0_res, cfg)
        arms = {"L1": "image", "L2": "pitch"}
        link_res: dict[str, dict[str, Score]] = {}
        link_choice: dict[str, dict[str, int]] = {}
        for arm, mode in arms.items():
            pts = [p for p in cfg.linking_points if p["mode"] == mode]
            per = []
            for i, p in enumerate(pts):
                log(f"linking: {arm} point {i + 1}/{len(pts)}")
                per.append(evaluate({"linking": p}, ident=True)[0])
            choice = logo(per, names, team_u)
            link_choice[arm] = choice
            link_res[arm] = held_out(per, choice)
            rows += arm_rows(arm, link_res[arm], cfg, choice)
            for i in range(len(pts)):
                pooled = pool_scores(list(per[i].values()))
                rows += _rows(f"{arm}/grid{i}/{POOLED}", metrics(pooled, cfg, cfg.fps))
        base_m = {k: metrics(v, cfg, cfg.fps) for k, v in l0_res.items()}
        adopted = []
        for arm in arms:
            m = {k: metrics(v, cfg, cfg.fps) for k, v in link_res[arm].items()}
            # At least ``link_u_gain`` pooled and in 2 of 3 games (section 5.7, rule 2).
            need = cfg.selection["link_u_gain"] - 1e-12
            gain = m[POOLED]["U"] - base_m[POOLED]["U"]
            games_up = sum(m[g]["U"] - base_m[g]["U"] >= need for g in names)
            transfers_ok = (
                m[POOLED]["transfers_cross_team_per_min"]
                <= cfg.selection["link_transfer_factor"]
                * base_m[POOLED]["transfers_cross_team_per_min"]
            )
            ok = gain >= need and games_up >= 2 and transfers_ok
            decisions[f"{arm}_adoption"] = {
                "u_gain": gain, "games_up": games_up, "transfers_ok": bool(transfers_ok),
                "adopted": bool(ok),
            }  # fmt: skip
            if ok:
                adopted.append((m[POOLED]["U"], -list(arms).index(arm), arm))
        link_arm = max(adopted)[2] if adopted else "L0"
        decisions["linking"] = link_arm

        def link_change(game: str) -> dict[str, Any]:
            if link_arm == "L0":
                return {}
            pts = [p for p in cfg.linking_points if p["mode"] == arms[link_arm]]
            return {"linking": pts[link_choice[link_arm][game]]}

        decisions["linking_points"] = {g: link_change(g) for g in names}

        def evaluate_per_game(change: Mapping[str, Any], ball: bool = False) -> dict[str, Score]:
            out = {}
            for g in games:
                p = cfg.params(**{**link_change(g.name), **change})
                out[g.name] = run_game(g, p, cfg, ball)[0]
            return out

        # 2. Gap fill on the selected linking, LOGO on U_pos.
        per = []
        for v in cfg.gap_fill_max_s:
            log(f"gap fill: {v} s")
            per.append(evaluate_per_game({"gap_fill_max_s": v}))
        choice = logo(per, names, lambda s: metrics(s, cfg, cfg.fps)["U_pos"])
        rows += arm_rows("gap_fill", held_out(per, choice), cfg, choice)
        for i in range(len(cfg.gap_fill_max_s)):
            rows += _rows(f"gap_fill/grid{i}/{POOLED}",
                          metrics(pool_scores(list(per[i].values())), cfg, cfg.fps))  # fmt: skip
        gap_of = {g: cfg.gap_fill_max_s[i] for g, i in choice.items()}
        decisions["gap_fill_max_s"] = gap_of

        def base_change(game: str) -> dict[str, Any]:
            return {**link_change(game), "gap_fill_max_s": gap_of[game]}

        def evaluate_on_base(change: Mapping[str, Any], ball: bool = False) -> dict[str, Score]:
            out = {}
            for g in games:
                p = cfg.params(**{**base_change(g.name), **change})
                out[g.name] = run_game(g, p, cfg, ball)[0]
            return out

        # 3. Velocity windows, people and ball apart, LOGO on the p90 speed error.
        per = [evaluate_on_base({"velocity": {"window_s": v}}) for v in cfg.velocity_window_s]
        choice = logo(per, names, lambda s: -metrics(s, cfg, cfg.fps)["speed_err_p90_mps"])
        rows += arm_rows("velocity", held_out(per, choice), cfg, choice)
        vel_of = {g: cfg.velocity_window_s[i] for g, i in choice.items()}
        per = [
            evaluate_on_base({"ball_velocity": {"window_s": v}}, ball=True)
            for v in cfg.ball_window_s
        ]
        choice = logo(per, names, lambda s: -metrics(s, cfg, cfg.fps)["ball_speed_err_p90_mps"])
        rows += arm_rows("ball_velocity", held_out(per, choice), cfg, choice)
        ball_vel_of = {g: cfg.ball_window_s[i] for g, i in choice.items()}
        decisions["velocity_window_s"] = vel_of
        decisions["ball_window_s"] = ball_vel_of

        # 4. Keepers: G0 against G3, LOGO on keeper U.
        g0 = evaluate_on_base({})
        g0_res = held_out([g0], dict.fromkeys(names, 0))
        rows += arm_rows("G0", g0_res, cfg)
        per = [
            evaluate_on_base({"keeper": {"rule": "position", "keeper_share": k}})
            for k in cfg.keeper_share
        ]
        choice = logo(per, names, lambda s: metrics(s, cfg, cfg.fps)["keeper_U"])
        g3_res = held_out(per, choice)
        rows += arm_rows("G3", g3_res, cfg, choice)
        a, b = metrics(g3_res[POOLED], cfg, cfg.fps), metrics(g0_res[POOLED], cfg, cfg.fps)
        g3_ok = (
            a["keeper_accuracy"] >= cfg.selection["keeper_accuracy_min"]
            and a["false_keeper"] <= cfg.selection["false_keeper_max"]
            and b["U"] - a["U"] <= cfg.selection["keeper_u_cost"] + 1e-12
        )
        decisions["keeper"] = {
            "rule": "position" if g3_ok else "none",
            "keeper_share": {g: cfg.keeper_share[i] for g, i in choice.items()},
            "keeper_accuracy": a["keeper_accuracy"], "false_keeper": a["false_keeper"],
            "u_cost": b["U"] - a["U"],
        }  # fmt: skip

        # 5. The final configuration, everything measured.
        def final_change(game: str) -> dict[str, Any]:
            ch: dict[str, Any] = {
                **base_change(game),
                "velocity": {"window_s": vel_of[game]},
                "ball_velocity": {"window_s": ball_vel_of[game]},
            }
            if g3_ok:
                ch["keeper"] = {
                    "rule": "position",
                    "keeper_share": decisions["keeper"]["keeper_share"][game],
                }
            return ch

        final = {}
        for g in games:
            p = cfg.params(**final_change(g.name))
            s, ppl = run_game(g, p, cfg, True)
            s.ident = identity_scores(g, ppl, labels, tc, pool, p.linking.mode != "none")
            final[g.name] = s
        rows += arm_rows("final", held_out([final], dict.fromkeys(names, 0)), cfg)
        decisions["final"] = {g: final_change(g) for g in names}
    frames = float(card["frames"])
    rows += _rows(
        "run",
        {
            "peak_rss_mib": peak_rss_mib(),
            "n_frames": frames,
            "n_games": float(len(games)),
            "stage_s_per_10min": sum(s.seconds for s in final.values()) / (frames / cfg.fps) * 600,
        },
    )
    results = write_results(
        results_table(rows, cfg.name, revision), workspace / cfg.results_dir, cfg.name, revision
    )
    out_dir = workspace / cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    full = {
        "config": cfg.name,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "registry": provenance,
        "inputs": card,
        "decisions": decisions,
        "results": str(results.relative_to(workspace)),
    }
    (out_dir / "bench.json").write_text(json.dumps(full, indent=2, default=str) + "\n")
    return BenchResult(results, decisions, tuple(rows))


SUMMARY_METRICS = (
    "U",
    "coverage",
    "keeper_role",
    "keeper_correct",
    "keeper_wrong",
    "false_keeper",
    "IDF1",
    "transfers_cross_team_per_min",
    "U_pos",
    "pos_error_median_m",
    "pos_error_p90_m",
    "speed_err_p90_mps",
    "ball_err_median_m",
    "ball_speed_err_p90_mps",
)


def summary_table(rows: Sequence[Mapping[str, Any]], scope: str = POOLED) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df = df[df["variant"].str.endswith(f"/{scope}") & ~df["variant"].str.contains("/grid")]
    df = df[df["metric"].isin(SUMMARY_METRICS)]
    table = df.pivot_table(index="variant", columns="metric", values="value", aggfunc="first")
    return table[[m for m in SUMMARY_METRICS if m in table.columns]]
