"""Cutting a tracklet where its kit changes team, on SoccerNet GSR (``docs/plans/ACTIVE.md``,
section 5.18, the one follow-up of condition E).

The baseline is one detector and one tracker point of a pipeline benchmark config, scored
as ``bench_pipeline`` does. Each point of ``evidence_s`` then cuts tracklets by the rule of
``teams`` (crops every ``every_s`` seconds, ``kit_scores``, ``change_points``), places the
parts in the run's own fit and scores the assembled result the same way. Tracklets the
detector calls a referee or a goalkeeper are never cut, and crops the sampler flags as too
small or occluded carry no evidence.

Selection: leave one game out on team U pooled over the other games, the larger
``evidence_s`` on a tie. Adopted when the held-out impurity ceiling falls pooled and team U
and U_pt rise in every game. Impurity can only fall when a tracklet is cut, so the two U's
decide. ``cut_truth`` says how many cuts separate two teams in GSR's truth; it is reported,
not judged.

Leakage: the detector, the tracker and the teams stage were chosen on this split too. The
test split is not read here.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.engine import assemble, bench_teams, bench_tracking, teams
from bfcv.engine import bench_pipeline as bp
from bfcv.engine.run import EngineError
from bfcv.eval.results import Revision, machine_id, results_table, write_results

KIND = "engine_bench_team_split"
POOLED = bp.POOLED
BASE = "base"
KEYS = frozenset(
    {"pipeline", "out_dir", "every_s", "evidence_s", "feature_processes", "feature_threads"}
)
COUNTS = ("cuts", "right", "same_team", "unmatched")


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_team_split`` config (module docstring)."""

    name: str
    pipeline: str
    out_dir: str
    every_s: float
    evidence_s: tuple[float, ...]
    feature_processes: int
    feature_threads: int

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(KEYS - set(d)), sorted(set(d) - KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        grid = tuple(float(v) for v in d["evidence_s"])
        if not grid:
            raise EngineError(f"{name}: evidence_s needs at least one value")
        if list(grid) != sorted(set(grid), reverse=True):
            raise EngineError(f"{name}: evidence_s must fall, fewest cuts first")
        cfg = cls(
            name=name,
            pipeline=str(d["pipeline"]),
            out_dir=str(d["out_dir"]),
            every_s=float(d["every_s"]),
            evidence_s=grid,
            feature_processes=int(d["feature_processes"]),
            feature_threads=int(d["feature_threads"]),
        )
        cfg.points()
        return cfg

    def points(self) -> list[teams.SplitParams]:
        return [teams.SplitParams(e, self.every_s) for e in self.evidence_s]


# ---------------------------------------------------------------------------------------
# One game


@dataclass(frozen=True)
class Cut:
    """``track_id``: every row's id after the cuts; ``labels``: ``teams.label``'s table of
    tracklets and parts; ``cuts``: per cut tracklet the first frames of its later parts;
    ``parent``: each new id's tracklet."""

    track_id: np.ndarray
    labels: pd.DataFrame
    cuts: dict[int, list[int]]
    parent: dict[int, int]


def split_game(
    rows: pd.DataFrame,
    cands: pd.DataFrame,
    feats: Mapping[str, np.ndarray],
    fit: teams.Fit,
    info: pd.DataFrame,
    n_crops: np.ndarray,
    params: teams.TeamParams,
    split: teams.SplitParams,
    next_id: int,
) -> Cut:
    """Cut one run's tracklets (module docstring).

    Args:
        rows: ``track_id``, ``frame``; a tracklet's frames are unique.
        cands, feats: the dense crops (``teams.split_candidates``) and their features.
        info: ``track_id``, ``role``, in the fit's order, with ``n_crops`` of the fit.
    """
    role = dict(zip(info["track_id"].astype(int), info["role"], strict=True))
    x = teams.crop_vectors(feats, params)
    clear = cands["usable"].to_numpy(bool) & ~cands["occluded"].to_numpy(bool)
    clear &= ~np.isnan(x).any(axis=1)
    frames = cands["frame"].to_numpy(np.int64)
    cuts: dict[int, list[int]] = {}
    for t, idx in cands.groupby("track_id", sort=True).indices.items():
        if role[int(t)] in ("referee", "goalkeeper"):
            continue
        own = idx[clear[idx]]
        if len(own) < 2:
            continue
        own = own[np.argsort(frames[own])]
        points = teams.change_points(teams.kit_scores(fit, x[own]), split)
        if points:
            cuts[int(t)] = teams.cut_frames(frames[own], points)
    ids, parent = teams.cut_ids(rows["track_id"], rows["frame"], cuts, next_id)
    roles = info["role"].tolist()
    if not cuts:
        return Cut(ids, teams.label(fit, roles, n_crops, params), cuts, parent)
    mine = cands["track_id"].isin(cuts).to_numpy()
    part = cands[mine].reset_index(drop=True)
    part["track_id"], _ = teams.cut_ids(part["track_id"], part["frame"], cuts, next_id)
    part_id, part_x, part_n = teams.tracklet_features(
        part, {k: v[mine] for k, v in feats.items()}, params
    )
    placed = teams.place_parts(fit, part_id, part_x)
    n_of = {**dict(zip(info["track_id"].astype(int), n_crops, strict=True)),
            **dict(zip(part_id.tolist(), part_n, strict=True))}  # fmt: skip
    all_ids = placed.track_id.tolist()
    labels = teams.label(
        placed,
        [role[parent.get(t, t)] for t in all_ids],
        np.array([n_of[t] for t in all_ids], dtype=np.int64),
        params,
    )
    return Cut(ids, labels, cuts, parent)


def cut_truth(rows: pd.DataFrame, cuts: Mapping[int, Sequence[int]]) -> Counter:
    """Per cut, the truth's majority team in the part before it and the part after it:
    ``right`` when they differ, ``same_team`` when they agree, ``unmatched`` when a part has
    no matched player. ``rows``: ``track_id``, ``frame``, ``gt_team`` (0, 1, else none)."""
    out: Counter = Counter(cuts=0, right=0, same_team=0, unmatched=0)
    by_track = rows[rows["track_id"].isin(cuts)].groupby("track_id")
    for t, r in by_track:
        part = np.searchsorted(sorted(cuts[int(t)]), r["frame"].to_numpy(), side="right")
        team = r["gt_team"].to_numpy()
        known = team >= 0
        side = []
        for k in range(len(cuts[int(t)]) + 1):
            own = team[known & (part == k)]
            side.append(int(np.bincount(own, minlength=2).argmax()) if len(own) else -1)
        for a, b in zip(side[:-1], side[1:], strict=True):
            out["cuts"] += 1
            out["unmatched" if min(a, b) < 0 else "right" if a != b else "same_team"] += 1
    return out


def adopted(
    base: Mapping[str, Mapping[str, float]],
    arm: Mapping[str, Mapping[str, float]],
    games: Sequence[str],
) -> dict[str, Any]:
    """The rule fixed in section 5.18 (module docstring)."""
    change = {m: {g: arm[g][m] - base[g][m] for g in games} for m in ("U", "U_pt")}
    impurity = arm[POOLED]["impurity_ceiling"] - base[POOLED]["impurity_ceiling"]
    ok = impurity < -1e-12 and all(v > 1e-12 for per in change.values() for v in per.values())
    return {"impurity_change": impurity, "change": change, "adopted": bool(ok)}


# ---------------------------------------------------------------------------------------
# The benchmark


def _game_features(
    rows: pd.DataFrame, split_dir: Path, params: teams.TeamParams, dense: teams.SplitParams,
    fps: float, key: str, out_dir: Path, threads: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, float]]:  # fmt: skip
    """One game's dense crops and features, cached; runs in its own process."""
    if "dinov2" in params.kinds:
        import torch

        torch.set_num_threads(threads)
    sampler = functools.partial(teams.split_candidates, split=dense, fps=fps)
    return bench_teams.cached_features(
        rows, split_dir, params, list(params.kinds), key, out_dir,
        functools.partial(print, flush=True), sampler,
    )  # fmt: skip


def _dense_key(data_key: str, game: str, dense: teams.SplitParams, fps: float) -> str:
    text = json.dumps(["split", data_key, game, dataclasses.asdict(dense), fps])
    return hashlib.sha256(text.encode()).hexdigest()


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    gsr_dir: Path,
    revision: Revision,
    log: Callable[[str], None] = print,
) -> bp.BenchResult:
    """The baseline, every grid point, leave one game out and the adoption rule."""
    name, raw = bp._load_yaml(cfg.pipeline, workspace, bp.KIND)
    pcfg = bp.BenchConfig.from_dict(name, raw)
    if len(pcfg.detectors) != 1 or len(pcfg.trackers) != 1:
        raise EngineError(f"{cfg.name}: {cfg.pipeline} must hold one detector and one tracker")
    provenance = bp.gate(pcfg, workspace, gsr_dir)
    det, point = pcfg.detectors[0], pcfg.trackers[pcfg.incumbent][0]
    out_dir = workspace / cfg.out_dir
    rows: list[dict[str, Any]] = []
    pool_cls = ProcessPoolExecutor if pcfg.workers > 1 else lambda _: bench_tracking._NoPool()
    with pool_cls(pcfg.workers) as pool:
        sh = bp.load_shared(pcfg, workspace, gsr_dir, log)
        di = bp.load_detector(pcfg, sh, det, workspace, pool, log)
        params = teams.TeamParams.from_dict(sh.stages["teams"])
        if params.scope != "run" or params.keeper != "none" or params.referee_kit:
            raise EngineError(f"{cfg.name}: cuts need one fit per run and no keeper or kit rule")
        asm = assemble.AssembleParams.from_dict(sh.stages["assemble"])
        tc = bench_teams._TrackCfg(pcfg.fps, sh.tcfg.nominal_height_m, pcfg.match_iou,
                                   sh.tcfg.ignore_min_share)  # fmt: skip
        data = bench_teams.load_input(
            det, dataclasses.replace(sh.tcfg, tracker=dict(point)), workspace, sh.split,
            sh.labels, sh.info, sh.ident, sh.frames_sha, list(params.kinds), pool, log,
        )  # fmt: skip
        games = list(sh.games)
        dense = teams.SplitParams(min(cfg.evidence_s), cfg.every_s)
        with ProcessPoolExecutor(cfg.feature_processes) as fpool:
            jobs = {
                g: fpool.submit(
                    _game_features,
                    data.rows[data.rows["game"] == g],
                    sh.split,
                    params,
                    dense,
                    pcfg.fps,
                    _dense_key(data.key, g, dense, pcfg.fps),
                    out_dir / "features",
                    cfg.feature_threads,
                )  # fmt: skip
                for g in games
            }
            crops = {g: j.result() for g, j in jobs.items()}
        next_id = int(data.rows["track_id"].max()) + 1
        points = cfg.points()
        base: dict[str, bp.Score] = {}
        per: list[dict[str, bp.Score]] = [{} for _ in points]
        truth: list[dict[str, Counter]] = [{} for _ in points]
        cut_rows = []
        for game in games:
            g = bp._game_input(sh, data, di, game, False, pcfg.fps)
            base[game] = bp.score_game(pcfg, sh, di, g, asm, tc, pool)
            fit, (info, n) = bench_teams.fit_run(data, game, params)
            cands, feats, _ = crops[game]
            for i, sp in enumerate(points):
                cut = split_game(g.rows, cands, feats, fit, info, n, params, sp, next_id)
                h = dataclasses.replace(
                    g,
                    rows=g.rows.assign(track_id=cut.track_id),
                    tracklets=g.tracklets.assign(track_id=cut.track_id),
                    teams=cut.labels,
                )
                per[i][game] = bp.score_game(pcfg, sh, di, h, asm, tc, pool)
                truth[i][game] = cut_truth(g.rows, cut.cuts)
                cut_rows += [
                    {"evidence_s": sp.evidence_s, "game": game, "track_id": t, "frame": f}
                    for t, fs in cut.cuts.items()
                    for f in fs
                ]
                log(f"game {game}, evidence {sp.evidence_s} s: {dict(truth[i][game])}")

    def values(s: Mapping[str, bp.Score]) -> dict[str, dict[str, float]]:
        return {k: bp.metrics(v, pcfg, sh.acfg) for k, v in s.items()}

    base[POOLED] = bp.pool_scores([base[g] for g in games])
    for i in range(len(points)):
        per[i][POOLED] = bp.pool_scores([per[i][g] for g in games])
        truth[i][POOLED] = sum((truth[i][g] for g in games), Counter())
    choice = bp.logo(per, games, lambda s: bp.metrics(s, pcfg, sh.acfg)["U"])
    held = bp.held_out(per, choice)
    held_truth = {g: truth[i][g] for g, i in choice.items()}
    held_truth[POOLED] = sum(held_truth.values(), Counter())
    pooled_u = [bp.metrics(p[POOLED], pcfg, sh.acfg)["U"] for p in per]
    best = next(i for i, u in enumerate(pooled_u) if u >= max(pooled_u) - 1e-12)
    m_base, m_held = values(base), values(held)
    decisions = {
        **adopted(m_base, m_held, games),
        "evidence_s": {g: points[i].evidence_s for g, i in choice.items()},
        "evidence_s_all_games": points[best].evidence_s,
    }
    arms = [(BASE, m_base, None), ("split-logo", m_held, held_truth)]
    arms += [(f"split-{sp.evidence_s:g}s", values(per[i]), truth[i]) for i, sp in enumerate(points)]
    for arm, scopes, cuts in arms:
        for scope, m in scopes.items():
            counts = {} if cuts is None else {f"cuts_{k}": float(cuts[scope][k]) for k in COUNTS}
            rows += bp._rows(f"{det}/{arm}/{scope}", {**m, **counts})
    results = write_results(
        results_table(rows, cfg.name, revision), workspace / pcfg.results_dir, cfg.name, revision
    )
    pd.DataFrame(cut_rows, columns=["evidence_s", "game", "track_id", "frame"]).to_csv(
        out_dir / "cuts.csv", index=False
    )
    card = {
        "config": cfg.name,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "registry": provenance,
        "decisions": decisions,
        "feature_seconds": {g: c[2] for g, c in crops.items()},
        "results": str(results.relative_to(workspace)),
    }
    (out_dir / "bench.json").write_text(json.dumps(card, indent=2, default=str) + "\n")
    return bp.BenchResult(results, decisions, tuple(rows))


SUMMARY = ("impurity_ceiling", "U", "accuracy", "coverage", "U_pt", "IDF1",
           "transfers_cross_team_per_min", "cuts_cuts", "cuts_right", "cuts_same_team")  # fmt: skip


def summary_table(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    t = df[df["metric"].isin(SUMMARY)].pivot(index="variant", columns="metric", values="value")
    return t.reindex(index=df["variant"].unique(), columns=[m for m in SUMMARY if m in t.columns])
