"""Ball tracking reliability on SoccerNet GSR (``docs/plans/ACTIVE.md``, step 1.5a and
section 5.4): the ball stage's gap rules, and a sample of positions on frames GSR left
without a ball for adjudication by eye.

Every arm is the step 1.5 chain (S2 boxes, compensation ``none``) on the step 1.5 chain
grid, times the arm's own gap-rule values (``ball.BallParams.gap_fill_max_s`` and
``gap_check_diam``). The gap rules only turn bridged rows missing; observed rows are the
chain's.

Selection (fixed in section 5.4 before any result):

- Utility ``U = hit - off_weight * off``: a wrong position costs possession more than a
  missing one.
- Within an arm, per game (leave one game out): the point with the highest ``U`` on the
  other games pooled, among points with hit at least ``min_hit`` and off at most
  ``max_off`` there; if none, the lowest off. Ties go to the earlier point.
- Between arms, on the held-out results: an arm replaces the first arm (the baseline)
  only if pooled hit is at least ``min_hit`` and off at most ``max_off``, off falls in
  every game and pooled off falls by at least ``min_off_gain``. Among those, the highest
  pooled ``U``; within ``u_tie`` of it, the earlier arm in the config (the simpler).

Metrics (pooled and per game). Those of ``bench_ball.ball_metrics`` (denominators named
there), plus: ``precision`` (hits over positions on labelled frames), ``u``,
``observed_cov`` and ``bridged_cov`` (positions of that state over labelled frames); over
bridged positions on labelled frames, by gap kind (``predicted`` inside a tracklet,
``bridge`` between pieces) and gap length in frames: ``hit_gap_<kind>_<bin>``,
``n_gap_...`` and ``err_gap_..._diam`` (median distance to the nearest labelled ball,
in its diameters); over labelled frames, by whether the labelled ball's centre lies in a
GSR person box (GSR has no visibility flag): ``hit_occ_inside``, ``hit_occ_free``.

Leakage and limits: GSR valid only, the test split is not read; all of it is development
data seen at step 1.5, so nothing here is an independent validation. Results go to
``<results_dir>/<config>__<commit>.parquet``.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from bfcv import registry
from bfcv.engine import ball, bench_ball, bench_detection, bench_tracking
from bfcv.engine.run import EngineError, peak_rss_mib
from bfcv.eval.results import Revision, machine_id, results_table, write_results

KIND = "engine_bench_ball_gaps"
POOLED = "pooled"
GAP_KEYS = ("gap_fill_max_s", "gap_check_diam")

BENCH_KEYS = frozenset(
    {
        "dataset",
        "registry_dir",
        "detections_dir",
        "out_dir",
        "results_dir",
        "fps",
        "workers",
        "detector",
        "speed_motion",
        "ball",
        "arms",
        "selection",
        "size_bins_px",
        "camera_speed_bins_px",
        "gap_bins_frames",
        "lost_run_s",
        "sample",
    }
)
SELECTION_KEYS = frozenset({"min_hit", "max_off", "off_weight", "min_off_gain", "u_tie"})
SAMPLE_KEYS = frozenset({"per_cell_game", "static", "label_gap_s", "static_window_s", "seed"})


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_ball_gaps`` config (module docstring).

    Attributes:
        detector: (name, the detection arm whose cached boxes the chain reads).
        speed_motion: ``config`` and ``arm`` of the ``bench_ball`` motion that gives the
            camera speed (a covariate only).
        points: the chain grid points (stage parameters without the gap keys), in order.
        arms: name to its gap-rule points (``gap_fill_max_s``, ``gap_check_diam``); the
            first arm is the baseline.
    """

    name: str
    dataset: str
    registry_dir: str
    detections_dir: str
    out_dir: str
    results_dir: str
    fps: float
    workers: int
    detector: tuple[str, Mapping[str, Any]]
    speed_motion: Mapping[str, str]
    points: tuple[dict[str, Any], ...]
    arms: Mapping[str, tuple[dict[str, float | None], ...]]
    min_hit: float
    max_off: float
    off_weight: float
    min_off_gain: float
    u_tie: float
    size_bins_px: tuple[float, ...]
    camera_speed_bins_px: tuple[float, ...]
    gap_bins_frames: tuple[int, ...]
    lost_run_s: float
    sample: Mapping[str, float]

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(BENCH_KEYS - set(d)), sorted(set(d) - BENCH_KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        det = d["detector"]
        if not isinstance(det, Mapping) or len(det) != 1:
            raise EngineError(f"{name}: detector names exactly one detection arm")
        det_name, det_params = next(iter(det.items()))
        bench_detection.detect.Arm.from_dict(det_params)
        sm = d["speed_motion"]
        if not isinstance(sm, Mapping) or set(sm) != {"config", "arm"}:
            raise EngineError(f"{name}: speed_motion needs exactly config and arm")
        bl = d["ball"]
        if not isinstance(bl, Mapping) or set(bl) != {"base", "grid"}:
            raise EngineError(f"{name}: ball needs exactly base and grid")
        _, points = bench_tracking._grid(f"{name}: ball", bl)
        arms_raw = d["arms"]
        if not isinstance(arms_raw, Mapping) or not arms_raw:
            raise EngineError(f"{name}: arms must name at least one arm")
        arms: dict[str, tuple[dict[str, float | None], ...]] = {}
        for arm, spec in arms_raw.items():
            if not isinstance(spec, Mapping) or set(spec) != set(GAP_KEYS):
                raise EngineError(f"{name}: arm {arm} needs exactly {list(GAP_KEYS)} (lists)")
            fills, checks = spec["gap_fill_max_s"], spec["gap_check_diam"]
            if (
                not isinstance(fills, list)
                or not isinstance(checks, list)
                or not fills
                or not checks
            ):
                raise EngineError(f"{name}: arm {arm}: gap values are non-empty lists")
            arms[str(arm)] = tuple(
                {"gap_fill_max_s": f, "gap_check_diam": c} for f in fills for c in checks
            )
        for p in points:
            if any(k in p for k in (*GAP_KEYS, "compensation")):
                raise EngineError(f"{name}: gap keys and compensation are set per arm")
            for gp in (g for a in arms.values() for g in a):
                ball.BallParams.from_dict({**p, **gp, "compensation": "none"})
        sel = d["selection"]
        if not isinstance(sel, Mapping) or set(sel) != SELECTION_KEYS:
            raise EngineError(f"{name}: selection needs exactly {sorted(SELECTION_KEYS)}")
        sample = d["sample"]
        if not isinstance(sample, Mapping) or set(sample) != SAMPLE_KEYS:
            raise EngineError(f"{name}: sample needs exactly {sorted(SAMPLE_KEYS)}")
        cfg = cls(
            name=name,
            dataset=str(d["dataset"]),
            registry_dir=str(d["registry_dir"]),
            detections_dir=str(d["detections_dir"]),
            out_dir=str(d["out_dir"]),
            results_dir=str(d["results_dir"]),
            fps=float(d["fps"]),
            workers=int(d["workers"]),
            detector=(str(det_name), dict(det_params)),
            speed_motion={"config": str(sm["config"]), "arm": str(sm["arm"])},
            points=tuple(points),
            arms=arms,
            min_hit=float(sel["min_hit"]),
            max_off=float(sel["max_off"]),
            off_weight=float(sel["off_weight"]),
            min_off_gain=float(sel["min_off_gain"]),
            u_tie=float(sel["u_tie"]),
            size_bins_px=tuple(float(b) for b in d["size_bins_px"]),
            camera_speed_bins_px=tuple(float(b) for b in d["camera_speed_bins_px"]),
            gap_bins_frames=tuple(int(b) for b in d["gap_bins_frames"]),
            lost_run_s=float(d["lost_run_s"]),
            sample={str(k): float(v) for k, v in sample.items()},
        )
        if cfg.fps <= 0 or cfg.workers < 1 or cfg.lost_run_s <= 0:
            raise EngineError(f"{name}: fps and lost_run_s over 0, workers at least 1")
        if not (0 < cfg.min_hit <= 1 and 0 < cfg.max_off <= 1 and cfg.off_weight >= 0):
            raise EngineError(f"{name}: min_hit and max_off in (0, 1], off_weight at least 0")
        for bins in (cfg.size_bins_px, cfg.camera_speed_bins_px, cfg.gap_bins_frames):
            if not bins or list(bins) != sorted(set(bins)):
                raise EngineError(f"{name}: bins must be non-empty and increasing")
        return cfg


# ---------------------------------------------------------------------------------------
# Scoring


@dataclass
class GapCounts:
    """The counts ``bench_ball.BallCounts`` lacks, of one clip or pooled."""

    by_gap: Counter[str] = field(default_factory=Counter)
    hit_by_gap: Counter[str] = field(default_factory=Counter)
    err_by_gap: dict[str, list[float]] = field(default_factory=dict)
    by_occ: Counter[str] = field(default_factory=Counter)
    hit_by_occ: Counter[str] = field(default_factory=Counter)

    def add(self, other: GapCounts) -> None:
        self.by_gap.update(other.by_gap)
        self.hit_by_gap.update(other.hit_by_gap)
        for k, v in other.err_by_gap.items():
            self.err_by_gap.setdefault(k, []).extend(v)
        self.by_occ.update(other.by_occ)
        self.hit_by_occ.update(other.hit_by_occ)


def gap_bin(n: int, edges: Sequence[int]) -> str:
    """``1to2``, ``3to5``, ... for edges ``(2, 5, ...)``; ``over<last>`` above them."""
    lo = 1
    for e in edges:
        if n <= e:
            return f"{lo}to{e}"
        lo = e + 1
    return f"over{edges[-1]}"


def occluded_frames(balls: pd.DataFrame, people: pd.DataFrame) -> set[int]:
    """The frames of one clip where a labelled ball's centre lies inside a GSR person box
    (an occlusion proxy: GSR has no visibility flag)."""
    m = balls.merge(people[["frame", *bench_tracking.BOX]], on="frame")
    inside = (
        (m["x1_px"] <= m["cx"])
        & (m["cx"] <= m["x2_px"])
        & (m["y1_px"] <= m["cy"])
        & (m["cy"] <= m["y2_px"])
    )
    return set(m.loc[inside, "frame"].astype(int).tolist())


def gap_counts(
    rows: pd.DataFrame,
    balls: pd.DataFrame,
    occluded: set[int],
    frames: Sequence[int],
    edges: Sequence[int],
) -> GapCounts:
    """``GapCounts`` of one clip: ``rows`` are the ball stage's (with ``GAP_COLUMNS``),
    ``balls`` the clip's labelled balls, ``occluded`` its ``occluded_frames``."""
    frames = np.asarray(frames, dtype=np.int64)
    pos = rows.set_index("frame").reindex(frames)
    state = pos["ball_state"].fillna("missing").to_numpy()
    x, y = pos["x_px"].to_numpy(np.float64), pos["y_px"].to_numpy(np.float64)
    row_of = {int(f): i for i, f in enumerate(frames)}
    b = balls[balls["frame"].isin(row_of)].copy()
    b["i"] = b["frame"].map(row_of).astype(np.int64)
    b["dist"] = np.hypot(b["cx"] - x[b["i"]], b["cy"] - y[b["i"]])
    b["hit"] = b["dist"] <= b["d"]
    hit_any = b.groupby("i")["hit"].any()
    nearest = b.sort_values(["i", "dist"], na_position="last").drop_duplicates("i")
    nearest = nearest.set_index("i").assign(hit=hit_any)
    c = GapCounts()

    inside = np.isin(frames[nearest.index.to_numpy()], list(occluded))
    have = np.isfinite(x)
    hits = nearest["hit"].to_numpy(bool) & have[nearest.index.to_numpy()]
    for occ, h in zip(np.where(inside, "inside", "free"), hits, strict=True):
        c.by_occ[str(occ)] += 1
        c.hit_by_occ[str(occ)] += int(h)

    kind = pos["gap_kind"].fillna("").to_numpy(object)
    length = pos["gap_frames"].fillna(0).to_numpy(np.int64)
    for i, r in nearest.iterrows():
        k = int(i)
        if state[k] != "bridged":
            continue
        label = f"{kind[k]}_{gap_bin(int(length[k]), edges)}"
        c.by_gap[label] += 1
        c.hit_by_gap[label] += int(bool(r["hit"]))
        c.err_by_gap.setdefault(label, []).append(float(r["dist"] / r["d"]))
    return c


@dataclass
class Counts:
    """One arm point's counts of one clip, or pooled."""

    ball: bench_ball.BallCounts = field(default_factory=bench_ball.BallCounts)
    gaps: GapCounts = field(default_factory=GapCounts)

    def add(self, other: Counts) -> None:
        self.ball.add(other.ball)
        self.gaps.add(other.gaps)


def _ratio(a: float, b: float) -> float:
    return a / b if b else math.nan


def utility(c: bench_ball.BallCounts, off_weight: float) -> float:
    return _ratio(c.hit - off_weight * c.off, c.n_gt)


def metrics(c: Counts, off_weight: float) -> dict[str, float]:
    b = c.ball
    out = bench_ball.ball_metrics(b)
    out.update(
        {
            "precision": _ratio(b.hit, b.hit + b.off),
            "u": utility(b, off_weight),
            "observed_cov": _ratio(b.n_observed, b.n_gt),
            "bridged_cov": _ratio(b.n_bridged, b.n_gt),
            "f1": bench_ball.f1_counts(b),
        }
    )
    for label, n in sorted(c.gaps.by_gap.items()):
        out[f"n_gap_{label}"] = float(n)
        out[f"hit_gap_{label}"] = _ratio(c.gaps.hit_by_gap[label], n)
        out[f"err_gap_{label}_diam"] = float(np.median(c.gaps.err_by_gap[label]))
    for label, n in sorted(c.gaps.by_occ.items()):
        out[f"n_occ_{label}"] = float(n)
        out[f"hit_occ_{label}"] = _ratio(c.gaps.hit_by_occ[label], n)
    return out


def occlusion(gsr: bench_ball.Gsr) -> dict[str, set[int]]:
    """``occluded_frames`` of every clip."""
    people = {c: g for c, g in gsr.people.groupby("clip", sort=False)}
    return {
        str(c): occluded_frames(g, people.get(c, gsr.people.iloc[:0]))
        for c, g in gsr.balls.groupby("clip", sort=False)
    }


def score_clips(
    rows: pd.DataFrame,
    gsr: bench_ball.Gsr,
    speeds: Mapping[str, Mapping[int, float]],
    cfg: BenchConfig,
    max_speed_diamps: float,
    occluded: Mapping[str, set[int]],
) -> dict[str, Counts]:
    """Per clip, the counts of one arm point's rows (``occluded``: ``occlusion(gsr)``)."""
    by_clip = {c: g for c, g in rows.groupby("clip", sort=False)}
    balls = {c: g for c, g in gsr.balls.groupby("clip", sort=False)}
    out = {}
    for clip, g in gsr.frames.groupby("clip", sort=True):
        r = by_clip.get(clip, rows.iloc[:0])
        bl = balls.get(clip, gsr.balls.iloc[:0])
        frames = g["frame"].tolist()
        out[clip] = Counts(
            bench_ball.score_ball(
                r,
                bl,
                frames,
                speeds.get(clip, {}),
                cast(bench_ball.BenchConfig, cfg),  # reads fps and the bins only
                max_speed_diamps,
            ),
            gap_counts(r, bl, occluded.get(clip, set()), frames, cfg.gap_bins_frames),
        )
    return out


# ---------------------------------------------------------------------------------------
# Selection


def _pool(per_clip: Mapping[str, Counts], clips: Sequence[str]) -> Counts:
    out = Counts()
    for c in clips:
        out.add(per_clip[c])
    return out


def logo_choice(
    per_point: Sequence[Mapping[str, Counts]], games: Mapping[str, Sequence[str]], cfg: BenchConfig
) -> dict[str, int]:
    """Per game, the point chosen on the other games (module docstring)."""
    if len(games) < 2:
        raise EngineError("leave one game out needs at least two games")
    out = {}
    for game in games:
        others = [c for g, clips in games.items() if g != game for c in clips]
        pooled = [_pool(p, others).ball for p in per_point]
        hit = [_ratio(c.hit, c.n_gt) for c in pooled]
        off = [_ratio(c.off, c.n_gt) for c in pooled]
        u = [utility(c, cfg.off_weight) for c in pooled]
        meets = [
            i
            for i in range(len(pooled))
            if hit[i] >= cfg.min_hit - 1e-12 and off[i] <= cfg.max_off + 1e-12
        ]
        if meets:
            out[game] = max(meets, key=lambda i: (u[i], -i))
        else:
            out[game] = min(range(len(off)), key=lambda i: (off[i], i))
    return out


def held_out(
    per_point: Sequence[Mapping[str, Counts]],
    choice: Mapping[str, int],
    games: Mapping[str, Sequence[str]],
    off_weight: float,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    pooled = Counts()
    for game, clips in games.items():
        c = _pool(per_point[choice[game]], clips)
        pooled.add(c)
        out[game] = {**metrics(c, off_weight), "grid_point": float(choice[game])}
    out[POOLED] = metrics(pooled, off_weight)
    return out


def recommend(
    results: Mapping[str, Mapping[str, Mapping[str, float]]],
    games: Sequence[str],
    cfg: BenchConfig,
) -> tuple[str, dict[str, str]]:
    """The arm the between-arm rule picks (module docstring), and why each other arm
    did or did not qualify."""
    names = list(results)
    base = names[0]
    b = results[base]
    why: dict[str, str] = {}
    qualified = []
    for arm in names[1:]:
        r = results[arm]
        reasons = []
        if r[POOLED]["hit"] < cfg.min_hit:
            reasons.append(f"hit {r[POOLED]['hit']:.3f} under {cfg.min_hit}")
        if r[POOLED]["off"] > cfg.max_off:
            reasons.append(f"off {r[POOLED]['off']:.3f} over {cfg.max_off}")
        worse = [g for g in games if not r[g]["off"] < b[g]["off"]]
        if worse:
            reasons.append(f"off not lower in game(s) {', '.join(worse)}")
        gain = b[POOLED]["off"] - r[POOLED]["off"]
        if gain < cfg.min_off_gain - 1e-12:
            reasons.append(f"off gain {gain:.3f} under {cfg.min_off_gain}")
        why[arm] = "; ".join(reasons) or "qualifies"
        if not reasons:
            qualified.append(arm)
    if not qualified:
        return base, why
    best = max(results[a][POOLED]["u"] for a in qualified)
    for arm in qualified:  # config order: the simpler first
        if results[arm][POOLED]["u"] >= best - cfg.u_tie - 1e-12:
            return arm, why
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------------------
# Frames without a GSR ball: the adjudication sample


UNLABELLED_COLUMNS = [
    "clip",
    "game",
    "frame",
    "path",
    "x_px",
    "y_px",
    "diameter_px",
    "ball_state",
    "label_gap_frames",
    "long_gap",
    "cam",
    "static",
    "edge_diam",
]


def unlabelled_positions(
    rows: pd.DataFrame,
    gsr: bench_ball.Gsr,
    speeds: Mapping[str, Mapping[int, float]],
    cfg: BenchConfig,
) -> pd.DataFrame:
    """Every frame with a position and no GSR ball, with its strata: ``clip``, ``game``,
    ``frame``, ``path``, ``x_px``, ``y_px``, ``diameter_px``, ``ball_state``,
    ``label_gap_frames`` (the run of frames without a GSR ball it is in), ``long_gap``
    (over ``sample.label_gap_s``), ``cam`` (camera speed bin), ``static`` (the position
    stayed within one diameter on every frame of the previous ``sample.static_window_s``),
    ``edge_diam`` (distance to the GSR ball on the nearest labelled frame, in its
    diameters)."""
    labelled = set(map(tuple, gsr.balls[["clip", "frame"]].drop_duplicates().to_numpy()))
    window = max(1, round(cfg.sample["static_window_s"] * cfg.fps))
    long_frames = cfg.sample["label_gap_s"] * cfg.fps
    balls = gsr.balls.sort_values(["clip", "frame"]).drop_duplicates(["clip", "frame"])
    by_clip_balls = {c: g for c, g in balls.groupby("clip")}
    by_clip_rows = {c: g.set_index("frame") for c, g in rows.groupby("clip")}
    parts = []
    for (clip, game), g in gsr.frames.groupby(["clip", "game"], sort=True):
        r = by_clip_rows.get(clip)
        if r is None:
            continue
        f = g["frame"].to_numpy(np.int64)
        lab = np.array([(clip, int(x)) in labelled for x in f])
        # Runs of unlabelled frames.
        run_len = np.zeros(len(f), np.int64)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], (~lab).astype(np.int8), [0]])))
        for s, e in zip(edges[::2], edges[1::2], strict=True):
            run_len[s:e] = e - s
        pos = r.reindex(f)
        x, y = pos["x_px"].to_numpy(np.float64), pos["y_px"].to_numpy(np.float64)
        d = pos["diameter_px"].to_numpy(np.float64)
        keep = ~lab & np.isfinite(x)
        bl = by_clip_balls.get(clip)
        for k in np.flatnonzero(keep):
            lo = max(0, k - window)
            seg = np.column_stack([x[lo : k + 1], y[lo : k + 1]])
            static = (
                k - lo == window
                and bool(np.isfinite(seg).all())
                and float(np.hypot(*(seg - seg[-1]).T).max()) <= d[k]
            )
            edge = math.nan
            if bl is not None and len(bl):
                j = int(np.argmin(np.abs(bl["frame"].to_numpy() - f[k])))
                nb = bl.iloc[j]
                edge = float(np.hypot(nb["cx"] - x[k], nb["cy"] - y[k]) / nb["d"])
            speed = speeds.get(clip, {}).get(int(f[k]), math.nan)
            parts.append(
                {
                    "clip": clip,
                    "game": str(game),
                    "frame": int(f[k]),
                    "path": str(g["path"].iloc[k]),
                    "x_px": float(x[k]),
                    "y_px": float(y[k]),
                    "diameter_px": float(d[k]),
                    "ball_state": str(pos["ball_state"].iloc[k]),
                    "label_gap_frames": int(run_len[k]),
                    "long_gap": bool(run_len[k] > long_frames),
                    "cam": bench_ball.bin_label(speed, cfg.camera_speed_bins_px, "pxpf"),
                    "static": static,
                    "edge_diam": edge,
                }
            )
    return pd.DataFrame(parts, columns=UNLABELLED_COLUMNS)


def adjudication_sample(pool: pd.DataFrame, cfg: BenchConfig) -> pd.DataFrame:
    """The sample of section 5.4: per cell (state times short or long label gap) and
    game, ``per_cell_game`` frames spread over camera speed bins; then ``static`` frames
    among the static positions not yet drawn, spread over games. Seeded."""
    rng = np.random.default_rng(int(cfg.sample["seed"]))
    per = int(cfg.sample["per_cell_game"])
    picked = []
    for (state, long_gap, _game), g in pool.groupby(["ball_state", "long_gap", "game"], sort=True):
        order = g.iloc[rng.permutation(len(g))]
        # Round robin over camera speed bins, so each bin present is drawn.
        queues = [q for _, q in order.groupby("cam", sort=True)]
        take: list[int] = []
        while len(take) < min(per, len(order)):
            for q in queues:
                left = [i for i in q.index if i not in take]
                if left and len(take) < per:
                    take.append(left[0])
        picked.append(
            pool.loc[take].assign(
                cell=f"{state}_{'long' if long_gap else 'short'}_gap", reason="cell"
            )
        )
    out = pd.concat(picked) if picked else pool.iloc[:0].assign(cell="", reason="")
    rest = pool[pool["static"] & ~pool.index.isin(out.index)]
    n_static = int(cfg.sample["static"])
    if len(rest) and n_static:
        rest = rest.iloc[rng.permutation(len(rest))]
        queues = [q for _, q in rest.groupby("game", sort=True)]
        take = []
        while len(take) < min(n_static, len(rest)):
            for q in queues:
                left = [i for i in q.index if i not in take]
                if left and len(take) < n_static:
                    take.append(left[0])
        st = rest.loc[take]
        out = pd.concat(
            [
                out,
                st.assign(
                    cell=[
                        f"{s}_{'long' if lg else 'short'}_gap"
                        for s, lg in zip(st["ball_state"], st["long_gap"], strict=True)
                    ],
                    reason="static",
                ),
            ]
        )
    out = out.reset_index(drop=True)
    out.insert(0, "sample_id", np.arange(1, len(out) + 1))
    return out


def contact_sheets(sample: pd.DataFrame, out_dir: Path, per_page: int = 16) -> list[Path]:
    """Pages of the sample: per frame, a full-resolution crop around the position and
    the whole frame, both marked, with the strata written on top."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    crop, thumb_w = 216, 384
    tiles = []
    for r in sample.itertuples(index=False):
        img = cv2.imread(r.path)
        if img is None:
            raise EngineError(f"cannot read {r.path}")
        h, w = img.shape[:2]
        cx, cy = int(r.x_px), int(r.y_px)
        rad = max(int(r.diameter_px * 0.9), 6)
        marked = img.copy()
        cv2.circle(marked, (cx, cy), rad, (0, 255, 255), 2)
        x0 = int(np.clip(cx - crop // 2, 0, w - crop))
        y0 = int(np.clip(cy - crop // 2, 0, h - crop))
        c = marked[y0 : y0 + crop, x0 : x0 + crop]
        t = cv2.resize(img, (thumb_w, round(h * thumb_w / w)))
        s = thumb_w / w
        cv2.circle(t, (int(cx * s), int(cy * s)), 9, (0, 255, 255), 2)
        t = cv2.resize(t, (thumb_w, crop)) if t.shape[0] != crop else t
        tile = np.hstack([c, t])
        text = (
            f"#{r.sample_id} g{r.game} {r.ball_state[:3]} gap{r.label_gap_frames} "
            f"{r.cam} {'static ' if r.static else ''}edge {r.edge_diam:.1f}d"
        )
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 16), (0, 0, 0), -1)
        cv2.putText(tile, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(tile)
    pages = []
    for p in range(0, len(tiles), per_page):
        chunk = tiles[p : p + per_page]
        while len(chunk) % 2:
            chunk.append(np.zeros_like(chunk[0]))
        rows = [np.hstack(chunk[i : i + 2]) for i in range(0, len(chunk), 2)]
        path = out_dir / f"page{p // per_page + 1}.jpg"
        cv2.imwrite(str(path), np.vstack(rows))
        pages.append(path)
    return pages


# ---------------------------------------------------------------------------------------
# The run


@dataclass(frozen=True)
class BenchResult:
    results: Path
    rows: tuple[dict[str, Any], ...]
    recommended: str


def gate(cfg: BenchConfig, workspace: Path, gsr_dir: Path) -> dict[str, Any]:
    reg = registry.load_registry(workspace / cfg.registry_dir)
    row = registry.footage_for(gsr_dir / cfg.dataset, gsr_dir, reg, bench_detection.GSR_ROOT)
    registry.require_analysis(row)
    weights = [registry.weights_for(str(cfg.detector[1]["sha256"]).lower(), reg)]
    return registry.provenance([row], weights)


def _rows(variant: str, values: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {"check": "ball_gaps", "variant": variant, "metric": k, "value": float(v)}
        for k, v in values.items()
    ]


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    gsr_dir: Path,
    revision: Revision,
    log: Callable[[str], None] = print,
) -> BenchResult:
    """Gate, score every arm point, select, recommend, and draw the adjudication sample.

    Raises:
        EngineError: if the detector's cached predictions are missing.
        registry.RegistryError: if the gate refuses.
    """
    provenance = gate(cfg, workspace, gsr_dir)
    gsr, frames_sha = bench_ball.load_gsr(gsr_dir / cfg.dataset)
    det_name, det = cfg.detector
    key_in = bench_detection.arm_key(det, frames_sha)
    pred_path, _ = bench_detection.cache_paths(workspace / cfg.detections_dir, det_name, key_in)
    if not pred_path.is_file():
        raise EngineError(f"no cached predictions of {det_name} at {pred_path}")
    boxes = bench_ball.ball_input(pd.read_parquet(pred_path))
    m_rows, m_card = bench_ball.motion_for(
        cfg.speed_motion["config"], cfg.speed_motion["arm"], workspace, gsr_dir, log
    )
    clips = sorted(gsr.frames["clip"].unique())
    speeds = {
        c: bench_ball.camera_speed(bench_ball.clip_motion(m_rows, c), tuple(m_card["size"][c]))
        for c in clips
    }
    games = bench_ball.games_of(gsr)
    occluded = occlusion(gsr)
    n_frames = len(gsr.frames)
    out_dir = workspace / cfg.out_dir
    rows: list[dict[str, Any]] = []
    results: dict[str, dict[str, dict[str, float]]] = {}
    card: dict[str, Any] = {"arms": {}}
    baseline_rows: pd.DataFrame | None = None
    with ProcessPoolExecutor(cfg.workers) if cfg.workers > 1 else bench_tracking._NoPool() as pool:
        for arm, gap_points in cfg.arms.items():
            per_point, secs, params_of = [], [], []
            for point in cfg.points:
                for gp in gap_points:
                    params = {**point, **gp, "compensation": "none"}
                    i = len(per_point)
                    log(f"{arm} point {i + 1}/{len(cfg.points) * len(gap_points)}")
                    b_rows, seconds = bench_ball.cached_ball(
                        params, boxes, gsr, None, key_in, out_dir / "tracks", cfg.fps, pool
                    )
                    if baseline_rows is None:
                        baseline_rows = b_rows  # the first arm's first point: step 1.5's B1
                    per_point.append(
                        score_clips(
                            b_rows, gsr, speeds, cfg, float(point["max_speed_diamps"]), occluded
                        )
                    )
                    secs.append(seconds)
                    params_of.append(params)
                    rows += _rows(
                        f"{arm}/grid{i}/{POOLED}",
                        metrics(_pool(per_point[-1], clips), cfg.off_weight),
                    )
            choice = logo_choice(per_point, games, cfg)
            result = held_out(per_point, choice, games, cfg.off_weight)
            result[POOLED]["s_per_frame"] = float(
                np.mean([secs[choice[g]] for g in games]) / n_frames
            )
            results[arm] = result
            for scope, values in result.items():
                rows += _rows(f"{arm}/{scope}", values)
            card["arms"][arm] = {g: params_of[i] for g, i in choice.items()}
    recommended, why = recommend(results, list(games), cfg)
    card["recommended"], card["why"] = recommended, why
    log(f"recommended: {recommended} ({why})")

    # Frames without a GSR ball: the step 1.5 configuration's positions there.
    assert baseline_rows is not None
    pool_rows = unlabelled_positions(baseline_rows, gsr, speeds, cfg)
    sample = adjudication_sample(pool_rows, cfg)
    adj_dir = out_dir / "adjudication"
    adj_dir.mkdir(parents=True, exist_ok=True)
    pool_rows.to_csv(adj_dir / "unlabelled_positions.csv", index=False)
    sample.to_csv(adj_dir / "sample.csv", index=False)
    pages = contact_sheets(sample, adj_dir)
    strata = pool_rows.groupby(["ball_state", "long_gap"]).size()
    card["unlabelled"] = {
        "positions": len(pool_rows),
        "frames_without_ball": int(
            n_frames - gsr.balls.drop_duplicates(["clip", "frame"]).shape[0]
        ),
        "strata": {f"{s}_{'long' if lg else 'short'}": int(n) for (s, lg), n in strata.items()},
        "static": int(pool_rows["static"].sum()) if len(pool_rows) else 0,
        "sample": len(sample),
        "pages": [str(p.relative_to(workspace)) for p in pages],
    }
    rows += _rows(
        "run",
        {"peak_rss_mib": peak_rss_mib(), "n_frames": float(n_frames), "n_games": len(games)},
    )
    path = write_results(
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
            "results": str(path.relative_to(workspace)),
        }
    )
    (out_dir / "bench.json").write_text(json.dumps(card, indent=2, default=str) + "\n")
    return BenchResult(path, tuple(rows), recommended)


SUMMARY_METRICS = (
    "hit",
    "off",
    "none",
    "precision",
    "u",
    "observed_cov",
    "bridged_cov",
    "hit_observed",
    "hit_bridged",
    "lost_run_share",
    "positions_unlabelled",
    "s_per_frame",
)


def summary_table(rows: Sequence[Mapping[str, Any]], scope: str = POOLED) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))
    parts = df["variant"].str.split("/")
    keep = parts.str.len().eq(2) & parts.str[1].eq(scope)
    df = df[keep].assign(arm=parts[keep].str[0])
    table = df.pivot_table(index="arm", columns="metric", values="value", aggfunc="first")
    table = table.reindex(list(dict.fromkeys(df["arm"])))
    return table[[m for m in SUMMARY_METRICS if m in table.columns]]
