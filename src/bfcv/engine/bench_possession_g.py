"""Possession benchmark, condition G: ground-truth inputs on SoccerTrack v2
(``docs/possession.md``, 7.1 and 7.2; ``docs/plans/ACTIVE.md``, section 5.12).

The possession stage's own function (``bfcv.engine.possession.possession_table``) runs on
contract-shaped tables built from the dataset's annotations, one run per half, one
``main_wide`` shot per run (fixed camera, no cuts, no replays):

- ``tracks``: GSR players and goalkeepers, GSR ``track_id``, pitch metres (the bottom
  middle of ``bbox_pitch``, corner origin), team A for side ``left`` and B for ``right``;
  velocities by the assembly stage's estimator at the configured windows.
- ``ball``: the ball arrays (``observed`` where finite). The position is the ball's own
  ground-plane position, so the height flag uses speed only (``v_flight``); the static
  test's image pixels are metres times ``px_per_m``.

The reference is the event conversion of 7.1 (:func:`event_reference`). Arms: P0 and P1
(``bfcv.engine.possession_eval``; P1's pixels are the released calibration's video pixels
scaled to a 1,080 px frame height), P2 at the starting candidates and on the grid,
selected by leaving one match out on pooled all-interval accuracy. Diagnostic D1 scores
against the ball arrays' undocumented ``status`` field (an inferred reading).

Leakage: the ball track is interpolated between the events the reference comes from, so
every number is optimistic (7.1). A match whose registry split is ``test`` (128057, 132831) is
refused. Frames are 1-based video frames; times are seconds from the half's first frame.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.engine import assemble, possession
from bfcv.engine import possession_eval as pe
from bfcv.engine.run import EngineError
from bfcv.eval.results import Revision, machine_id, results_table, write_results
from bfcv.video import video_fingerprint

KIND = "engine_bench_possession_g"
POOLED = "pooled"
HALVES = {"1st": "1", "2nd": "2"}
SIDE_TEAM = {"left": "A", "right": "B"}
FIELD_ROLES = ("player", "goalkeeper")
STOP_LABELS = ("OUT", "GOAL")
SKIP_LABELS = ("BALL PLAYER BLOCK",)
PITCH = (105.0, 68.0)
CENTRE = (52.5, 34.0)
EXTRACT_VERSION = "1"
PREPARE_VERSION = "1"
GRID_KEYS = ("r_enter", "r_exit_margin", "v_rel", "t_enter")
BENCH_KEYS = frozenset(
    {
        "match_dir",
        "matches",
        "registry_dir",
        "out_dir",
        "results_dir",
        "fps",
        "workers",
        "extract_workers",
        "inputs",
        "reference",
        "p1",
        "start",
        "grid",
        "selection",
        "boundary_s",
        "transition_max_s",
    }
)
INPUT_KEYS = frozenset({"velocity", "ball_velocity", "v_flight_mps", "px_per_m", "diameter_m"})
REFERENCE_KEYS = frozenset({"t_ref_max_s"})
P1_KEYS = frozenset({"radius_px", "frames", "frame_height_px"})
SELECTION_KEYS = frozenset({"tie"})


def _exact(where: str, d: Any, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(d, Mapping):
        raise EngineError(f"{where}: expected a mapping")
    missing, unknown = keys - set(d), set(d) - keys
    if missing or unknown:
        raise EngineError(f"{where}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return d


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_possession_g`` config (``configs/bench_possession_soccertrack.yaml``).

    Attributes:
        match_dir: the SoccerTrack v2 folder under ``VIDEO_LOCAL_DIR``.
        matches: match ids; each must have a registry row whose split is not ``test``.
        fps: the dataset's frame rate.
        workers, extract_workers: processes for the grid and for reading the GSR files
            (about 6 GB each).
        velocity, ball_velocity: the assembly stage's estimator settings.
        v_flight_mps: the height flag's speed limit (no size signal here).
        px_per_m, diameter_m: the static test's stand-in image (metres times ``px_per_m``).
        t_ref_max_s: the reference's loose limit after a touch (7.1).
        p1_radius_px, p1_frames, p1_frame_height_px: arm P1, distances scaled to this
            frame height.
        start: the stage's 14 starting candidates.
        grid: lists for ``r_enter``, ``r_exit_margin`` (``r_exit - r_enter``), ``v_rel``
            and ``t_enter``; ``r_contest`` follows ``r_enter``. The starting candidates
            must be the first point.
        tie: all-interval accuracies within this are a tie.
        boundary_s: frames this close to a reference change are also reported without.
        transition_max_s: transitions further apart do not match.
    """

    name: str
    match_dir: str
    matches: tuple[str, ...]
    registry_dir: Path
    out_dir: Path
    results_dir: Path
    fps: float
    workers: int
    extract_workers: int
    velocity: Mapping[str, Any]
    ball_velocity: Mapping[str, Any]
    v_flight_mps: float
    px_per_m: float
    diameter_m: float
    t_ref_max_s: float
    p1_radius_px: float
    p1_frames: int
    p1_frame_height_px: float
    start: Mapping[str, float]
    grid: Mapping[str, tuple[float, ...]]
    tie: float
    boundary_s: float
    transition_max_s: float

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        d = _exact(KIND, d, BENCH_KEYS)
        inp = _exact(f"{KIND}.inputs", d["inputs"], INPUT_KEYS)
        ref = _exact(f"{KIND}.reference", d["reference"], REFERENCE_KEYS)
        p1 = _exact(f"{KIND}.p1", d["p1"], P1_KEYS)
        sel = _exact(f"{KIND}.selection", d["selection"], SELECTION_KEYS)
        grid = _exact(f"{KIND}.grid", d["grid"], frozenset(GRID_KEYS))
        cfg = cls(
            name=name,
            match_dir=str(d["match_dir"]),
            matches=tuple(str(m) for m in d["matches"]),
            registry_dir=Path(d["registry_dir"]),
            out_dir=Path(d["out_dir"]),
            results_dir=Path(d["results_dir"]),
            fps=float(d["fps"]),
            workers=int(d["workers"]),
            extract_workers=int(d["extract_workers"]),
            velocity=dict(inp["velocity"]),
            ball_velocity=dict(inp["ball_velocity"]),
            v_flight_mps=float(inp["v_flight_mps"]),
            px_per_m=float(inp["px_per_m"]),
            diameter_m=float(inp["diameter_m"]),
            t_ref_max_s=float(ref["t_ref_max_s"]),
            p1_radius_px=float(p1["radius_px"]),
            p1_frames=int(p1["frames"]),
            p1_frame_height_px=float(p1["frame_height_px"]),
            start={k: float(v) for k, v in dict(d["start"]).items()},
            grid={k: tuple(float(v) for v in grid[k]) for k in GRID_KEYS},
            tie=float(sel["tie"]),
            boundary_s=float(d["boundary_s"]),
            transition_max_s=float(d["transition_max_s"]),
        )
        possession.check_params(cfg.start)
        assemble.VelocityParams.from_dict("velocity", cfg.velocity)
        assemble.VelocityParams.from_dict("ball_velocity", cfg.ball_velocity)
        if len(set(cfg.matches)) != len(cfg.matches) or len(cfg.matches) < 2:
            raise EngineError(f"{KIND}.matches: at least two, no repeats")
        if min(cfg.workers, cfg.extract_workers) < 1 or cfg.fps <= 0 or cfg.p1_frames < 1:
            raise EngineError(f"{KIND}: workers, fps and p1.frames must be positive")
        first = cfg.grid_points()[0]
        if any(abs(first[k] - cfg.start[k]) > 1e-9 for k in first):
            raise EngineError(f"{KIND}.grid: the starting candidates must be the first point")
        return cfg

    def grid_points(self) -> list[dict[str, float]]:
        """Every grid point as stage parameters (``r_exit``, ``r_contest`` resolved), in
        grid order: the first value of each list varies slowest."""
        out = []
        for values in itertools.product(*(self.grid[k] for k in GRID_KEYS)):
            g = dict(zip(GRID_KEYS, values, strict=True))
            out.append(
                {
                    "r_enter": g["r_enter"],
                    "r_contest": g["r_enter"],
                    "r_exit": round(g["r_enter"] + g["r_exit_margin"], 6),
                    "v_rel": g["v_rel"],
                    "t_enter": g["t_enter"],
                }
            )
        return out

    def params(self, point: Mapping[str, float] | None = None) -> possession.PossessionParams:
        return possession.PossessionParams.from_dict({**self.start, **(point or {})})


# ---------------------------------------------------------------------------------------
# Files


@dataclass(frozen=True)
class Half:
    """One half's files."""

    match: str
    half: str
    gsr: Path
    ball: Path
    events: Path
    intrinsics: Path
    homography: Path

    @property
    def name(self) -> str:
        return f"{self.match}_{self.half}"


def half_files(root: Path, match: str, half: str) -> Half:
    """The files of a half under ``root`` (the match folder's parent).

    Raises:
        EngineError: if a file is missing or the GSR file is not exactly one.
    """
    d = root / match
    gsr = sorted(p for p in d.glob(f"{match}_{half}*.json"))
    if len(gsr) != 1:
        raise EngineError(f"{d}: expected one GSR file {match}_{half}*.json, got {len(gsr)}")
    h = Half(
        match,
        half,
        gsr[0],
        d / "ball" / f"{match}_{half}_ball.npz",
        d / f"{match}_12_class_events.json",
        d / "raw" / f"{match}_camera_intrinsics.npz",
        d / "raw" / f"{match}_homography.npy",
    )
    for p in (h.ball, h.events, h.intrinsics, h.homography):
        if not p.is_file():
            raise EngineError(f"missing {p}")
    return h


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------
# GSR extraction (the 2.7 GB files are read once)


GSR_COLUMNS = ["frame", "track_id", "role", "side", "x_m", "y_m"]


def extract_gsr(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``GSR_COLUMNS`` for every object annotation of a GSR file (corner origin), and its
    ``info`` with the frame height. Objects without a pitch position are counted, not
    kept.

    Raises:
        EngineError: if an image id does not carry the file's ``info.id``.
    """
    text = path.read_text()
    dec = json.JSONDecoder()
    head = text.index('"info"')
    info, _ = dec.raw_decode(text, text.index("{", head))
    img = text.index('"images"')
    first_image, _ = dec.raw_decode(text, text.index("{", img))
    prefix = "3" + str(info["id"])
    i = text.index("[", text.index('"annotations"')) + 1
    ws = " \t\n\r,"
    frames, tracks, roles, sides, xs, ys = [], [], [], [], [], []
    no_pitch = 0
    while True:
        while text[i] in ws:
            i += 1
        if text[i] == "]":
            break
        a, i = dec.raw_decode(text, i)
        if a.get("supercategory") != "object":
            continue
        image_id = str(a["image_id"])
        if not image_id.startswith(prefix) or len(image_id) != len(prefix) + 6:
            raise EngineError(f"{path.name}: image id {image_id} is not {prefix}<frame:06d>")
        p = a.get("bbox_pitch") or {}
        x, y = p.get("x_bottom_middle"), p.get("y_bottom_middle")
        if x is None or y is None:
            no_pitch += 1
            continue
        at = a.get("attributes") or {}
        frames.append(int(image_id[-6:]))
        tracks.append(int(a["track_id"]))
        roles.append(str(at.get("role")))
        sides.append(str(at.get("team")))
        xs.append(float(x) + CENTRE[0])
        ys.append(float(y) + CENTRE[1])
    df = pd.DataFrame(
        {
            "frame": np.asarray(frames, np.int64),
            "track_id": np.asarray(tracks, np.int64),
            "role": roles,
            "side": sides,
            "x_m": np.asarray(xs, np.float64),
            "y_m": np.asarray(ys, np.float64),
        }
    )
    meta = {
        "info_id": str(info["id"]),
        "seq_length": int(info["seq_length"]),
        "frame_height_px": int(first_image["height"]),
        "frame_width_px": int(first_image["width"]),
        "objects": len(df),
        "objects_without_pitch": no_pitch,
    }
    return df, meta


def extract_key(h: Half) -> str:
    return hashlib.sha256(
        json.dumps([video_fingerprint(h.gsr), EXTRACT_VERSION]).encode()
    ).hexdigest()[:16]


def _extract_task(args: tuple[Half, Path]) -> str:
    h, out = args
    df, meta = extract_gsr(h.gsr)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    tmp.rename(out)
    return h.name


# ---------------------------------------------------------------------------------------
# Reference (docs/possession.md 7.1)


@dataclass(frozen=True)
class Event:
    frame: int
    kind: str  # touch, stop
    side: str
    label: str


def half_events(actions: Iterable[Mapping[str, Any]], half: str) -> list[Event]:
    """A half's events in frame order (stable), exact duplicates dropped,
    ``BALL PLAYER BLOCK`` skipped (a deflection: it neither starts nor ends possession)."""
    seen: set[str] = set()
    out = []
    for a in actions:
        if not str(a["gameTime"]).startswith(HALVES[half] + " "):
            continue
        key = json.dumps(a, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        label = str(a["label"])
        if label in SKIP_LABELS:
            continue
        kind = "stop" if label in STOP_LABELS else "touch"
        out.append(Event(int(a["frame"]), kind, str(a.get("team", "")), label))
    out.sort(key=lambda e: e.frame)
    return out


def event_reference(events: Sequence[Event], n_frames: int, loose_frames: int) -> np.ndarray:
    """Per video frame 1 to ``n_frames`` (index ``frame - 1``): ``A``, ``B``,
    ``unattributed``, ``stopped`` or ``unreferenced``.

    From the first touch to the last event: between two touches of one side, that side;
    from a touch to a touch of the other side or to a stoppage event, the touching side
    for ``loose_frames`` frames, then ``unattributed``; from ``OUT`` or ``GOAL`` to the
    next touch, ``stopped``. The last event's own frame takes its value.

    Raises:
        EngineError: if an event lies outside the frames or a touch has no side.
    """
    ref = np.full(n_frames, pe.UNREFERENCED, dtype=object)
    for e in events:
        if not 1 <= e.frame <= n_frames:
            raise EngineError(f"event {e.label} at frame {e.frame} outside 1 to {n_frames}")
        if e.kind == "touch" and e.side not in SIDE_TEAM:
            raise EngineError(f"touch {e.label} at frame {e.frame} has side {e.side!r}")
    first = next((i for i, e in enumerate(events) if e.kind == "touch"), None)
    if first is None:
        return ref
    seq = events[first:]

    def value(e: Event) -> str:
        return SIDE_TEAM[e.side] if e.kind == "touch" else "stopped"

    for e, nxt in zip(seq, seq[1:], strict=False):
        a, b = e.frame - 1, nxt.frame - 1
        if e.kind == "stop":
            ref[a:b] = "stopped"
        elif nxt.kind == "touch" and nxt.side == e.side:
            ref[a:b] = value(e)
        else:
            cut = min(b, a + loose_frames)
            ref[a:cut] = value(e)
            ref[cut:b] = "unattributed"
    ref[seq[-1].frame - 1] = value(seq[-1])
    return ref


def status_reference(
    status: np.ndarray, events: Sequence[Event]
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Diagnostic D1: the ball arrays' ``status`` as a reference, an inferred reading
    (0 ``stopped``; 1 and 2 the two clubs, mapped to A and B by the majority side at
    touch frames; 3 ``unattributed``; anything else ``unreferenced``). None when the
    half has no status 1 or 2."""
    st = np.asarray(status, dtype=np.int64)
    votes: Counter[tuple[int, str]] = Counter()
    for e in events:
        if e.kind == "touch" and st[e.frame - 1] in (1, 2):
            votes[(int(st[e.frame - 1]), e.side)] += 1
    if not votes:
        return None, {"available": False}
    one = max(SIDE_TEAM, key=lambda s: votes[(1, s)])
    two = max(SIDE_TEAM, key=lambda s: votes[(2, s)])
    info = {
        "available": True,
        "status_1": one,
        "status_2": two,
        "votes": {f"{k[0]}_{k[1]}": v for k, v in sorted(votes.items())},
        "consistent": one != two,
    }
    if one == two:
        return None, info
    out = np.full(len(st), pe.UNREFERENCED, dtype=object)
    out[st == 0] = "stopped"
    out[st == 1] = SIDE_TEAM[one]
    out[st == 2] = SIDE_TEAM[two]
    out[st == 3] = "unattributed"
    return out, info


# ---------------------------------------------------------------------------------------
# Inputs


@dataclass
class Prepared:
    """One half's inputs: the stage's tables and the per-frame references."""

    name: str
    match: str
    frames: pd.DataFrame
    shots: pd.DataFrame
    tracks: pd.DataFrame
    ball: pd.DataFrame
    people_px: pd.DataFrame
    ball_px: pd.DataFrame
    t: np.ndarray
    dur: np.ndarray
    ref: np.ndarray
    status_ref: np.ndarray | None
    info: dict[str, Any]


def build_tables(
    gsr: pd.DataFrame, ball_xy: np.ndarray, n_frames: int, cfg: BenchConfig, run_id: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """``frames``, ``shots``, ``tracks`` and ``ball`` as the stage reads them (the columns
    it uses), one ``main_wide`` shot over the half."""
    frame = np.arange(1, n_frames + 1, dtype=np.int64)
    frames = pd.DataFrame(
        {"run_id": run_id, "frame": frame, "source_frame": frame - 1, "t_s": (frame - 1) / cfg.fps}
    )
    shots = pd.DataFrame(
        {"shot_id": [0], "first_frame": [1], "last_frame": [n_frames], "shot_type": ["main_wide"]}
    )
    g = gsr[gsr["role"].isin(FIELD_ROLES) & (gsr["frame"] <= n_frames)]
    tracks = pd.DataFrame(
        {
            "frame": g["frame"].to_numpy(np.int64),
            "track_id": g["track_id"].to_numpy(np.int64),
            "role": g["role"].to_numpy(str),
            "team": g["side"].map(SIDE_TEAM).fillna("unknown").to_numpy(str),
            "pitch_x_m": g["x_m"].to_numpy(np.float64),
            "pitch_y_m": g["y_m"].to_numpy(np.float64),
            "shot_id": 0,
        }
    )
    vp = assemble.VelocityParams.from_dict("velocity", cfg.velocity)
    v = assemble.track_velocities(tracks, "track_id", cfg.fps, vp)
    tracks["vx_mps"], tracks["vy_mps"] = v[:, 0], v[:, 1]
    xy = np.asarray(ball_xy, dtype=np.float64)[:n_frames]
    has = np.isfinite(xy).all(axis=1)
    ball = pd.DataFrame(
        {"frame": frame, "shot_id": 0, "pitch_x_m": xy[:, 0], "pitch_y_m": xy[:, 1]}
    )
    bp = assemble.VelocityParams.from_dict("ball_velocity", cfg.ball_velocity)
    bv = assemble.track_velocities(ball, "shot_id", cfg.fps, bp)
    speed = np.hypot(bv[:, 0], bv[:, 1])
    with np.errstate(invalid="ignore"):
        reliable = has & ~(speed > cfg.v_flight_mps)
    ball = ball.assign(
        ball_state=np.where(has, "observed", "missing"),
        x_px=xy[:, 0] * cfg.px_per_m,
        y_px=xy[:, 1] * cfg.px_per_m,
        diameter_px=np.where(has, cfg.diameter_m * cfg.px_per_m, np.nan),
        vx_mps=bv[:, 0],
        vy_mps=bv[:, 1],
        speed_mps=speed,
        projection_reliable=reliable,
    )
    return frames, shots, tracks, ball


def to_px(cal: Any, xy: np.ndarray, scale: float) -> np.ndarray:
    """Pitch metres to video pixels through the released calibration, times ``scale``;
    NaN rows stay NaN."""
    from bfcv.soccertrack_calibration import to_video

    out = np.full((len(xy), 2), np.nan)
    ok = np.isfinite(xy).all(axis=1)
    if ok.any():
        out[ok] = to_video(cal, xy[ok]) * scale
    return out


def prepare_half(h: Half, gsr_path: Path, cfg: BenchConfig) -> Prepared:
    """Every input of a half from its extraction and files."""
    from bfcv.soccertrack_labels import load_ball
    from bfcv.soccertrack_positions import load_released

    gsr = pd.read_parquet(gsr_path)
    meta = json.loads(gsr_path.with_suffix(".json").read_text())
    ball_raw = load_ball(h.ball)
    with np.load(h.ball, allow_pickle=False) as z:
        status = np.asarray(z["status"], dtype=np.int64)
    n = int(meta["seq_length"])
    if len(ball_raw) != n:
        raise EngineError(f"{h.name}: {len(ball_raw)} ball rows for {n} frames")
    xy = ball_raw[["ball_x_m", "ball_y_m"]].to_numpy(np.float64)
    frames, shots, tracks, ball = build_tables(gsr, xy, n, cfg, h.name)
    events = half_events(json.loads(h.events.read_text())["actions"], h.half)
    ref = event_reference(events, n, round(cfg.t_ref_max_s * cfg.fps))
    status_ref, status_info = status_reference(status, events)
    cal = load_released(h.intrinsics, h.homography)
    scale = cfg.p1_frame_height_px / float(meta["frame_height_px"])
    ppx = to_px(cal, tracks[["pitch_x_m", "pitch_y_m"]].to_numpy(np.float64), scale)
    people_px = pd.DataFrame(
        {
            "frame": tracks["frame"],
            "track_id": tracks["track_id"],
            "team": tracks["team"],
            "x": ppx[:, 0],
            "y": ppx[:, 1],
        }  # fmt: skip
    )
    bpx = to_px(cal, xy, scale)
    ball_px = pd.DataFrame({"frame": frames["frame"], "x": bpx[:, 0], "y": bpx[:, 1]})
    t = frames["t_s"].to_numpy(np.float64)
    dur = possession.frame_durations(frames, cfg.fps)
    labels = Counter(e.label for e in events)
    info = {
        **meta,
        "events": len(events),
        "event_labels": dict(sorted(labels.items())),
        "ball_missing_frames": int((~np.isfinite(xy).all(axis=1)).sum()),
        "status": status_info,
        "p1_scale": scale,
    }
    return Prepared(h.name, h.match, frames, shots, tracks, ball, people_px, ball_px, t, dur,
                    ref, status_ref, info)  # fmt: skip


# ---------------------------------------------------------------------------------------
# Arms


def run_p2(prep: Prepared, params: possession.PossessionParams, fps: float) -> pd.DataFrame:
    """The stage's table for a half."""
    return possession.possession_table(
        prep.name, prep.frames, prep.shots, prep.tracks, prep.ball, params, PITCH, fps
    )


def p2_states(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return (
        pe.pred_states(table["team_possession"], table["view_state"]),
        table["reason"].to_numpy(str),
    )


def p0(prep: Prepared) -> np.ndarray:
    people = prep.tracks.rename(columns={"pitch_x_m": "x", "pitch_y_m": "y"})
    ball = prep.ball.rename(columns={"pitch_x_m": "x", "pitch_y_m": "y"})
    nearest = pe.nearest_player(people[["frame", "track_id", "team", "x", "y"]], ball)
    return pe.p0_states(prep.frames["frame"], nearest)


def p1(prep: Prepared, cfg: BenchConfig) -> np.ndarray:
    return pe.p1_states(
        prep.frames["frame"], prep.people_px, prep.ball_px, cfg.p1_radius_px, cfg.p1_frames
    )


# ---------------------------------------------------------------------------------------
# Tasks


@dataclass(frozen=True)
class _GridTask:
    half: Half
    gsr_path: Path
    cfg: BenchConfig
    points: tuple[int, ...]


def _grid_task(task: _GridTask) -> tuple[str, dict[int, pe.Score], float]:
    t0 = time.perf_counter()
    prep = prepare_half(task.half, task.gsr_path, task.cfg)
    grid = task.cfg.grid_points()
    out = {}
    for i in task.points:
        pred, _ = p2_states(run_p2(prep, task.cfg.params(grid[i]), task.cfg.fps))
        out[i] = pe.score_run(prep.ref, pred, prep.dur, prep.t,
                              max_transition_s=task.cfg.transition_max_s)  # fmt: skip
    return task.half.name, out, time.perf_counter() - t0


@dataclass(frozen=True)
class _FinalTask:
    half: Half
    gsr_path: Path
    cfg: BenchConfig
    lomo_point: int
    all_point: int
    pred_dir: Path


@dataclass
class HalfResult:
    name: str
    match: str
    info: dict[str, Any]
    scores: dict[str, pe.Score]  # "<arm>" events, "<arm>~nb" without boundaries, "<arm>@status"
    same_frames: dict[str, tuple[float, float, float]]
    seconds: float


def _final_task(task: _FinalTask) -> HalfResult:
    t0 = time.perf_counter()
    cfg = task.cfg
    prep = prepare_half(task.half, task.gsr_path, cfg)
    grid = cfg.grid_points()
    arms: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        "P0": (p0(prep), None),
        "P1": (p1(prep, cfg), None),
    }
    for arm, point in (("P2-start", 0), ("P2-lomo", task.lomo_point), ("P2-all", task.all_point)):
        arms[arm] = p2_states(run_p2(prep, cfg.params(grid[point]), cfg.fps))
    keep = ~pe.near_boundary(prep.ref, prep.t, prep.dur, cfg.boundary_s)
    scores: dict[str, pe.Score] = {}
    for arm, (pred, reason) in arms.items():
        scores[arm] = pe.score_run(prep.ref, pred, prep.dur, prep.t, reason=reason,
                                   max_transition_s=cfg.transition_max_s)  # fmt: skip
        scores[f"{arm}~nb"] = pe.score_run(prep.ref, pred, prep.dur, prep.t, keep=keep)
        if prep.status_ref is not None:
            scores[f"{arm}@status"] = pe.score_run(
                prep.status_ref, pred, prep.dur, prep.t, max_transition_s=cfg.transition_max_s
            )
    if prep.status_ref is not None:
        scores["events@status"] = pe.score_run(
            prep.status_ref, prep.ref, prep.dur, prep.t, max_transition_s=cfg.transition_max_s
        )
    same = {
        f"{arm}|P1": pe.same_frames_hits(prep.ref, arms[arm][0], arms["P1"][0], prep.dur)
        for arm in ("P2-start", "P2-lomo")
    }
    pred = pd.DataFrame({"frame": prep.frames["frame"], "ref": prep.ref.astype(str)})
    if prep.status_ref is not None:
        pred["status_ref"] = prep.status_ref.astype(str)
    for arm, (states, reason) in arms.items():
        pred[arm] = states
        if reason is not None:
            pred[f"{arm}_reason"] = reason
    task.pred_dir.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(task.pred_dir / f"{prep.name}.parquet", index=False)
    return HalfResult(prep.name, prep.match, prep.info, scores, same, time.perf_counter() - t0)


class _NoPool:
    def map(self, fn: Callable[[Any], Any], items: Iterable[Any]) -> Iterable[Any]:
        return map(fn, items)

    def __enter__(self) -> _NoPool:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _pool(workers: int) -> Any:
    return ProcessPoolExecutor(workers) if workers > 1 else _NoPool()


# ---------------------------------------------------------------------------------------
# Selection


def pick(per_point: Mapping[int, pe.Score], tie: float) -> int:
    """The grid point with the highest all-interval accuracy; within ``tie`` of it, the
    lowest wrong confident attribution, then the earliest point."""
    m = {i: pe.metrics(s) for i, s in per_point.items()}
    best = max(v["all_interval_accuracy"] for v in m.values())
    near = [i for i, v in m.items() if v["all_interval_accuracy"] >= best - tie - 1e-12]
    return min(near, key=lambda i: (round(m[i]["wrong_confident"], 9), i))


def lomo(
    scores: Mapping[str, Mapping[int, pe.Score]], match_of: Mapping[str, str], tie: float
) -> tuple[dict[str, int], int]:
    """Per held-out match, the pick on the other matches' halves; and the pick on all."""
    matches = sorted(set(match_of.values()))
    points = sorted(next(iter(scores.values())))

    def pooled(halves: Iterable[str]) -> dict[int, pe.Score]:
        hs = list(halves)
        return {i: pe.pool(scores[h][i] for h in hs) for i in points}

    folds = {m: pick(pooled(h for h in scores if match_of[h] != m), tie) for m in matches}
    return folds, pick(pooled(scores), tie)


# ---------------------------------------------------------------------------------------
# The run


def gate(cfg: BenchConfig, workspace: Path, root: Path) -> dict[str, Any]:
    """The registry gate: each match's footage row; a ``test`` row is refused (128057 and
    132831 are read once each, at step 2.6, by another config)."""
    from bfcv import registry

    reg = registry.load_registry(workspace / cfg.registry_dir)
    rows = []
    for m in cfg.matches:
        row = registry.footage_for(root / cfg.match_dir / m, root, reg)
        registry.require_analysis(row)
        if row.split == "test":
            raise EngineError(f"{row.source_id}: split test is held out; not read here")
        rows.append(row)
    return registry.provenance(rows, [])


def _rows(variant: str, values: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {"check": "possession_g", "variant": variant, "metric": k, "value": float(v)}
        for k, v in values.items()
    ]


@dataclass(frozen=True)
class BenchResult:
    results: Path
    decisions: Mapping[str, Any]
    rows: tuple[dict[str, Any], ...]


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    video_dir: Path,
    revision: Revision,
    log: Callable[[str], None] = print,
) -> BenchResult:
    """Extraction, the grid, the selection, the arms, results and the card."""
    t_start = time.perf_counter()
    provenance = gate(cfg, workspace, video_dir)
    root = video_dir / cfg.match_dir
    halves = [half_files(root, m, h) for m in cfg.matches for h in HALVES]
    out = workspace / cfg.out_dir
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    gsr_paths = {h.name: inputs / f"{h.name}__{extract_key(h)}.parquet" for h in halves}
    todo = [(h, gsr_paths[h.name]) for h in halves if not gsr_paths[h.name].is_file()]
    if todo:
        log(f"extracting {len(todo)} GSR files")
        with _pool(cfg.extract_workers) as p:
            for name in p.map(_extract_task, todo):
                log(f"  {name}")

    grid = cfg.grid_points()
    chunk = max(1, math.ceil(len(grid) / 9))
    tasks = [
        _GridTask(h, gsr_paths[h.name], cfg, tuple(range(i, min(i + chunk, len(grid)))))
        for h in halves
        for i in range(0, len(grid), chunk)
    ]
    log(f"grid: {len(grid)} points x {len(halves)} halves in {len(tasks)} tasks")
    scores: dict[str, dict[int, pe.Score]] = {h.name: {} for h in halves}
    busy = 0.0
    with _pool(cfg.workers) as p:
        for k, (name, part, sec) in enumerate(p.map(_grid_task, tasks), 1):
            scores[name].update(part)
            busy += sec
            if k % 18 == 0:
                log(f"  {k}/{len(tasks)} tasks")
    match_of = {h.name: h.match for h in halves}
    folds, final = lomo(scores, match_of, cfg.tie)
    log(f"folds: {folds}; all matches: {final}")

    pred_dir = out / "predictions"
    final_tasks = [
        _FinalTask(h, gsr_paths[h.name], cfg, folds[h.match], final, pred_dir) for h in halves
    ]
    with _pool(cfg.workers) as p:
        results = list(p.map(_final_task, final_tasks))

    rows: list[dict[str, Any]] = []
    arms = sorted({k for r in results for k in r.scores})
    by_scope: dict[str, list[HalfResult]] = {r.name: [r] for r in results}
    for m in cfg.matches:
        by_scope[m] = [r for r in results if r.match == m]
    by_scope[POOLED] = results
    for scope, rs in by_scope.items():
        for arm in arms:
            have = [r.scores[arm] for r in rs if arm in r.scores]
            if have:
                rows += _rows(f"{arm}/{scope}", pe.metrics(pe.pool(have)))
        for key in ("P2-start|P1", "P2-lomo|P1"):
            a, b, tot = (sum(r.same_frames[key][i] for r in rs) for i in range(3))
            rows += _rows(
                f"{key}/{scope}",
                {
                    "arm_accuracy": a / tot if tot else math.nan,
                    "p1_accuracy": b / tot if tot else math.nan,
                    "seconds": tot,
                },  # fmt: skip
            )
    for i, point in enumerate(grid):
        pooled = pe.metrics(pe.pool(scores[h][i] for h in scores))
        rows += _rows(f"grid{i:03d}/{POOLED}", {**point, **pooled})
    for m, i in folds.items():
        rows += _rows(f"fold/{m}", {"grid_point": i, **grid[i]})
    rows += _rows("fold/all", {"grid_point": final, **grid[final]})

    revision_table = results_table(rows, cfg.name, revision)
    path = write_results(revision_table, workspace / cfg.results_dir, cfg.name, revision)
    confusion = {
        arm: {f"{r}|{p}": v for (r, p), v in sorted(pe.pool(
            x.scores[arm] for x in results if arm in x.scores).confusion.items())}
        for arm in ("P0", "P1", "P2-start", "P2-lomo", "P2-all")
    }  # fmt: skip
    reasons = {
        arm: {f"{k}|{rc}": v for (k, rc), v in sorted(pe.pool(
            x.scores[arm] for x in results).reasons.items())}
        for arm in ("P2-start", "P2-lomo")
    }  # fmt: skip
    decisions = {
        "folds": {m: {"grid_point": i, **grid[i]} for m, i in folds.items()},
        "all": {"grid_point": final, **grid[final]},
        "start": cfg.start,
        "confusion_s": confusion,
        "reasons_s": reasons,
        "halves": {r.name: r.info for r in results},
    }
    (out / "decisions.json").write_text(json.dumps(decisions, indent=2, default=str))
    card = {
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "workers": cfg.workers,
        "wall_s": time.perf_counter() - t_start,
        "grid_busy_s": busy,
        "final_busy_s": sum(r.seconds for r in results),
        "results": str(path),
        **provenance,
    }
    (out / "run.json").write_text(json.dumps(card, indent=2, default=str))
    return BenchResult(path, decisions, tuple(rows))


SUMMARY_METRICS = (
    "conditional_accuracy",
    "all_interval_accuracy",
    "known_team_coverage",
    "wrong_confident",
    "state_accuracy",
    "share_error_abs_mean_pts",
    "transition_offset_median_s",
    "transitions_missed_per_min",
    "transitions_spurious_per_min",
    "pred_unattributed_share",
    "pred_unknown_share",
)


def summary_table(rows: Sequence[Mapping[str, Any]], scope: str = POOLED) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df = df[df["variant"].str.endswith(f"/{scope}") & df["variant"].str.startswith("P")]
    df = df[df["metric"].isin(SUMMARY_METRICS)]
    table = df.pivot_table(index="variant", columns="metric", values="value", aggfunc="first")
    return table[[m for m in SUMMARY_METRICS if m in table.columns]]
