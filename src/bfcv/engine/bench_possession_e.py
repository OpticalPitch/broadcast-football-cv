"""Possession benchmark, condition E: the engine's own tables on the 17 broadcast
development windows against the owner's labels (``docs/plans/ACTIVE.md``, section 5.18;
``docs/possession.md``, section 7).

Five steps, in the plan's order; each refuses to run before what it needs exists:

1. ``runs``: the frozen engine up to ``assemble`` on every window without a valid run.
   Only run folders under ``out_dir`` are written; a run elsewhere is reused while its
   cache keys hold and refused otherwise.
2. ``inputs``: the input coverage on reference team time. Runs no possession.
3. ``sheets``: crops of both engine teams per window, for the team mapping. Runs no
   possession.
4. ``score`` (E1): arms P0, P1 and P2 (grid, selection by leaving one match out, scores).
   Needs the confirmed team mapping and its hash in the config.

5. ``image`` (E2): the image fallback (P3) at P2's frozen points, its selection and its
   bar, in ``bfcv.engine.bench_possession_e2``.

Every step checks the registry, the label files' hashes (the freeze of section 5.17) and,
from ``inputs`` on, that every window's run holds under the frozen configuration.

Arms read the same tables on the same frames, and are written under the labels' team
names. P0: the nearest player, metres where calibrated, box heights elsewhere. P1: the
reel's rule in pixels at 1080p, started again at every shot. P2: the possession stage in
spatial mode at the starting candidates (``P2-start``), at the point chosen without the
window's match (``P2-lomo``, the headline) and at the point chosen on all matches
(``P2-all``, in-sample: it is the setting step 2.6 would freeze, not a result).

Suffixes of an arm: ``~nb`` without frames near a reference boundary, ``~spatial`` and
``~none`` by the stage's evidence mode, ``@<parameter>=<value>`` a sensitivity after the
selection, which selects nothing. Scopes: a window, a match, ``pooled``, ``pooled`` without
one match, and coverage bands (a window belongs to the band of its own coverage on
reference live time).

The development numbers are optimistic: thresholds are set on these windows, and the
detector saw frames of all eight matches in training (section 5.18, limits).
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

import cv2
import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from bfcv import registry
from bfcv.engine import annotations as ann
from bfcv.engine import possession
from bfcv.engine import possession_eval as pe
from bfcv.engine import possession_windows as pw
from bfcv.engine.possession_windows import POOLED, Window
from bfcv.engine.run import EngineConfig, EngineError, Stage, run_engine, uncached_stages
from bfcv.eval.results import Revision, machine_id, results_table, write_results

KIND = "engine_bench_possession_e"
RUN_KIND = "engine_run"
STEPS = ("runs", "inputs", "sheets", "score", "image")
GRID_KEYS = ("r_enter", "r_exit_margin", "v_rel", "t_enter")
BENCH_KEYS = frozenset(
    {
        "engine_config",
        "registry_dir",
        "out_dir",
        "results_dir",
        "workers",
        "labels",
        "windows",
        "without_match",
        "team_mapping",
        "sheet",
        "input_gaps_s",
        "p1",
        "start",
        "grid",
        "selection",
        "sensitivity",
        "bands",
        "bootstrap",
        "targets",
        "boundary_s",
        "transition_max_s",
        "image",
    }
)
LABEL_KEYS = frozenset({"folder", "sha256"})
MAPPING_KEYS = frozenset({"sha256", "engine_a"})
SHEET_KEYS = frozenset({"crops", "seed"})
P1_KEYS = frozenset({"radius_px", "frames", "frame_height_px"})
SELECTION_KEYS = frozenset({"max_wrong", "tie"})
BAND_KEYS = frozenset({"calib_valid", "ball_observed"})
BOOTSTRAP_KEYS = frozenset({"draws", "seed", "level"})
IMAGE_KEYS = frozenset({"p2_points", "window_s", "grid", "bar"})
IMAGE_GRID_KEYS = ("r_enter", "r_exit_margin", "v_rel")
BAR_KEYS = frozenset({"accuracy_below", "wrong_above"})
ALL = "all"
# Section 8's rows: the metric each limits and the side of the limit that meets it.
TARGETS = {
    "all_interval_accuracy": "min",
    "wrong_confident": "max",
    "conditional_accuracy": "min",
    "p1_margin": "min",
    "share_error_abs_mean_pts": "max",
    "unknown_of_live": "max",
    "replay_leakage": "max",
}
# The rows that decide what follows from the result (section 5.18).
DECIDING = ("all_interval_accuracy", "wrong_confident", "conditional_accuracy", "p1_margin")
P2_ARMS = ("P2-start", "P2-lomo", "P2-all")
INTERVAL_METRICS = {
    "conditional_accuracy": ("match", "both"),
    "all_interval_accuracy": ("match", "ref_ab"),
    "known_team_coverage": ("both", "ref_ab"),
    "wrong_confident": ("wrong", "ref_ab"),
}


def _exact(where: str, d: Any, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(d, Mapping):
        raise EngineError(f"{where}: expected a mapping")
    missing, unknown = keys - set(d), set(d) - keys
    if missing or unknown:
        raise EngineError(f"{where}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return d


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_possession_e`` config (``configs/bench_possession_broadcast.yaml``).

    Attributes:
        engine_config: the ``engine_run`` config whose stages every run must match.
        labels_dir, labels_sha256: the label folder and the frozen files' hashes.
        windows: window id to run folder, relative to the workspace.
        without_match: the match left out of the second pooled reading.
        mapping, mapping_sha256: per window the labels' team the engine's A is, and the
            hash that says the owner confirmed it (None: not confirmed).
        sheet_crops, sheet_seed: the crop sheets behind the mapping.
        input_gaps_s: how long a ball position counts in the input table.
        p1_radius_px, p1_frames, p1_frame_height_px: arm P1, pixels at this frame height.
        start: the stage's 14 starting candidates.
        grid: lists for ``r_enter``, ``r_exit_margin`` (``r_exit - r_enter``), ``v_rel``
            and ``t_enter``; ``r_contest`` follows ``r_enter``; the start comes first.
        max_wrong, tie: the selection rule (:func:`pick`).
        sensitivity: stage parameters and the values reported after the selection.
        bands: the inner edges of the coverage bands.
        draws, seed, level: the bootstrap over matches.
        targets: section 8's limits (``TARGETS``).
        boundary_s: frames this close to a reference change are also reported without.
        transition_max_s: transitions further apart do not match.
        p2_points: P2's grid points as E1 chose them, per held-out match and for ``all``:
            frozen before E2, so nothing in E2 can move them.
        image_window_s: the span of the fallback's relative speed.
        image_grid: lists for the fallback's ``r_enter``, ``r_exit_margin`` and ``v_rel``
            in box heights; ``r_contest`` follows ``r_enter``.
        bar_accuracy_below, bar_wrong_above: how far image mode may lie below spatial
            mode's conditional accuracy and above its wrong confident attribution.
    """

    name: str
    engine_config: str
    registry_dir: Path
    out_dir: Path
    results_dir: Path
    workers: int
    labels_dir: Path
    labels_sha256: Mapping[str, str]
    windows: Mapping[str, Path]
    without_match: str
    mapping: Mapping[str, str]
    mapping_sha256: str | None
    sheet_crops: int
    sheet_seed: int
    input_gaps_s: tuple[float, ...]
    p1_radius_px: float
    p1_frames: int
    p1_frame_height_px: float
    start: Mapping[str, float]
    grid: Mapping[str, tuple[float, ...]]
    max_wrong: float
    tie: float
    sensitivity: Mapping[str, tuple[float, ...]]
    bands: Mapping[str, tuple[float, ...]]
    draws: int
    seed: int
    level: float
    targets: Mapping[str, float]
    boundary_s: float
    transition_max_s: float
    p2_points: Mapping[str, int]
    image_window_s: float
    image_grid: Mapping[str, tuple[float, ...]]
    bar_accuracy_below: float
    bar_wrong_above: float

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        d = _exact(KIND, d, BENCH_KEYS)
        labels = _exact(f"{KIND}.labels", d["labels"], LABEL_KEYS)
        mapping = _exact(f"{KIND}.team_mapping", d["team_mapping"], MAPPING_KEYS)
        sheet = _exact(f"{KIND}.sheet", d["sheet"], SHEET_KEYS)
        p1 = _exact(f"{KIND}.p1", d["p1"], P1_KEYS)
        sel = _exact(f"{KIND}.selection", d["selection"], SELECTION_KEYS)
        grid = _exact(f"{KIND}.grid", d["grid"], frozenset(GRID_KEYS))
        bands = _exact(f"{KIND}.bands", d["bands"], BAND_KEYS)
        boot = _exact(f"{KIND}.bootstrap", d["bootstrap"], BOOTSTRAP_KEYS)
        targets = _exact(f"{KIND}.targets", d["targets"], frozenset(TARGETS))
        image = _exact(f"{KIND}.image", d["image"], IMAGE_KEYS)
        image_grid = _exact(f"{KIND}.image.grid", image["grid"], frozenset(IMAGE_GRID_KEYS))
        bar = _exact(f"{KIND}.image.bar", image["bar"], BAR_KEYS)
        sha = mapping["sha256"]
        cfg = cls(
            name=name,
            engine_config=str(d["engine_config"]),
            registry_dir=Path(d["registry_dir"]),
            out_dir=Path(d["out_dir"]),
            results_dir=Path(d["results_dir"]),
            workers=int(d["workers"]),
            labels_dir=Path(labels["folder"]),
            labels_sha256={str(k): str(v) for k, v in dict(labels["sha256"]).items()},
            windows={str(k): Path(v) for k, v in dict(d["windows"]).items()},
            without_match=str(d["without_match"]),
            mapping={str(k): str(v) for k, v in dict(mapping["engine_a"] or {}).items()},
            mapping_sha256=None if sha is None else str(sha),
            sheet_crops=int(sheet["crops"]),
            sheet_seed=int(sheet["seed"]),
            input_gaps_s=tuple(float(g) for g in d["input_gaps_s"]),
            p1_radius_px=float(p1["radius_px"]),
            p1_frames=int(p1["frames"]),
            p1_frame_height_px=float(p1["frame_height_px"]),
            start={k: float(v) for k, v in dict(d["start"]).items()},
            grid={k: tuple(float(v) for v in grid[k]) for k in GRID_KEYS},
            max_wrong=float(sel["max_wrong"]),
            tie=float(sel["tie"]),
            sensitivity={
                str(k): tuple(float(x) for x in v) for k, v in dict(d["sensitivity"]).items()
            },
            bands={k: tuple(float(x) for x in bands[k]) for k in sorted(BAND_KEYS)},
            draws=int(boot["draws"]),
            seed=int(boot["seed"]),
            level=float(boot["level"]),
            targets={k: float(targets[k]) for k in TARGETS},
            boundary_s=float(d["boundary_s"]),
            transition_max_s=float(d["transition_max_s"]),
            p2_points={str(k): int(v) for k, v in dict(image["p2_points"]).items()},
            image_window_s=float(image["window_s"]),
            image_grid={k: tuple(float(v) for v in image_grid[k]) for k in IMAGE_GRID_KEYS},
            bar_accuracy_below=float(bar["accuracy_below"]),
            bar_wrong_above=float(bar["wrong_above"]),
        )
        cfg._check()
        return cfg

    def _check(self) -> None:
        possession.check_params(self.start)
        if ann.FINAL_PART in self.labels_dir.parts:
            raise EngineError(f"{KIND}.labels: the final segment's labels are never read here")
        if set(self.labels_sha256) != set(ann.FILES):
            raise EngineError(f"{KIND}.labels.sha256: needs exactly {list(ann.FILES)}")
        if unknown := sorted(set(self.windows) - set(ann.DEV_WINDOWS)):
            raise EngineError(f"{KIND}.windows: {unknown} are not development windows")
        if len(self.matches) < 2:
            raise EngineError(f"{KIND}.windows: at least two matches")
        if self.without_match not in self.matches:
            raise EngineError(f"{KIND}.without_match: no window of {self.without_match!r}")
        for w, team in self.mapping.items():
            if w not in self.windows or team not in pe.TEAMS:
                raise EngineError(f"{KIND}.team_mapping: {w}: {team!r} must be A or B, of a window")
        if unknown := sorted(set(self.sensitivity) - possession.KEYS):
            raise EngineError(f"{KIND}.sensitivity: unknown parameters {unknown}")
        for k, values in self.sensitivity.items():
            for v in values:
                self.params({k: v})
        if any(list(e) != sorted(set(e)) or not all(0 < x < 1 for x in e)
               for e in self.bands.values()):  # fmt: skip
            raise EngineError(f"{KIND}.bands: edges between 0 and 1, ascending")
        if min(self.workers, self.sheet_crops, self.p1_frames, self.draws) < 1:
            raise EngineError(f"{KIND}: workers, crops, p1.frames and draws must be positive")
        if not 0 < self.level < 1:
            raise EngineError(f"{KIND}.bootstrap.level: between 0 and 1")
        first = self.grid_points()[0]
        if any(abs(first[k] - self.start[k]) > 1e-9 for k in first):
            raise EngineError(f"{KIND}.grid: the starting candidates must be the first point")
        points = range(len(self.grid_points()))
        if set(self.p2_points) != {*self.matches, ALL} or any(
            i not in points for i in self.p2_points.values()
        ):
            raise EngineError(
                f"{KIND}.image.p2_points: a grid point for every match and {ALL!r}, no others"
            )
        for point in self.image_points():
            self.params({"image": point})
        if min(self.bar_accuracy_below, self.bar_wrong_above) < 0:
            raise EngineError(f"{KIND}.image.bar: both margins are at least 0")

    @property
    def matches(self) -> list[str]:
        return sorted({pw.match_of(w) for w in self.windows})

    def grid_points(self) -> list[dict[str, float]]:
        """Every grid point as stage parameters (``r_exit``, ``r_contest`` resolved), in
        grid order: the first value of each list varies slowest."""
        return [
            {
                "r_enter": r,
                "r_contest": r,
                "r_exit": round(r + margin, 6),
                "v_rel": v,
                "t_enter": t,
            }
            for r, margin, v, t in itertools.product(*(self.grid[k] for k in GRID_KEYS))
        ]

    def image_points(self) -> list[dict[str, float]]:
        """Every point of the fallback's grid as the stage's ``image`` parameters."""
        return [
            {
                "r_enter": r,
                "r_contest": r,
                "r_exit": round(r + margin, 6),
                "v_rel": v,
                "window_s": self.image_window_s,
            }
            for r, margin, v in itertools.product(*(self.image_grid[k] for k in IMAGE_GRID_KEYS))
        ]

    def params(self, point: Mapping[str, Any] | None = None) -> possession.PossessionParams:
        return possession.PossessionParams.from_dict({**self.start, **(point or {})})


# ---------------------------------------------------------------------------------------
# Windows: registry, labels, engine runs


@dataclass(frozen=True)
class Site:
    """What every step reads besides the config."""

    workspace: Path
    videos: Path
    engine: Mapping[str, Any]
    available: Mapping[str, Stage]

    def run_config(self, window_id: str, run_dir: Path) -> EngineConfig:
        """The frozen engine on one window: only the video and the run folder change."""
        return EngineConfig.from_dict(
            run_dir.name,
            {**self.engine, "video": ann.DEV_WINDOWS[window_id], "output_dir": str(run_dir.parent)},
        )

    def todo(self, window_id: str, run_dir: Path) -> list[str]:
        cfg = self.run_config(window_id, run_dir)
        return uncached_stages(cfg, self.workspace, self.videos, self.available)


def gate(cfg: BenchConfig, site: Site) -> dict[str, Any]:
    """The registry gate, one row per window's video, and the label files' hashes.

    Raises:
        EngineError: if a label file is not the frozen one.
        registry.RegistryError: if a video is unregistered or may not be analysed.
    """
    reg = registry.load_registry(site.workspace / cfg.registry_dir)
    rows = {}
    for w in cfg.windows:
        row = registry.footage_for(site.videos / ann.DEV_WINDOWS[w], site.videos, reg)
        registry.require_analysis(row)
        rows[row.source_id] = row
    for name, want in cfg.labels_sha256.items():
        path = site.workspace / cfg.labels_dir / name
        got = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "no file"
        if got != want:
            raise EngineError(
                f"{name}: {got}, the config names {want}; a changed label needs a new "
                "freeze (ACTIVE.md, section 5.17)"
            )
    return registry.provenance(list(rows.values()), [])


def require_runs(cfg: BenchConfig, site: Site) -> None:
    """Raises ``EngineError`` unless every window has a full run of the frozen engine."""
    missing = {w: todo for w, d in cfg.windows.items() if (todo := site.todo(w, d))}
    if missing:
        lines = "; ".join(f"{w}: {', '.join(todo)}" for w, todo in missing.items())
        raise EngineError(f"stages without a valid run ({lines}); run --step runs")


def run_windows(
    cfg: BenchConfig, site: Site, revision: Revision, log: Callable[[str], None]
) -> tuple[str, ...]:
    """Step ``runs``: the windows it ran the engine on.

    Raises:
        EngineError: if a run outside ``out_dir`` no longer holds; nothing is run then.
    """
    todo = [w for w, d in cfg.windows.items() if site.todo(w, d)]
    for w in todo:
        if not cfg.windows[w].is_relative_to(cfg.out_dir):
            raise EngineError(
                f"{w}: the run {cfg.windows[w]} does not hold under {cfg.engine_config} and "
                f"lies outside {cfg.out_dir}; point the window to a folder of its own"
            )
    for k, w in enumerate(todo, 1):
        log(f"{k}/{len(todo)} {w}")
        start = time.perf_counter()
        run_cfg = site.run_config(w, cfg.windows[w])
        run_engine(run_cfg, site.workspace, site.videos, site.available, revision)
        log(f"  {time.perf_counter() - start:.0f} s")
    return tuple(todo)


def load_windows(cfg: BenchConfig, workspace: Path, only: str | None = None) -> list[Window]:
    labels = ann.load(workspace / cfg.labels_dir)
    return [
        pw.load_window(w, workspace / d, labels)
        for w, d in cfg.windows.items()
        if only is None or w == only
    ]


def write_sheets(cfg: BenchConfig, site: Site, log: Callable[[str], None]) -> Path:
    """Step ``sheets``: one picture per window and ``crops.csv`` with what it shows."""
    from bfcv.engine.teams import frame_images

    folder = site.workspace / cfg.out_dir / "sheets"
    folder.mkdir(parents=True, exist_ok=True)
    listed = []
    for w in load_windows(cfg, site.workspace):
        rows = pw.crop_rows(w.tracks, w.shots, cfg.sheet_crops, cfg.sheet_seed)
        video = site.videos / ann.DEV_WINDOWS[w.window_id]
        images = dict(frame_images(video, w.frames, rows["frame"].astype(int).tolist(), "seek"))
        sheet = pw.draw_sheet(rows, images, w.window_id, cfg.sheet_crops)
        if not cv2.imwrite(str(folder / f"{w.window_id}.png"), sheet):
            raise EngineError(f"cannot write {folder / w.window_id}.png")
        rows = rows.assign(window_id=w.window_id, engine_team=rows["team"])
        rows["crop"] = rows.groupby("engine_team").cumcount() + 1
        listed.append(rows[["window_id", "engine_team", "crop", "frame", "t_s", "track_id"]])
        log(f"  {w.window_id}")
    pd.concat(listed).to_csv(folder / "crops.csv", index=False)
    return folder


# ---------------------------------------------------------------------------------------
# Arms (states in the engine's team names)


def _candidates(w: Window) -> pd.DataFrame:
    """The people every arm may pick: field roles, no referees (as the stage's own)."""
    t = w.tracks
    return t[t["role"].isin(possession.FIELD_ROLES) & (t["team"] != "referee")]


def _in_view(w: Window, states: NDArray[np.str_]) -> NDArray[np.str_]:
    """``states`` on the engine's live frames, its view state elsewhere."""
    kind = dict(zip(w.shots["shot_id"], w.shots["shot_type"], strict=True))
    view = [possession.VIEW_OF_SHOT[kind[s]] for s in w.shot_id]
    return pe.merge_non_live(np.where(w.main, states, view))


def p0(w: Window) -> NDArray[np.str_]:
    """The team of the nearest player on each frame with an observed ball: in metres where
    the calibration is valid, in the player's own box heights elsewhere."""
    people, ball = _candidates(w), w.ball[w.ball["ball_state"] == "observed"]
    valid = ball["calib_valid"].astype(bool)
    metres = {"pitch_x_m": "x", "pitch_y_m": "y"}
    near_m = pe.nearest_player(
        people.dropna(subset=list(metres)).rename(columns=metres)[
            ["frame", "track_id", "team", "x", "y"]
        ],
        ball[valid].rename(columns=metres)[["frame", "x", "y"]],
    )
    near_px = pe.nearest_player(
        pd.DataFrame(
            {
                "frame": people["frame"],
                "track_id": people["track_id"],
                "team": people["team"],
                "x": people["foot_x_px"],
                "y": people["foot_y_px"],
                "unit": people["y2_px"] - people["y1_px"],
            }
        ),
        ball[~valid].rename(columns={"x_px": "x", "y_px": "y"})[["frame", "x", "y"]],
    )
    nearest = pd.concat([d for d in (near_m, near_px) if len(d)] or [near_m])
    return _in_view(w, pe.p0_states(w.frames["frame"], nearest))


def p1(w: Window, cfg: BenchConfig) -> NDArray[np.str_]:
    """The reel's rule on each main-camera shot by itself, pixels at 1080p."""
    scale = cfg.p1_frame_height_px / w.height_px
    people, ball = _candidates(w), w.ball
    people_px = pd.DataFrame(
        {
            "frame": people["frame"],
            "track_id": people["track_id"],
            "team": people["team"],
            "x": people["foot_x_px"] * scale,
            "y": people["foot_y_px"] * scale,
            "shot_id": people["shot_id"],
        }
    )
    seen = ball["ball_state"] == "observed"
    ball_px = pd.DataFrame(
        {
            "frame": ball["frame"],
            "x": (ball["x_px"] * scale).where(seen),
            "y": (ball["y_px"] * scale).where(seen),
        }
    )
    out = np.full(len(w.frames), "unknown", dtype=object)
    for shot in np.unique(w.shot_id[w.main]):
        on = w.shot_id == shot
        of_shot = people_px[people_px["shot_id"] == shot].drop(columns="shot_id")
        out[on] = pe.p1_states(
            w.frames["frame"][on], of_shot, ball_px[on], cfg.p1_radius_px, cfg.p1_frames
        )
    return _in_view(w, out)


@dataclass(frozen=True)
class P2:
    """The stage's decision per frame."""

    state: NDArray[np.str_]
    reason: NDArray[np.str_]
    mode: NDArray[np.str_]


def p2(w: Window, params: possession.PossessionParams) -> P2:
    """The possession stage's own function on the window's tables."""
    table = possession.possession_table(
        w.window_id, w.frames, w.shots, w.tracks, w.ball, params, w.pitch, w.fps
    )
    states = pe.pred_states(table["team_possession"], table["view_state"])
    return P2(
        pe.merge_non_live(states),
        table["reason"].to_numpy(str),
        table["evidence_mode"].to_numpy(str),
    )


# ---------------------------------------------------------------------------------------
# Selection


def pick(per_point: Mapping[int, pe.Score], max_wrong: float, tie: float) -> int:
    """Of the grid points with wrong confident attribution of at most ``max_wrong``, the
    one with the highest all-interval accuracy; within ``tie`` of it, the lowest wrong
    attribution, then the earliest point. If no point is within the bound, the one with the
    lowest wrong attribution, then the earliest."""
    m = {i: pe.metrics(s) for i, s in per_point.items()}

    def wrong_then_first(i: int) -> tuple[float, int]:
        return round(m[i]["wrong_confident"], 9), i

    within = [i for i, v in m.items() if v["wrong_confident"] <= max_wrong + 1e-12]
    if not within:
        return min(m, key=wrong_then_first)
    best = max(m[i]["all_interval_accuracy"] for i in within)
    near = [i for i in within if m[i]["all_interval_accuracy"] >= best - tie - 1e-12]
    return min(near, key=wrong_then_first)


# ---------------------------------------------------------------------------------------
# Metrics of section 5.18


def extra_metrics(s: pe.Score) -> dict[str, float]:
    """Shares of reference live time (``docs/possession.md``, 7.3: K, U and C beside the
    reference's own), and replay leakage: team possession or a contest predicted on
    reference non-live time, in seconds and as a share of it."""
    live: Counter[str] = Counter()
    ref: Counter[str] = Counter()
    away: Counter[str] = Counter()
    for (r, p), v in s.confusion.items():
        if r == pe.NON_LIVE:
            away[p] += v
        else:
            live[p] += v
            ref[r] += v
    total, outside = sum(live.values()), sum(away.values())
    leaked = sum(away[p] for p in ("A", "B", "contested"))

    def share(v: float, of: float) -> float:
        return v / of if of > 0 else math.nan

    return {
        "ref_live_s": total,
        "unknown_of_live": share(live["unknown"], total),
        "unattributed_of_live": share(live["unattributed"], total),
        "contested_of_live": share(live["contested"], total),
        "engine_non_live_of_live": share(live[pe.NON_LIVE], total),
        "ref_unattributed_of_live": share(ref["unattributed"], total),
        "ref_contested_of_live": share(ref["contested"], total),
        "ref_stopped_of_live": share(ref["stopped"], total),
        "ref_non_live_s": outside,
        "replay_leakage_s": leaked,
        "replay_leakage": share(leaked, outside),
    }


def team_metrics(s: pe.Score) -> dict[str, float]:
    """Accuracy on reference A time and on B time, and their mean (NaN if one is empty):
    naming one team throughout scores 0.5 however one-sided the window is."""
    out: dict[str, float] = {}
    for team in pe.TEAMS:
        hit = s.confusion[(team, team)]
        decided = hit + s.confusion[(team, pw.OTHER_TEAM[team])]
        total = sum(v for (r, _), v in s.confusion.items() if r == team)
        out[f"all_interval_{team}"] = hit / total if total > 0 else math.nan
        out[f"conditional_{team}"] = hit / decided if decided > 0 else math.nan
    for kind in ("all_interval", "conditional"):
        out[f"balanced_{kind}"] = (out[f"{kind}_A"] + out[f"{kind}_B"]) / 2
    return out


def per_match(scores: Iterable[tuple[str, pe.Score]]) -> dict[str, pe.Score]:
    """Each match's windows pooled, the share error taken from the summed seconds."""
    groups: dict[str, list[pe.Score]] = {}
    for match, s in scores:
        groups.setdefault(match, []).append(s)
    return {m: pe.share_from_sums(pe.pool(g)) for m, g in groups.items()}


def scope_metrics(scores: Sequence[tuple[str, pe.Score]]) -> dict[str, float]:
    """Every metric of a set of windows (``(match, score)``). A and B are different clubs in
    every match, so the accuracies by team are given for one match only; the balanced ones
    are averaged over the matches that have both teams."""
    matches = per_match(scores)
    total = pe.pool(matches.values())
    by_team = [team_metrics(s) for s in matches.values()]
    out = {**pe.metrics(total), **extra_metrics(total)}
    if len(by_team) == 1:
        out.update(by_team[0])
    for k in ("balanced_all_interval", "balanced_conditional"):
        known = [b[k] for b in by_team if not math.isnan(b[k])]
        out[k] = float(np.mean(known)) if known else math.nan
    return out


def band(value: float, edges: Sequence[float]) -> str:
    """The band of a share between 0 and 1; an edge belongs to the band above it."""
    k = int(np.searchsorted(edges, value, side="right"))
    ends = (0.0, *edges, 1.0)
    return f"{ends[k]:g}-{ends[k + 1]:g}"


def judge(
    metrics: Mapping[str, float], p1_margin: float, targets: Mapping[str, float]
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Section 8's rows as a development reading, and whether the four that decide what
    follows are all met. A metric without a value is not met."""
    values = {**metrics, "p1_margin": p1_margin}
    rows = {}
    for k, side in TARGETS.items():
        v, limit = float(values[k]), targets[k]
        met = v >= limit - 1e-12 if side == "min" else v <= limit + 1e-12
        rows[k] = {"value": v, side: limit, "met": bool(met)}
    return rows, all(rows[k]["met"] for k in DECIDING)


# ---------------------------------------------------------------------------------------
# Tasks


@dataclass(frozen=True)
class _Task:
    cfg: BenchConfig
    workspace: Path
    window_id: str
    lomo_point: int = 0
    all_point: int = 0

    def window(self) -> Window:
        (w,) = load_windows(self.cfg, self.workspace, only=self.window_id)
        return w


def _score(w: Window, pred: NDArray[np.str_], cfg: BenchConfig, **options: Any) -> pe.Score:
    return pe.score_run(w.ref.state, pred, w.dur, w.t, segment=w.ref.segment,
                        max_transition_s=cfg.transition_max_s, **options)  # fmt: skip


def _grid_task(task: _Task) -> dict[int, pe.Score]:
    cfg, w = task.cfg, task.window()
    engine_a = cfg.mapping[w.window_id]
    out = {}
    for i, point in enumerate(cfg.grid_points()):
        pred = pw.to_label_teams(p2(w, cfg.params(point)).state, engine_a)
        out[i] = _score(w, pred, cfg)
    return out


@dataclass
class WindowResult:
    window_id: str
    match: str
    scores: dict[str, pe.Score]
    same_frames: dict[str, tuple[float, float, float]]
    inputs: dict[str, float]
    keeper: list[dict[str, Any]]
    wrong: pd.DataFrame
    predictions: pd.DataFrame


def _keeper_spells(w: Window, arms: Mapping[str, NDArray[np.str_]]) -> list[dict[str, Any]]:
    """Each keeper spell with the seconds each arm gives to each state."""
    out = []
    for k in range(int(w.ref.keeper.max(initial=-1)) + 1):
        on = w.ref.keeper == k
        if not on.any():
            continue
        spell: dict[str, Any] = {
            "window_id": w.window_id,
            "team": str(w.ref.state[on][0]),
            "start_s": float(w.t[on][0]),
            "seconds": float(w.dur[on].sum()),
        }
        for arm, pred in arms.items():
            held = pd.Series(w.dur[on]).groupby(pred[on]).sum()
            spell[f"{arm}_s"] = {str(s): round(float(v), 3) for s, v in held.items()}
        out.append(spell)
    return out


def _final_task(task: _Task) -> WindowResult:
    cfg, w = task.cfg, task.window()
    engine_a = cfg.mapping[w.window_id]
    grid = cfg.grid_points()

    def stage(point: Mapping[str, float]) -> P2:
        r = p2(w, cfg.params(point))
        return P2(pw.to_label_teams(r.state, engine_a), r.reason, r.mode)

    staged = {
        "P2-start": stage(grid[0]),
        "P2-lomo": stage(grid[task.lomo_point]),
        "P2-all": stage(grid[task.all_point]),
    }
    arms = {
        "P0": pw.to_label_teams(p0(w), engine_a),
        "P1": pw.to_label_teams(p1(w, cfg), engine_a),
        **{arm: r.state for arm, r in staged.items()},
    }
    keep = ~pe.near_boundary(w.ref.state, w.t, w.dur, cfg.boundary_s)
    scores: dict[str, pe.Score] = {}
    for arm, pred in arms.items():
        reason = staged[arm].reason if arm in staged else None
        scores[arm] = _score(w, pred, cfg, reason=reason)
        scores[f"{arm}~nb"] = _score(w, pred, cfg, keep=keep)
    for arm, r in staged.items():
        scores[f"{arm}~spatial"] = _score(w, r.state, cfg, keep=r.mode == "spatial")
        scores[f"{arm}~none"] = _score(w, r.state, cfg, keep=r.mode == "none")
    for k, values in cfg.sensitivity.items():
        for v in values:
            pred = stage({**grid[task.lomo_point], k: v}).state
            scores[f"P2-lomo@{k}={v:g}"] = _score(w, pred, cfg)
    predictions = pd.DataFrame(
        {"frame": w.frames["frame"], "t_s": w.t, "dur_s": w.dur, "ref": w.ref.state, **arms}
    )
    for arm, r in staged.items():
        predictions[f"{arm}_reason"] = r.reason
    lomo_ = staged["P2-lomo"]
    wrong = pe.wrong_spans(w.ref.state, lomo_.state, w.dur, w.t, lomo_.reason)
    frame = w.frames["frame"].to_numpy(np.int64)
    for c in ("first", "last"):
        wrong[c] = frame[wrong[c].to_numpy(np.int64)]
    wrong.insert(0, "window_id", w.window_id)
    return WindowResult(
        window_id=w.window_id,
        match=w.match,
        scores=scores,
        same_frames={
            f"{arm}|P1": pe.same_frames_hits(w.ref.state, r.state, arms["P1"], w.dur)
            for arm, r in staged.items()
        },
        inputs=pw.input_seconds(w, cfg.input_gaps_s),
        keeper=_keeper_spells(w, {a: arms[a] for a in ("P0", "P1", "P2-lomo")}),
        wrong=wrong.rename(columns={"first": "first_frame", "last": "last_frame"}),
        predictions=predictions,
    )


def _map(fn: Callable[[_Task], Any], tasks: Sequence[_Task], workers: int) -> list[Any]:
    if workers == 1:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fn, tasks))


# ---------------------------------------------------------------------------------------
# E1


def require_mapping(cfg: BenchConfig) -> None:
    """Raises ``EngineError`` unless the config holds the confirmed mapping of every window."""
    if cfg.mapping_sha256 is None:
        raise EngineError(
            f"{KIND}.team_mapping is not confirmed: set engine_a for every window from the "
            "sheets and, once the owner confirms it, its sha256"
        )
    if missing := sorted(set(cfg.windows) - set(cfg.mapping)):
        raise EngineError(f"{KIND}.team_mapping: no team for {missing}")
    if (got := pw.mapping_sha256(cfg.mapping)) != cfg.mapping_sha256:
        raise EngineError(f"{KIND}.team_mapping: its hash {got} differs from the confirmed one")


def _rows(variant: str, values: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {"check": "possession_e", "variant": variant, "metric": k, "value": float(v)}
        for k, v in values.items()
    ]


def _sums(matches: Mapping[str, pe.Score]) -> dict[str, list[float]]:
    s = list(matches.values())
    return {
        "match": [x.match for x in s],
        "both": [x.both for x in s],
        "ref_ab": [x.ref_ab for x in s],
        "wrong": [x.both - x.match for x in s],
    }


def intervals(
    results: Sequence[WindowResult],
    cfg: BenchConfig,
    arms: Sequence[str] = ("P0", "P1", *P2_ARMS),
    pairs: Sequence[tuple[str, str]] = (("P2-lomo", "P1"),),
) -> dict[str, dict[str, float]]:
    """Intervals from resampling the matches, per arm, and per pair of arms for the first
    minus the second: on all reference team time, and on the frames where both decide. The
    selection is not repeated inside a draw."""

    def bounds(num: Sequence[float], den: Sequence[float], name: str) -> dict[str, float]:
        lo, hi = pe.bootstrap_ratio(num, den, cfg.draws, cfg.seed, cfg.level)
        return {f"{name}_lo": lo, f"{name}_hi": hi}

    sums = {arm: _sums(per_match((r.match, r.scores[arm]) for r in results)) for arm in arms}
    out: dict[str, dict[str, float]] = {}
    for arm, s in sums.items():
        out[arm] = {}
        for name, (num, den) in INTERVAL_METRICS.items():
            out[arm].update(bounds(s[num], s[den], name))
    for one, other in pairs:
        a, b = sums[one], sums[other]
        same: dict[str, NDArray[np.float64]] = {}
        for r in results:
            same[r.match] = same.get(r.match, np.zeros(3)) + np.array(
                r.same_frames[f"{one}|{other}"]
            )
        gain = [x - y for x, y in zip(a["match"], b["match"], strict=True)]
        out[f"{one}-{other}"] = {
            "all_interval_accuracy": sum(gain) / sum(a["ref_ab"]),
            **bounds(gain, a["ref_ab"], "all_interval_accuracy"),
            **bounds([v[0] - v[1] for v in same.values()], [v[2] for v in same.values()],
                     "same_frames_margin"),
        }  # fmt: skip
    return out


def scopes_of(results: Sequence[WindowResult], cfg: BenchConfig) -> dict[str, list[WindowResult]]:
    """The windows of every reporting scope: each window, each match, all, all without one
    match, and the coverage bands."""
    scopes: dict[str, list[WindowResult]] = {r.window_id: [r] for r in results}
    for m in cfg.matches:
        scopes[m] = [r for r in results if r.match == m]
    scopes[POOLED] = list(results)
    scopes[f"{POOLED}_without_{cfg.without_match}"] = [
        r for r in results if r.match != cfg.without_match
    ]
    for name, edges in cfg.bands.items():
        for r in results:
            live = r.inputs["ref_live_s"]
            share = r.inputs[f"{name}_live_s"] / live if live > 0 else 0.0
            scopes.setdefault(f"{name} {band(share, edges)}", []).append(r)
    return scopes


ByScope = dict[tuple[str, str], dict[str, float]]


def scope_rows(
    scopes: Mapping[str, Sequence[WindowResult]],
) -> tuple[list[dict[str, Any]], ByScope, ByScope]:
    """The result rows of every arm, and of every pair on the frames both decide, in every
    scope; and the same values keyed by (arm or pair, scope)."""
    rows: list[dict[str, Any]] = []
    metrics: ByScope = {}
    same: ByScope = {}
    for scope, rs in scopes.items():
        for arm in rs[0].scores:
            metrics[arm, scope] = scope_metrics([(r.match, r.scores[arm]) for r in rs])
            rows += _rows(f"{arm}/{scope}", metrics[arm, scope])
        for key in rs[0].same_frames:
            a, b, total = (sum(r.same_frames[key][i] for r in rs) for i in range(3))
            same[key, scope] = {
                "arm_accuracy": a / total if total else math.nan,
                "p1_accuracy": b / total if total else math.nan,
                "margin": (a - b) / total if total else math.nan,
                "seconds": total,
            }
            rows += _rows(f"{key}/{scope}", same[key, scope])
    return rows, metrics, same


def run_bench(
    cfg: BenchConfig,
    site: Site,
    provenance: Mapping[str, Any],
    revision: Revision,
    log: Callable[[str], None],
) -> StepResult:
    """Step ``score``: the grid, the selection, the arms, results, decisions and the card."""
    t_start = time.perf_counter()
    grid = cfg.grid_points()
    windows = list(cfg.windows)
    log(f"grid: {len(grid)} points x {len(windows)} windows")
    tasks = [_Task(cfg, site.workspace, w) for w in windows]
    scores = dict(zip(windows, _map(_grid_task, tasks, cfg.workers), strict=True))
    match_of = {w: pw.match_of(w) for w in windows}
    folds, final = pe.leave_one_match_out(
        scores, match_of, lambda per_point: pick(per_point, cfg.max_wrong, cfg.tie)
    )
    log(f"folds: {folds}; all matches: {final}")
    tasks = [_Task(cfg, site.workspace, w, folds[match_of[w]], final) for w in windows]
    results: list[WindowResult] = _map(_final_task, tasks, cfg.workers)

    without = f"{POOLED}_without_{cfg.without_match}"
    scopes = scopes_of(results, cfg)
    rows, metrics, same = scope_rows(scopes)
    bounds = {
        POOLED: intervals(results, cfg),
        without: intervals(scopes[without], cfg),
    }
    for scope, per_arm in bounds.items():
        for arm, values in per_arm.items():
            rows += _rows(f"{arm}/{scope}", values)
    for i, point in enumerate(grid):
        pooled = pe.metrics(pe.pool(scores[w][i] for w in windows))
        rows += _rows(f"grid{i:03d}/{POOLED}", {**point, **pooled})

    def tuning(i: int, held_out: str | None) -> dict[str, Any]:
        """How the chosen point scores on the matches it was chosen on."""
        m = pe.metrics(pe.pool(scores[w][i] for w in windows if match_of[w] != held_out))
        return {
            "all_interval_accuracy": m["all_interval_accuracy"],
            "wrong_confident": m["wrong_confident"],
            "within_bound": bool(m["wrong_confident"] <= cfg.max_wrong + 1e-12),
        }

    chosen = {m: {"grid_point": i, **grid[i], "tuning": tuning(i, m)} for m, i in folds.items()}
    chosen_all = {"grid_point": final, **grid[final], "tuning": tuning(final, None)}
    for m, c in {**chosen, "all": chosen_all}.items():
        rows += _rows(f"fold/{m}", {k: v for k, v in c.items() if k != "tuning"})

    section_8, freeze = judge(
        metrics["P2-lomo", POOLED], same["P2-lomo|P1", POOLED]["margin"], cfg.targets
    )
    pooled_all = {arm: pe.pool(r.scores[arm] for r in results) for arm in ("P0", "P1", *P2_ARMS)}
    decisions = {
        "folds": chosen,
        "all": chosen_all,
        "start": dict(cfg.start),
        "section_8": section_8,
        "next": "freeze the setting; step 2.6 can be proposed"
        if freeze
        else "one proposal for the largest cause of error; no new grid",
        "better_with_teams_swapped": [
            r.window_id
            for r in results
            if r.scores["P2-lomo"].both - r.scores["P2-lomo"].match > r.scores["P2-lomo"].match
        ],
        "keeper_spells": [s for r in results for s in r.keeper],
        "confusion_s": {
            arm: {f"{r}|{p}": v for (r, p), v in sorted(s.confusion.items())}
            for arm, s in pooled_all.items()
        },
        "reasons_s": {
            arm: {f"{k}|{rc}": v for (k, rc), v in sorted(pooled_all[arm].reasons.items())}
            for arm in P2_ARMS
        },
    }
    out = site.workspace / cfg.out_dir
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    for r in results:
        r.predictions.to_parquet(out / "predictions" / f"{r.window_id}.parquet", index=False)
    wrong = pd.concat([r.wrong for r in results]).sort_values("seconds", ascending=False)
    wrong.to_csv(out / "wrong_spans.csv", index=False)
    (out / "decisions.json").write_text(json.dumps(decisions, indent=2) + "\n")
    path = write_results(
        results_table(rows, cfg.name, revision),
        site.workspace / cfg.results_dir,
        cfg.name,
        revision,
    )
    card = {
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "workers": cfg.workers,
        "wall_s": time.perf_counter() - t_start,
        "engine_config": cfg.engine_config,
        "runs": {w: str(d) for w, d in cfg.windows.items()},
        "labels_sha256": dict(cfg.labels_sha256),
        "team_mapping": dict(cfg.mapping),
        "team_mapping_sha256": cfg.mapping_sha256,
        "results": str(path),
        **provenance,
    }
    (out / "run.json").write_text(json.dumps(card, indent=2) + "\n")
    return StepResult(results=path, rows=tuple(rows), decisions=decisions)


# ---------------------------------------------------------------------------------------
# Steps


@dataclass(frozen=True)
class StepResult:
    """What a step gives back: the windows it ran, its input table, its folder, or E1's
    results."""

    ran: tuple[str, ...] = ()
    table: pd.DataFrame | None = None
    folder: Path | None = None
    results: Path | None = None
    rows: tuple[dict[str, Any], ...] = ()
    decisions: Mapping[str, Any] | None = None


def _inputs(cfg: BenchConfig, site: Site, revision: Revision) -> StepResult:
    per = {w.window_id: pw.input_seconds(w, cfg.input_gaps_s)
           for w in load_windows(cfg, site.workspace)}  # fmt: skip
    table = pw.input_table(per, cfg.without_match)
    rows = [
        row
        for scope, values in table.iterrows()
        for row in _rows(f"inputs/{scope}", {str(k): v for k, v in values.items()})
    ]
    name = f"{cfg.name}_inputs"
    path = write_results(
        results_table(rows, name, revision), site.workspace / cfg.results_dir, name, revision
    )
    return StepResult(table=table, results=path, rows=tuple(rows))


def run_step(
    step: str,
    cfg: BenchConfig,
    workspace: Path,
    videos: Path,
    config_path: Callable[[str], Path],
    revision: Revision,
    available: Mapping[str, Stage],
    log: Callable[[str], None] = print,
) -> StepResult:
    """One step of the module docstring. ``config_path`` resolves a config name.

    Raises:
        EngineError: on an unknown step, or if what the step needs is missing or changed.
        registry.RegistryError: if a video is unregistered or may not be analysed.
    """
    if step not in STEPS:
        raise EngineError(f"unknown step {step!r}; one of {list(STEPS)}")
    engine = yaml.safe_load(config_path(cfg.engine_config).read_text())[RUN_KIND]
    site = Site(workspace, videos, engine, available)
    provenance = gate(cfg, site)
    if step in ("score", "image"):
        require_mapping(cfg)
    if step == "runs":
        return StepResult(ran=run_windows(cfg, site, revision, log))
    require_runs(cfg, site)
    if step == "inputs":
        return _inputs(cfg, site, revision)
    if step == "sheets":
        return StepResult(folder=write_sheets(cfg, site, log))
    if step == "image":
        from bfcv.engine import bench_possession_e2

        return bench_possession_e2.run_image(cfg, site, provenance, revision, log)
    return run_bench(cfg, site, provenance, revision, log)


SUMMARY_METRICS = (
    "conditional_accuracy",
    "all_interval_accuracy",
    "known_team_coverage",
    "wrong_confident",
    "state_accuracy",
    "balanced_all_interval",
    "share_error_abs_mean_pts",
    "unknown_of_live",
    "replay_leakage",
)


def summary_table(rows: Sequence[Mapping[str, Any]], scope: str = POOLED) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df = df[df["variant"].str.endswith(f"/{scope}") & df["variant"].str.startswith("P")]
    df = df[df["metric"].isin(SUMMARY_METRICS)]
    table = df.pivot_table(index="variant", columns="metric", values="value", aggfunc="first")
    return table[[m for m in SUMMARY_METRICS if m in table.columns]]
