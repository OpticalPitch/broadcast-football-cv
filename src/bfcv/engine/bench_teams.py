"""Teams benchmark on SoccerNet GSR (``docs/plans/ACTIVE.md``, section 5.5, step 1.6).

The teams stage's own code (``bfcv.engine.teams``) labels the tracklets of the tracking
benchmark's cache (``bfcv.engine.bench_tracking``, ByteTrack K0 at its starting values)
on every frame of GSR valid.

Runs. Each game's clips, in match time order, form one pseudo-run and each clip is one
shot: one team fit per run, so A and B must hold across 18 to 21 cuts. The cut between two
clips is harder than a broadcast cut (minutes apart, both halves).

Team identity. GSR's ``left`` and ``right`` name the side a team defends in a clip. Per
game, each clip's two sides are oriented to two kit groups by the median torso Lab colour
of GSR's field-player boxes on ``identity.frames_per_clip`` frames (a two-way choice per
clip; the two sides are always different teams), and checked against the half rule
(sides swap at half-time). A clip where the two disagree must be listed in
``identity.checked`` with the decision taken by eye (``kit`` or ``half``) before anything
is scored; otherwise the run stops and names it. Keepers take their side's identity;
referees have none. Only GSR boxes and pixels are used, never a prediction.

Inputs: a detector's cached boxes (``detectors``) or GSR's own boxes (``gsr_boxes``; GSR's
referee role, keepers as players: no detection or role error), tracked by the stage's
tracker at ``tracker``. Own rows are matched to GSR people per frame by
``bench_tracking.clear_matches`` at ``match_iou``; rows in GSR ``other`` boxes are ignore
regions and not scored.

Arms (section 5.5): feature arms ``features`` (per run), each on ``grid`` (``n_min`` by
``margin_min`` by ``occlusion_filter``), leave one game out; the per-shot variant of the
selected feature; R1 (``referee_kit``); keeper rules G1 (``unknown``), G2 (``side``) on
``outlier_quantile`` by LOGO; G2p (oracle: the side vote on GSR's pitch x of the matched
people, reference only). K1t: step 1.4's K1 image linking with the final teams kept
apart, next to K0 and K1 recomputed on the same tracklets (reference only).

Metrics, with one A/B mapping per run (the better of the two on field-player rows):

- Field-player rows (own rows matched to a GSR player with an identity): ``correct``,
  ``wrong``, ``unknown``, ``referee`` shares; ``U = correct - wrong_weight * wrong``;
  ``accuracy`` on assigned rows; ``coverage`` (assigned over all).
- Shots with at least ``min_shot_rows`` assigned matched field and keeper rows: purity with
  the shot's own mapping (median, worst tenth, share under 0.8), lift (purity minus the
  larger side's share), flips (the shot's mapping differs from the run's); the
  consistency gap (accuracy with per-shot mappings minus with the run's).
- Temporal: A to B changes over consecutive matched rows of one GSR person (unknown
  skipped), per person-minute, all and within one tracklet; the impurity ceiling (field
  rows whose GSR identity differs from their tracklet's majority), an input property.
- Keeper rows: role goalkeeper; team correct, wrong, unknown, referee. Outlier rows
  (reasons outlier and keeper_side) matched to GSR: the share that are keepers.
- Referee rows: labelled referee; labelled A or B (leak). False referees: field rows
  labelled referee.
- Own rows matched to no GSR person (outside ignore regions) with A or B, over all A and B
  rows.
- Tracklets and field rows by reason; crop decode and feature seconds; peak RSS.

Selection (section 5.5, fixed before the run) is ``recommend``. Leakage: H1g chose T3 (T2
the runner-up) on GSR clips that include valid ones; GSR test was read for team purity
by H1 and H1g. The test split is not read here.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from bfcv import registry
from bfcv.engine import bench_detection, bench_tracking, teams, track
from bfcv.engine.run import ENGINE_VERSION, EngineError, peak_rss_mib
from bfcv.eval.results import Revision, machine_id, results_table, write_results
from bfcv.tracklets import Association

KIND = "engine_bench_teams"
GSR_INPUT = bench_tracking.GSR_INPUT
POOLED = "pooled"
BOX = bench_tracking.BOX
REFEREE_CODE = -2
UNKNOWN_CODE = -1
GRID_KEYS = ("n_min", "margin_min", "occlusion_filter")

BENCH_KEYS = frozenset(
    {
        "dataset",
        "registry_dir",
        "detections_dir",
        "tracklets_dir",
        "out_dir",
        "results_dir",
        "fps",
        "match_iou",
        "ignore_min_share",
        "workers",
        "detectors",
        "primary",
        "confirm",
        "gsr_boxes",
        "tracker",
        "identity",
        "base",
        "features",
        "grid",
        "incumbent",
        "simpler",
        "outlier_quantile",
        "selection",
        "min_shot_rows",
        "linking",
        "nominal_height_m",
    }
)
SELECTION_KEYS = frozenset(
    {
        "coverage_min",
        "wrong_weight",
        "better_points",
        "tie_points",
        "worst_game_points",
        "scope_points",
        "referee_leak_cut",
        "false_referee_max",
        "keeper_wrong_cut",
        "keeper_u_cost",
        "outlier_precision_min",
        "keeper_accuracy_min",
        "runtime_factor",
        "runtime_points",
    }
)


@dataclass(frozen=True)
class Selection:
    """The selection rule's numbers (section 5.5); shares, not points (0.02 is 2 points)."""

    coverage_min: float
    wrong_weight: float
    better_points: float
    tie_points: float
    worst_game_points: float
    scope_points: float
    referee_leak_cut: float
    false_referee_max: float
    keeper_wrong_cut: float
    keeper_u_cost: float
    outlier_precision_min: float
    keeper_accuracy_min: float
    runtime_factor: float
    runtime_points: float


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_teams`` config (module docstring)."""

    name: str
    dataset: str
    registry_dir: str
    detections_dir: str
    tracklets_dir: str
    out_dir: str
    results_dir: str
    fps: float
    match_iou: float
    ignore_min_share: float
    workers: int
    detectors: Mapping[str, Mapping[str, Any]]
    primary: str
    confirm: tuple[str, ...]
    gsr_boxes: bool
    tracker: Mapping[str, Any]
    frames_per_clip: int
    checked: Mapping[str, str]
    base: Mapping[str, Any]
    features: Mapping[str, Mapping[str, Any]]
    grid: tuple[dict[str, Any], ...]
    incumbent: str
    simpler: tuple[str, ...]
    outlier_quantile: tuple[float, ...]
    selection: Selection
    min_shot_rows: int
    link_points: tuple[Association, ...]
    link_raw: tuple[dict[str, Any], ...]
    nominal_height_m: float

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(BENCH_KEYS - set(d)), sorted(set(d) - BENCH_KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        detectors = dict(d["detectors"] or {})
        for det_name, params in detectors.items():
            if det_name == GSR_INPUT:
                raise EngineError(f"{name}: detector name {GSR_INPUT} is GSR's own boxes")
            bench_detection.detect.Arm.from_dict(params)
        primary, confirm = str(d["primary"]), tuple(str(c) for c in d["confirm"] or ())
        if primary not in detectors or not set(confirm) <= set(detectors):
            raise EngineError(f"{name}: primary and confirm must name detectors")
        track.TrackerParams.from_dict(d["tracker"])
        identity = d["identity"]
        if not isinstance(identity, Mapping) or set(identity) != {"frames_per_clip", "checked"}:
            raise EngineError(f"{name}: identity needs frames_per_clip and checked")
        checked = {str(k): str(v) for k, v in (identity["checked"] or {}).items()}
        if bad := sorted(v for v in checked.values() if v not in ("kit", "half")):
            raise EngineError(f"{name}: identity.checked values must be kit or half: {bad}")
        grid_raw = d["grid"]
        if not isinstance(grid_raw, Mapping) or set(grid_raw) != set(GRID_KEYS):
            raise EngineError(f"{name}: grid must have exactly {GRID_KEYS}")
        grid = tuple(
            dict(zip(GRID_KEYS, combo, strict=True))
            for combo in itertools.product(*(grid_raw[k] for k in GRID_KEYS))
        )
        features = {str(k): dict(v) for k, v in d["features"].items()}
        base = dict(d["base"])
        for arm, spec in features.items():
            for point in grid:
                teams.TeamParams.from_dict({**base, **spec, **point})
            if spec.get("scope", "run") != "run":
                raise EngineError(f"{name}: feature arm {arm} must be per run")
        incumbent = str(d["incumbent"])
        simpler = tuple(str(s) for s in d["simpler"])
        if incumbent not in features or not set(simpler) <= set(features):
            raise EngineError(f"{name}: incumbent and simpler must name feature arms")
        sel = d["selection"]
        if not isinstance(sel, Mapping) or set(sel) != SELECTION_KEYS:
            raise EngineError(f"{name}: selection needs exactly {sorted(SELECTION_KEYS)}")
        _, link_raw = bench_tracking._grid(f"{name}: linking", d["linking"])
        try:
            link_points = tuple(Association.from_dict(p) for p in link_raw)
        except (KeyError, ValueError) as err:
            raise EngineError(f"{name}: linking: {err}") from err
        cfg = cls(
            name=name,
            dataset=str(d["dataset"]),
            registry_dir=str(d["registry_dir"]),
            detections_dir=str(d["detections_dir"]),
            tracklets_dir=str(d["tracklets_dir"]),
            out_dir=str(d["out_dir"]),
            results_dir=str(d["results_dir"]),
            fps=float(d["fps"]),
            match_iou=float(d["match_iou"]),
            ignore_min_share=float(d["ignore_min_share"]),
            workers=int(d["workers"]),
            detectors=detectors,
            primary=primary,
            confirm=confirm,
            gsr_boxes=bool(d["gsr_boxes"]),
            tracker=dict(d["tracker"]),
            frames_per_clip=int(identity["frames_per_clip"]),
            checked=checked,
            base=base,
            features=features,
            grid=grid,
            incumbent=incumbent,
            simpler=simpler,
            outlier_quantile=tuple(float(q) for q in d["outlier_quantile"]),
            selection=Selection(**{k: float(v) for k, v in sel.items()}),
            min_shot_rows=int(d["min_shot_rows"]),
            link_points=link_points,
            link_raw=tuple(link_raw),
            nominal_height_m=float(d["nominal_height_m"]),
        )
        if cfg.fps <= 0 or cfg.workers < 1 or cfg.frames_per_clip < 1:
            raise EngineError(f"{name}: fps over 0, workers and frames_per_clip at least 1")
        return cfg

    def params(self, arm: str, **change: Any) -> teams.TeamParams:
        """The stage parameters of a feature arm with changes."""
        return teams.TeamParams.from_dict({**self.base, **self.features[arm], **change})


# ---------------------------------------------------------------------------------------
# Team identity of GSR sides


def clip_info(split_dir: Path) -> pd.DataFrame:
    """``clip``, ``game``, ``half``, ``start_s`` (match time in its half) of every clip."""
    rows = []
    for clip in sorted(split_dir.iterdir()):
        path = clip / bench_detection.LABELS_FILE
        if not path.is_file():
            continue
        info = json.loads(path.read_text())["info"]
        m = re.match(r"\s*(\d+)\s*-\s*(\d+):(\d+)", str(info["game_time_start"]))
        if m is None:
            raise EngineError(f"{clip.name}: cannot read game_time_start")
        half, mm, ss = (int(g) for g in m.groups())
        rows.append([clip.name, str(info["game_id"]), half, mm * 60 + ss])
    return pd.DataFrame(rows, columns=["clip", "game", "half", "start_s"])


def side_colours(
    split_dir: Path, people: pd.DataFrame, clip: str, n_frames: int
) -> dict[str, np.ndarray]:
    """Per side (left, right), the median torso Lab of GSR's field players on ``n_frames``
    labelled frames of the clip, evenly spaced."""
    p = people[(people["clip"] == clip) & (people["cls"] == "player")]
    p = p[p["team"].isin(["left", "right"])]
    frames = np.sort(p["frame"].unique())
    if not len(frames):
        return {}
    frames = frames[np.linspace(0, len(frames) - 1, min(n_frames, len(frames))).astype(int)]
    per_side: dict[str, list[np.ndarray]] = {"left": [], "right": []}
    band = teams.TORSO
    for f in frames:
        path = split_dir / clip / bench_detection.FRAMES_DIR / f"{int(f):06d}.jpg"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise EngineError(f"cannot read {path}")
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        for r in p[p["frame"] == f].itertuples(index=False):
            w, h = r.x2_px - r.x1_px, r.y2_px - r.y1_px
            y1, y2 = int(r.y1_px + band["y_lo"] * h), int(r.y1_px + band["y_hi"] * h)
            x1, x2 = int(r.x1_px + band["x_lo"] * w), int(r.x1_px + band["x_hi"] * w)
            crop = lab[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
            if crop.size:
                per_side[r.team].append(np.median(crop.reshape(-1, 3), axis=0))
    return {s: np.median(v, axis=0) for s, v in per_side.items() if v}


def orient(colours: Mapping[str, Mapping[str, np.ndarray]], clips: Sequence[str]) -> dict:
    """Per clip, whether its sides are swapped against the first clip's, by kit: each
    clip's (left, right) goes to the two kit centres the cheaper way, the centres
    recomputed until nothing changes. Clips without both sides are left unswapped."""
    usable = [c for c in clips if {"left", "right"} <= set(colours.get(c, {}))]
    swap = {c: False for c in clips}
    if not usable:
        return swap
    c0, c1 = colours[usable[0]]["left"], colours[usable[0]]["right"]
    for _ in range(50):
        new = {}
        for c in usable:
            left, right = colours[c]["left"], colours[c]["right"]
            keep = np.linalg.norm(left - c0) + np.linalg.norm(right - c1)
            flip = np.linalg.norm(left - c1) + np.linalg.norm(right - c0)
            new[c] = bool(flip < keep)
        g0 = [colours[c]["right" if new[c] else "left"] for c in usable]
        g1 = [colours[c]["left" if new[c] else "right"] for c in usable]
        c0, c1 = np.mean(g0, axis=0), np.mean(g1, axis=0)
        if all(new[c] == swap[c] for c in usable):
            break
        swap.update(new)
    return swap


@dataclass(frozen=True)
class Identity:
    """Team code (0, 1) of each clip's sides, and how each clip was decided."""

    code: dict[tuple[str, str], int]
    by_kit: dict[str, bool]
    by_half: dict[str, bool]
    decision: dict[str, str]

    def disagreements(self) -> list[str]:
        return sorted(c for c in self.by_kit if self.by_kit[c] != self.by_half[c])


def team_identity(
    split_dir: Path,
    labels: bench_tracking.Labels,
    info: pd.DataFrame,
    n_frames: int,
    checked: Mapping[str, str],
) -> Identity:
    """GSR team identity across clips (module docstring).

    Raises:
        EngineError: if kit and half rule disagree on a clip not in ``checked``, or a
            checked clip does not disagree.
    """
    by_kit: dict[str, bool] = {}
    by_half: dict[str, bool] = {}
    for _, g in info.sort_values(["game", "half", "start_s"]).groupby("game", sort=True):
        clips = g["clip"].tolist()
        colours = {c: side_colours(split_dir, labels.people, c, n_frames) for c in clips}
        by_kit.update(orient(colours, clips))
        first_half = int(g["half"].iloc[0])
        by_half.update({c: int(h) != first_half for c, h in zip(clips, g["half"], strict=True)})
    ident = Identity({}, by_kit, by_half, {})
    disagree = ident.disagreements()
    if sorted(checked) != disagree:
        raise EngineError(
            f"team identity: kit and half rule disagree on {disagree}; identity.checked "
            f"lists {sorted(checked)}. Look at a frame of each and record kit or half."
        )
    decision, code = {}, {}
    for c in by_kit:
        rule = checked.get(c, "kit")
        decision[c] = rule if c in checked else "agree"
        swapped = by_kit[c] if rule == "kit" else by_half[c]
        code[(c, "left")], code[(c, "right")] = (1, 0) if swapped else (0, 1)
    return Identity(code, by_kit, by_half, decision)


# ---------------------------------------------------------------------------------------
# Inputs: tracklets, roles, matches


@dataclass
class InputData:
    """One input prepared for the arms.

    Attributes:
        rows: every tracklet row: ``clip``, ``game``, ``frame``, ``gframe`` (unique per
            run: clip index times 10^6 plus frame), ``track_id``, box, ``foot_x_px``,
            ``kept`` (outside ignore regions), ``gt_id`` (-1 unmatched), ``gt_cls``,
            ``gt_team`` (0, 1, -1 unknown, -2 referee), ``gt_pitch_x``.
        info: per tracklet: ``track_id``, ``game``, ``shot_id``, ``duration_s``,
            ``role``, ``shot_type``.
        cands: the sampler's candidates of every clip, with ``game``.
        feats: per kind, the candidates' features.
        seconds: decode and per-kind feature seconds; tracklet count.
    """

    name: str
    rows: pd.DataFrame
    info: pd.DataFrame
    cands: pd.DataFrame
    feats: dict[str, np.ndarray]
    seconds: dict[str, float]
    key: str


@dataclass(frozen=True)
class _TrackCfg:
    """What ``bench_tracking`` scoring reads of its config."""

    fps: float
    nominal_height_m: float
    match_iou: float
    ignore_min_share: float


def _match_clip(args: tuple[bench_tracking.Labels, pd.DataFrame, _TrackCfg]) -> pd.DataFrame:
    lab, rows, tc = args
    kept = bench_tracking.kept_predictions(
        lab.people, lab.regions, rows, tc.match_iou, tc.ignore_min_share
    )
    data = bench_tracking.prepare_clip(lab, rows, None, tc)  # type: ignore[arg-type]
    m = bench_tracking.clear_matches(data, tc.match_iou)
    out = rows[["frame", "track_id"]].copy()
    keys = set(zip(kept["frame"].tolist(), kept["track_id"].tolist(), strict=True))
    out["kept"] = [k in keys for k in zip(out["frame"], out["track_id"], strict=True)]
    m = m.rename(columns={"pr_id": "track_id"})
    return out.merge(m, on=["frame", "track_id"], how="left")


def game_shots(info: pd.DataFrame) -> dict[str, int]:
    """Clip to its shot index within its game (match time order)."""
    out = {}
    for _, g in info.sort_values(["game", "half", "start_s"]).groupby("game"):
        out.update({c: i for i, c in enumerate(g["clip"])})
    return out


def prepare_input(
    name: str,
    boxes: pd.DataFrame,
    tracklet_rows: pd.DataFrame,
    labels: bench_tracking.Labels,
    info: pd.DataFrame,
    ident: Identity,
    cfg: BenchConfig,
    pool: ProcessPoolExecutor | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ``rows`` and ``info`` of ``InputData`` (roles from the boxes' classes)."""
    rows = tracklet_rows.merge(
        boxes[["clip", "frame", "det_id", "cls"]], on=["clip", "frame", "det_id"], validate="1:1"
    )
    if name == GSR_INPUT:
        rows["cls"] = rows["cls"].replace({"goalkeeper": "player"})
    rows["role"] = track.tracklet_roles(rows["cls"], rows["score_raw"], rows["track_id"])
    game_of = dict(zip(info["clip"], info["game"], strict=True))
    shot_of = game_shots(info)
    rows["game"] = rows["clip"].map(game_of)
    clip_idx = {c: i for i, c in enumerate(sorted(info["clip"]))}
    rows["gframe"] = rows["clip"].map(clip_idx).astype(np.int64) * 1_000_000 + rows["frame"]
    rows["foot_x_px"] = (rows["x1_px"] + rows["x2_px"]) / 2
    tc = _TrackCfg(cfg.fps, cfg.nominal_height_m, cfg.match_iou, cfg.ignore_min_share)
    clips = sorted(rows["clip"].unique())
    by_clip = {c: g for c, g in rows.groupby("clip", sort=False)}
    tasks = [(labels.clip(c), by_clip[c], tc) for c in clips]
    parts = list(pool.map(_match_clip, tasks)) if pool else [_match_clip(t) for t in tasks]
    matched = pd.concat(
        [p.assign(clip=c) for c, p in zip(clips, parts, strict=True)], ignore_index=True
    )
    rows = rows.merge(matched, on=["clip", "frame", "track_id"], how="left", validate="1:1")
    rows["kept"] = rows["kept"].fillna(False).astype(bool)
    rows["gt_id"] = rows["gt_id"].fillna(-1).astype(np.int64)
    people = labels.people[["clip", "frame", "gt_id", "cls", "team", "pitch_x"]].rename(
        columns={"cls": "gt_cls", "team": "gt_side", "pitch_x": "gt_pitch_x"}
    )
    rows = rows.merge(people, on=["clip", "frame", "gt_id"], how="left")
    side_code = [
        REFEREE_CODE
        if s == "referee"
        else ident.code.get((c, s), UNKNOWN_CODE)
        if isinstance(s, str)
        else UNKNOWN_CODE
        for c, s in zip(rows["clip"], rows["gt_side"], strict=True)
    ]
    rows["gt_team"] = np.asarray(side_code, dtype=np.int64)
    rows["gt_cls"] = rows["gt_cls"].fillna("none")
    g = rows.groupby("track_id", sort=True)
    tinfo = pd.DataFrame(
        {
            "game": g["game"].first(),
            "clip": g["clip"].first(),
            "duration_s": (g["frame"].max() - g["frame"].min()) / cfg.fps,
            "role": g["role"].first(),
        }
    ).reset_index()
    tinfo["shot_id"] = tinfo["clip"].map(shot_of).astype(np.int64)
    tinfo["shot_type"] = "main_wide"
    return rows, tinfo


def feature_key(tracklets_key: str, params: teams.TeamParams, kinds: Sequence[str]) -> str:
    sampler = {
        "candidates": params.candidates,
        "min_box_h_px": params.min_box_h_px,
        "occlusion_share": params.occlusion_share,
        "crop": vars(params.crop),
        "colour": None if params.colour is None else vars(params.colour),
        "model": None if params.model is None else params.model.sha256,
    }
    text = json.dumps(
        {
            "tracklets": tracklets_key,
            "sampler": sampler,
            "kinds": sorted(kinds),
            "teams_version": teams.TEAMS.version,
            "engine_version": ENGINE_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(text.encode()).hexdigest()


def compute_features(
    rows: pd.DataFrame,
    split_dir: Path,
    params: teams.TeamParams,
    kinds: Sequence[str],
    log: Callable[[str], None],
    sampler: Callable[[pd.DataFrame, teams.TeamParams], pd.DataFrame] = teams.candidates,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, float]]:
    """Candidates of every clip and their features, decoding each needed frame once."""
    embedder = teams.Embedder(params)
    parts, feats = [], {k: [] for k in kinds}
    decode_s = 0.0
    clips = sorted(rows["clip"].unique())
    for i, clip in enumerate(clips):
        r = rows[rows["clip"] == clip]
        cands = sampler(r[["frame", "track_id", *BOX]], params)
        wanted = sorted(cands.loc[cands["usable"], "frame"].unique().tolist())

        def images(clip: str = clip, wanted: list[int] = wanted) -> Any:
            nonlocal decode_s
            for f in wanted:
                start = time.perf_counter()
                path = split_dir / clip / bench_detection.FRAMES_DIR / f"{int(f):06d}.jpg"
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                decode_s += time.perf_counter() - start
                if image is None:
                    raise EngineError(f"cannot read {path}")
                yield int(f), image

        f = teams.crop_features(cands, images(), kinds, params, embedder)
        parts.append(cands.assign(clip=clip))
        for k in kinds:
            feats[k].append(f[k])
        if (i + 1) % 10 == 0 or i + 1 == len(clips):
            log(f"features: {i + 1}/{len(clips)} clips")
    cands = pd.concat(parts, ignore_index=True)
    dims = {k: max(a.shape[1] for a in feats[k]) for k in kinds}
    out = {}
    for k in kinds:
        blocks = [
            a if a.shape[1] == dims[k] else np.full((len(a), dims[k]), np.nan) for a in feats[k]
        ]
        out[k] = np.concatenate(blocks)
    seconds = {"decode": decode_s, "crop": embedder.seconds["crop"]}
    seconds.update({k: embedder.seconds[k] for k in kinds})
    return cands, out, seconds


def cached_features(
    rows: pd.DataFrame,
    split_dir: Path,
    params: teams.TeamParams,
    kinds: Sequence[str],
    key: str,
    out_dir: Path,
    log: Callable[[str], None],
    sampler: Callable[[pd.DataFrame, teams.TeamParams], pd.DataFrame] = teams.candidates,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, float]]:
    """``compute_features`` from the cache under ``out_dir`` when its key matches."""
    stem = out_dir / f"features__{key[:16]}"
    path, npz, card = (
        stem.with_suffix(".parquet"),
        stem.with_suffix(".npz"),
        stem.with_suffix(".json"),
    )
    if path.is_file() and npz.is_file() and card.is_file():
        data = np.load(npz)
        return (
            pd.read_parquet(path),
            {k: data[k] for k in kinds},
            json.loads(card.read_text())["seconds"],
        )
    cands, feats, seconds = compute_features(rows, split_dir, params, kinds, log, sampler)
    out_dir.mkdir(parents=True, exist_ok=True)
    cands.to_parquet(path, index=False)
    np.savez(npz, **feats)
    card.write_text(json.dumps({"key": key, "kinds": list(kinds), "seconds": seconds}) + "\n")
    return cands, feats, seconds


# ---------------------------------------------------------------------------------------
# Labelling one run


def run_features(
    data: InputData, game: str, params: teams.TeamParams
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """``info``, features and crop counts of one game's tracklets."""
    info = data.info[data.info["game"] == game].sort_values("track_id").reset_index(drop=True)
    sel = data.cands["track_id"].isin(set(info["track_id"])).to_numpy()
    cands = data.cands[sel].reset_index(drop=True)
    feats = {k: data.feats[k][sel] for k in params.kinds}
    ids, x, n = teams.tracklet_features(cands, feats, params)
    if not np.array_equal(ids, info["track_id"].to_numpy()):
        missing = sorted(set(info["track_id"]) - set(ids.tolist()))[:5]
        raise EngineError(f"{data.name} game {game}: tracklets without candidates: {missing}")
    return info, x, n


def fit_run(data: InputData, game: str, params: teams.TeamParams) -> tuple[teams.Fit, Any]:
    info, x, n = run_features(data, game, params)
    fit = teams.fit_teams(
        info["track_id"].to_numpy(np.int64),
        x,
        info["role"].tolist(),
        teams.fittable_of(info, n, params),
        info["shot_id"].to_numpy(np.int64),
        params,
    )
    return fit, (info, n)


def label_run(
    data: InputData,
    game: str,
    fit: teams.Fit,
    extra: Any,
    params: teams.TeamParams,
    oracle_side: bool = False,
) -> pd.DataFrame:
    info, n = extra
    rows = data.rows[data.rows["game"] == game]
    if oracle_side:
        side_rows = rows[rows["gt_id"] >= 0].dropna(subset=["gt_pitch_x"])
        x_col = "gt_pitch_x"
    else:
        side_rows, x_col = rows, "foot_x_px"
    side_rows = side_rows[["gframe", "track_id", x_col]].rename(columns={"gframe": "frame"})

    def vote(kit: Mapping[int, str], targets: Sequence[int]) -> Mapping[int, str | None]:
        return teams.side_vote(
            side_rows, kit, targets, params.side_min_players, params.side_min_share, x_col
        )

    return teams.label(fit, info["role"].tolist(), n, params, vote)


# ---------------------------------------------------------------------------------------
# Scoring


@dataclass
class Scored:
    """Counts of one run (or several pooled) and its shots."""

    counts: Counter = field(default_factory=Counter)
    shots: list[dict[str, float]] = field(default_factory=list)

    def add(self, other: Scored) -> Scored:
        out = Scored(Counter(self.counts), list(self.shots))
        out.counts.update(other.counts)
        out.shots += other.shots
        return out


def pool(parts: Sequence[Scored]) -> Scored:
    out = Scored()
    for p in parts:
        out = out.add(p)
    return out


def score_run(rows: pd.DataFrame, lab: pd.DataFrame) -> Scored:
    """The counts of one run's labels (module docstring)."""
    lab = lab.set_index("track_id")
    r = rows[rows["kept"]]
    team = r["track_id"].map(lab["team"]).to_numpy()
    role = r["track_id"].map(lab["role"]).to_numpy()
    reason = r["track_id"].map(lab["reason"]).to_numpy()
    code = np.where(team == "A", 0, np.where(team == "B", 1, UNKNOWN_CODE))
    is_ab = code >= 0
    gt_cls, gt_team = r["gt_cls"].to_numpy(), r["gt_team"].to_numpy()
    matched = r["gt_id"].to_numpy() >= 0
    has_id = gt_team >= 0
    field_ = matched & (gt_cls == "player") & has_id
    keeper = matched & (gt_cls == "goalkeeper") & has_id
    referee = matched & (gt_cls == "referee")

    def right(mask: np.ndarray, s: int) -> int:
        return int((mask & is_ab & ((code ^ s) == gt_team)).sum())

    s = 0 if right(field_, 0) >= right(field_, 1) else 1
    c: Counter = Counter()
    c["n_field"] = int(field_.sum())
    c["field_correct"] = right(field_, s)
    c["field_assigned"] = int((field_ & is_ab).sum())
    c["field_referee"] = int((field_ & (team == "referee")).sum())
    c["field_unknown"] = int((field_ & (team == "unknown")).sum())
    c["n_keeper"] = int(keeper.sum())
    c["keeper_role"] = int((keeper & (role == "goalkeeper")).sum())
    c["keeper_correct"] = right(keeper, s)
    c["keeper_assigned"] = int((keeper & is_ab).sum())
    c["keeper_referee"] = int((keeper & (team == "referee")).sum())
    c["keeper_unknown"] = int((keeper & (team == "unknown")).sum())
    c["n_referee"] = int(referee.sum())
    c["referee_ok"] = int((referee & (team == "referee")).sum())
    c["referee_leak"] = int((referee & is_ab).sum())
    c["ab_rows"] = int(is_ab.sum())
    c["ab_unmatched"] = int((is_ab & ~matched).sum())
    outlier = np.isin(reason, ["outlier", "keeper_side"])
    c["outlier_matched"] = int((outlier & matched).sum())
    c["outlier_keeper"] = int((outlier & matched & (gt_cls == "goalkeeper")).sum())
    for why in teams.schema.TEAM_REASONS:
        c[f"field_reason_{why}"] = int((field_ & (reason == why)).sum())
        c[f"tracklets_reason_{why}"] = int((lab["reason"] == why).sum())
    c["tracklets"] = len(lab)
    # Temporal: consecutive matched rows of one GSR person, A or B only.
    person = field_ | keeper
    t = pd.DataFrame(
        {
            "clip": r["clip"].to_numpy()[person],
            "gt": r["gt_id"].to_numpy()[person],
            "frame": r["frame"].to_numpy()[person],
            "track": r["track_id"].to_numpy()[person],
            "code": code[person],
        }
    )
    c["person_rows"] = len(t)
    t = t[t["code"] >= 0].sort_values(["clip", "gt", "frame"])
    same = (t["clip"].to_numpy()[1:] == t["clip"].to_numpy()[:-1]) & (
        t["gt"].to_numpy()[1:] == t["gt"].to_numpy()[:-1]
    )
    change = same & (t["code"].to_numpy()[1:] != t["code"].to_numpy()[:-1])
    c["changes"] = int(change.sum())
    c["changes_same_track"] = int(
        (change & (t["track"].to_numpy()[1:] == t["track"].to_numpy()[:-1])).sum()
    )
    # Shots: assigned field and keeper rows with an identity, per clip.
    shots = []
    clip = r["clip"].to_numpy()
    assigned = (field_ | keeper) & is_ab
    shot_correct_total = 0
    for k in np.unique(clip[assigned]):
        m = assigned & (clip == k)
        n = int(m.sum())
        c0 = int((m & (code == gt_team)).sum())
        best = max(c0, n - c0)
        run_right = c0 if s == 0 else n - c0
        shot_correct_total += best
        larger = max(int((m & (gt_team == 0)).sum()), int((m & (gt_team == 1)).sum()))
        flip = float(best > run_right)
        shots.append({"n": n, "purity": best / n, "lift": (best - larger) / n, "flip": flip})
    c["shot_correct"] = shot_correct_total
    c["run_correct_fk"] = int((assigned & ((code ^ s) == gt_team)).sum())
    c["assigned_fk"] = int(assigned.sum())
    return Scored(c, shots)


def impurity(rows: pd.DataFrame) -> Counter:
    """The impurity ceiling's counts: field rows off their tracklet's majority identity."""
    r = rows[rows["kept"] & (rows["gt_id"] >= 0) & (rows["gt_cls"] == "player")]
    r = r[r["gt_team"] >= 0]
    counts = r.groupby(["track_id", "gt_team"]).size().unstack(fill_value=0)
    off = int((counts.sum(axis=1) - counts.max(axis=1)).sum()) if len(counts) else 0
    return Counter(impure_rows=off, impure_of=len(r))


def _ratio(a: float, b: float) -> float:
    return a / b if b else math.nan


def metrics(sc: Scored, sel: Selection, fps: float, min_shot_rows: int) -> dict[str, float]:
    c = sc.counts
    n = c["n_field"]
    correct, assigned = c["field_correct"], c["field_assigned"]
    wrong = assigned - correct
    out = {
        "field_rows": float(n),
        "correct": _ratio(correct, n),
        "wrong": _ratio(wrong, n),
        "unknown": _ratio(c["field_unknown"], n),
        "referee": _ratio(c["field_referee"], n),
        "U": _ratio(correct - sel.wrong_weight * wrong, n),
        "accuracy": _ratio(correct, assigned),
        "coverage": _ratio(assigned, n),
        "keeper_rows": float(c["n_keeper"]),
        "keeper_role": _ratio(c["keeper_role"], c["n_keeper"]),
        "keeper_correct": _ratio(c["keeper_correct"], c["n_keeper"]),
        "keeper_wrong": _ratio(c["keeper_assigned"] - c["keeper_correct"], c["n_keeper"]),
        "keeper_unknown": _ratio(c["keeper_unknown"], c["n_keeper"]),
        "keeper_referee": _ratio(c["keeper_referee"], c["n_keeper"]),
        "keeper_accuracy": _ratio(c["keeper_correct"], c["keeper_assigned"]),
        "outlier_precision": _ratio(c["outlier_keeper"], c["outlier_matched"]),
        "outlier_rows": float(c["outlier_matched"]),
        "referee_rows": float(c["n_referee"]),
        "referee_recall": _ratio(c["referee_ok"], c["n_referee"]),
        "referee_leak": _ratio(c["referee_leak"], c["n_referee"]),
        "unmatched_ab": _ratio(c["ab_unmatched"], c["ab_rows"]),
        "changes_per_min": _ratio(c["changes"], c["person_rows"] / fps / 60.0),
        "changes_same_track": float(c["changes_same_track"]),
        "consistency_gap": _ratio(c["shot_correct"] - c["run_correct_fk"], c["assigned_fk"]),
        "tracklets": float(c["tracklets"]),
    }
    for why in teams.schema.TEAM_REASONS:
        out[f"field_reason_{why}"] = _ratio(c[f"field_reason_{why}"], n)
        out[f"tracklets_reason_{why}"] = float(c[f"tracklets_reason_{why}"])
    shots = [s for s in sc.shots if s["n"] >= min_shot_rows]
    pur = np.array([s["purity"] for s in shots])
    out.update(
        {
            "shots": float(len(shots)),
            "purity_median": float(np.median(pur)) if len(pur) else math.nan,
            "purity_p10": float(np.quantile(pur, 0.1)) if len(pur) else math.nan,
            "shots_under_0p8": float((pur < 0.8).mean()) if len(pur) else math.nan,
            "lift_median": float(np.median([s["lift"] for s in shots])) if shots else math.nan,
            "flips": float(sum(s["flip"] for s in shots)),
            "flip_share": float(np.mean([s["flip"] for s in shots])) if shots else math.nan,
        }
    )
    return out


def u_of(sc: Scored, sel: Selection) -> tuple[float, float]:
    c = sc.counts
    n, correct, assigned = c["n_field"], c["field_correct"], c["field_assigned"]
    u = _ratio(correct - sel.wrong_weight * (assigned - correct), n)
    return u, _ratio(assigned, n)


def logo_choice(
    per_point: Sequence[Mapping[str, Scored]], games: Sequence[str], sel: Selection
) -> dict[str, int]:
    """Per game, the point with the highest U on the other games pooled, among points
    with coverage at least ``coverage_min`` there (else the highest U); earlier on ties."""
    out = {}
    for game in games:
        others = [g for g in games if g != game]
        scored = [u_of(pool([p[g] for g in others]), sel) for p in per_point]
        ok = [i for i, (_, cov) in enumerate(scored) if cov >= sel.coverage_min]
        pick = ok or list(range(len(per_point)))
        best = pick[0]
        for i in pick:
            if scored[i][0] > scored[best][0] + 1e-12:
                best = i
        out[game] = best
    return out


def held_out(
    per_point: Sequence[Mapping[str, Scored]], choice: Mapping[str, int]
) -> dict[str, Scored]:
    out = {g: per_point[i][g] for g, i in choice.items()}
    out[POOLED] = pool(list(out.values()))
    return out


# ---------------------------------------------------------------------------------------
# Arms


@dataclass
class ArmResult:
    """One arm on one input: held-out scores per game and pooled, its choices, and its
    labels per game at those choices."""

    name: str
    scores: dict[str, Scored]
    choice: dict[str, int]
    params: dict[str, dict[str, Any]]
    labels: dict[str, pd.DataFrame]
    oracle: bool = False


def run_grid(
    data: InputData,
    games: Sequence[str],
    cfg: BenchConfig,
    arm: str,
    points: Sequence[Mapping[str, Any]],
    log: Callable[[str], None],
    oracle_side: bool = False,
    name: str | None = None,
) -> ArmResult:
    """Every point of an arm on every game; LOGO choice; the held-out results. Fits are
    shared among points that differ only in labelling."""
    fit_keys = ("feature", "scope", "occlusion_filter")
    fits: dict[tuple, tuple[teams.Fit, Any]] = {}
    per_point: list[dict[str, Scored]] = []
    labels: list[dict[str, pd.DataFrame]] = []
    for point in points:
        params = cfg.params(arm, **point)
        per_game, lab_game = {}, {}
        for g in games:
            key = (g, *(str(getattr(params, k)) for k in fit_keys))
            if key not in fits:
                fits[key] = fit_run(data, g, params)
            fit, extra = fits[key]
            lab = label_run(data, g, fit, extra, params, oracle_side)
            per_game[g] = score_run(data.rows[data.rows["game"] == g], lab)
            lab_game[g] = lab
        per_point.append(per_game)
        labels.append(lab_game)
    choice = logo_choice(per_point, games, cfg.selection)
    log(f"{data.name} {name or arm}: {len(points)} points, choice {choice}")
    return ArmResult(
        name or arm,
        held_out(per_point, choice),
        choice,
        {g: dict(points[i]) for g, i in choice.items()},
        {g: labels[i][g] for g, i in choice.items()},
        oracle_side,
    )


def recommend_feature(
    results: Mapping[str, ArmResult],
    cfg: BenchConfig,
    runtime: Mapping[str, float],
    games: Sequence[str],
) -> tuple[str, list[str]]:
    """Selection rule 2 and section 5's runtime rule; returns the arm and the reasons."""
    sel = cfg.selection
    u = {a: u_of(r.scores[POOLED], sel)[0] for a, r in results.items()}
    ug = {a: {g: u_of(r.scores[g], sel)[0] for g in games} for a, r in results.items()}
    inc = cfg.incumbent
    notes = []
    better = [
        a
        for a in results
        if a != inc
        and u[a] >= u[inc] + sel.better_points - 1e-12
        and sum(ug[a][g] > ug[inc][g] for g in games) >= 2
    ]
    chosen = inc
    if better:
        chosen = max(better, key=lambda a: u[a])
        notes.append(f"{chosen} beats {inc} by {100 * (u[chosen] - u[inc]):.1f} points")
    else:
        simpler = [
            a
            for a in cfg.simpler
            if a in results
            and u[a] >= u[inc] - sel.tie_points - 1e-12
            and all(ug[a][g] >= ug[inc][g] - sel.worst_game_points - 1e-12 for g in games)
        ]
        if simpler:
            chosen = max(simpler, key=lambda a: u[a])
            notes.append(f"{chosen} is simpler and within {100 * sel.tie_points:.0f} point")
        else:
            notes.append(f"{inc} stays")
    cheaper = [
        a
        for a in results
        if runtime[a] * sel.runtime_factor <= runtime[chosen]
        and u[a] >= u[chosen] - sel.runtime_points - 1e-12
    ]
    if cheaper:
        pick = max(cheaper, key=lambda a: u[a])
        notes.append(
            f"runtime rule: {chosen} costs over {sel.runtime_factor:g} times {pick} for "
            f"under {100 * sel.runtime_points:.0f} points; {pick} taken"
        )
        chosen = pick
    return chosen, notes


def adopt_scope(base: ArmResult, shot: ArmResult, cfg: BenchConfig, games: Sequence[str]) -> bool:
    sel = cfg.selection
    ub, us = u_of(base.scores[POOLED], sel)[0], u_of(shot.scores[POOLED], sel)[0]
    wins = sum(u_of(shot.scores[g], sel)[0] > u_of(base.scores[g], sel)[0] for g in games)
    fb = metrics(base.scores[POOLED], sel, cfg.fps, cfg.min_shot_rows)["flips"]
    fs = metrics(shot.scores[POOLED], sel, cfg.fps, cfg.min_shot_rows)["flips"]
    return us >= ub + sel.scope_points - 1e-12 and wins >= 2 and fs <= fb


def adopt_referee_kit(base: ArmResult, r1: ArmResult, cfg: BenchConfig) -> bool:
    sel = cfg.selection
    mb = metrics(base.scores[POOLED], sel, cfg.fps, cfg.min_shot_rows)
    mr = metrics(r1.scores[POOLED], sel, cfg.fps, cfg.min_shot_rows)
    return (
        mr["referee_leak"] <= mb["referee_leak"] * (1 - sel.referee_leak_cut) + 1e-12
        and mr["referee"] <= sel.false_referee_max + 1e-12
    )


def adopt_keeper(base: ArmResult, rule: ArmResult, cfg: BenchConfig, kind: str) -> bool:
    """Rule 5: G1 against G0 (``unknown``), G2 against G1 (``side``)."""
    sel = cfg.selection
    mb = metrics(base.scores[POOLED], sel, cfg.fps, cfg.min_shot_rows)
    mr = metrics(rule.scores[POOLED], sel, cfg.fps, cfg.min_shot_rows)
    if kind == "unknown":
        return (
            mr["keeper_wrong"] <= mb["keeper_wrong"] - sel.keeper_wrong_cut + 1e-12
            and mr["U"] >= mb["U"] - sel.keeper_u_cost - 1e-12
        )
    return (
        mr["outlier_precision"] >= sel.outlier_precision_min - 1e-12
        and mr["keeper_accuracy"] >= sel.keeper_accuracy_min - 1e-12
    )


# ---------------------------------------------------------------------------------------
# The run


@dataclass(frozen=True)
class BenchResult:
    results: Path
    recommended: dict[str, Any]
    rows: tuple[dict[str, Any], ...]


def gate(cfg: BenchConfig, workspace: Path, gsr_dir: Path) -> dict[str, Any]:
    """The registry gate: GSR's footage row, the detectors' and DINOv2's weights rows."""
    reg = registry.load_registry(workspace / cfg.registry_dir)
    row = registry.footage_for(gsr_dir / cfg.dataset, gsr_dir, reg, bench_detection.GSR_ROOT)
    registry.require_analysis(row)
    shas = [str(p["sha256"]).lower() for p in cfg.detectors.values()]
    model = cfg.base.get("model")
    if model:
        shas.append(str(model["sha256"]).lower())
    weights = [registry.weights_for(s, reg) for s in shas]
    return registry.provenance([row], weights)


def _rows(variant: str, values: Mapping[str, float]) -> list[dict[str, Any]]:
    return [
        {"check": "teams", "variant": variant, "metric": k, "value": float(v)}
        for k, v in values.items()
    ]


def _arm_rows(inp: str, arm: ArmResult, cfg: BenchConfig, extra: Mapping[str, float]) -> list:
    out = []
    for scope, sc in arm.scores.items():
        values = dict(metrics(sc, cfg.selection, cfg.fps, cfg.min_shot_rows))
        if scope != POOLED:
            values["grid_point"] = float(arm.choice[scope])
        else:
            values.update(extra)
            values["oracle"] = float(arm.oracle)
        out += _rows(f"{inp}/{arm.name}/{scope}", values)
    return out


def load_input(
    name: str,
    cfg: BenchConfig,
    workspace: Path,
    split: Path,
    labels: bench_tracking.Labels,
    info: pd.DataFrame,
    ident: Identity,
    frames_sha: str,
    kinds: Sequence[str],
    pool_: ProcessPoolExecutor | None,
    log: Callable[[str], None],
) -> InputData:
    """Boxes from the tracking benchmark's cache, tracklets (cached), matches, features."""
    params = track.TrackerParams.from_dict(cfg.tracker)
    if name == GSR_INPUT:
        boxes = bench_tracking.gsr_detections(labels)
        key_in = hashlib.sha256(f"gsr:{frames_sha}".encode()).hexdigest()
    else:
        key_in = bench_detection.arm_key(cfg.detectors[name], frames_sha)
        pred_path, _ = bench_detection.cache_paths(workspace / cfg.detections_dir, name, key_in)
        if not pred_path.is_file():
            raise EngineError(f"{name}: no cached detections at {pred_path}; run bench_tracking")
        boxes = bench_tracking.detections_of(pd.read_parquet(pred_path))
    t_rows, _ = bench_tracking.cached_tracklets(
        boxes, labels, params, dict(cfg.tracker), key_in, workspace / cfg.tracklets_dir, cfg.fps
    )
    t_key = bench_tracking.tracklets_key(key_in, dict(cfg.tracker))
    log(f"{name}: {t_rows['track_id'].nunique()} tracklets, {len(t_rows)} rows")
    rows, tinfo = prepare_input(name, boxes, t_rows, labels, info, ident, cfg, pool_)
    sampler = cfg.params(cfg.incumbent)
    fkey = feature_key(t_key, sampler, kinds)
    cands, feats, seconds = cached_features(
        rows, split, sampler, kinds, fkey, workspace / cfg.out_dir / "features", log
    )
    cands["game"] = cands["clip"].map(dict(zip(info["clip"], info["game"], strict=True)))
    seconds = {**seconds, "tracklets": float(len(tinfo)), "frames": float(len(labels.frames))}
    return InputData(name, rows, tinfo, cands, feats, seconds, fkey)


def runtime_of(data: InputData, arm_kinds: Sequence[str]) -> float:
    """Seconds per tracklet of an arm's features: decoding and its own kinds."""
    s = data.seconds
    own = sum(s.get(k, 0.0) for k in arm_kinds)
    return (s["decode"] + s.get("crop", 0.0) + own) / max(s["tracklets"], 1.0)


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    gsr_dir: Path,
    revision: Revision,
    log: Callable[[str], None] = print,
) -> BenchResult:
    """Every arm on the primary input and GSR's boxes, the selection, the final
    configuration on the confirm inputs, K1t; results and the card."""
    provenance = gate(cfg, workspace, gsr_dir)
    split = gsr_dir / cfg.dataset
    truth = bench_detection.load_truth(split, 1)
    frames_sha = bench_detection.frames_sha256(truth)
    labels = bench_tracking.load_labels(split)
    info = clip_info(split)
    ident = team_identity(split, labels, info, cfg.frames_per_clip, cfg.checked)
    games = sorted(info["game"].unique())
    sel = cfg.selection
    all_kinds = sorted({k for a in cfg.features.values() for k in teams.KINDS[a["feature"]]})
    arm_kinds = {a: teams.KINDS[spec["feature"]] for a, spec in cfg.features.items()}
    rows: list[dict[str, Any]] = []
    card: dict[str, Any] = {"identity": ident.decision, "inputs": {}}
    workers = cfg.workers
    with ProcessPoolExecutor(workers) if workers > 1 else bench_tracking._NoPool() as pool_:
        inputs = [cfg.primary, *([GSR_INPUT] if cfg.gsr_boxes else [])]
        data = {
            n: load_input(
                n, cfg, workspace, split, labels, info, ident, frames_sha, all_kinds, pool_, log
            )
            for n in inputs
        }
        for n, d in data.items():
            imp = impurity(d.rows)
            rows += _rows(
                f"{n}/input",
                {
                    "impurity_ceiling": _ratio(imp["impure_rows"], imp["impure_of"]),
                    **{f"seconds_{k}": v for k, v in d.seconds.items()},
                },
            )
        prim = data[cfg.primary]
        # 1. Feature arms, per run, on the primary input and GSR's boxes.
        feature_results: dict[str, dict[str, ArmResult]] = {}
        for n, d in data.items():
            feature_results[n] = {}
            for arm in cfg.features:
                r = run_grid(d, games, cfg, arm, cfg.grid, log)
                feature_results[n][arm] = r
                rows += _arm_rows(n, r, cfg, {"s_per_tracklet": runtime_of(d, arm_kinds[arm])})
        runtime = {a: runtime_of(prim, arm_kinds[a]) for a in cfg.features}
        feature, notes = recommend_feature(feature_results[cfg.primary], cfg, runtime, games)
        decisions: dict[str, Any] = {"feature": feature, "feature_notes": notes}
        # 2. Scope.
        shot_points = [{**p, "scope": "shot"} for p in cfg.grid]
        shot_arm = run_grid(prim, games, cfg, feature, shot_points, log, name=f"{feature}s")
        rows += _arm_rows(cfg.primary, shot_arm, cfg, {})
        base = feature_results[cfg.primary][feature]
        scope = "shot" if adopt_scope(base, shot_arm, cfg, games) else "run"
        if scope == "shot":
            base = shot_arm
        decisions["scope"] = scope

        def per_game_run(
            arm_base: ArmResult,
            name: str,
            change_points: Sequence[Mapping[str, Any]],
            oracle: bool = False,
            d: InputData = prim,
        ) -> ArmResult:
            """``change_points`` on top of each game's chosen point; LOGO over them."""
            per_point: list[dict[str, Scored]] = []
            labs: list[dict[str, pd.DataFrame]] = []
            for change in change_points:
                pg, lg = {}, {}
                for g in games:
                    params = cfg.params(feature, **{**arm_base.params[g], "scope": scope}, **change)
                    fit, extra = fit_run(d, g, params)
                    lab = label_run(d, g, fit, extra, params, oracle)
                    pg[g], lg[g] = score_run(d.rows[d.rows["game"] == g], lab), lab
                per_point.append(pg)
                labs.append(lg)
            choice = logo_choice(per_point, games, sel)
            log(f"{d.name} {name}: choice {choice}")
            return ArmResult(
                name,
                held_out(per_point, choice),
                choice,
                {g: {**arm_base.params[g], **change_points[i]} for g, i in choice.items()},
                {g: labs[i][g] for g, i in choice.items()},
                oracle,
            )

        # 3. Referee kit.
        r1 = per_game_run(base, "R1", [{"referee_kit": True}])
        rows += _arm_rows(cfg.primary, r1, cfg, {})
        referee_kit = adopt_referee_kit(base, r1, cfg)
        decisions["referee_kit"] = referee_kit
        if referee_kit:
            base = r1
        # 4. Keepers.
        qs = [{"outlier_quantile": q} for q in cfg.outlier_quantile]
        g1 = per_game_run(base, "G1", [{**q, "keeper": "unknown"} for q in qs])
        g2 = per_game_run(base, "G2", [{**q, "keeper": "side"} for q in qs])
        g2p = per_game_run(base, "G2p", [{**q, "keeper": "side"} for q in qs], oracle=True)
        for r in (g1, g2, g2p):
            rows += _arm_rows(cfg.primary, r, cfg, {})
        keeper = "none"
        final = base
        if adopt_keeper(base, g1, cfg, "unknown"):
            keeper, final = "unknown", g1
            if adopt_keeper(g1, g2, cfg, "side"):
                keeper, final = "side", g2
        decisions["keeper"] = keeper
        decisions["final_params"] = final.params
        rows += _arm_rows(cfg.primary, replace(final, name="final"), cfg, {})
        # 5. The final configuration on GSR's boxes and the confirm inputs.
        final_change = {
            "scope": scope,
            "referee_kit": referee_kit,
            **({"keeper": keeper} if keeper != "none" else {}),
        }
        keeper_points = (
            [{"outlier_quantile": q, "keeper": keeper} for q in cfg.outlier_quantile]
            if keeper != "none"
            else [{}]
        )
        confirm_points = [{**p, **final_change, **k} for p in cfg.grid for k in keeper_points]
        for n in [GSR_INPUT] if cfg.gsr_boxes else []:
            r = run_grid(data[n], games, cfg, feature, confirm_points, log, name="final")
            rows += _arm_rows(n, r, cfg, {})
        for n in cfg.confirm:
            d = load_input(
                n,
                cfg,
                workspace,
                split,
                labels,
                info,
                ident,
                frames_sha,
                arm_kinds[feature],
                pool_,
                log,
            )
            imp = impurity(d.rows)
            rows += _rows(
                f"{n}/input", {"impurity_ceiling": _ratio(imp["impure_rows"], imp["impure_of"])}
            )
            r = run_grid(d, games, cfg, feature, confirm_points, log, name="final")
            rows += _arm_rows(n, r, cfg, {"s_per_tracklet": runtime_of(d, arm_kinds[feature])})
        # 6. K1t: team-gated linking on the primary's tracklets, against K0 and K1.
        rows += k1t_rows(cfg, prim, final, labels, games, pool_, log)
        card["inputs"] = {n: {"features_key": d.key, "seconds": d.seconds} for n, d in data.items()}
        card["decisions"] = decisions
    rows += _rows(
        "run",
        {
            "peak_rss_mib": peak_rss_mib(),
            "n_frames": float(len(labels.frames)),
            "n_clips": float(info["clip"].nunique()),
            "n_games": float(len(games)),
            "identity_checked": float(len(cfg.checked)),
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
            "identity_by_kit": ident.by_kit,
            "identity_by_half": ident.by_half,
            "results": str(results.relative_to(workspace)),
        }
    )
    out_dir = workspace / cfg.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench.json").write_text(json.dumps(card, indent=2, default=str) + "\n")
    return BenchResult(results, card["decisions"], tuple(rows))


def k1t_rows(
    cfg: BenchConfig,
    data: InputData,
    final: ArmResult,
    labels: bench_tracking.Labels,
    games: Sequence[str],
    pool_: ProcessPoolExecutor | None,
    log: Callable[[str], None],
) -> list[dict[str, Any]]:
    """K0, K1 and K1t on the primary's tracklets, scored as section 5.2 (LOGO on IDF1)."""
    tc = _TrackCfg(cfg.fps, cfg.nominal_height_m, cfg.match_iou, cfg.ignore_min_share)
    t_rows = data.rows[["clip", "frame", "track_id", "det_id", "backfilled", *BOX, "score_raw"]]
    code = {"A": 0, "B": 1, "referee": 2}
    team_of: dict[int, int] = {}
    for lab in final.labels.values():
        for t, team in zip(lab["track_id"], lab["team"], strict=True):
            if team in code:
                team_of[int(t)] = code[team]
    tgames = {
        g: sorted(labels.frames.loc[labels.frames["game"] == g, "clip"].unique()) for g in games
    }
    out: list[dict[str, Any]] = []
    k0 = bench_tracking.score_variant(tc, labels, t_rows, "none", None, pool_)  # type: ignore[arg-type]
    res = bench_tracking.held_out([k0], {g: 0 for g in games}, tgames, cfg.fps)
    for scope, values in res.items():
        out += _rows(f"{data.name}/K0/{scope}", values)
    for name, teams_map in (("K1", None), ("K1t", team_of)):
        log(f"{data.name} {name}: linking grid")
        per = [
            bench_tracking.score_variant(
                tc,
                labels,
                t_rows,
                "image",
                assoc,
                pool_,
                teams_map,  # type: ignore[arg-type]
            )
            for assoc in cfg.link_points
        ]
        choice = bench_tracking.logo_choice(per, tgames)
        res = bench_tracking.held_out(per, choice, tgames, cfg.fps)
        for scope, values in res.items():
            out += _rows(f"{data.name}/{name}/{scope}", values)
    return out


SUMMARY_METRICS = (
    "U",
    "correct",
    "wrong",
    "unknown",
    "accuracy",
    "coverage",
    "purity_median",
    "purity_p10",
    "shots_under_0p8",
    "flips",
    "consistency_gap",
    "changes_per_min",
    "keeper_correct",
    "keeper_wrong",
    "referee_recall",
    "referee_leak",
    "unmatched_ab",
    "s_per_tracklet",
)


def summary_table(rows: Sequence[Mapping[str, Any]], scope: str = POOLED) -> pd.DataFrame:
    """Input and arm by the headline metrics, for one scope (pooled or a game id)."""
    df = pd.DataFrame([r for r in rows if r["check"] == "teams"])
    parts = df["variant"].str.split("/")
    keep = parts.str.len().eq(3) & parts.str[2].eq(scope) & ~parts.str[1].eq("input")
    df = df[keep & df["metric"].isin(SUMMARY_METRICS)]
    df = df.assign(arm=df["variant"].str.rsplit("/", n=1).str[0])
    table = df.pivot_table(index="arm", columns="metric", values="value", aggfunc="first")
    return table[[m for m in SUMMARY_METRICS if m in table.columns]]
