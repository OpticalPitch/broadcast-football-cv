"""Tracking benchmark on SoccerNet GSR (``docs/plans/ACTIVE.md``, section 5.2, step 1.4).

The tracking stage's own code (``bfcv.engine.track``: ``track_shot``) runs on every
frame of every clip of one GSR split, on three kinds of input boxes: each detector's
cached predictions (``bfcv.engine.bench_detection``, the detection stage's code) and GSR's
own person boxes, which separate association errors from detection errors. Each clip is
one shot: no GSR valid clip has a cut at the shots stage's settings (section 5.2).

Arms, fixed before the run:

- ``tracker`` arms (``linking: none``): ByteTrack or OC-SORT per shot.
- ``linking`` arms: the tracklets of a tracker arm joined by ``tracklets.associate``
  (Hungarian, at most one successor per tracklet):

  - ``image``: distances between a tracklet's last foot point and the next one's first,
    in pixels over the mean of the two box heights, times ``nominal_height_m``. An image
    fallback: a stand-in for metres, not a measurement. Perspective makes a box height
    a different length across the picture, box heights vary with pose and cropping, and
    a camera that pans or zooms during the gap moves the foot point on the image without
    the player moving (camera motion is not compensated here). It is flagged as unit
    ``px_norm`` in the results.
  - ``pitch`` (oracle): distances in metres from foot points projected by a homography
    fitted per frame to GSR's own image-to-pitch pairs, as ideal calibration would give.
  - ``pitch_teams`` (oracle): ``pitch`` with GSR's team labels kept apart.

  Oracle arms read ground truth and are reference only: never selected, never in the
  stage. Kit cost and re-identification are not arms (section 5.2).
- ``motion: stabilised`` arms (step 1.5, section 5.3): the same tracker on boxes mapped
  into the pixels of the clip's first frame by the camera motion that the ball benchmark
  chose (``camera_motion``: its config and motion arm, read from its cache), so a pan
  does not move a standing player in the tracker's eyes; the tracklets keep the image
  boxes. The same tracker, not another one; no linking.

Protocol:

- Ignore regions: a box that matches no GSR person at IoU ``match_iou`` and lies at least
  ``ignore_min_share`` inside a GSR ``other`` box (staff, ball boys) is dropped before
  scoring, as at step 1.3. People are matched class-agnostic at IoU ``match_iou``.
- Parameters, leave one game out: each arm's grid is fixed in the config, its first point
  the starting values. For each game, the grid point with the highest IDF1 on the other
  games (summed identity counts; the earlier point of a tie) is applied to that game. A
  linking arm links the tracklets its tracker arm chose for that game. Pooled numbers sum
  the games, each at its own choice; no number rests on a choice made on its own game.
- Valid has three games: per-game numbers are reported next to the pooled ones, and
  the frame count is no measure of confidence.

Metrics (pooled and per game; denominators named):

- ``HOTA``, ``DetA``, ``AssA`` (19 IoU thresholds), ``IDF1``, ``IDR``, ``IDP``, ``MOTA``,
  ``IDSW`` and ``Frag`` from ``trackers.eval`` (Apache 2.0, a port of TrackEval).
- ``idf1_segments``: IDF1 against GSR ids split at every label gap, so a person who
  leaves the picture and comes back is a new person. For an arm without linking,
  ``idf1_segments - IDF1`` is what re-entry costs IDF1. A linking arm is penalised
  here for its correct links too, so the number is not compared across linking arms.
- Identity events from a CLEAR matching of each frame (a GSR person keeps its previous
  own id where it can, then the most overlap at IoU ``match_iou``). A switch is a GSR
  person matched to another own id than at its previous match:

  - ``switches_in_view``: the person was labelled on every frame between the two
    matches (it never left the picture); per person-minute.
  - ``switches_reentry``: there was a label gap in between; per person-minute.
  - ``transfers``: an own id matched to another GSR person than at its previous match;
    ``transfers_cross_team`` when the two persons' teams differ (left, right or referee;
    unknown teams never count); both per person-minute.
  - ``person_minutes``: labelled GSR person boxes over ``fps`` over 60.

- ``reentry_recovery``: of the label gaps with a match on the last labelled frame
  segment before and the first one after (``reentries_measurable``), the share where
  the own id is the same on both sides.
- ``ids_per_person``: distinct own ids per GSR person with at least one match.
- ``coverage``: matched GSR person boxes over all labelled ones (the tracker's output);
  ``detection_recall``: the same for the input boxes from the tracker's score floor,
  before tracking (the ceiling of coverage).
- Linking arms: ``links`` made; a link is judged when both tracklets have a majority GSR
  person (most matched frames); ``link_precision`` is correct links over judged ones;
  ``links_cross_team`` judged links between persons of different teams.
- Runtime: ``track_s_per_frame`` (the tracker over all frames), ``link_s_per_frame``,
  and the process's ``peak_rss_mib``.

Leakage: GSR is Soccana's (S0) home ground and S2's labels came from Soccana. The test
split is not read here; it is scored once, at step 1.8. Results go to
``<results_dir>/<config>__<commit>.parquet``; tracklets are cached by content key.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from bfcv import registry
from bfcv.engine import bench_detection, track
from bfcv.engine.run import ENGINE_VERSION, EngineError, peak_rss_mib
from bfcv.eval.results import Revision, machine_id, results_table, write_results
from bfcv.tracklets import Association, associate

KIND = "engine_bench_tracking"
GSR_INPUT = "GSR"
POOLED = "pooled"
LINKINGS = ("none", "image", "pitch", "pitch_teams")
ORACLE_LINKINGS = ("pitch", "pitch_teams")
TEAM_CODES = {"left": 0, "right": 1, "referee": 2}
BOX = ["x1_px", "y1_px", "x2_px", "y2_px"]
_EPS = np.finfo(float).eps

BENCH_KEYS = frozenset(
    {
        "dataset",
        "registry_dir",
        "detections_dir",
        "out_dir",
        "results_dir",
        "device",
        "fps",
        "match_iou",
        "ignore_min_share",
        "nominal_height_m",
        "workers",
        "detectors",
        "gsr_boxes",
        "trackers",
        "linking",
        "camera_motion",
        "arms",
    }
)


def _grid(name: str, section: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``base`` and the grid points of a ``{base, grid}`` section, in config order."""
    if not isinstance(section, Mapping) or set(section) != {"base", "grid"}:
        raise EngineError(f"{name}: needs exactly base and grid")
    base, grid = dict(section["base"]), dict(section["grid"])
    if overlap := sorted(set(base) & set(grid)):
        raise EngineError(f"{name}: {overlap} in both base and grid")
    for key, values in grid.items():
        if not isinstance(values, Sequence) or isinstance(values, str) or not values:
            raise EngineError(f"{name}: grid {key} must be a non-empty list")
    keys = list(grid)
    points = [
        {**base, **dict(zip(keys, combo, strict=True))}
        for combo in itertools.product(*(grid[k] for k in keys))
    ]
    return base, points


@dataclass(frozen=True)
class ArmSpec:
    """One arm: a tracker kind, how its tracklets are linked, and whether its boxes are
    stabilised by the camera's motion first."""

    name: str
    tracker: str
    linking: str
    stabilised: bool = False

    @property
    def oracle(self) -> bool:
        return self.linking in ORACLE_LINKINGS

    @property
    def variant(self) -> str:
        """The tracker output it reads: the kind, or the kind on stabilised boxes."""
        return f"{self.tracker}+stabilised" if self.stabilised else self.tracker


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_tracking`` config (module docstring).

    Attributes:
        name: the config's file stem; names the results file.
        dataset: the GSR split directory relative to ``SOCCERNET_LOCAL_DIR``.
        registry_dir, detections_dir, out_dir, results_dir: relative to the workspace.
        device: torch device for the detectors.
        fps: GSR's frame rate.
        match_iou: least IoU of a match.
        ignore_min_share: share of a box inside an ``other`` box that ignores it.
        nominal_height_m: the person height of the image fallback.
        workers: processes that score clips in parallel.
        detectors: detector name to its parameters (``detect.Arm``).
        gsr_boxes: also track GSR's own boxes (input ``GSR``).
        tracker_points: per tracker kind, its grid points (stage parameters).
        link_points: the linking grid points (``tracklets.Association`` keys).
        arms: arm name to its spec.
        camera_motion: the ball benchmark's config and motion arm that stabilised arms
            take their motion from; None without such arms.
    """

    name: str
    dataset: str
    registry_dir: str
    detections_dir: str
    out_dir: str
    results_dir: str
    device: str
    fps: float
    match_iou: float
    ignore_min_share: float
    nominal_height_m: float
    workers: int
    detectors: Mapping[str, Mapping[str, Any]]
    gsr_boxes: bool
    tracker_points: Mapping[str, tuple[track.TrackerParams, ...]]
    tracker_raw: Mapping[str, tuple[dict[str, Any], ...]]
    link_points: tuple[Association, ...]
    link_raw: tuple[dict[str, Any], ...]
    arms: Mapping[str, ArmSpec]
    camera_motion: Mapping[str, str] | None = None

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(BENCH_KEYS - set(d)), sorted(set(d) - BENCH_KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        detectors = d["detectors"] or {}
        if not isinstance(detectors, Mapping):
            raise EngineError(f"{name}: detectors must map names to detector arms")
        for det_name, params in detectors.items():
            if det_name == GSR_INPUT:
                raise EngineError(f"{name}: detector name {GSR_INPUT} is GSR's own boxes")
            bench_detection.detect.Arm.from_dict(params)
        trackers = d["trackers"]
        if not isinstance(trackers, Mapping) or not trackers:
            raise EngineError(f"{name}: trackers must name at least one tracker")
        tracker_points: dict[str, tuple[track.TrackerParams, ...]] = {}
        tracker_raw: dict[str, tuple[dict[str, Any], ...]] = {}
        for kind, section in trackers.items():
            _, points = _grid(f"{name}: trackers.{kind}", section)
            for p in points:
                if p.get("tracker") != kind:
                    raise EngineError(f"{name}: trackers.{kind}: base.tracker must be {kind}")
            tracker_raw[str(kind)] = tuple(points)
            tracker_points[str(kind)] = tuple(track.TrackerParams.from_dict(p) for p in points)
        _, link_raw = _grid(f"{name}: linking", d["linking"])
        try:
            link_points = tuple(Association.from_dict(p) for p in link_raw)
        except (KeyError, ValueError) as err:
            raise EngineError(f"{name}: linking: {err}") from err
        arms: dict[str, ArmSpec] = {}
        raw_arms = d["arms"]
        if not isinstance(raw_arms, Mapping) or not raw_arms:
            raise EngineError(f"{name}: arms must name at least one arm")
        for arm_name, spec in raw_arms.items():
            if (
                not isinstance(spec, Mapping)
                or not {"tracker", "linking"} <= set(spec)
                or (set(spec) - {"tracker", "linking", "motion"})
            ):
                raise EngineError(
                    f"{name}: arm {arm_name} needs tracker and linking, and may set motion"
                )
            if spec["tracker"] not in tracker_points:
                raise EngineError(f"{name}: arm {arm_name}: unknown tracker {spec['tracker']!r}")
            if spec["linking"] not in LINKINGS:
                raise EngineError(f"{name}: arm {arm_name}: linking must be one of {LINKINGS}")
            stabilised = spec.get("motion", "image") == "stabilised"
            if spec.get("motion", "image") not in ("image", "stabilised"):
                raise EngineError(f"{name}: arm {arm_name}: motion must be image or stabilised")
            if stabilised and (spec["linking"] != "none" or d["camera_motion"] is None):
                raise EngineError(
                    f"{name}: arm {arm_name}: stabilised needs camera_motion and no linking"
                )
            arms[str(arm_name)] = ArmSpec(
                str(arm_name), str(spec["tracker"]), str(spec["linking"]), stabilised
            )
        camera_motion = d["camera_motion"]
        if camera_motion is not None and (
            not isinstance(camera_motion, Mapping) or set(camera_motion) != {"config", "arm"}
        ):
            raise EngineError(f"{name}: camera_motion must be null or have config and arm")
        cfg = cls(
            name=name,
            dataset=str(d["dataset"]),
            registry_dir=str(d["registry_dir"]),
            detections_dir=str(d["detections_dir"]),
            out_dir=str(d["out_dir"]),
            results_dir=str(d["results_dir"]),
            device=str(d["device"]),
            fps=float(d["fps"]),
            match_iou=float(d["match_iou"]),
            ignore_min_share=float(d["ignore_min_share"]),
            nominal_height_m=float(d["nominal_height_m"]),
            workers=int(d["workers"]),
            detectors={str(k): dict(v) for k, v in detectors.items()},
            gsr_boxes=bool(d["gsr_boxes"]),
            tracker_points=tracker_points,
            tracker_raw=tracker_raw,
            link_points=link_points,
            link_raw=tuple(link_raw),
            arms=arms,
            camera_motion=None if camera_motion is None else dict(camera_motion),
        )
        if cfg.fps <= 0 or cfg.nominal_height_m <= 0 or cfg.workers < 1:
            raise EngineError(f"{name}: fps and nominal_height_m over 0, workers at least 1")
        if not 0 < cfg.match_iou <= 1 or not 0 < cfg.ignore_min_share <= 1:
            raise EngineError(f"{name}: match_iou and ignore_min_share must be in (0, 1]")
        if not cfg.detectors and not cfg.gsr_boxes:
            raise EngineError(f"{name}: no input: name a detector or set gsr_boxes")
        return cfg

    @property
    def inputs(self) -> list[str]:
        return [*self.detectors, *([GSR_INPUT] if self.gsr_boxes else [])]


# ---------------------------------------------------------------------------------------
# Ground truth


@dataclass(frozen=True)
class Labels:
    """GSR's people of one split at every frame.

    Attributes:
        frames: ``clip``, ``game``, ``frame`` for every labelled frame.
        people: ``clip``, ``frame``, ``gt_id`` (GSR's track id, unique within a clip),
            ``cls``, ``team`` (``left``, ``right``, ``referee`` or ``unknown``), the box
            and ``pitch_x``, ``pitch_y`` (GSR's metres, centre origin; NaN when absent).
        regions: ``clip``, ``frame`` and the box of every ``other`` box.
    """

    frames: pd.DataFrame
    people: pd.DataFrame
    regions: pd.DataFrame

    def clip(self, clip: str) -> Labels:
        return Labels(
            self.frames[self.frames["clip"] == clip],
            self.people[self.people["clip"] == clip],
            self.regions[self.regions["clip"] == clip],
        )


def clip_labels(clip: str, labels: Mapping[str, Any]) -> Labels:
    """``Labels`` of one clip's ``Labels-GameState.json``."""
    game = str(labels["info"]["game_id"])
    frame_of = {
        str(im["image_id"]): int(Path(im["file_name"]).stem)
        for im in labels["images"]
        if im.get("is_labeled", False)
    }
    people, regions = [], []
    for a in labels["annotations"]:
        frame = frame_of.get(str(a.get("image_id")))
        cls = bench_detection.GSR_CLASSES.get(a.get("category_id"))
        box = a.get("bbox_image")
        if frame is None or cls is None or not box or cls == bench_detection.BALL:
            continue
        x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
        if cls == "other":
            regions.append([clip, frame, x, y, x + w, y + h])
            continue
        attributes = a.get("attributes") or {}
        team = "referee" if cls == "referee" else str(attributes.get("team") or "unknown")
        if team not in TEAM_CODES:
            team = "unknown"
        pitch = a.get("bbox_pitch") or {}
        px, py = pitch.get("x_bottom_middle"), pitch.get("y_bottom_middle")
        people.append(
            [
                clip,
                frame,
                int(a["track_id"]),
                cls,
                team,
                x,
                y,
                x + w,
                y + h,
                math.nan if px is None else float(px),
                math.nan if py is None else float(py),
            ]
        )
    return Labels(
        pd.DataFrame(
            [[clip, game, f] for f in sorted(frame_of.values())],
            columns=["clip", "game", "frame"],
        ),
        pd.DataFrame(
            people,
            columns=["clip", "frame", "gt_id", "cls", "team", *BOX, "pitch_x", "pitch_y"],
        ),
        pd.DataFrame(regions, columns=["clip", "frame", *BOX]),
    )


def load_labels(split_dir: Path) -> Labels:
    """``clip_labels`` of every clip with a label file under ``split_dir``, in name order.

    Raises:
        EngineError: if no clip is found.
    """
    parts = [
        clip_labels(clip.name, json.loads((clip / bench_detection.LABELS_FILE).read_text()))
        for clip in sorted(split_dir.iterdir())
        if (clip / bench_detection.LABELS_FILE).is_file()
    ]
    if not parts:
        raise EngineError(f"no GSR clip under {split_dir}")
    return Labels(
        *(
            pd.concat([getattr(p, f) for p in parts], ignore_index=True)
            for f in ("frames", "people", "regions")
        )
    )


# ---------------------------------------------------------------------------------------
# Inputs


def detections_of(pred: pd.DataFrame) -> pd.DataFrame:
    """Cached predictions (``bench_detection.PRED_COLUMNS``) as tracking input: ``clip``,
    ``frame``, ``det_id`` (by falling score within the frame), ``cls``, box,
    ``score_raw``; people only."""
    people = pred[pred["class"].isin(track.PERSON_CLASSES)]
    clip_frame = people["image"].str.split("/", n=1, expand=True)
    out = pd.DataFrame(
        {
            "clip": clip_frame[0].to_numpy(),
            "frame": clip_frame[1].astype(np.int64).to_numpy(),
            "cls": people["class"].to_numpy(),
            **{c: people[c].to_numpy(np.float64) for c in BOX},
            "score_raw": people["score"].to_numpy(np.float64),
        }
    )
    out = out.sort_values(
        ["clip", "frame", "score_raw"],
        ascending=[True, True, False],
        kind="stable",
        ignore_index=True,
    )
    out["det_id"] = out.groupby(["clip", "frame"]).cumcount().astype(np.int64)
    return out


def gsr_detections(labels: Labels) -> pd.DataFrame:
    """GSR's own person boxes as tracking input, score 1."""
    p = labels.people.sort_values(["clip", "frame", "gt_id"], ignore_index=True)
    out = p[["clip", "frame", "cls", *BOX]].assign(score_raw=1.0)
    out["det_id"] = out.groupby(["clip", "frame"]).cumcount().astype(np.int64)
    return out


def input_key(name: str, cfg: BenchConfig, frames_sha: str) -> str:
    """Content key of an input's boxes: the detector's cache key, or GSR's frame list."""
    if name == GSR_INPUT:
        return hashlib.sha256(f"gsr:{frames_sha}".encode()).hexdigest()
    return bench_detection.arm_key(cfg.detectors[name], frames_sha)


# ---------------------------------------------------------------------------------------
# Tracking and linking


def clip_frames(labels: Labels, clip: str, fps: float) -> pd.DataFrame:
    """A clip's frames with ``t_s`` from the first frame at ``fps``."""
    f = labels.frames.loc[labels.frames["clip"] == clip, "frame"].sort_values().to_numpy()
    return pd.DataFrame({"frame": f, "t_s": (f - f[0]) / fps if len(f) else f.astype(float)})


def track_all(
    boxes: pd.DataFrame, labels: Labels, params: track.TrackerParams, fps: float
) -> tuple[pd.DataFrame, float]:
    """Every clip as one shot through ``track.track_shot``.

    Returns:
        ``clip``, ``frame``, ``track_id`` (unique across clips), ``det_id``,
        ``backfilled``, box, ``score_raw``; and the seconds the tracker took.
    """
    people = track.people(boxes, params.score_floor)
    by_clip = {c: g for c, g in people.groupby("clip", sort=False)}
    parts, next_id, seconds = [], 0, 0.0
    for clip in sorted(labels.frames["clip"].unique()):
        g = by_clip.get(clip, people.iloc[:0])
        start = time.perf_counter()
        rows = track.track_shot(clip_frames(labels, clip, fps), g, params, fps)
        seconds += time.perf_counter() - start
        if rows.empty:
            continue
        local = sorted(rows["local_id"].unique())
        ids = {int(k): next_id + i for i, k in enumerate(local)}
        next_id += len(local)
        rows = rows.assign(clip=clip, track_id=rows["local_id"].map(ids)).drop(columns="local_id")
        parts.append(
            rows.merge(
                g[["frame", "det_id", *BOX, "score_raw"]], on=["frame", "det_id"], validate="1:1"
            )
        )
    cols = ["clip", "frame", "track_id", "det_id", "backfilled", *BOX, "score_raw"]
    if not parts:
        return pd.DataFrame(columns=cols), seconds
    return pd.concat(parts, ignore_index=True)[cols], seconds


def stabilised_boxes(boxes: pd.DataFrame, motion_rows: pd.DataFrame) -> pd.DataFrame:
    """``boxes`` (``clip``, ``frame``, box columns) mapped into the pixels of the first
    frame of their clip's motion segment (``motion.reference_transforms``): the box
    around the four mapped corners.

    Raises:
        EngineError: if a box's frame has no motion row.
    """
    from bfcv.engine import motion

    parts = []
    by_clip = {c: g for c, g in motion_rows.groupby("clip", sort=False)}
    for clip, g in boxes.groupby("clip", sort=False):
        m = motion.frame_motion(by_clip.get(clip, motion_rows.iloc[:0]), str(clip))
        _, to_ref = motion.reference_transforms(m)
        row_of = {int(f): i for i, f in enumerate(m.frame_idx)}
        rows = g["frame"].map(row_of)
        if rows.isna().any():
            raise EngineError(f"{clip}: frames without camera motion")
        h = to_ref[rows.to_numpy(np.int64)]
        b = g[BOX].to_numpy(np.float64)
        corners = np.stack(
            [b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1
        )  # (N, 4, 2)
        homog = np.concatenate([corners, np.ones((len(b), 4, 1))], axis=2)
        mapped = np.einsum("nij,nkj->nki", h, homog)
        xy = mapped[:, :, :2] / mapped[:, :, 2:3]
        out = g.copy()
        out[BOX] = np.column_stack([xy.min(axis=1), xy.max(axis=1)])
        parts.append(out)
    return pd.concat(parts) if parts else boxes.copy()


def oracle_homographies(people: pd.DataFrame) -> dict[int, np.ndarray]:
    """Per frame of one clip, the image-to-pitch homography fitted to GSR's foot points
    and pitch positions (at least 4 people; RANSAC at 0.5 m). Reference arms only."""
    import cv2

    out: dict[int, np.ndarray] = {}
    ok = people.dropna(subset=["pitch_x", "pitch_y"])
    for frame, g in ok.groupby("frame", sort=False):
        if len(g) < 4:
            continue
        src = np.column_stack([(g["x1_px"] + g["x2_px"]) / 2, g["y2_px"]]).astype(np.float64)
        dst = g[["pitch_x", "pitch_y"]].to_numpy(np.float64)
        h, _ = cv2.findHomography(src, dst, cv2.RANSAC, 0.5)
        if h is not None and np.isfinite(h).all():
            out[int(frame)] = h
    return out


def project(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.column_stack([points, np.ones(len(points))]) @ h.T
    return p[:, :2] / p[:, 2:3]


def image_distance(nominal_height_m: float) -> Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]:
    """The image fallback: foot-point distance in mean box heights times a nominal
    height (module docstring; not metres)."""

    def distance(last: pd.DataFrame, first: pd.DataFrame) -> np.ndarray:
        dx = (
            first["foot_x_px"].to_numpy(float)[None, :] - last["foot_x_px"].to_numpy(float)[:, None]
        )
        dy = (
            first["foot_y_px"].to_numpy(float)[None, :] - last["foot_y_px"].to_numpy(float)[:, None]
        )
        h = (first["h_px"].to_numpy(float)[None, :] + last["h_px"].to_numpy(float)[:, None]) / 2
        return np.hypot(dx, dy) / np.maximum(h, 1.0) * nominal_height_m

    return distance


def link_rows(
    rows: pd.DataFrame,
    linking: str,
    assoc: Association,
    fps: float,
    nominal_height_m: float,
    homographies: Mapping[int, np.ndarray] | None = None,
    teams: Mapping[int, int] | None = None,
) -> tuple[dict[int, int], list[tuple[int, int]]]:
    """One clip's tracklets linked: ``track_id`` to its new id (the first tracklet of its
    chain; unlinked tracklets keep their own) and the links made, in chain order.

    Args:
        rows: the clip's ``track_all`` rows.
        linking: ``image``, ``pitch`` or ``pitch_teams``.
        homographies: per frame (``pitch`` arms): the oracle homography.
        teams: per track id: the oracle team code (``pitch_teams``), or teams to keep
            apart in ``image`` linking (step 1.6's K1t).
    """
    r = rows.assign(
        foot_x_px=(rows["x1_px"] + rows["x2_px"]) / 2,
        foot_y_px=rows["y2_px"],
        h_px=rows["y2_px"] - rows["y1_px"],
    )
    if linking == "image":
        mapping = associate(r, fps, assoc, teams=teams, distance=image_distance(nominal_height_m))
    else:
        h = homographies or {}
        has = r["frame"].isin(list(h))
        r = r[has].copy()
        xy = np.full((len(r), 2), np.nan)
        for frame, idx in r.groupby("frame", sort=False).indices.items():
            xy[idx] = project(h[int(frame)], r[["foot_x_px", "foot_y_px"]].to_numpy()[idx])
        r["x_m"], r["y_m"] = xy[:, 0], xy[:, 1]
        r = r.dropna(subset=["x_m", "y_m"])
        mapping = associate(r, fps, assoc, teams=teams if linking == "pitch_teams" else None)
    ids = {int(t): int(t) for t in rows["track_id"].unique()}
    ids.update({int(k): int(v) for k, v in mapping.items()})
    first = rows.groupby("track_id")["frame"].min()
    links: list[tuple[int, int]] = []
    for _, members in pd.Series(ids).groupby(pd.Series(ids)):
        chain = sorted(members.index, key=lambda t: (first[t], t))
        links += list(itertools.pairwise(chain))
    return ids, links


# ---------------------------------------------------------------------------------------
# Scoring


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return track.box_iou(a.reshape(-1, 4), b.reshape(-1, 4))


def _by_frame(df: pd.DataFrame) -> dict[int, np.ndarray]:
    return {int(f): idx for f, idx in df.groupby("frame", sort=False).indices.items()}


def kept_predictions(
    people: pd.DataFrame, regions: pd.DataFrame, pred: pd.DataFrame, iou: float, min_share: float
) -> pd.DataFrame:
    """``pred`` of one clip without the boxes in ignore regions: a box that matches no GSR
    person at ``iou`` (one-to-one, most overlap) and lies at least ``min_share`` inside
    an ``other`` box."""
    if regions.empty or pred.empty:
        return pred
    gt_at, pr_at, rg_at = _by_frame(people), _by_frame(pred), _by_frame(regions)
    drop = np.zeros(len(pred), dtype=bool)
    p_box = pred[BOX].to_numpy(np.float64)
    g_box = people[BOX].to_numpy(np.float64)
    r_box = regions[BOX].to_numpy(np.float64)
    for frame, pi in pr_at.items():
        ri = rg_at.get(frame)
        if ri is None:
            continue
        matched = np.zeros(len(pi), dtype=bool)
        gi = gt_at.get(frame)
        if gi is not None:
            sim = iou_matrix(g_box[gi], p_box[pi])
            rows, cols = linear_sum_assignment(-sim)
            matched[cols[sim[rows, cols] >= iou - _EPS]] = True
        b, r = p_box[pi], r_box[ri]
        w = np.minimum(b[:, None, 2], r[None, :, 2]) - np.maximum(b[:, None, 0], r[None, :, 0])
        h = np.minimum(b[:, None, 3], r[None, :, 3]) - np.maximum(b[:, None, 1], r[None, :, 1])
        inter = (np.clip(w, 0, None) * np.clip(h, 0, None)).max(axis=1)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        share = np.divide(inter, area, out=np.zeros(len(pi)), where=area > 0)
        drop[pi[~matched & (share >= min_share)]] = True
    return pred[~drop]


@dataclass(frozen=True)
class ClipData:
    """One clip prepared for scoring: per frame, GSR ids and own ids with their IoU.

    Attributes:
        frames: the labelled frames, in order.
        gt_ids, pr_ids, sims: per frame, GSR ids, own ids and the IoU matrix.
        gt_team: GSR id to team.
        gt_frames: GSR id to its labelled frames, sorted.
    """

    frames: list[int]
    gt_ids: list[np.ndarray]
    pr_ids: list[np.ndarray]
    sims: list[np.ndarray]
    gt_team: dict[int, str]
    gt_frames: dict[int, np.ndarray]


def prepare_clip(
    labels: Labels, pred: pd.DataFrame, ids: Mapping[int, int] | None, cfg: BenchConfig
) -> ClipData:
    """``ClipData`` of one clip; ``ids`` relabels own track ids (linking), None keeps them."""
    pred = kept_predictions(
        labels.people, labels.regions, pred, cfg.match_iou, cfg.ignore_min_share
    )
    gt_at, pr_at = _by_frame(labels.people), _by_frame(pred)
    g_box, g_id = labels.people[BOX].to_numpy(np.float64), labels.people["gt_id"].to_numpy()
    p_box = pred[BOX].to_numpy(np.float64)
    p_id = pred["track_id"].to_numpy(np.int64)
    if ids is not None:
        p_id = np.array([ids[int(t)] for t in p_id], dtype=np.int64)
    frames = labels.frames["frame"].sort_values().tolist()
    empty = np.zeros(0, dtype=np.int64)
    gts, prs, sims = [], [], []
    for f in frames:
        gi, pi = gt_at.get(f, empty), pr_at.get(f, empty)
        gts.append(g_id[gi].astype(np.int64))
        prs.append(p_id[pi])
        sims.append(iou_matrix(g_box[gi], p_box[pi]))
    team = dict(zip(labels.people["gt_id"].tolist(), labels.people["team"].tolist(), strict=True))
    gt_frames = {int(k): np.sort(v.to_numpy()) for k, v in labels.people.groupby("gt_id")["frame"]}
    return ClipData(frames, gts, prs, sims, team, gt_frames)


def clear_matches(data: ClipData, threshold: float) -> pd.DataFrame:
    """The CLEAR matching of every frame (TrackEval's rule): a GSR person keeps its
    previous own id where the IoU allows, then the most overlap; pairs from
    ``threshold``. Returns ``frame``, ``gt_id``, ``pr_id``."""
    prev: dict[int, int] = {}
    out_f, out_g, out_p = [], [], []
    for f, g, p, s in zip(data.frames, data.gt_ids, data.pr_ids, data.sims, strict=True):
        if not len(g) or not len(p):
            continue
        last = np.array([prev.get(int(x), -1) for x in g])
        score = s + 1000.0 * (last[:, None] == p[None, :])
        score[s < threshold - _EPS] = 0.0
        rows, cols = linear_sum_assignment(-score)
        ok = score[rows, cols] > 0
        for r, c in zip(rows[ok], cols[ok], strict=True):
            prev[int(g[r])] = int(p[c])
            out_f.append(f)
            out_g.append(int(g[r]))
            out_p.append(int(p[c]))
    return pd.DataFrame({"frame": out_f, "gt_id": out_g, "pr_id": out_p})


def identity_events(data: ClipData, matches: pd.DataFrame) -> dict[str, float]:
    """Switches by kind, transfers, re-entry recovery and own ids per person (module
    docstring), as counts to sum over clips."""
    out = Counter(
        switches_in_view=0,
        switches_reentry=0,
        transfers=0,
        transfers_cross_team=0,
        reentries_measurable=0,
        reentries_recovered=0,
        persons_matched=0,
        own_ids=0,
    )
    for gt, m in matches.groupby("gt_id", sort=False):
        frames = m["frame"].to_numpy()
        prs = m["pr_id"].to_numpy()
        labelled = data.gt_frames[int(gt)]
        out["persons_matched"] += 1
        out["own_ids"] += len(set(prs.tolist()))
        # Index of each match among the person's labelled frames: a jump of more than one
        # frame number across consecutive labelled frames is a label gap.
        pos = np.searchsorted(labelled, frames)
        gap_before = np.concatenate([[False], np.diff(labelled) > 1])
        gaps_upto = np.cumsum(gap_before)
        for i in range(1, len(frames)):
            if prs[i] == prs[i - 1]:
                continue
            if gaps_upto[pos[i]] == gaps_upto[pos[i - 1]]:
                out["switches_in_view"] += 1
            else:
                out["switches_reentry"] += 1
        segment = gaps_upto[pos]
        for k in np.flatnonzero(gap_before):
            seg_after = gaps_upto[k]
            before = np.flatnonzero(segment == seg_after - 1)
            after = np.flatnonzero(segment == seg_after)
            if len(before) and len(after):
                out["reentries_measurable"] += 1
                out["reentries_recovered"] += int(prs[before[-1]] == prs[after[0]])
    for _, m in matches.groupby("pr_id", sort=False):
        gts = m.sort_values("frame")["gt_id"].to_numpy()
        for a, b in itertools.pairwise(gts):
            if a == b:
                continue
            out["transfers"] += 1
            ta, tb = data.gt_team.get(int(a), "unknown"), data.gt_team.get(int(b), "unknown")
            if "unknown" not in (ta, tb) and ta != tb:
                out["transfers_cross_team"] += 1
    return {k: float(v) for k, v in out.items()}


def segment_ids(data: ClipData) -> list[np.ndarray]:
    """GSR ids split at label gaps: a new id for each visible segment of a person."""
    seg: dict[int, dict[int, int]] = {}
    for gt, frames in data.gt_frames.items():
        idx = np.concatenate([[0], np.cumsum(np.diff(frames) > 1)])
        seg[gt] = dict(zip(frames.tolist(), idx.tolist(), strict=True))
    out = []
    for f, g in zip(data.frames, data.gt_ids, strict=True):
        out.append(np.array([int(x) * 1000 + seg[int(x)][f] for x in g], dtype=np.int64))
    return out


def score_clip(data: ClipData, threshold: float) -> dict[str, Any]:
    """Every metric of one clip in a form that sums over clips (``aggregate``)."""
    from trackers.eval import (  # optional group `rfdetr`
        compute_clear_metrics,
        compute_hota_metrics,
        compute_identity_metrics,
    )

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        hota = compute_hota_metrics(data.gt_ids, data.pr_ids, data.sims)
        clear = compute_clear_metrics(data.gt_ids, data.pr_ids, data.sims, threshold)
        ident = compute_identity_metrics(data.gt_ids, data.pr_ids, data.sims, threshold)
        ident_seg = compute_identity_metrics(segment_ids(data), data.pr_ids, data.sims, threshold)
    matches = clear_matches(data, threshold)
    n_gt = float(sum(len(g) for g in data.gt_ids))
    return {
        "hota": hota,
        "clear": clear,
        "identity": ident,
        "identity_segments": ident_seg,
        "events": {**identity_events(data, matches), "n_gt": n_gt, "matched": float(len(matches))},
    }


def aggregate(scores: Sequence[Mapping[str, Any]], fps: float) -> dict[str, float]:
    """The metrics of a set of clips (module docstring)."""
    from trackers.eval import (  # optional group `rfdetr`
        aggregate_clear_metrics,
        aggregate_hota_metrics,
        aggregate_identity_metrics,
    )

    hota = aggregate_hota_metrics([s["hota"] for s in scores])
    clear = aggregate_clear_metrics([s["clear"] for s in scores])
    ident = aggregate_identity_metrics([s["identity"] for s in scores])
    seg = aggregate_identity_metrics([s["identity_segments"] for s in scores])
    ev: Counter[str] = Counter()
    for s in scores:
        ev.update(s["events"])
    minutes = ev["n_gt"] / fps / 60.0

    def per_minute(n: float) -> float:
        return n / minutes if minutes else math.nan

    return {
        "HOTA": float(hota["HOTA"]),
        "DetA": float(hota["DetA"]),
        "AssA": float(hota["AssA"]),
        "IDF1": float(ident["IDF1"]),
        "IDR": float(ident["IDR"]),
        "IDP": float(ident["IDP"]),
        "IDTP": float(ident["IDTP"]),
        "IDFN": float(ident["IDFN"]),
        "IDFP": float(ident["IDFP"]),
        "idf1_segments": float(seg["IDF1"]),
        "MOTA": float(clear["MOTA"]),
        "IDSW": float(clear["IDSW"]),
        "Frag": float(clear["Frag"]),
        "coverage": ev["matched"] / ev["n_gt"] if ev["n_gt"] else math.nan,
        "person_minutes": minutes,
        "switches_in_view": ev["switches_in_view"],
        "switches_reentry": ev["switches_reentry"],
        "switches_in_view_per_min": per_minute(ev["switches_in_view"]),
        "switches_reentry_per_min": per_minute(ev["switches_reentry"]),
        "transfers_per_min": per_minute(ev["transfers"]),
        "transfers_cross_team": ev["transfers_cross_team"],
        "transfers_cross_team_per_min": per_minute(ev["transfers_cross_team"]),
        "reentries_measurable": ev["reentries_measurable"],
        "reentry_recovery": (
            ev["reentries_recovered"] / ev["reentries_measurable"]
            if ev["reentries_measurable"]
            else math.nan
        ),
        "ids_per_person": ev["own_ids"] / ev["persons_matched"]
        if ev["persons_matched"]
        else math.nan,
    }


def judge_links(
    links: Sequence[tuple[int, int]], majority: Mapping[int, int], team: Mapping[int, str]
) -> dict[str, float]:
    """Links made, judged, correct and across teams (module docstring)."""
    judged = correct = cross = 0
    for a, b in links:
        ga, gb = majority.get(a), majority.get(b)
        if ga is None or gb is None:
            continue
        judged += 1
        correct += int(ga == gb)
        ta, tb = team.get(ga, "unknown"), team.get(gb, "unknown")
        cross += int("unknown" not in (ta, tb) and ta != tb)
    return {
        "links": float(len(links)),
        "links_judged": float(judged),
        "links_correct": float(correct),
        "links_cross_team": float(cross),
    }


def majority_person(matches: pd.DataFrame) -> dict[int, int]:
    """Own id to the GSR person it matched on most frames."""
    if matches.empty:
        return {}
    counts = matches.groupby(["pr_id", "gt_id"]).size().reset_index(name="n")
    counts = counts.sort_values(["pr_id", "n", "gt_id"], ascending=[True, False, True])
    best = counts.drop_duplicates("pr_id")
    return dict(zip(best["pr_id"].astype(int), best["gt_id"].astype(int), strict=True))


# ---------------------------------------------------------------------------------------
# Runs


@dataclass(frozen=True)
class ClipTask:
    """What a worker needs to score one clip of one variant."""

    labels: Labels
    pred: pd.DataFrame
    linking: str
    assoc: Association | None
    fps: float
    nominal_height_m: float
    match_iou: float
    ignore_min_share: float
    cfg: BenchConfig
    # Teams to keep apart in ``image`` linking (step 1.6's K1t); None for none.
    teams: Mapping[int, int] | None = None


def _score_task(task: ClipTask) -> dict[str, Any]:
    """Link (when asked) and score one clip; the worker's unit."""
    cfg = task.cfg
    ids, links, link_s = None, [], 0.0
    base = prepare_clip(task.labels, task.pred, None, cfg)
    base_matches = clear_matches(base, cfg.match_iou)
    if task.linking != "none" and not task.pred.empty:
        assert task.assoc is not None
        homographies = teams = None
        majority = majority_person(base_matches)
        if task.linking in ORACLE_LINKINGS:
            homographies = oracle_homographies(task.labels.people)
        if task.linking == "image" and task.teams is not None:
            own = set(task.pred["track_id"].astype(int))
            teams = {t: v for t, v in task.teams.items() if t in own}
        if task.linking == "pitch_teams":
            teams = {
                t: TEAM_CODES[base.gt_team[g]]
                for t, g in majority.items()
                if base.gt_team.get(g) in TEAM_CODES
            }
        start = time.perf_counter()
        ids, links = link_rows(
            task.pred,
            task.linking,
            task.assoc,
            task.fps,
            task.nominal_height_m,
            homographies,
            teams,
        )
        link_s = time.perf_counter() - start
        data = prepare_clip(task.labels, task.pred, ids, cfg)
        judged = judge_links(links, majority, base.gt_team)
    else:
        data = base
        judged = judge_links([], {}, {})
    score = score_clip(data, cfg.match_iou)
    score["events"] = {**score["events"], **judged, "link_s": link_s}
    return score


def detection_recall(labels: Labels, boxes: pd.DataFrame, cfg: BenchConfig, floor: float) -> float:
    """Share of GSR person boxes matched one-to-one at ``match_iou`` by an input box from
    ``floor`` up (any id), ignore regions as for tracking."""
    kept = track.people(boxes, floor)
    found = total = 0
    for clip in sorted(labels.frames["clip"].unique()):
        lab = labels.clip(clip)
        pred = kept[kept["clip"] == clip]
        gt_at, pr_at = _by_frame(lab.people), _by_frame(pred)
        g, p = lab.people[BOX].to_numpy(np.float64), pred[BOX].to_numpy(np.float64)
        total += len(lab.people)
        for f, gi in gt_at.items():
            pi = pr_at.get(f)
            if pi is None:
                continue
            sim = iou_matrix(g[gi], p[pi])
            rows, cols = linear_sum_assignment(-sim)
            found += int((sim[rows, cols] >= cfg.match_iou - _EPS).sum())
    return found / total if total else math.nan


def tracklets_key(input_key_: str, params: Mapping[str, Any]) -> str:
    text = json.dumps(
        {
            "input": input_key_,
            "params": dict(params),
            "track_version": track.TRACK.version,
            "engine_version": ENGINE_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(text.encode()).hexdigest()


def cached_tracklets(
    boxes: pd.DataFrame,
    labels: Labels,
    params: track.TrackerParams,
    raw: Mapping[str, Any],
    key_in: str,
    out_dir: Path,
    fps: float,
) -> tuple[pd.DataFrame, float]:
    """``track_all`` from the cache under ``out_dir`` when its key matches."""
    key = tracklets_key(key_in, raw)
    path, card = out_dir / f"tracklets__{key[:16]}.parquet", out_dir / f"tracklets__{key[:16]}.json"
    if path.is_file() and card.is_file():
        return pd.read_parquet(path), float(json.loads(card.read_text())["seconds"])
    rows, seconds = track_all(boxes, labels, params, fps)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(path, index=False)
    card.write_text(json.dumps({"key": key, "params": dict(raw), "seconds": seconds}) + "\n")
    return rows, seconds


def score_variant(
    cfg: BenchConfig,
    labels: Labels,
    rows: pd.DataFrame,
    linking: str,
    assoc: Association | None,
    pool: ProcessPoolExecutor | None,
    teams: Mapping[int, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per clip, its score of one tracker output and linking (``teams`` kept apart in
    ``image`` linking when given)."""
    clips = sorted(labels.frames["clip"].unique())
    by_clip = {c: g for c, g in rows.groupby("clip", sort=False)}
    tasks = [
        ClipTask(
            labels.clip(c),
            by_clip.get(c, rows.iloc[:0]),
            linking,
            assoc,
            cfg.fps,
            cfg.nominal_height_m,
            cfg.match_iou,
            cfg.ignore_min_share,
            cfg,
            teams,
        )
        for c in clips
    ]
    results = list(pool.map(_score_task, tasks)) if pool else [_score_task(t) for t in tasks]
    return dict(zip(clips, results, strict=True))


def games_of(labels: Labels) -> dict[str, list[str]]:
    """Game id to its clips."""
    g = labels.frames.drop_duplicates("clip")
    return {str(k): sorted(v["clip"]) for k, v in g.groupby("game")}


def logo_choice(
    per_point: Sequence[Mapping[str, Mapping[str, Any]]], games: Mapping[str, Sequence[str]]
) -> dict[str, int]:
    """Per game, the grid point with the highest IDF1 summed over the other games' clips
    (the earlier point of a tie)."""
    from trackers.eval import aggregate_identity_metrics  # optional group `rfdetr`

    if len(games) < 2:
        raise EngineError("leave one game out needs at least two games")
    out = {}
    for game in games:
        others = [c for g, clips in games.items() if g != game for c in clips]
        best, best_f1 = 0, -1.0
        for i, scores in enumerate(per_point):
            f1 = aggregate_identity_metrics([scores[c]["identity"] for c in others])["IDF1"]
            if f1 > best_f1 + 1e-12:
                best, best_f1 = i, f1
        out[game] = best
    return out


def held_out(
    per_point: Sequence[Mapping[str, Mapping[str, Any]]],
    choice: Mapping[str, int],
    games: Mapping[str, Sequence[str]],
    fps: float,
) -> dict[str, dict[str, float]]:
    """Each game at its chosen point, and all games pooled."""
    out: dict[str, dict[str, float]] = {}
    pooled: list[Mapping[str, Any]] = []
    for game, clips in games.items():
        scores = [per_point[choice[game]][c] for c in clips]
        pooled += scores
        out[game] = {
            **aggregate(scores, fps),
            **_link_numbers(scores),
            "grid_point": float(choice[game]),
        }
    out[POOLED] = {**aggregate(pooled, fps), **_link_numbers(pooled)}
    return out


def _link_numbers(scores: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    ev: Counter[str] = Counter()
    for s in scores:
        ev.update(
            {
                k: s["events"][k]
                for k in ("links", "links_judged", "links_correct", "links_cross_team", "link_s")
            }
        )
    judged = ev["links_judged"]
    return {
        "links": ev["links"],
        "links_judged": judged,
        "link_precision": ev["links_correct"] / judged if judged else math.nan,
        "links_cross_team": ev["links_cross_team"],
        "link_seconds": ev["link_s"],
    }


@dataclass(frozen=True)
class BenchResult:
    """What ``run_bench`` did: the results file (None while a detector has no
    predictions), detectors predicted now and still missing, and the result rows."""

    results: Path | None
    ran: tuple[str, ...]
    missing: tuple[str, ...]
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
        {"check": "tracking", "variant": variant, "metric": k, "value": float(v)}
        for k, v in values.items()
    ]


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    gsr_dir: Path,
    revision: Revision,
    detectors: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> BenchResult:
    """Gate, predict the named detectors that are not cached (every one for None), then,
    once every detector has predictions, track, link and score every arm.

    Raises:
        EngineError: on an unknown detector or a bad dataset.
        registry.RegistryError: if the gate refuses.
    """
    selected = list(cfg.detectors) if detectors is None else list(detectors)
    if unknown := sorted(set(selected) - set(cfg.detectors)):
        raise EngineError(f"unknown detectors {unknown}; known: {sorted(cfg.detectors)}")
    provenance = gate(cfg, workspace, gsr_dir)
    split = gsr_dir / cfg.dataset
    truth = bench_detection.load_truth(split, 1)
    frames_sha = bench_detection.frames_sha256(truth)
    det_dir = workspace / cfg.detections_dir
    ran, missing = [], []
    for name in cfg.detectors:
        pred_path, card_path = bench_detection.cache_paths(
            det_dir, name, input_key(name, cfg, frames_sha)
        )
        cached = pred_path.is_file() and card_path.is_file()
        if not cached and name in selected:
            bench_detection.cached_predictions(
                name, cfg.detectors[name], cfg.device, truth, det_dir, log
            )
            ran.append(name)
        elif not cached:
            missing.append(name)
    if missing:
        return BenchResult(None, tuple(ran), tuple(missing), ())

    labels = load_labels(split)
    games = games_of(labels)
    out_dir = workspace / cfg.out_dir
    motion_rows, motion_key = None, ""
    if any(a.stabilised for a in cfg.arms.values()):
        from bfcv.engine import bench_ball  # imports this module

        assert cfg.camera_motion is not None
        motion_rows, motion_card = bench_ball.motion_for(
            cfg.camera_motion["config"], cfg.camera_motion["arm"], workspace, gsr_dir, log
        )
        motion_key = str(motion_card["key"])
    rows: list[dict[str, Any]] = []
    cards: dict[str, Any] = {}
    n_frames = len(labels.frames)
    with ProcessPoolExecutor(cfg.workers) if cfg.workers > 1 else _NoPool() as pool:
        for inp in cfg.inputs:
            if inp == GSR_INPUT:
                boxes = gsr_detections(labels)
                det_card: dict[str, Any] = {"input": GSR_INPUT}
            else:
                pred, det_card = bench_detection.cached_predictions(
                    inp, cfg.detectors[inp], cfg.device, truth, det_dir, log
                )
                boxes = detections_of(pred)
            key_in = input_key(inp, cfg, frames_sha)
            floors = {p.score_floor for pts in cfg.tracker_points.values() for p in pts}
            for floor in sorted(floors):
                rows += _rows(
                    f"{inp}/input",
                    {
                        f"detection_recall_floor{floor:g}": detection_recall(
                            labels, boxes, cfg, floor
                        )
                    },
                )
            # Tracker grids: every point tracked and scored once on every clip; again on
            # stabilised boxes for a kind that a stabilised arm uses.
            tracked: dict[str, list[pd.DataFrame]] = {}
            scored: dict[str, list[dict[str, dict[str, Any]]]] = {}
            track_seconds: dict[str, list[float]] = {}
            variants = [(kind, False) for kind in cfg.tracker_points]
            variants += sorted({(a.tracker, True) for a in cfg.arms.values() if a.stabilised})
            for kind, stab in variants:
                points = cfg.tracker_points[kind]
                vkey = f"{kind}+stabilised" if stab else kind
                tracked[vkey], scored[vkey], track_seconds[vkey] = [], [], []
                feed, extra = boxes, {}
                if stab:
                    feed = stabilised_boxes(boxes, motion_rows)  # type: ignore[arg-type]
                    extra = {"camera_motion": motion_key}
                for i, (params, raw) in enumerate(zip(points, cfg.tracker_raw[kind], strict=True)):
                    log(f"{inp} {vkey} point {i + 1}/{len(points)}")
                    t_rows, seconds = cached_tracklets(
                        feed,
                        labels,
                        params,
                        {**raw, **extra},
                        key_in,
                        out_dir / "tracklets",
                        cfg.fps,
                    )
                    if stab:  # scored on the image boxes the tracklets came from
                        t_rows = t_rows.drop(columns=BOX).merge(
                            boxes[["clip", "frame", "det_id", *BOX]],
                            on=["clip", "frame", "det_id"],
                            validate="1:1",
                        )[t_rows.columns]
                    tracked[vkey].append(t_rows)
                    track_seconds[vkey].append(seconds)
                    scored[vkey].append(score_variant(cfg, labels, t_rows, "none", None, pool))
                    rows += _rows(
                        f"{inp}/{vkey}/grid{i}/{POOLED}",
                        aggregate(list(scored[vkey][-1].values()), cfg.fps),
                    )
            choices = {v: logo_choice(scored[v], games) for v in scored}
            for arm in cfg.arms.values():
                choice = choices[arm.variant]
                if arm.linking == "none":
                    result = held_out(scored[arm.variant], choice, games, cfg.fps)
                    secs = [track_seconds[arm.variant][choice[g]] for g in games]
                    result[POOLED]["track_s_per_frame"] = float(np.mean(secs)) / n_frames
                    params_used = {g: cfg.tracker_raw[arm.tracker][choice[g]] for g in games}
                else:
                    # Per game: its tracker's choice, then the linking grid on those tracklets;
                    # the linking point chosen on the other games at that same base.
                    result, params_used = {}, {}
                    per_base: dict[int, list[dict[str, dict[str, Any]]]] = {}
                    for base in sorted(set(choice.values())):
                        log(f"{inp} {arm.name}: linking grid on {arm.tracker} point {base}")
                        per_base[base] = [
                            score_variant(
                                cfg, labels, tracked[arm.tracker][base], arm.linking, assoc, pool
                            )
                            for assoc in cfg.link_points
                        ]
                    pooled_scores: list[Mapping[str, Any]] = []
                    for game, clips in games.items():
                        base = choice[game]
                        link_choice = logo_choice(per_base[base], games)[game]
                        scores = [per_base[base][link_choice][c] for c in clips]
                        pooled_scores += scores
                        result[game] = {
                            **aggregate(scores, cfg.fps),
                            **_link_numbers(scores),
                            "grid_point": float(base),
                            "link_grid_point": float(link_choice),
                        }
                        params_used[game] = {
                            "tracker": cfg.tracker_raw[arm.tracker][base],
                            "linking": cfg.link_raw[link_choice],
                        }
                    result[POOLED] = {
                        **aggregate(pooled_scores, cfg.fps),
                        **_link_numbers(pooled_scores),
                    }
                    secs = [track_seconds[arm.tracker][choice[g]] for g in games]
                    result[POOLED]["track_s_per_frame"] = float(np.mean(secs)) / n_frames
                    result[POOLED]["link_s_per_frame"] = result[POOLED]["link_seconds"] / n_frames
                result[POOLED]["oracle"] = float(arm.oracle)
                for scope, values in result.items():
                    rows += _rows(f"{inp}/{arm.name}/{scope}", values)
                cards.setdefault(inp, {"detections": det_card, "arms": {}})["arms"][arm.name] = {
                    "tracker": arm.tracker,
                    "linking": arm.linking,
                    "stabilised": arm.stabilised,
                    "oracle": arm.oracle,
                    "chosen": params_used,
                }
    rows += _rows(
        "run",
        {
            "peak_rss_mib": peak_rss_mib(),
            "n_frames": float(n_frames),
            "n_clips": float(labels.frames["clip"].nunique()),
            "n_games": float(len(games)),
        },
    )
    results = write_results(
        results_table(rows, cfg.name, revision), workspace / cfg.results_dir, cfg.name, revision
    )
    card = {
        "config": cfg.name,
        "commit": revision.commit,
        "dirty": revision.dirty,
        "machine": machine_id(),
        "frames_sha256": frames_sha,
        "registry": provenance,
        "inputs": cards,
        "results": str(results.relative_to(workspace)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench.json").write_text(json.dumps(card, indent=2, default=str) + "\n")
    return BenchResult(results, tuple(ran), (), tuple(rows))


class _NoPool:
    """Stands in for a process pool when ``workers`` is 1."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None


SUMMARY_METRICS = (
    "HOTA",
    "DetA",
    "AssA",
    "IDF1",
    "idf1_segments",
    "coverage",
    "switches_in_view_per_min",
    "switches_reentry_per_min",
    "transfers_cross_team_per_min",
    "reentry_recovery",
    "ids_per_person",
    "link_precision",
    "links_cross_team",
    "track_s_per_frame",
)


def summary_table(rows: Sequence[Mapping[str, Any]], scope: str = POOLED) -> pd.DataFrame:
    """Input and arm by the headline metrics, for one scope (pooled or a game id)."""
    df = pd.DataFrame(list(rows))
    parts = df["variant"].str.split("/")
    keep = parts.str.len().eq(3) & parts.str[2].eq(scope) & ~parts.str[1].eq("input")
    df = df[keep & df["metric"].isin(SUMMARY_METRICS)]
    df = df.assign(arm=df["variant"].str.rsplit("/", n=1).str[0])
    table = df.pivot(index="arm", columns="metric", values="value")
    return table[[m for m in SUMMARY_METRICS if m in table.columns]]
