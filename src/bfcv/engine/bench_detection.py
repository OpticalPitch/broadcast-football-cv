"""Detection benchmark on SoccerNet GSR (``docs/plans/ACTIVE.md``, section 5 and step 1.3).

Every arm runs the detection stage's own code (``bfcv.engine.detect``: ``build_detector``
and ``frame_boxes``) on the labelled frames of one GSR split, sampled every
``frame_step`` frames, and is scored against the GSR boxes.

Protocol, fixed before the run:

- Ground truth: GSR's ``player``, ``goalkeeper`` and ``referee`` boxes are the people,
  ``ball`` the ball. GSR's ``other`` boxes (staff, ball boys) are ignore regions: a
  prediction that matches no labelled box and lies at least ``ignore_min_share`` inside
  one is neither true nor false.
- People: every person class of an arm merged under ``person``, matched at IoU
  ``match_iou``. ``player_recall`` is the share of player and goalkeeper boxes found by
  any person box (round R2's definition). The ball by the centre rule (within
  ``radius_diameters`` ball diameters), as in R2.
- Operating thresholds, leave one game out: for each game, the threshold of the grid with
  the best F1 on the other games (the lowest of a tie), applied to that game; counts are
  pooled over games. No game's numbers rest on a threshold chosen on it. Average precision
  needs no threshold and is pooled over all frames.
- Runtime: seconds per frame of the arm's detector (decoding the JPEG included, loading
  the model not), and the process's peak memory. Run one arm per process (``--arm``) for a
  peak that belongs to that arm.

Leakage (section 5): Soccana trained on SoccerNet, so GSR is its home ground; S2's labels
came from Soccana. Numbers on GSR favour both.

Predictions are cached per arm, keyed by the arm's parameters, the weights' hash, the
frame list and the detection stage's version, so scoring again or adding an arm never
reruns a detector. Results go to ``<results_dir>/<config>__<commit>.parquet``.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from bfcv import registry
from bfcv.engine import detect
from bfcv.engine.run import ENGINE_VERSION, EngineError, peak_rss_mib
from bfcv.eval.detection import (
    COCO_IOUS,
    COORDS,
    Counts,
    Ignore,
    average_precision,
    ball_counts,
    ball_recall_by_size,
    count_matches,
    gt_found,
    size_bin_labels,
)
from bfcv.eval.results import Revision, machine_id, results_table, write_results

KIND = "engine_bench_detection"
LABELS_FILE = "Labels-GameState.json"
FRAMES_DIR = "img1"
GSR_ROOT = "SOCCERNET_LOCAL_DIR"
# GSR category ids to contract classes; ``other`` becomes an ignore region.
GSR_CLASSES = {1: "player", 2: "goalkeeper", 3: "referee", 4: "ball", 7: "other"}
PERSON_CLASSES = ("player", "goalkeeper", "referee")
PLAYER_CLASSES = ("player", "goalkeeper")
BALL = "ball"
PERSON = "person"
POOLED = "pooled"
TRUTH_COLUMNS = ["image", "game", "clip", "frame", "class", *COORDS]
PRED_COLUMNS = ["image", "class", "score", *COORDS]

BENCH_KEYS = frozenset(
    {
        "dataset",
        "frame_step",
        "registry_dir",
        "out_dir",
        "results_dir",
        "device",
        "match_iou",
        "ignore_min_share",
        "ball",
        "person_height_bins_px",
        "grid",
        "arms",
    }
)


@dataclass(frozen=True)
class BenchConfig:
    """An ``engine_bench_detection`` config (module docstring).

    Attributes:
        name: the config's file stem; names the results file.
        dataset: the GSR split directory relative to ``SOCCERNET_LOCAL_DIR``.
        frame_step: every this many frames of a clip, from its first.
        registry_dir, out_dir, results_dir: relative to the workspace.
        device: torch device for every arm.
        match_iou: least IoU of a person match.
        ignore_min_share: share of a box inside an ``other`` box that ignores it.
        ball_radius_diameters: the ball's reach, in ball diameters.
        ball_size_bins_px: ball size bins (longer side of the GSR box).
        person_height_bins_px: person recall bins (GSR box height).
        grid: thresholds tried, ``lo`` to ``hi`` by ``step``.
        arms: arm name to its detector.
        arm_params: arm name to its parameters as written (its cache key).
    """

    name: str
    dataset: str
    frame_step: int
    registry_dir: str
    out_dir: str
    results_dir: str
    device: str
    match_iou: float
    ignore_min_share: float
    ball_radius_diameters: float
    ball_size_bins_px: tuple[int, ...]
    person_height_bins_px: tuple[int, ...]
    grid: tuple[float, ...]
    arms: Mapping[str, detect.Arm]
    arm_params: Mapping[str, Mapping[str, Any]]

    @classmethod
    def from_dict(cls, name: str, d: Any) -> BenchConfig:
        """Raises ``EngineError`` on a missing or unknown key or a bad value."""
        if not isinstance(d, Mapping):
            raise EngineError(f"{name}: {KIND} must be a mapping")
        missing, unknown = sorted(BENCH_KEYS - set(d)), sorted(set(d) - BENCH_KEYS)
        if missing or unknown:
            raise EngineError(f"{name}: missing keys {missing}, unknown keys {unknown}")
        ball, grid = d["ball"], d["grid"]
        if not isinstance(ball, Mapping) or set(ball) != {"radius_diameters", "size_bins_px"}:
            raise EngineError(f"{name}: ball needs exactly radius_diameters and size_bins_px")
        if not isinstance(grid, Mapping) or set(grid) != {"lo", "hi", "step"}:
            raise EngineError(f"{name}: grid needs exactly lo, hi and step")
        lo, hi, step = float(grid["lo"]), float(grid["hi"]), float(grid["step"])
        if not 0 <= lo <= hi < 1 or step <= 0:
            raise EngineError(f"{name}: grid must satisfy 0 <= lo <= hi < 1 and step > 0")
        n = int(round((hi - lo) / step))
        arms = d["arms"]
        if not isinstance(arms, Mapping) or not arms:
            raise EngineError(f"{name}: arms must name at least one arm")
        cfg = cls(
            name=name,
            dataset=str(d["dataset"]),
            frame_step=int(d["frame_step"]),
            registry_dir=str(d["registry_dir"]),
            out_dir=str(d["out_dir"]),
            results_dir=str(d["results_dir"]),
            device=str(d["device"]),
            match_iou=float(d["match_iou"]),
            ignore_min_share=float(d["ignore_min_share"]),
            ball_radius_diameters=float(ball["radius_diameters"]),
            ball_size_bins_px=tuple(int(b) for b in ball["size_bins_px"]),
            person_height_bins_px=tuple(int(b) for b in d["person_height_bins_px"]),
            grid=tuple(round(lo + i * step, 6) for i in range(n + 1)),
            arms={str(k): detect.Arm.from_dict(v) for k, v in arms.items()},
            arm_params={str(k): dict(v) for k, v in arms.items()},
        )
        if cfg.frame_step < 1:
            raise EngineError(f"{name}: frame_step must be at least 1")
        if not 0 < cfg.ignore_min_share <= 1 or not 0 < cfg.match_iou <= 1:
            raise EngineError(f"{name}: match_iou and ignore_min_share must be in (0, 1]")
        return cfg


@dataclass(frozen=True)
class Truth:
    """The sampled frames and their GSR boxes.

    Attributes:
        frames: ``image`` (``<clip>/<frame:06d>``), ``game``, ``clip``, ``frame``, ``path``.
        boxes: ``TRUTH_COLUMNS``, ``other`` boxes included.
    """

    frames: pd.DataFrame
    boxes: pd.DataFrame

    def regions(self) -> pd.DataFrame:
        return self.boxes[self.boxes["class"] == "other"]

    def of(self, cls: Sequence[str]) -> pd.DataFrame:
        return self.boxes[self.boxes["class"].isin(cls)]

    def subset(self, images: set[str]) -> Truth:
        return Truth(
            self.frames[self.frames["image"].isin(images)],
            self.boxes[self.boxes["image"].isin(images)],
        )


def clip_truth(clip_dir: Path, labels: Mapping[str, Any], frame_step: int) -> Truth:
    """The frames ``1, 1 + frame_step, ...`` of one clip that GSR labelled, and their boxes.

    Raises:
        EngineError: if a sampled frame's image is missing.
    """
    info = labels["info"]
    clip, game = clip_dir.name, str(info["game_id"])
    images = {str(im["image_id"]): im for im in labels["images"] if im.get("is_labeled", False)}
    by_file = {int(Path(im["file_name"]).stem): image_id for image_id, im in images.items()}
    sampled = [f for f in sorted(by_file) if (f - 1) % frame_step == 0]
    frame_rows, box_rows = [], []
    keep = {by_file[f]: f for f in sampled}
    for f in sampled:
        path = clip_dir / FRAMES_DIR / images[by_file[f]]["file_name"]
        if not path.is_file():
            raise EngineError(f"missing frame image {path}")
        frame_rows.append([f"{clip}/{f:06d}", game, clip, f, str(path)])
    for a in labels["annotations"]:
        frame = keep.get(str(a.get("image_id")))
        cls = GSR_CLASSES.get(a.get("category_id"))
        box = a.get("bbox_image")
        if frame is None or cls is None or not box:
            continue
        x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
        box_rows.append([f"{clip}/{frame:06d}", game, clip, frame, cls, x, y, x + w, y + h])
    return Truth(
        pd.DataFrame(frame_rows, columns=["image", "game", "clip", "frame", "path"]),
        pd.DataFrame(box_rows, columns=TRUTH_COLUMNS),
    )


def load_truth(split_dir: Path, frame_step: int) -> Truth:
    """``clip_truth`` of every clip with a label file under ``split_dir``, in name order.

    Raises:
        EngineError: if no clip is found.
    """
    parts = [
        clip_truth(clip, json.loads((clip / LABELS_FILE).read_text()), frame_step)
        for clip in sorted(split_dir.iterdir())
        if (clip / LABELS_FILE).is_file()
    ]
    if not parts:
        raise EngineError(f"no GSR clip under {split_dir}")
    return Truth(
        pd.concat([p.frames for p in parts], ignore_index=True),
        pd.concat([p.boxes for p in parts], ignore_index=True),
    )


def frames_sha256(truth: Truth) -> str:
    """Content address of the frame list: image keys and file sizes."""
    digest = hashlib.sha256()
    for image, path in zip(truth.frames["image"], truth.frames["path"], strict=True):
        digest.update(f"{image}:{Path(path).stat().st_size}\n".encode())
    return digest.hexdigest()


def arm_key(params: Mapping[str, Any], frames_sha: str) -> str:
    """The cache key of one arm's predictions on one frame list."""
    text = json.dumps(
        {
            "arm": dict(params),
            "frames": frames_sha,
            "detect_version": detect.DETECT.version,
            "engine_version": ENGINE_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(text.encode()).hexdigest()


def predict(
    truth: Truth,
    detector: detect.FrameDetector,
    arm: detect.Arm,
    on_frame: Callable[[int], None] | None = None,
) -> tuple[pd.DataFrame, float]:
    """The arm's kept boxes on every sampled frame and the seconds it took.

    Returns:
        ``PRED_COLUMNS`` in frame order, and the total seconds (decode and detect).
    """
    rows: list[list[Any]] = []
    start = time.perf_counter()
    for n, f in enumerate(truth.frames.itertuples(index=False), start=1):
        image = cv2.imread(f.path, cv2.IMREAD_COLOR)
        if image is None:
            raise EngineError(f"cannot read {f.path}")
        kept = detect.frame_boxes(detector(image), arm.class_names, arm.score_floor)
        for cls, box, score in zip(kept.cls, kept.boxes, kept.scores, strict=True):
            rows.append([f.image, cls, float(score), *map(float, box)])
        if on_frame is not None:
            on_frame(n)
    seconds = time.perf_counter() - start
    return pd.DataFrame(rows, columns=PRED_COLUMNS), seconds


def f1(counts: Counts) -> float:
    total = 2 * counts.tp + counts.fp + counts.fn
    return 2 * counts.tp / total if total else 0.0


def _people(pred: pd.DataFrame) -> pd.DataFrame:
    return pred[pred["class"].isin(PERSON_CLASSES)]


def _ball(pred: pd.DataFrame) -> pd.DataFrame:
    return pred[pred["class"] == BALL]


def line_counts(
    cfg: BenchConfig, line: str, truth: Truth, pred: pd.DataFrame, threshold: float
) -> Counts:
    """Counts of one line (``person`` or ``ball``) on ``truth``'s frames at a threshold."""
    ignore = Ignore(truth.regions(), cfg.ignore_min_share)
    mine = pred[pred["image"].isin(set(truth.frames["image"]))]
    if line == PERSON:
        return count_matches(
            truth.of(PERSON_CLASSES), _people(mine), cfg.match_iou, threshold, ignore
        )
    return ball_counts(truth.of([BALL]), _ball(mine), threshold, cfg.ball_radius_diameters, ignore)


def best_threshold(cfg: BenchConfig, line: str, truth: Truth, pred: pd.DataFrame) -> float:
    """The grid threshold with the best F1 on ``truth``, the lowest of a tie."""
    best, best_f1 = cfg.grid[0], -1.0
    for t in cfg.grid:
        score = f1(line_counts(cfg, line, truth, pred, t))
        if score > best_f1:
            best, best_f1 = t, score
    return best


def logo_thresholds(
    cfg: BenchConfig, truth: Truth, pred: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """Per game, the threshold of each line chosen on the other games."""
    games = sorted(truth.frames["game"].unique())
    if len(games) < 2:
        raise EngineError("leave one game out needs at least two games")
    out: dict[str, dict[str, float]] = {}
    for game in games:
        others = truth.subset(set(truth.frames.loc[truth.frames["game"] != game, "image"]))
        out[game] = {line: best_threshold(cfg, line, others, pred) for line in (PERSON, BALL)}
    return out


def _add(a: Counts, b: Counts) -> Counts:
    return Counts(a.tp + b.tp, a.fp + b.fp, a.fn + b.fn)


def _ratio(num: float, den: float) -> float:
    return num / den if den else math.nan


def arm_metrics(
    cfg: BenchConfig, arm: detect.Arm, truth: Truth, pred: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """Metrics of one arm, pooled over games and per game (module docstring).

    Returns:
        Variant (``pooled`` or a game id) to metric name to value.
    """
    thresholds = logo_thresholds(cfg, truth, pred)
    ignore = Ignore(truth.regions(), cfg.ignore_min_share)
    has = set(arm.class_names.values())
    out: dict[str, dict[str, float]] = {}

    pooled: dict[str, float] = {
        "n_frames": float(len(truth.frames)),
        "n_person": float(len(truth.of(PERSON_CLASSES))),
        "n_player": float(len(truth.of(PLAYER_CLASSES))),
        "n_ball": float(len(truth.of([BALL]))),
    }
    people_gt, people = truth.of(PERSON_CLASSES), _people(pred)
    pooled["ap50_person"] = average_precision(people_gt, people, cfg.match_iou, ignore)
    pooled["ap5095_person"] = float(
        np.mean([average_precision(people_gt, people, i, ignore) for i in COCO_IOUS])
    )
    pooled["ap50_ball"] = average_precision(truth.of([BALL]), _ball(pred), cfg.match_iou, ignore)
    # Per class only where the arm has the class; without a goalkeeper class its player
    # boxes are scored against players and goalkeepers together.
    for cls in ("goalkeeper", "referee"):
        if cls in has:
            pooled[f"ap50_{cls}"] = average_precision(
                truth.of([cls]), pred[pred["class"] == cls], cfg.match_iou, ignore
            )
    if "player" in has:
        gt_cls = ["player"] if "goalkeeper" in has else list(PLAYER_CLASSES)
        name = "ap50_player" if "goalkeeper" in has else "ap50_player_goalkeeper"
        pooled[name] = average_precision(
            truth.of(gt_cls), pred[pred["class"] == "player"], cfg.match_iou, ignore
        )

    totals = {PERSON: Counts(0, 0, 0), BALL: Counts(0, 0, 0), "player": Counts(0, 0, 0)}
    height_labels = size_bin_labels(cfg.person_height_bins_px)
    ball_labels = size_bin_labels(cfg.ball_size_bins_px)
    height_found = {label: [0, 0] for label in height_labels}
    ball_found = {label: [0, 0] for label in ball_labels}
    for game, chosen in thresholds.items():
        sub = truth.subset(set(truth.frames.loc[truth.frames["game"] == game, "image"]))
        sub_pred = pred[pred["image"].isin(set(sub.frames["image"]))]
        sub_ignore = Ignore(sub.regions(), cfg.ignore_min_share)
        person = line_counts(cfg, PERSON, sub, sub_pred, chosen[PERSON])
        ball = line_counts(cfg, BALL, sub, sub_pred, chosen[BALL])
        player = count_matches(
            sub.of(PLAYER_CLASSES), _people(sub_pred), cfg.match_iou, chosen[PERSON], sub_ignore
        )
        totals = {
            PERSON: _add(totals[PERSON], person),
            BALL: _add(totals[BALL], ball),
            "player": _add(totals["player"], player),
        }
        # Recall by person height: one matching of every person box, then binned.
        gt = sub.of(PERSON_CLASSES)
        found = gt_found(gt, _people(sub_pred), cfg.match_iou, chosen[PERSON])
        height = (gt["y2_px"] - gt["y1_px"]).to_numpy()
        which = np.searchsorted(np.asarray(cfg.person_height_bins_px, float), height, "right")
        for i, label in enumerate(height_labels):
            height_found[label][0] += int(found[which == i].sum())
            height_found[label][1] += int((which == i).sum())
        by_size = ball_recall_by_size(
            sub.of([BALL]),
            _ball(sub_pred),
            chosen[BALL],
            cfg.ball_radius_diameters,
            cfg.ball_size_bins_px,
        )
        for row in by_size.itertuples(index=False):
            ball_found[row.size_px][0] += int(row.n_found)
            ball_found[row.size_px][1] += int(row.n_gt)
        out[game] = {
            "threshold_person": chosen[PERSON],
            "threshold_ball": chosen[BALL],
            "n_frames": float(len(sub.frames)),
            "person_recall": person.recall,
            "person_precision": person.precision,
            "player_recall": player.recall,
            "ball_recall": ball.recall,
            "ball_precision": ball.precision,
        }
    pooled["person_recall"] = totals[PERSON].recall
    pooled["person_precision"] = totals[PERSON].precision
    pooled["person_f1"] = f1(totals[PERSON])
    pooled["player_recall"] = totals["player"].recall
    pooled["ball_recall"] = totals[BALL].recall
    pooled["ball_precision"] = totals[BALL].precision
    for label, (n_found, n_gt) in height_found.items():
        pooled[f"person_recall_h{label}px"] = _ratio(n_found, n_gt)
        pooled[f"n_person_h{label}px"] = float(n_gt)
    for label, (n_found, n_gt) in ball_found.items():
        pooled[f"ball_recall_{label}px"] = _ratio(n_found, n_gt)
        pooled[f"n_ball_{label}px"] = float(n_gt)
    out[POOLED] = pooled
    return out


def result_rows(
    metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    cards: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Long-format rows: check ``detection``, variant ``<arm>/<pooled or game>``."""
    rows = []
    for arm, variants in metrics.items():
        card = cards[arm]
        extra = {
            "s_per_frame": card["seconds"] / card["n_frames"],
            "peak_rss_mib": card["peak_rss_mib"],
        }
        for variant, values in variants.items():
            merged = {**values, **(extra if variant == POOLED else {})}
            for metric, value in merged.items():
                rows.append(
                    {
                        "check": "detection",
                        "variant": f"{arm}/{variant}",
                        "metric": metric,
                        "value": float(value),
                    }
                )
    return rows


def gate(cfg: BenchConfig, workspace: Path, gsr_dir: Path) -> dict[str, Any]:
    """The registry gate: the split's footage row may be analysed, every arm's weights
    have a row. Returns the provenance for the run card.

    Raises:
        registry.RegistryError: if a row is missing or analysis is not permitted.
    """
    reg = registry.load_registry(workspace / cfg.registry_dir)
    row = registry.footage_for(gsr_dir / cfg.dataset, gsr_dir, reg, GSR_ROOT)
    registry.require_analysis(row)
    weights = [registry.weights_for(arm.sha256, reg) for arm in cfg.arms.values()]
    return registry.provenance([row], weights)


def cache_paths(out_dir: Path, name: str, key: str) -> tuple[Path, Path]:
    """The predictions and card files of one arm under one key."""
    stem = f"{name}__{key[:12]}"
    return out_dir / f"{stem}.parquet", out_dir / f"{stem}.json"


def cached_predictions(
    name: str,
    params: Mapping[str, Any],
    device: str,
    truth: Truth,
    out_dir: Path,
    log: Callable[[str], None] = print,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One detector's predictions on ``truth``'s frames and its card, from the cache in
    ``out_dir`` when the key (``arm_key``) matches; else run and cached there.

    Args:
        name: the arm's name, for the file names and the log.
        params: the arm's parameters as written (``detect.Arm.from_dict``).
        device: the torch device.
    """
    key = arm_key(params, frames_sha256(truth))
    pred_path, card_path = cache_paths(out_dir, name, key)
    if pred_path.is_file() and card_path.is_file():
        return pd.read_parquet(pred_path), json.loads(card_path.read_text())
    arm = detect.Arm.from_dict(params)
    detector = detect.build_detector(arm, device)
    total = len(truth.frames)

    def progress(n: int) -> None:
        if n % 200 == 0 or n == total:
            log(f"{name}: {n}/{total} frames")

    pred, seconds = predict(truth, detector, arm, progress)
    card = {
        "arm": name,
        "key": key,
        "params": dict(params),
        "n_frames": total,
        "seconds": round(seconds, 3),
        "peak_rss_mib": round(peak_rss_mib(), 1),
        "device": detect.torch_device(device),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(pred_path, index=False)
    card_path.write_text(json.dumps(card, indent=2) + "\n")
    return pred, card


def run_arm(
    cfg: BenchConfig,
    name: str,
    truth: Truth,
    out_dir: Path,
    log: Callable[[str], None] = print,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One arm's predictions and card, from the cache when its key matches."""
    return cached_predictions(name, cfg.arm_params[name], cfg.device, truth, out_dir, log)


@dataclass(frozen=True)
class BenchResult:
    """What ``run_bench`` did: the results file (None when an arm has no predictions
    yet), the arms run now and the arms still missing."""

    results: Path | None
    ran: tuple[str, ...]
    missing: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]


def run_bench(
    cfg: BenchConfig,
    workspace: Path,
    gsr_dir: Path,
    revision: Revision,
    arms: Sequence[str] | None = None,
    log: Callable[[str], None] = print,
) -> BenchResult:
    """Gate, predict the ``arms`` named (every arm for None) that are not cached, then
    score every arm once all have predictions.

    Raises:
        EngineError: on an unknown arm or a bad dataset.
        registry.RegistryError: if the gate refuses.
    """
    selected = list(cfg.arms) if arms is None else list(arms)
    if unknown := sorted(set(selected) - set(cfg.arms)):
        raise EngineError(f"unknown arms {unknown}; known: {sorted(cfg.arms)}")
    provenance = gate(cfg, workspace, gsr_dir)
    truth = load_truth(gsr_dir / cfg.dataset, cfg.frame_step)
    out_dir = workspace / cfg.out_dir
    frames_sha = frames_sha256(truth)
    ran = []
    for name in selected:
        pred_path, card_path = cache_paths(out_dir, name, arm_key(cfg.arm_params[name], frames_sha))
        if not (pred_path.is_file() and card_path.is_file()):
            ran.append(name)
        run_arm(cfg, name, truth, out_dir, log)
    missing = [
        name
        for name in cfg.arms
        if not all(
            p.is_file()
            for p in cache_paths(out_dir, name, arm_key(cfg.arm_params[name], frames_sha))
        )
    ]
    if missing:
        return BenchResult(None, tuple(ran), tuple(missing), ())
    metrics, cards = {}, {}
    for name in cfg.arms:
        pred, cards[name] = run_arm(cfg, name, truth, out_dir, log)
        metrics[name] = arm_metrics(cfg, cfg.arms[name], truth, pred)
    rows = result_rows(metrics, cards)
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
        "arms": cards,
        "results": str(results.relative_to(workspace)),
    }
    (out_dir / "bench.json").write_text(json.dumps(card, indent=2) + "\n")
    return BenchResult(results, tuple(ran), (), tuple(rows))


SUMMARY_METRICS = (
    "ap50_person",
    "person_recall",
    "person_precision",
    "player_recall",
    "ap50_ball",
    "ball_recall",
    "ball_precision",
    "s_per_frame",
    "peak_rss_mib",
)


def summary_table(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Arms by the headline metrics, pooled."""
    df = pd.DataFrame(list(rows))
    df = df[df["variant"].str.endswith(f"/{POOLED}") & df["metric"].isin(SUMMARY_METRICS)]
    df = df.assign(arm=df["variant"].str.split("/").str[0])
    table = df.pivot(index="arm", columns="metric", values="value")
    return table[[m for m in SUMMARY_METRICS if m in table.columns]]
