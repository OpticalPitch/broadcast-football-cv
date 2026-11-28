"""Round R3 on SoccerTrack v2 (Project 1 plan, A5, SoccerTrack v2, step 5): detectors on
the tiles of the whole val frames of a ``soccertrack_dataset``, scored against the
hand-corrected labels.

A ``panorama_round:`` config names the systems (RF-DETR checkpoints, each pinned by
sha256), the dataset and its checksum, the match rules of R2 and R3's pass rule.
``bfcv run`` writes the boxes of every system from a low score floor up, ``bfcv eval``
chooses each system's operating thresholds on the same frames (best F1, as R2), scores
them and prints the pass rule.

Two lines of boxes per system, both on tiles: ``person`` (every person class of the
system) and ``ball``. The metrics are R2's (``bfcv.eval.detection``), with two more
lines judged: goalkeeper recall with the class judged, and referee AP50.

Step 5b scores the test matches once: ``split: test`` reads a test set of
``soccertrack_dataset``, ``thresholds.fixed`` holds each system's operating thresholds
fixed beforehand (R3's on val) in place of the grid, ``by_match`` adds the numbers per
match, and ``hand_drawn`` adds the recall on the labels drawn by hand alone (not a seed
kept unchanged), which seeds from a judged system cannot raise.

Boxes are ``(x1, y1, x2, y2)`` in video pixels. Recalls, precisions and AP are fractions;
the bounds of the pass rule are points (hundredths), the goalkeeper bound a fraction.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.dataset import read_boxes
from bfcv.eval.detection import (
    COCO_IOUS,
    Counts,
    Ignore,
    average_precision,
    ball_counts,
    ball_recall_by_size,
    count_matches,
)
from bfcv.eval.detector_round import BALL, PERSON, RoundRefused, Truth, f1

LINES = (PERSON, BALL)
SCORED_SPLIT = "valid"


@dataclass(frozen=True)
class RoundSystem:
    """One detector of the round.

    Attributes:
        name: as the config names it (T0, T1, T2).
        weights_file: checkpoint under ``RFDETR_WEIGHTS_DIR``.
        weights_sha256: its pinned checksum; None while not pinned, which no run takes.
        resolution: model input size, None for the checkpoint's own.
        class_names: model class id to class name: a person class of the round,
            ``person`` for a system with one person class, or the ball class.
        agnostic_nms_iou: merge person boxes of different classes above this IoU within
            a tile, None for none.
    """

    name: str
    weights_file: str
    weights_sha256: str | None
    resolution: int | None
    class_names: Mapping[int, str]
    agnostic_nms_iou: float | None

    def ids(self, line: str, ball_class: str) -> tuple[int, ...]:
        """Model class ids of a line."""
        is_ball = line == BALL
        return tuple(i for i, n in self.class_names.items() if (n == ball_class) == is_ball)

    def has(self, name: str) -> bool:
        return name in self.class_names.values()


@dataclass(frozen=True)
class R3Rule:
    """The pass rule: the judged system against the baseline, every line met.

    Attributes:
        player_recall_max_drop, person_ap50_max_drop, referee_ap50_max_drop,
        ball_recall_max_drop: points the judged system may lie under the baseline.
        goalkeeper_recall_min: the judged system's goalkeeper recall, at least.
    """

    player_recall_max_drop: float
    person_ap50_max_drop: float
    goalkeeper_recall_min: float
    referee_ap50_max_drop: float
    ball_recall_max_drop: float


@dataclass(frozen=True)
class PanoramaRoundConfig:
    """A ``panorama_round:`` config. Paths are relative to the repo root."""

    name: str
    device: str
    dataset: Path
    dataset_sha256: str
    images: Path
    out_dir: Path
    results_dir: Path
    score_floor: float
    match_iou: float
    person_classes: tuple[str, ...]
    player_classes: tuple[str, ...]
    ignore_min_share: float
    ball_class: str
    ball_radius_diameters: float
    ball_size_bins_px: tuple[int, ...]
    tiles: Mapping[str, Any]
    grid_lo: float
    grid_hi: float
    grid_step: float
    baseline: str
    judged: str
    rule: R3Rule
    systems: tuple[RoundSystem, ...]
    split: str = SCORED_SPLIT
    fixed: Mapping[str, Mapping[str, float]] | None = None
    by_match: bool = False
    hand_seeds: tuple[Path, ...] = ()
    hand_classes: tuple[str, ...] = ()
    hand_tol_px: float = 0.5

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PanoramaRoundConfig:
        r = d["panorama_round"]
        rule = r["pass_rule"]
        grid = r["thresholds"].get("grid") or {"lo": math.nan, "hi": math.nan, "step": math.nan}
        fixed = r["thresholds"].get("fixed")
        hand = r.get("hand_drawn") or {}
        systems = []
        for sname, s in r["systems"].items():
            res, sha, merge = s.get("resolution"), s["weights"]["sha256"], s["agnostic_nms_iou"]
            systems.append(
                RoundSystem(
                    name=str(sname),
                    weights_file=str(s["weights"]["file"]),
                    weights_sha256=None if sha is None else str(sha),
                    resolution=None if res is None else int(res),
                    class_names={int(k): str(v) for k, v in s["class_names"].items()},
                    agnostic_nms_iou=None if merge is None else float(merge),
                )
            )
        cfg = cls(
            name=name,
            device=str(d["device"]),
            dataset=Path(r["dataset"]),
            dataset_sha256=str(r["dataset_sha256"]),
            images=Path(r["images"]),
            out_dir=Path(r["out_dir"]),
            results_dir=Path(r["results_dir"]),
            score_floor=float(r["score_floor"]),
            match_iou=float(r["match_iou"]),
            person_classes=tuple(str(c) for c in r["person_classes"]),
            player_classes=tuple(str(c) for c in r["player_classes"]),
            ignore_min_share=float(r["ignore_min_share"]),
            ball_class=str(r["ball"]["class"]),
            ball_radius_diameters=float(r["ball"]["radius_diameters"]),
            ball_size_bins_px=tuple(int(b) for b in r["ball"]["size_bins_px"]),
            tiles=dict(r["tiles"]),
            grid_lo=float(grid["lo"]),
            grid_hi=float(grid["hi"]),
            grid_step=float(grid["step"]),
            baseline=str(r["baseline"]),
            judged=str(r["judged"]),
            rule=R3Rule(**{k: float(v) for k, v in rule.items()}),
            systems=tuple(systems),
            split=str(r.get("split", SCORED_SPLIT)),
            fixed=None
            if fixed is None
            else {str(k): {str(line): float(t) for line, t in v.items()} for k, v in fixed.items()},
            by_match=bool(r.get("by_match", False)),
            hand_seeds=tuple(Path(x) for x in hand.get("seeds", [])),
            hand_classes=tuple(str(c) for c in hand.get("classes", [])),
            hand_tol_px=float(hand.get("tol_px", 0.5)),
        )
        names = [s.name for s in cfg.systems]
        if len(set(names)) != len(names) or {cfg.baseline, cfg.judged} - set(names):
            raise ValueError("panorama_round: baseline and judged name two of the systems")
        known = {*cfg.person_classes, "person", cfg.ball_class}
        for s in cfg.systems:
            unknown = set(s.class_names.values()) - known
            if unknown:
                raise ValueError(f"panorama_round.systems.{s.name}: unknown class {unknown}")
        if not set(cfg.player_classes) <= set(cfg.person_classes):
            raise ValueError("panorama_round.player_classes must be person classes")
        if cfg.split not in (SCORED_SPLIT, "test"):
            raise ValueError("panorama_round.split must be valid or test")
        if cfg.fixed is None:
            if not 0 <= cfg.score_floor < cfg.grid_lo:
                raise ValueError("panorama_round: the score floor lies under the threshold grid")
        else:
            for s in cfg.systems:
                if set(cfg.fixed.get(s.name, {})) != set(LINES):
                    raise ValueError(f"panorama_round.thresholds.fixed: {s.name} needs "
                                     f"exactly {list(LINES)}")  # fmt: skip
                if min(cfg.fixed[s.name].values()) <= cfg.score_floor:
                    raise ValueError("panorama_round: a fixed threshold lies on the score floor")
        if cfg.split == "test" and cfg.fixed is None:
            raise ValueError("panorama_round: the test split is scored at fixed thresholds")
        if bool(cfg.hand_seeds) != bool(cfg.hand_classes):
            raise ValueError("panorama_round.hand_drawn names seeds and classes")
        unknown = set(cfg.hand_classes) - {*cfg.person_classes, cfg.ball_class}
        if unknown:
            raise ValueError(f"panorama_round.hand_drawn.classes: unknown {sorted(unknown)}")
        return cfg

    def system(self, name: str) -> RoundSystem:
        return next(s for s in self.systems if s.name == name)

    def predictions(self, system: str) -> Path:
        return self.out_dir / f"{system}.parquet"

    def card(self, system: str) -> Path:
        """What fixed a system's boxes; boxes under another card are other boxes."""
        return self.out_dir / f"{system}.json"

    def grid(self) -> list[float]:
        n = int(round((self.grid_hi - self.grid_lo) / self.grid_step))
        return [round(self.grid_lo + i * self.grid_step, 6) for i in range(n + 1)]


def thresholds_of(
    cfg: PanoramaRoundConfig, system: RoundSystem, truth: Truth, pred: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """Per line the operating threshold and the F1 there: fixed in the config, or the
    grid's best on these frames."""
    if cfg.fixed is None:
        return choose_thresholds(cfg, truth, pred)
    return {
        line: {"threshold": t, "f1": f1(line_counts(cfg, line, truth, pred, t))}
        for line, t in cfg.fixed[system.name].items()
    }


def of_match(truth: Truth, pred: pd.DataFrame, match: str) -> tuple[Truth, pd.DataFrame]:
    """The frames of one match, their labels, regions and boxes."""
    frames = truth.frames[truth.frames["match"].astype(str) == match].reset_index(drop=True)
    images = set(frames["image"])
    part = Truth(
        frames=frames,
        labels=truth.labels[truth.labels["image"].isin(images)].reset_index(drop=True),
        regions=truth.regions[truth.regions["image"].isin(images)].reset_index(drop=True),
    )
    return part, pred[pred["image"].isin(images)]


def hand_drawn(labels: pd.DataFrame, seeds: pd.DataFrame, tol_px: float) -> np.ndarray:
    """(n,) bool: labels not a seed of their frame and class kept unchanged (every
    coordinate within ``tol_px`` of the seed's)."""
    out = np.ones(len(labels), dtype=bool)
    coords = ["x1_px", "y1_px", "x2_px", "y2_px"]
    by_key = {k: g[coords].to_numpy(float) for k, g in seeds.groupby(["image", "class"])}
    boxes = labels[coords].to_numpy(float)
    for i, key in enumerate(zip(labels["image"], labels["class"], strict=True)):
        own = by_key.get(key)
        if own is not None:
            out[i] = not bool((np.abs(own - boxes[i]) <= tol_px).all(axis=1).any())
    return out


def hand_metrics(
    cfg: PanoramaRoundConfig,
    system: RoundSystem,
    truth: Truth,
    pred: pd.DataFrame,
    thresholds: Mapping[str, float],
    seeds: pd.DataFrame,
) -> dict[str, float]:
    """Recall on the labels drawn by hand alone, per class of ``hand_classes``: class
    judged for a person class (NaN for a class the system lacks), the centre rule for the
    ball. Only recall: a system's boxes on kept seeds are not false."""
    labels = truth.labels
    mine = labels[hand_drawn(labels, seeds, cfg.hand_tol_px)]
    ignore = Ignore(truth.regions, cfg.ignore_min_share)
    out: dict[str, float] = {}
    for name in cfg.hand_classes:
        gt = mine[mine["class"] == name]
        out[f"n_{name}_hand"] = float(len(gt))
        if name == cfg.ball_class:
            balls = pred[pred["line"] == BALL]
            c = ball_counts(gt, balls, thresholds[BALL], cfg.ball_radius_diameters, ignore)
            out[f"recall_{name}_hand"] = c.recall
        elif not system.has(name):
            out[f"recall_{name}_hand"] = math.nan
        else:
            people = pred[(pred["line"] == PERSON) & (pred["class"] == name)]
            c = count_matches(gt, people, cfg.match_iou, thresholds[PERSON], ignore)
            out[f"recall_{name}_hand"] = c.recall
    return out


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def load_truth(cfg: PanoramaRoundConfig, repo_root: Path) -> Truth:
    """The whole val frames of the dataset, their cleaned labels and ignore regions, as
    the manifest pins them.

    Raises:
        RoundRefused: if the manifest is not the pinned one or a file differs from it.
    """
    root = repo_root / cfg.dataset
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise RoundRefused(f"no dataset at {cfg.dataset}: manifest.json is missing")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("dataset_sha256") != cfg.dataset_sha256:
        raise RoundRefused(
            f"{cfg.dataset} is another dataset than the config pins: "
            f"{manifest.get('dataset_sha256')} against {cfg.dataset_sha256}"
        )
    split = cfg.split
    labels_path = root / "frames" / f"{split}.json"
    regions_path = root / "ignore" / f"{split}.json"
    if _sha256(labels_path) != manifest["labels_sha256"].get(f"frames_{split}"):
        raise RoundRefused(f"{labels_path} is missing or differs from the manifest")
    if _sha256(regions_path) != manifest["ignore_sha256"].get(split):
        raise RoundRefused(f"{regions_path} is missing or differs from the manifest")
    frames = pd.read_parquet(root / "frames" / f"{split}.parquet")
    return Truth(
        frames=frames.reset_index(drop=True),
        labels=read_boxes(json.loads(labels_path.read_text()), split),
        regions=read_boxes(json.loads(regions_path.read_text()), split),
    )


def line_counts(
    cfg: PanoramaRoundConfig, line: str, truth: Truth, pred: pd.DataFrame, threshold: float
) -> Counts:
    """True, false and missed boxes of one line at a threshold (R2's rules)."""
    ignore = Ignore(truth.regions, cfg.ignore_min_share)
    mine = pred[pred["line"] == line]
    if line == PERSON:
        gt = truth.labels[truth.labels["class"].isin(cfg.person_classes)]
        return count_matches(gt, mine, cfg.match_iou, threshold, ignore)
    gt = truth.labels[truth.labels["class"] == cfg.ball_class]
    return ball_counts(gt, mine, threshold, cfg.ball_radius_diameters, ignore)


def choose_thresholds(
    cfg: PanoramaRoundConfig, truth: Truth, pred: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """Per line the grid threshold with the best F1, the lowest one of a tie."""
    chosen: dict[str, dict[str, float]] = {}
    for line in LINES:
        best, best_score = math.nan, -1.0
        for threshold in cfg.grid():
            score = f1(line_counts(cfg, line, truth, pred, threshold))
            if score > best_score:
                best, best_score = threshold, score
        chosen[line] = {"threshold": best, "f1": best_score}
    return chosen


def metrics(
    cfg: PanoramaRoundConfig,
    system: RoundSystem,
    truth: Truth,
    pred: pd.DataFrame,
    thresholds: Mapping[str, float],
) -> dict[str, float]:
    """The numbers of one system. Per class lines are NaN for a class the system lacks.

    ``player_recall``, ``ap50_person``, ``goalkeeper_recall``, ``ap50_referee`` and
    ``ball_recall`` are the judged ones.
    """
    labels = truth.labels
    ignore = Ignore(truth.regions, cfg.ignore_min_share)
    iou = cfg.match_iou
    people_gt = labels[labels["class"].isin(cfg.person_classes)]
    players_gt = labels[labels["class"].isin(cfg.player_classes)]
    ball_gt = labels[labels["class"] == cfg.ball_class]
    people = pred[pred["line"] == PERSON]
    balls = pred[pred["line"] == BALL]
    at, at_ball = thresholds[PERSON], thresholds[BALL]
    out: dict[str, float] = {
        "n_frames": float(len(truth.frames)),
        "n_person": float(len(people_gt)),
        "n_players": float(len(players_gt)),
        "n_ball": float(len(ball_gt)),
        "threshold_person": at,
        "threshold_ball": at_ball,
    }
    out["ap50_person"] = average_precision(people_gt, people, iou, ignore)
    levels = [average_precision(people_gt, people, level, ignore) for level in COCO_IOUS]
    out["ap5095_person"] = float(np.mean(levels))
    out["player_recall"] = count_matches(players_gt, people, iou, at, ignore).recall
    counts = count_matches(people_gt, people, iou, at, ignore)
    out["person_recall"], out["person_precision"] = counts.recall, counts.precision
    for name in cfg.person_classes:
        gt = labels[labels["class"] == name]
        out[f"n_{name}"] = float(len(gt))
        # Class judged: only the system's boxes of that class count. ``recall_<class>``,
        # never ``<class>_recall``: ``player_recall`` is the class-blind judged line.
        if not system.has(name):
            out[f"ap50_{name}"] = out[f"recall_{name}"] = out[f"precision_{name}"] = math.nan
            continue
        mine = people[people["class"] == name]
        out[f"ap50_{name}"] = average_precision(gt, mine, iou, ignore)
        c = count_matches(gt, mine, iou, at, ignore)
        out[f"recall_{name}"], out[f"precision_{name}"] = c.recall, c.precision
    out["goalkeeper_recall"] = out.get("recall_goalkeeper", math.nan)

    c = ball_counts(ball_gt, balls, at_ball, cfg.ball_radius_diameters, ignore)
    out["ball_recall"], out["ball_precision"] = c.recall, c.precision
    by_size = ball_recall_by_size(
        ball_gt, balls, at_ball, cfg.ball_radius_diameters, cfg.ball_size_bins_px
    )
    for row in by_size.itertuples(index=False):
        out[f"ball_recall_{row.size_px}px"] = float(row.recall)
        out[f"n_ball_{row.size_px}px"] = float(row.n_gt)
    out["ball_recall_iou"] = count_matches(ball_gt, balls, iou, at_ball, ignore).recall
    out["ap50_ball"] = average_precision(ball_gt, balls, iou, ignore)
    return out


def _met(value: float, ok: bool) -> float:
    return float(not math.isnan(value) and ok)


def pass_rows(
    cfg: PanoramaRoundConfig, numbers: Mapping[str, Mapping[str, float]]
) -> list[dict[str, Any]]:
    """The pass rule from each system's numbers. Rows with check ``pass_rule``; the last
    one, ``met``, is 1 only if every line is met. A missing number is not met."""
    base, judged, rule = numbers[cfg.baseline], numbers[cfg.judged], cfg.rule
    out: list[dict[str, Any]] = []
    drops = [
        ("player_recall", rule.player_recall_max_drop),
        ("ap50_person", rule.person_ap50_max_drop),
        ("ap50_referee", rule.referee_ap50_max_drop),
        ("ball_recall", rule.ball_recall_max_drop),
    ]
    for metric, bound in drops:
        drop = 100 * (base[metric] - judged[metric])
        out += [
            {"metric": f"{metric}_worse_by", "value": drop},
            {"metric": f"{metric}_bound", "value": bound},
            {"metric": f"{metric}_met", "value": _met(drop, drop <= bound + 1e-9)},
        ]
    gk = judged["goalkeeper_recall"]
    out += [
        {"metric": "goalkeeper_recall", "value": gk},
        {"metric": "goalkeeper_recall_bound", "value": rule.goalkeeper_recall_min},
        {"metric": "goalkeeper_recall_met",
         "value": _met(gk, gk >= rule.goalkeeper_recall_min - 1e-9)},
    ]  # fmt: skip
    out.append({"metric": "met", "value": float(all(r["value"] for r in out[2::3]))})
    return [{"check": "pass_rule", "variant": f"{cfg.judged}_vs_{cfg.baseline}", **r} for r in out]


def system_card(cfg: PanoramaRoundConfig, system: RoundSystem) -> dict[str, Any]:
    """What fixes the boxes of a system."""
    return {
        "dataset_sha256": cfg.dataset_sha256,
        "weights": {"file": system.weights_file, "sha256": system.weights_sha256},
        "resolution": system.resolution,
        "class_names": {str(k): v for k, v in system.class_names.items()},
        "agnostic_nms_iou": system.agnostic_nms_iou,
        "score_floor": cfg.score_floor,
        "tiles": dict(cfg.tiles),
        "device": cfg.device,
    }


def same_card(written: Mapping[str, Any], wanted: Mapping[str, Any]) -> bool:
    """A written card holds every key of the wanted one with the same value."""
    return all(written.get(k) == v for k, v in wanted.items())
