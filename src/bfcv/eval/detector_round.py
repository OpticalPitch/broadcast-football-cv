"""A detector round on labelled frames (A6, round R2): several detectors over the val and
test split of a detector dataset, scored against the corrected labels.

A ``detector_round:`` config names the systems, the dataset and its checksum, the match
rules and the pass rule. ``bfcv run`` writes the boxes of every system on both splits,
from a low score floor up; ``bfcv eval`` fixes the operating thresholds on the val split,
scores the test split and prints the pass rule.

Three lines of boxes per system: ``person`` (every person class of the system, as its
pipeline stage gives them), ``ball`` (the full frame) and ``ball_tiles`` (the frame in
tiles). Ground truth classes are the dataset's; a system names its own classes, and a
system with one ``person`` class has no line per class.

Boxes are ``(x1, y1, x2, y2)`` in pixels. Scores, recalls and precisions are fractions in
[0, 1]; the bounds of the pass rule are points (hundredths) where the config says so.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from bfcv.dataset import ANNOTATIONS_FILE, read_boxes
from bfcv.eval.detection import (
    COCO_IOUS,
    COORDS,
    Counts,
    Ignore,
    average_precision,
    ball_counts,
    ball_recall_by_size,
    count_matches,
)
from bfcv.interfaces import Detector

MANIFEST = "manifest.json"
PERSON, BALL, BALL_TILES = "person", "ball", "ball_tiles"
LINES = (PERSON, BALL, BALL_TILES)
BACKENDS = ("ultralytics", "rfdetr")
POOLED = "pooled"
# One row per box of a system.
PRED_COLUMNS = ["split", "image", "line", "class", "score", *COORDS]


class RoundRefused(ValueError):
    """The round cannot run or be scored as the config asks."""


@dataclass(frozen=True)
class SystemConfig:
    """One detector of the round.

    Attributes:
        name: short name, e.g. ``S0``.
        backend: ``ultralytics`` or ``rfdetr``.
        class_names: detector class id to class name. The ball carries the round's ball
            name; every other id is a person class.
        thresholds: operating threshold per line, fixed in the config; None for a system
            whose thresholds are chosen on the val split.
        settings: the system's section as read, for the adapter that loads it.
    """

    name: str
    backend: str
    class_names: Mapping[int, str]
    thresholds: Mapping[str, float] | None
    settings: Mapping[str, Any]

    def ids(self, line: str, ball_class: str) -> tuple[int, ...]:
        """Detector class ids of a line: the ball's for both ball lines, the rest for
        ``person``."""
        is_ball = line != PERSON
        return tuple(i for i, n in self.class_names.items() if (n == ball_class) == is_ball)

    def person_classes(self, ball_class: str) -> set[str]:
        return {n for n in self.class_names.values() if n != ball_class}


@dataclass(frozen=True)
class PassRule:
    """Set 1, judged system against the baseline, pooled over the test split. Points.

    Attributes:
        player_recall_max_drop: player recall may lie this far under the baseline.
        person_ap50_max_drop: AP50 on ``person`` likewise.
        ball_recall_max_drop: ball recall over all sizes likewise.
    """

    player_recall_max_drop: float
    person_ap50_max_drop: float
    ball_recall_max_drop: float


@dataclass(frozen=True)
class Set2Rule:
    """Set 2, the pipeline cohort: the results tables of ``bfcv eval`` per system.

    Attributes:
        results: system name to its results table, relative to the repo root; None
            while that run has not happened.
        clip_mae_max_rise: each clip MAE may lie this far over the baseline's.
        pc_in_box_bias_max_rise: the absolute ``pc_in_box`` bias likewise.
        autonomous_max_drop: clips with an autonomous ball the judged system may have
            fewer than the baseline.
    """

    results: Mapping[str, Path | None]
    clip_mae_max_rise: float
    pc_in_box_bias_max_rise: float
    autonomous_max_drop: int


@dataclass(frozen=True)
class DetectorRoundConfig:
    """A ``detector_round:`` run.

    Attributes:
        name: config name (file stem).
        dataset: the dataset directory, relative to the repo root.
        dataset_sha256: checksum of the dataset the round is run on; None while it is
            not pinned, which no run accepts.
        out_dir: where the boxes of every system go, relative to the repo root.
        results_dir: where ``eval`` writes its results table.
        val_split, test_split: the split the thresholds are chosen on, and the one that
            is scored.
        score_floor: boxes under this score are not kept; average precision is taken
            over the rest.
        match_iou: least IoU for a match of person boxes.
        person_classes: ground-truth classes merged under ``person``.
        player_classes: ground-truth classes of the player recall.
        ball_class: name of the ball, in the labels and in every system.
        ignore_min_share: share of a box's own area inside an ignore region from which
            the box lies in it.
        ball_radius_diameters: reach of the ball's centre rule, in ball diameters.
        ball_size_bins_px: ascending bin edges of the ball's size in pixels.
        tiles: tile layout of the ``ball_tiles`` line.
        threshold_grid: ``(lowest, highest, step)`` of the thresholds tried on val.
        systems: the detectors.
        baseline, judged: the two systems of the pass rule.
        pass_rule: bounds of set 1.
        set2: bounds and tables of set 2.
        num_threads: torch threads every system runs at (top-level ``num_threads``);
            None for the library default. Every system of a round runs on one machine,
            at one thread count, from one commit (owner decision of 2026-11-21).
    """

    name: str
    dataset: Path
    dataset_sha256: str | None
    out_dir: Path
    results_dir: Path
    val_split: str
    test_split: str
    score_floor: float
    match_iou: float
    person_classes: tuple[str, ...]
    player_classes: tuple[str, ...]
    ball_class: str
    ignore_min_share: float
    ball_radius_diameters: float
    ball_size_bins_px: tuple[int, ...]
    tiles: Mapping[str, Any]
    threshold_grid: tuple[float, float, float]
    systems: tuple[SystemConfig, ...]
    baseline: str
    judged: str
    pass_rule: PassRule
    set2: Set2Rule
    num_threads: int | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> DetectorRoundConfig:
        s = d["detector_round"]
        grid = s["thresholds"]["grid"]
        rule, set2 = s["pass_rule"], s["set2"]
        systems = tuple(
            SystemConfig(
                name=str(key),
                backend=str(v["backend"]),
                class_names={int(i): str(n) for i, n in v["class_names"].items()},
                thresholds=(
                    None
                    if v.get("thresholds") is None
                    else {str(k): float(t) for k, t in v["thresholds"].items()}
                ),
                settings=v,
            )
            for key, v in s["systems"].items()
        )
        cfg = cls(
            name=name,
            dataset=Path(s["dataset"]),
            dataset_sha256=None if s["dataset_sha256"] is None else str(s["dataset_sha256"]),
            out_dir=Path(s["out_dir"]),
            results_dir=Path(s["results_dir"]),
            val_split=str(s["val_split"]),
            test_split=str(s["test_split"]),
            score_floor=float(s["score_floor"]),
            match_iou=float(s["match_iou"]),
            person_classes=tuple(str(c) for c in s["person_classes"]),
            player_classes=tuple(str(c) for c in s["player_classes"]),
            ball_class=str(s["ball"]["class"]),
            ignore_min_share=float(s["ignore_min_share"]),
            ball_radius_diameters=float(s["ball"]["radius_diameters"]),
            ball_size_bins_px=tuple(int(b) for b in s["ball"]["size_bins_px"]),
            tiles=s["tiles"],
            threshold_grid=(float(grid["lo"]), float(grid["hi"]), float(grid["step"])),
            systems=systems,
            baseline=str(s["baseline"]),
            judged=str(s["judged"]),
            pass_rule=PassRule(
                player_recall_max_drop=float(rule["player_recall_max_drop"]),
                person_ap50_max_drop=float(rule["person_ap50_max_drop"]),
                ball_recall_max_drop=float(rule["ball_recall_max_drop"]),
            ),
            set2=Set2Rule(
                results={
                    str(k): None if v is None else Path(v) for k, v in set2["results"].items()
                },
                clip_mae_max_rise=float(set2["clip_mae_max_rise"]),
                pc_in_box_bias_max_rise=float(set2["pc_in_box_bias_max_rise"]),
                autonomous_max_drop=int(set2["autonomous_max_drop"]),
            ),
            num_threads=None if d.get("num_threads") is None else int(d["num_threads"]),
        )
        cfg._check()
        return cfg

    def _check(self) -> None:
        names = [s.name for s in self.systems]
        if self.val_split == self.test_split:
            raise ValueError("detector_round: the thresholds are not chosen on the test split")
        if not 0 < self.score_floor < 1 or not 0 < self.ignore_min_share <= 1:
            raise ValueError("detector_round: score_floor in (0, 1), ignore_min_share in (0, 1]")
        lo, hi, step = self.threshold_grid
        if not self.score_floor <= lo <= hi < 1 or step <= 0:
            raise ValueError(
                "thresholds.grid: score_floor <= lo <= hi < 1 and a step over 0; a threshold "
                "under the score floor has no boxes to keep"
            )
        if not set(self.player_classes) <= set(self.person_classes):
            raise ValueError("detector_round: player_classes are among person_classes")
        if list(self.ball_size_bins_px) != sorted(set(self.ball_size_bins_px)):
            raise ValueError("ball.size_bins_px must ascend")
        for name in (self.baseline, self.judged):
            if name not in names:
                raise ValueError(f"detector_round: {name} is not one of the systems {names}")
        if set(self.set2.results) - set(names):
            raise ValueError(f"set2.results names a system that is not one of {names}")
        for system in self.systems:
            if system.backend not in BACKENDS:
                raise ValueError(f"{system.name}: backend is one of {BACKENDS}")
            people = system.person_classes(self.ball_class)
            unknown = people - {PERSON, *self.person_classes}
            if unknown or not people or not system.ids(BALL, self.ball_class):
                raise ValueError(
                    f"{system.name}: class_names gives the ball ({self.ball_class}) and person "
                    f"classes among {[PERSON, *self.person_classes]}"
                )
            if system.thresholds is not None:
                if set(system.thresholds) != set(LINES):
                    raise ValueError(f"{system.name}: thresholds for {list(LINES)}, or null")
                if min(system.thresholds.values()) < self.score_floor:
                    raise ValueError(f"{system.name}: a threshold under score_floor")

    def system(self, name: str) -> SystemConfig:
        return next(s for s in self.systems if s.name == name)

    def predictions(self, system: str) -> Path:
        """The boxes of a system on both splits."""
        return self.out_dir / "predictions" / f"{system}.parquet"

    def card(self, system: str) -> Path:
        """What those boxes were made with: dataset, commit, the system's section."""
        return self.out_dir / "predictions" / f"{system}.json"

    @property
    def thresholds_file(self) -> Path:
        """The operating thresholds ``eval`` used, per system and line."""
        return self.out_dir / "thresholds.json"

    def written(self) -> list[Path]:
        """Every path a run or an eval writes to, relative to the repo root."""
        return [self.out_dir, self.results_dir]

    def grid(self) -> list[float]:
        """The thresholds tried on the val split, ascending."""
        lo, hi, step = self.threshold_grid
        n = math.floor((hi - lo) / step + 1e-9) + 1
        return [round(lo + i * step, 6) for i in range(n)]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_dataset(cfg: DetectorRoundConfig, repo_root: Path) -> dict[str, Any]:
    """The manifest of the dataset, if the round may run on it.

    Raises:
        RoundRefused: without a dataset, with a split that is not checked or not frozen,
            with another checksum than the config pins, or with a label file that
            differs from the manifest. A config that pins no checksum is refused with
            the checksum of the dataset found.
    """
    root = repo_root / cfg.dataset
    if not (root / MANIFEST).is_file():
        raise RoundRefused(f"no dataset at {cfg.dataset}: {MANIFEST} is missing")
    manifest = json.loads((root / MANIFEST).read_text())
    found = manifest.get("dataset_sha256")
    if found is None:
        raise RoundRefused(
            f"not every split of {cfg.dataset} has checked labels yet; "
            "run `bfcv eval` on the dataset config once all three are corrected"
        )
    if not manifest.get("split_frozen"):
        raise RoundRefused(f"the split of {cfg.dataset} is not frozen")
    if cfg.dataset_sha256 is None:
        raise RoundRefused(
            f"detector_round.dataset_sha256 is not pinned in the config; the dataset at "
            f"{cfg.dataset} has {found}"
        )
    if found != cfg.dataset_sha256:
        raise RoundRefused(
            f"{cfg.dataset} is another dataset than the config pins: {found} against "
            f"{cfg.dataset_sha256}"
        )
    for split in (cfg.val_split, cfg.test_split):
        files = {root / split / ANNOTATIONS_FILE: manifest["labels_sha256"].get(split)}
        regions = manifest.get("ignore_sha256", {}).get(split)
        if regions is not None:
            files[root / "ignore" / f"{split}.json"] = regions
        for path, sha in files.items():
            if sha is None or not path.is_file() or _sha256(path) != sha:
                raise RoundRefused(f"{path} is missing or differs from the manifest")
    return manifest


@dataclass(frozen=True)
class Truth:
    """The labelled frames of the two splits of a round.

    Attributes:
        frames: the frame list rows of both splits (``bfcv.dataset.FRAME_COLUMNS``).
        labels: the corrected boxes (``bfcv.dataset.BOX_COLUMNS``).
        regions: the ignore regions, same columns; empty for a dataset without them.
    """

    frames: pd.DataFrame
    labels: pd.DataFrame
    regions: pd.DataFrame

    def of(self, images: Sequence[str]) -> Truth:
        """The same for a subset of the images."""
        keep = set(images)
        return Truth(
            frames=self.frames[self.frames["image"].isin(keep)],
            labels=self.labels[self.labels["image"].isin(keep)],
            regions=self.regions[self.regions["image"].isin(keep)],
        )


def load_truth(cfg: DetectorRoundConfig, repo_root: Path, manifest: Mapping[str, Any]) -> Truth:
    """Frames, labels and ignore regions of the val and the test split, as checked."""
    root = repo_root / cfg.dataset
    splits = (cfg.val_split, cfg.test_split)
    frames = pd.read_parquet(root / "frames.parquet")
    labels, regions = [], []
    for split in splits:
        labels.append(read_boxes(json.loads((root / split / ANNOTATIONS_FILE).read_text()), split))
        if split in manifest.get("ignore_sha256", {}):
            path = root / "ignore" / f"{split}.json"
            regions.append(read_boxes(json.loads(path.read_text()), split))
    return Truth(
        frames=frames[frames["split"].isin(splits)].reset_index(drop=True),
        labels=pd.concat(labels, ignore_index=True),
        regions=pd.concat(regions, ignore_index=True) if regions else labels[0].iloc[:0],
    )


def predict_frames(
    frames: pd.DataFrame,
    root: Path,
    detectors: Mapping[str, Detector],
    class_names: Mapping[int, str],
    on_frame: Callable[[int], None] | None = None,
) -> pd.DataFrame:
    """The boxes of one system on every frame, one detector per line.

    Args:
        frames: frame list rows; the image of a row lies at ``root/<split>/<image>``.
        root: the dataset directory.
        detectors: line name to its detector.
        class_names: detector class id to class name; other ids are dropped.
        on_frame: called with the count of frames done, for progress.

    Returns:
        ``PRED_COLUMNS``, in frame and line order.

    Raises:
        RoundRefused: if an image is missing, unreadable, or not the one of the frame
            list.
    """
    rows: list[list[Any]] = []
    for n, f in enumerate(frames.itertuples(index=False), start=1):
        path = root / f.split / f.image
        data = path.read_bytes() if path.is_file() else b""
        if hashlib.sha256(data).hexdigest() != f.sha256:
            raise RoundRefused(f"{path} is missing or differs from the frame list")
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise RoundRefused(f"cannot read {path}")
        for line, detector in detectors.items():
            found = detector.detect(image, 0)
            for box, score, class_id in zip(
                found.bbox_xyxy_px, found.score, found.class_id, strict=True
            ):
                name = class_names.get(int(class_id))
                if name is not None:
                    rows.append([f.split, f.image, line, name, float(score), *map(float, box)])
        if on_frame is not None:
            on_frame(n)
    return pd.DataFrame(rows, columns=PRED_COLUMNS)


def f1(counts: Counts) -> float:
    """F1 of the counts; 0 without a true box."""
    total = 2 * counts.tp + counts.fp + counts.fn
    return 2 * counts.tp / total if total else 0.0


def line_counts(
    cfg: DetectorRoundConfig, line: str, truth: Truth, pred: pd.DataFrame, threshold: float
) -> Counts:
    """True, false and missed boxes of one line at a threshold: every person class as one
    at ``match_iou``, the ball by the centre rule. Unmatched boxes in an ignore region
    are left out."""
    ignore = Ignore(truth.regions, cfg.ignore_min_share)
    mine = pred[pred["line"] == line]
    if line == PERSON:
        gt = truth.labels[truth.labels["class"].isin(cfg.person_classes)]
        return count_matches(gt, mine, cfg.match_iou, threshold, ignore)
    gt = truth.labels[truth.labels["class"] == cfg.ball_class]
    return ball_counts(gt, mine, threshold, cfg.ball_radius_diameters, ignore)


def choose_thresholds(
    cfg: DetectorRoundConfig, system: SystemConfig, val: Truth, pred: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """The operating threshold of every line of a system, and its F1 on the val split.

    A system with thresholds in the config keeps them. For the others each line takes
    the threshold of the grid with the best F1 on the val split, the lowest one of a tie.

    Returns:
        Line name to ``{"threshold": ..., "f1_val": ..., "fixed": 0.0 or 1.0}``.
    """
    val_pred = pred[pred["image"].isin(set(val.frames["image"]))]
    chosen: dict[str, dict[str, float]] = {}
    for line in LINES:
        if system.thresholds is not None:
            threshold = system.thresholds[line]
            score = f1(line_counts(cfg, line, val, val_pred, threshold))
            chosen[line] = {"threshold": threshold, "f1_val": score, "fixed": 1.0}
            continue
        best, best_score = math.nan, -1.0
        for threshold in cfg.grid():
            score = f1(line_counts(cfg, line, val, val_pred, threshold))
            if score > best_score:
                best, best_score = threshold, score
        chosen[line] = {"threshold": best, "f1_val": best_score, "fixed": 0.0}
    return chosen


def set1_metrics(
    cfg: DetectorRoundConfig,
    system: SystemConfig,
    truth: Truth,
    pred: pd.DataFrame,
    thresholds: Mapping[str, float],
) -> dict[str, float]:
    """The numbers of set 1 for one system on a set of frames.

    Args:
        truth: the frames scored, their labels and regions.
        pred: the system's boxes on those frames (``PRED_COLUMNS``).
        thresholds: operating threshold per line.

    Returns:
        Metric name to value. ``player_recall``, ``ap50_person`` and ``ball_recall`` are
        the judged ones. A system gets an AP per person class only for the classes it
        has; one without a goalkeeper class has its player boxes scored against players
        and goalkeepers together (``ap50_player_goalkeeper``).
    """
    labels = truth.labels
    ignore = Ignore(truth.regions, cfg.ignore_min_share)
    iou = cfg.match_iou
    people_gt = labels[labels["class"].isin(cfg.person_classes)]
    players_gt = labels[labels["class"].isin(cfg.player_classes)]
    ball_gt = labels[labels["class"] == cfg.ball_class]
    people = pred[pred["line"] == PERSON]
    out: dict[str, float] = {
        "n_frames": float(len(truth.frames)),
        "n_person": float(len(people_gt)),
        "n_players": float(len(players_gt)),
        "n_ball": float(len(ball_gt)),
    }

    out["ap50_person"] = average_precision(people_gt, people, iou, ignore)
    levels = [average_precision(people_gt, people, level, ignore) for level in COCO_IOUS]
    out["ap5095_person"] = float(np.mean(levels))
    has = system.person_classes(cfg.ball_class)
    splits_players = set(cfg.player_classes) <= has
    for name in cfg.person_classes:
        if name in has and (name not in cfg.player_classes or splits_players):
            mine = people[people["class"] == name]
            out[f"ap50_{name}"] = average_precision(
                labels[labels["class"] == name], mine, iou, ignore
            )
    if has & set(cfg.player_classes):
        mine = people[people["class"].isin(cfg.player_classes)]
        merged = "_".join(cfg.player_classes)
        out[f"ap50_{merged}"] = average_precision(players_gt, mine, iou, ignore)

    at = thresholds[PERSON]
    out["player_recall"] = count_matches(players_gt, people, iou, at, ignore).recall
    counts = count_matches(people_gt, people, iou, at, ignore)
    out["person_recall"], out["person_precision"] = counts.recall, counts.precision

    for line in (BALL, BALL_TILES):
        mine = pred[pred["line"] == line]
        at = thresholds[line]
        counts = ball_counts(ball_gt, mine, at, cfg.ball_radius_diameters, ignore)
        out[f"{line}_recall"], out[f"{line}_precision"] = counts.recall, counts.precision
        by_size = ball_recall_by_size(
            ball_gt, mine, at, cfg.ball_radius_diameters, cfg.ball_size_bins_px
        )
        for row in by_size.itertuples(index=False):
            out[f"{line}_recall_{row.size_px}px"] = float(row.recall)
            if line == BALL:
                out[f"n_ball_{row.size_px}px"] = float(row.n_gt)
        out[f"{line}_recall_iou"] = count_matches(ball_gt, mine, iou, at, ignore).recall
        out[f"ap50_{line}"] = average_precision(ball_gt, mine, iou, ignore)
    return out


def set1_rows(
    cfg: DetectorRoundConfig,
    truth: Truth,
    predictions: Mapping[str, pd.DataFrame],
    thresholds: Mapping[str, Mapping[str, float]],
) -> list[dict[str, Any]]:
    """Result rows of set 1: every system on the test split, pooled and per match.

    Args:
        truth: both splits.
        predictions: system name to its boxes.
        thresholds: system name to the threshold per line.

    Returns:
        Rows with check ``set1`` and variant ``<system>/pooled`` or ``<system>/<match>``.
    """
    test = truth.frames[truth.frames["split"] == cfg.test_split]
    scopes = {POOLED: list(test["image"])}
    scopes |= {str(m): list(rows["image"]) for m, rows in test.groupby("match", sort=True)}
    rows: list[dict[str, Any]] = []
    for system in cfg.systems:
        pred = predictions[system.name]
        for scope, images in scopes.items():
            part = pred[pred["image"].isin(set(images))]
            numbers = set1_metrics(cfg, system, truth.of(images), part, thresholds[system.name])
            rows += [
                {"check": "set1", "variant": f"{system.name}/{scope}", "metric": m, "value": v}
                for m, v in numbers.items()
            ]
    return rows


def _judge(name: str, worse_by: float, bound: float) -> list[dict[str, Any]]:
    """Two rows of a pass rule line: how much worse the judged system is, and 1 if that
    is within the bound. A number that is missing is not met."""
    met = float(not math.isnan(worse_by) and worse_by <= bound + 1e-9)
    return [
        {"metric": f"{name}_worse_by", "value": worse_by},
        {"metric": f"{name}_bound", "value": bound},
        {"metric": f"{name}_met", "value": met},
    ]


def pass_rows_set1(cfg: DetectorRoundConfig, rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """The pass rule of set 1 from its result rows: the judged system against the
    baseline, pooled, in points. Rows with check ``pass_rule`` and variant ``set1``; the
    last one, ``met``, is 1 only if every line is met."""
    pooled = {
        (r["variant"].split("/")[0], r["metric"]): float(r["value"])
        for r in rows
        if r["variant"].endswith(f"/{POOLED}")
    }
    rule = cfg.pass_rule
    lines = [
        ("player_recall", rule.player_recall_max_drop),
        ("ap50_person", rule.person_ap50_max_drop),
        ("ball_recall", rule.ball_recall_max_drop),
    ]
    out: list[dict[str, Any]] = []
    for metric, bound in lines:
        drop = 100 * (pooled[(cfg.baseline, metric)] - pooled[(cfg.judged, metric)])
        out += _judge(metric, drop, bound)
    out.append({"metric": "met", "value": float(all(r["value"] for r in out[2::3]))})
    return [{"check": "pass_rule", "variant": "set1", **r} for r in out]


def pass_rows_set2(
    cfg: DetectorRoundConfig, repo_root: Path, made: Mapping[str, Any] | None = None
) -> list[dict] | None:
    """The pass rule of set 2 from the results tables of the pipeline runs.

    Args:
        cfg: the round.
        repo_root: repository root the table paths are relative to.
        made: ``commit``, ``machine`` and ``num_threads`` of the set-1 boxes. When
            given, every set-2 table must carry the same three, so the whole round runs
            on one machine, at one thread count, from one commit.

    Returns:
        Rows with check ``pass_rule`` and variant ``set2``, ``met`` last; None while the
        table of the baseline or of the judged system is not named in the config.

    Raises:
        RoundRefused: if a named table does not exist, lacks a number, or was made
            elsewhere than ``made`` says.
    """
    paths = [cfg.set2.results.get(name) for name in (cfg.baseline, cfg.judged)]
    if any(p is None for p in paths):
        return None
    tables = []
    for path in paths:
        if not (repo_root / path).is_file():
            raise RoundRefused(f"set2.results: {path} does not exist")
        table = pd.read_parquet(repo_root / path)
        if made is not None:
            for key in ("commit", "machine", "num_threads"):
                # A table from before 2026-11-21 has no such column and is refused; a
                # null thread count means the library default and matches None.
                found = (
                    {None if pd.isna(v) else v for v in table[key].unique()}
                    if key in table
                    else {"not recorded"}
                )
                if found != {made[key]}:
                    raise RoundRefused(
                        f"set2.results: {path} has {key} {sorted(map(str, found))}, "
                        f"the boxes of set 1 {made[key]!r}: one machine, one thread count "
                        "and one commit for the whole round"
                    )
        tables.append(table[table["variant"] == "pipeline"].set_index(["check", "metric"])["value"])
    base, judged = tables
    out: list[dict[str, Any]] = []
    try:
        for metric in base.loc["clip_mae"].index:
            rise = float(judged.loc[("clip_mae", metric)] - base.loc[("clip_mae", metric)])
            out += _judge(f"clip_mae_{metric}", rise, cfg.set2.clip_mae_max_rise)
        key = ("pc_in_box_bias", "pc_in_box")
        out += _judge(
            "pc_in_box_bias_abs",
            float(abs(judged.loc[key]) - abs(base.loc[key])),
            cfg.set2.pc_in_box_bias_max_rise,
        )
        key = ("ball_coverage", "n_autonomous")
        fewer = float(base.loc[key] - judged.loc[key])
        out += _judge("n_autonomous", fewer, float(cfg.set2.autonomous_max_drop))
    except KeyError as e:
        raise RoundRefused(f"set2.results: a table lacks {e}") from e
    out.append({"metric": "met", "value": float(all(r["value"] for r in out[2::3]))})
    return [{"check": "pass_rule", "variant": "set2", **r} for r in out]
