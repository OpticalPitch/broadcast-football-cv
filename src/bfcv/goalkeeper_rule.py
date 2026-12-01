"""Step 6b on SoccerTrack v2 (docs/archive/plans/soccertrack-v2-plan.md): the goalkeeper by a rule
on T2's boxes.

T2 tells goalkeepers from referees by kit and calls a goalkeeper in the referee's colour a
referee (step 5b). The rule acts only there: per frame and per half of the pitch, a
``goalkeeper`` box at the score threshold with its foot in that half is that half's
goalkeeper; where there is none, the ``referee`` box at the threshold whose foot lies in
that half's penalty area and nearest the goal line becomes it; otherwise none.

A ``goalkeeper_rule:`` config is scored only: ``bfcv eval`` reads the boxes of a
``soccertrack_seeds`` run on every labelled frame of a ``soccertrack_labels`` config and
scores the goalkeeper boxes, with and without the rule, against the MOT boxes with GSR's
goalkeeper role (``derived.parquet``), per match.

Pixels are video pixels; pitch metres have the origin at a corner, 105 by 68.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.eval.detection import count_matches
from bfcv.soccertrack_positions import PITCH_M

COORDS = ["x1_px", "y1_px", "x2_px", "y2_px"]
ToPitch = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class GoalkeeperRuleConfig:
    """A ``goalkeeper_rule:`` config. Paths are relative to the repo root.

    Attributes:
        name: config name.
        labels_config: the ``soccertrack_labels`` config whose frames and truth are read.
        detections: the table of a ``soccertrack_seeds`` run on all of its frames.
        keypoints: each match's keypoints file, relative to its folder (``{match}``).
        smoothing: smoothing of the ``keypoints`` arm, as steps 2 to 4.
        keeper_class, referee_class: the detector's class names.
        score: boxes from this score count (T2's person threshold of R3).
        area_depth_m, area_width_m: the penalty area, from the goal line and about the
            pitch's middle in y.
        behind_m: a foot may lie this far behind the goal line.
        match_iou: a goalkeeper box is right at this IoU with a true one.
        judged: matches the bound is read on.
        recall_min, precision_min: the bound, on each judged match.
        results_dir: where ``eval`` writes its results table.
    """

    name: str
    labels_config: Path
    detections: Path
    keypoints: str
    smoothing: float
    keeper_class: str
    referee_class: str
    score: float
    area_depth_m: float
    area_width_m: float
    behind_m: float
    match_iou: float
    judged: tuple[str, ...]
    recall_min: float
    precision_min: float
    results_dir: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> GoalkeeperRuleConfig:
        r = d["goalkeeper_rule"]
        area, bound = r["area"], r["bound"]
        cfg = cls(
            name=name,
            labels_config=Path(r["labels_config"]),
            detections=Path(r["detections"]),
            keypoints=str(r["keypoints"]),
            smoothing=float(r["smoothing"]),
            keeper_class=str(r["keeper_class"]),
            referee_class=str(r["referee_class"]),
            score=float(r["score"]),
            area_depth_m=float(area["depth_m"]),
            area_width_m=float(area["width_m"]),
            behind_m=float(area["behind_m"]),
            match_iou=float(r["match_iou"]),
            judged=tuple(str(m) for m in bound["matches"]),
            recall_min=float(bound["recall_min"]),
            precision_min=float(bound["precision_min"]),
            results_dir=Path(r["results_dir"]),
        )
        if not (0 < cfg.score < 1 and 0 < cfg.match_iou <= 1):
            raise ValueError("goalkeeper_rule: score in (0, 1), match_iou in (0, 1]")
        if not (0 < cfg.area_depth_m < PITCH_M[0] / 2 and 0 < cfg.area_width_m <= PITCH_M[1]):
            raise ValueError("goalkeeper_rule.area: depth within a half, width within the pitch")
        if "{match}" not in cfg.keypoints:
            raise ValueError("goalkeeper_rule.keypoints names the match as {match}")
        if not cfg.judged:
            raise ValueError("goalkeeper_rule.bound.matches names at least one match")
        return cfg


def feet(boxes: pd.DataFrame) -> np.ndarray:
    """(n, 2) bottom centres of the boxes, video pixels."""
    return np.c_[(boxes["x1_px"] + boxes["x2_px"]) / 2, boxes["y2_px"]].astype(np.float64)


def in_area(xy_m: np.ndarray, goal: int, cfg: GoalkeeperRuleConfig) -> np.ndarray:
    """(n,) bool: points in the penalty area of goal 0 (x = 0) or goal 1 (x = 105)."""
    x, y = xy_m[:, 0], xy_m[:, 1]
    wide = np.abs(y - PITCH_M[1] / 2) <= cfg.area_width_m / 2
    if goal == 0:
        deep = (x >= -cfg.behind_m) & (x <= cfg.area_depth_m)
    else:
        deep = (x <= PITCH_M[0] + cfg.behind_m) & (x >= PITCH_M[0] - cfg.area_depth_m)
    return np.isfinite(xy_m).all(axis=1) & wide & deep


def keepers(boxes: pd.DataFrame, to_pitch: ToPitch, cfg: GoalkeeperRuleConfig) -> pd.DataFrame:
    """The goalkeeper boxes of one match with the rule: every ``keeper_class`` box at the
    threshold, plus per frame and half without one the ``referee_class`` box in that
    half's penalty area nearest the goal line. Column ``by_rule`` marks the added ones."""
    sure = boxes[boxes["score"] >= cfg.score]
    keep = sure[sure["class"] == cfg.keeper_class].assign(by_rule=False)
    refs = sure[sure["class"] == cfg.referee_class]
    if keep.empty and refs.empty:
        return keep
    keeper_x = {image: to_pitch(feet(g))[:, 0] for image, g in keep.groupby("image", sort=False)}
    added = []
    for image, g in refs.groupby("image", sort=False):
        xy = to_pitch(feet(g))
        have = keeper_x.get(image, np.zeros(0))
        for goal in (0, 1):
            half_has = (have < PITCH_M[0] / 2) if goal == 0 else (have >= PITCH_M[0] / 2)
            if half_has.any():
                continue
            inside = in_area(xy, goal, cfg)
            if not inside.any():
                continue
            to_line = xy[:, 0] if goal == 0 else PITCH_M[0] - xy[:, 0]
            pick = int(np.flatnonzero(inside)[np.argmin(to_line[inside])])
            added.append(g.iloc[[pick]])
    if not added:
        return keep
    picked = pd.concat(added).assign(by_rule=True)
    return pd.concat([keep, picked], ignore_index=True)


def match_rows(
    match: str, truth: pd.DataFrame, found: pd.DataFrame, cfg: GoalkeeperRuleConfig
) -> list[dict[str, Any]]:
    """Goalkeeper recall and precision of one match, class judged at ``match_iou``, with
    and without the rule, and how the rule's picks fall."""
    gt = truth[truth["class"] == cfg.keeper_class]
    rows: list[dict[str, Any]] = [{"metric": "n_goalkeeper", "value": float(len(gt))}]
    for arm, pred in (("without", found[~found["by_rule"]]), ("with", found)):
        c = count_matches(gt, pred, cfg.match_iou, cfg.score)
        rows += [
            {"metric": f"recall_{arm}", "value": c.recall},
            {"metric": f"precision_{arm}", "value": c.precision},
        ]
    picks = found[found["by_rule"]]
    right = count_matches(gt, picks, cfg.match_iou, cfg.score).tp if len(picks) else 0
    rows += [
        {"metric": "rule_picks", "value": float(len(picks))},
        {"metric": "rule_picks_on_a_goalkeeper", "value": float(right)},
        {"metric": "rule_picks_not_a_goalkeeper", "value": float(len(picks) - right)},
    ]
    return [{"check": "goalkeeper", "variant": match, **r} for r in rows]


def bound_rows(rows: list[dict[str, Any]], cfg: GoalkeeperRuleConfig) -> list[dict[str, Any]]:
    """The bound on each judged match, with the rule; ``met`` only if every one holds. A
    missing number is not met."""
    value = {(r["variant"], r["metric"]): r["value"] for r in rows}
    out, met = [], True
    for m in cfg.judged:
        recall = value.get((m, "recall_with"), float("nan"))
        precision = value.get((m, "precision_with"), float("nan"))
        ok = bool(recall >= cfg.recall_min - 1e-9 and precision >= cfg.precision_min - 1e-9)
        met = met and ok
        out.append({"check": "bound", "variant": m, "metric": "met", "value": float(ok)})
    out.append({"check": "bound", "variant": "all", "metric": "met", "value": float(met)})
    return out
