"""Pseudo-labels for the train split of a detector dataset (A6, PR 8).

The train split is not corrected by hand (owner decision of 2026-11-20). Teachers label
its frames instead: the current detector (Soccana) for players and referees at the
pipeline's predict settings and for the ball as the pre-labels run it (on tiles in
``a6_dataset``), and a second detector (RF-DETR with COCO weights) as a second opinion on
people. Every box from a score floor up is cached per teacher; the rule below then keeps
or drops each frame, and a kept frame gets the Soccana boxes as its labels.

The rule, per frame (values in ``dataset.pseudo_labels``):

- Soccana person boxes from ``person.keep_from`` up are the labels.
- ``person_uncertain``: a Soccana person box from ``person.uncertain_from`` up but under
  ``person.keep_from``.
- ``person_unconfirmed``: a kept Soccana person box that no box of the second opinion from
  ``second_opinion.keep_from`` up matches at IoU ``person.agree_iou`` (one to one).
- ``second_unmatched``: a box of the second opinion from its ``keep_from`` up that no kept
  Soccana person box matches.
- The ball: the best Soccana ball box. From ``ball.keep_from`` up it is the one ball label;
  ``ball_uncertain`` when it lies from ``ball.uncertain_from`` up but under ``keep_from``.

A frame with any of the four reasons is dropped from the train layout; the frame list
itself is not resampled. Classes named in ``merge`` become another class (goalkeepers
become players: Soccana has no goalkeeper class).

Boxes are ``(x1, y1, x2, y2)`` in pixels. Scores are fractions in [0, 1].
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from bfcv.dataset import BOX_COLUMNS, SPLITS
from bfcv.eval.detection import COORDS, box_iou

SOCCANA, SECOND = "soccana", "second_opinion"
TEACHERS = (SOCCANA, SECOND)
PERSON, BALL = "person", "ball"
REASONS = ("person_uncertain", "person_unconfirmed", "second_unmatched", "ball_uncertain")
# One row per train frame: what the rule did with it.
DECISION_COLUMNS = ["split", "match", "image", "kept", *REASONS, "n_person", "n_ball"]
# One row per score bin of a teacher's line: the score distribution.
SCORE_COLUMNS = ["teacher", "line", "class", "source", "bin_lo", "bin_hi", "n_boxes"]


@dataclass(frozen=True)
class Band:
    """Score band of one kind of box.

    Attributes:
        keep_from: a box from this score up counts (kept, or checked against the other
            teacher).
        uncertain_from: a box from this score up but under ``keep_from`` drops the frame;
            None for a teacher whose boxes never drop a frame by their score.
    """

    keep_from: float
    uncertain_from: float | None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Band:
        band = cls(
            keep_from=float(d["keep_from"]),
            uncertain_from=None if d.get("uncertain_from") is None else float(d["uncertain_from"]),
        )
        if not 0 < band.keep_from < 1:
            raise ValueError("pseudo_labels: keep_from in (0, 1)")
        if band.uncertain_from is not None and not 0 < band.uncertain_from < band.keep_from:
            raise ValueError("pseudo_labels: uncertain_from in (0, keep_from)")
        return band


@dataclass(frozen=True)
class PseudoLabelConfig:
    """The ``pseudo_labels`` section of a ``dataset:`` config.

    Attributes:
        split: the split the teachers label (``train``).
        frozen: True once the owner has confirmed the values on the score distributions;
            only then is the label file of the split written.
        score_floor: boxes under this score are not cached.
        person: band of the Soccana person boxes.
        agree_iou: least IoU at which a box of one teacher matches one of the other.
        ball: band of the best Soccana ball box.
        merge: class name to the class it is labelled as.
        second_opinion: the second teacher's section as read (backend, weights,
            resolution, class names), for the adapter that loads it.
        second_band: band of the second teacher's boxes; it drops no frame by score.
        second_class_names: the second teacher's class id to name; every name is a
            person.
    """

    split: str
    frozen: bool
    score_floor: float
    person: Band
    agree_iou: float
    ball: Band
    merge: Mapping[str, str]
    second_opinion: Mapping[str, Any]
    second_band: Band
    second_class_names: Mapping[int, str]

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], classes: Sequence[str]) -> PseudoLabelConfig:
        second = d["teachers"][SECOND]
        cfg = cls(
            split=str(d["split"]),
            frozen=bool(d["frozen"]),
            score_floor=float(d["score_floor"]),
            person=Band.from_dict(d["person"]),
            agree_iou=float(d["person"]["agree_iou"]),
            ball=Band.from_dict(d["ball"]),
            merge={str(k): str(v) for k, v in (d.get("merge") or {}).items()},
            second_opinion=second,
            second_band=Band(keep_from=float(second["keep_from"]), uncertain_from=None),
            second_class_names={int(k): str(v) for k, v in second["class_names"].items()},
        )
        if cfg.split not in SPLITS:
            raise ValueError(f"pseudo_labels.split is one of {SPLITS}")
        if cfg.person.uncertain_from is None or cfg.ball.uncertain_from is None:
            raise ValueError("pseudo_labels: person and ball name uncertain_from")
        lowest = min(cfg.person.uncertain_from, cfg.ball.uncertain_from, cfg.second_band.keep_from)
        if not 0 < cfg.score_floor <= lowest:
            raise ValueError(
                "pseudo_labels.score_floor in (0, the lowest score the rule reads]: the "
                "cache would miss boxes the rule needs"
            )
        if not 0 < cfg.agree_iou <= 1:
            raise ValueError("pseudo_labels.person.agree_iou in (0, 1]")
        unknown = sorted(set(cfg.merge.values()) - set(classes))
        if unknown:
            raise ValueError(f"pseudo_labels.merge: {unknown} is not one of the classes")
        if str(second.get("backend")) != "rfdetr":
            raise ValueError("pseudo_labels.teachers.second_opinion.backend is rfdetr")
        return cfg

    def settings(self) -> dict[str, Any]:
        """What fixes the label file: the values of the rule."""
        return {
            "split": self.split,
            "score_floor": self.score_floor,
            "person": {
                "keep_from": self.person.keep_from,
                "uncertain_from": self.person.uncertain_from,
                "agree_iou": self.agree_iou,
            },
            "ball": {"keep_from": self.ball.keep_from, "uncertain_from": self.ball.uncertain_from},
            "second_opinion_keep_from": self.second_band.keep_from,
            "merge": dict(self.merge),
        }


def _unmatched(a: np.ndarray, b: np.ndarray, iou: float) -> tuple[int, int]:
    """Boxes of ``a`` and of ``b`` left without a partner after a one-to-one pairing on
    IoU (Hungarian); pairs under ``iou`` do not count. Boxes ``(n, 4)`` in pixels."""
    if len(a) == 0 or len(b) == 0:
        return len(a), len(b)
    overlap = box_iou(a, b)
    rows, cols = linear_sum_assignment(-overlap)
    paired = int(np.sum(overlap[rows, cols] >= iou))
    return len(a) - paired, len(b) - paired


def decide_frame(
    soccana: pd.DataFrame, second: pd.DataFrame, cfg: PseudoLabelConfig
) -> tuple[dict[str, bool], pd.DataFrame]:
    """The rule on one frame.

    Args:
        soccana: Soccana's boxes of the frame, lines ``person`` and ``ball``, with
            ``class``, ``score`` and ``COORDS``.
        second: the second opinion's boxes of the frame, line ``person``.
        cfg: the rule.

    Returns:
        The four reasons, each True if it holds, and the labels of the frame (``class``
        and ``COORDS``): the kept person boxes, in score order, then at most one ball.
    """
    people = soccana[soccana["line"] == PERSON].sort_values("score", ascending=False, kind="stable")
    kept = people[people["score"] >= cfg.person.keep_from]
    others = second[(second["line"] == PERSON) & (second["score"] >= cfg.second_band.keep_from)]
    lonely_kept, lonely_other = _unmatched(
        kept[COORDS].to_numpy(float), others[COORDS].to_numpy(float), cfg.agree_iou
    )
    balls = soccana[soccana["line"] == BALL].sort_values("score", ascending=False, kind="stable")
    best = balls.iloc[:1]
    best_score = float(best["score"].iloc[0]) if len(best) else -1.0
    assert cfg.person.uncertain_from is not None and cfg.ball.uncertain_from is not None
    reasons = {
        "person_uncertain": bool(
            people["score"].between(cfg.person.uncertain_from, cfg.person.keep_from, "left").any()
        ),
        "person_unconfirmed": lonely_kept > 0,
        "second_unmatched": lonely_other > 0,
        "ball_uncertain": cfg.ball.uncertain_from <= best_score < cfg.ball.keep_from,
    }
    ball = best if best_score >= cfg.ball.keep_from else best.iloc[:0]
    labels = pd.concat([kept, ball], ignore_index=True)[["class", *COORDS]]
    labels["class"] = labels["class"].map(lambda c: cfg.merge.get(c, c))
    return reasons, labels


def pseudo_label(
    frames: pd.DataFrame,
    soccana: pd.DataFrame,
    second: pd.DataFrame,
    cfg: PseudoLabelConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rule on every frame of the split.

    Args:
        frames: the frame list rows of the split (``bfcv.dataset.FRAME_COLUMNS``).
        soccana, second: the cached boxes of the two teachers on those frames
            (``bfcv.eval.detector_round.PRED_COLUMNS``).
        cfg: the rule.

    Returns:
        The labels of the kept frames (``BOX_COLUMNS``), in frame list order, and one
        decision row per frame (``DECISION_COLUMNS``).
    """
    by_soccana = dict(tuple(soccana.groupby("image", sort=False)))
    by_second = dict(tuple(second.groupby("image", sort=False)))
    empty = soccana.iloc[:0]
    labels: list[pd.DataFrame] = []
    rows: list[dict[str, Any]] = []
    for f in frames.itertuples(index=False):
        reasons, boxes = decide_frame(
            by_soccana.get(f.image, empty), by_second.get(f.image, second.iloc[:0]), cfg
        )
        kept = not any(reasons.values())
        n_ball = int((boxes["class"] == "ball").sum())
        rows.append(
            {
                "split": f.split,
                "match": f.match,
                "image": f.image,
                "kept": kept,
                **reasons,
                "n_person": len(boxes) - n_ball,
                "n_ball": n_ball,
            }
        )
        if kept and len(boxes):
            labels.append(boxes.assign(split=f.split, image=f.image)[BOX_COLUMNS])
    table = pd.concat(labels, ignore_index=True) if labels else pd.DataFrame(columns=BOX_COLUMNS)
    return table, pd.DataFrame(rows, columns=DECISION_COLUMNS)


def kept_per_match(decisions: pd.DataFrame) -> pd.DataFrame:
    """Per match: frames, kept frames, the share kept, and the frames each reason
    holds for (a frame can have several), then a ``total`` row."""
    columns = ["frames", "kept", *REASONS]

    def count(rows: pd.DataFrame) -> dict[str, float]:
        return {"frames": len(rows), "kept": int(rows["kept"].sum())} | {
            r: int(rows[r].sum()) for r in REASONS
        }

    table = pd.DataFrame(
        [count(rows) | {"match": m} for m, rows in decisions.groupby("match", sort=True)]
        + [count(decisions) | {"match": "total"}],
        columns=["match", *columns],
    ).set_index("match")
    table["kept_share"] = (table["kept"] / table["frames"]).round(3)
    return table


def score_bins(
    boxes: pd.DataFrame, teacher: str, sources: Mapping[str, str], edges: Sequence[float]
) -> pd.DataFrame:
    """The score distribution of a teacher's boxes, per line, class and source.

    Args:
        boxes: the teacher's cached boxes (``PRED_COLUMNS``).
        teacher: its name.
        sources: image name to its source (``wyscout``, ``streams``).
        edges: ascending bin edges; the last bin is closed.

    Returns:
        ``SCORE_COLUMNS``, one row per bin, empty bins included.
    """
    rows: list[dict[str, Any]] = []
    source = boxes["image"].map(sources)
    for (line, name, src), part in boxes.groupby([boxes["line"], boxes["class"], source]):
        counts, _ = np.histogram(part["score"].to_numpy(float), bins=np.asarray(edges))
        for lo, hi, n in zip(edges[:-1], edges[1:], counts, strict=True):
            rows.append(
                {
                    "teacher": teacher,
                    "line": line,
                    "class": name,
                    "source": src,
                    "bin_lo": float(lo),
                    "bin_hi": float(hi),
                    "n_boxes": int(n),
                }
            )
    return pd.DataFrame(rows, columns=SCORE_COLUMNS)


def band_counts(scores: pd.DataFrame, cuts: Sequence[float]) -> pd.DataFrame:
    """Boxes per teacher, line, class and source between the given score cuts, from the
    bins of ``score_bins`` (the cuts must be bin edges)."""
    edges = [-np.inf, *cuts, np.inf]
    labels = [
        f"<{cuts[0]:g}",
        *(f"{a:g}-{b:g}" for a, b in zip(cuts[:-1], cuts[1:], strict=True)),
        f">={cuts[-1]:g}",
    ]
    band = pd.cut(scores["bin_lo"], edges, right=False, labels=labels)
    return (
        scores.assign(band=band)
        .pivot_table(
            index=["teacher", "line", "class", "source"],
            columns="band",
            values="n_boxes",
            aggfunc="sum",
            observed=False,
        )
        .fillna(0)
        .astype(int)
    )
