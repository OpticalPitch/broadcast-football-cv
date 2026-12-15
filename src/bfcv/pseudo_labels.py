"""Pseudo-labels for the train split of a detector dataset (A6, PR 8).

The train split is not corrected by hand (owner decision of 2026-11-20). Teachers label
its frames instead: the current detector (Soccana) for players and referees at the
pipeline's predict settings and for the ball as the pre-labels run it (on tiles in
``detector_dataset_s2``), and a second detector (RF-DETR with COCO weights) as a second opinion on
people. Every box from a score floor up is cached per teacher; the rule below then labels
each frame or drops it.

The rule, per frame (values in ``dataset.pseudo_labels``; box rule decided by the owner on
2026-11-21 after the first teacher run, which replaced the frame rule of 2026-11-20):

- Soccana person boxes from ``person.keep_from`` up are labels. The second opinion is not
  asked about them.
- A Soccana person box from ``person.uncertain_from`` up but under ``keep_from`` is settled
  by its second-opinion score (``second_scores``): from ``person.promote_from`` up it is a
  label, under ``person.background_under`` it is no person and gets no box, in between
  the frame is dropped (``person_ambiguous``).
- People only the second opinion sees are not asked about: they are mostly coaches,
  stewards and spectators, whom the label rules leave out.
- The ball: the best Soccana ball box. From ``ball.keep_from`` up it is the one ball label;
  ``ball_uncertain`` drops the frame when it lies from ``ball.uncertain_from`` up but
  under ``keep_from``.

A dropped frame leaves the train layout; the frame list itself is not resampled. Classes
named in ``merge`` become another class (goalkeepers become players: Soccana has no
goalkeeper class).

The audit (``audit``): a fixed sample of train frames, a few per match, corrected by hand
under the label rules of the evaluation splits and without ignore regions; the rule's
labels are scored against it (``audit_scores``).

Boxes are ``(x1, y1, x2, y2)`` in pixels. Scores are fractions in [0, 1].
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from bfcv.dataset import BOX_COLUMNS, SPLITS, even_cut
from bfcv.eval.detection import COORDS, ball_counts, box_iou, count_matches

SOCCANA, SECOND = "soccana", "second_opinion"
TEACHERS = (SOCCANA, SECOND)
PERSON, BALL = "person", "ball"
REASONS = ("person_ambiguous", "ball_uncertain")
# One row per frame of the split: what the rule did with it. ``n_promoted``: uncertain
# Soccana boxes the second opinion made labels; ``n_background``: those it left boxless.
DECISION_COLUMNS = [
    "split",
    "match",
    "image",
    "kept",
    *REASONS,
    "n_person",
    "n_ball",
    "n_promoted",
    "n_background",
]
# One row per score bin of a teacher's line: the score distribution.
SCORE_COLUMNS = ["teacher", "line", "class", "source", "bin_lo", "bin_hi", "n_boxes"]
# One row per group of audit frames and line: the rule's labels against the hand labels.
AUDIT_COLUMNS = ["frames", "source", "line", "n_frames", "tp", "fp", "fn", "precision", "recall"]
# The lines of the audit: people of any class, then each label class, then the ball.
AUDIT_LINES = ("person", "player", "referee", "ball")


@dataclass(frozen=True)
class Band:
    """Score band of one kind of Soccana box.

    Attributes:
        keep_from: a box from this score up is a label.
        uncertain_from: a box from this score up but under ``keep_from`` is uncertain.
    """

    keep_from: float
    uncertain_from: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Band:
        if d.get("uncertain_from") is None:
            raise ValueError("pseudo_labels: person and ball name uncertain_from")
        band = cls(keep_from=float(d["keep_from"]), uncertain_from=float(d["uncertain_from"]))
        if not 0 < band.keep_from < 1:
            raise ValueError("pseudo_labels: keep_from in (0, 1)")
        if not 0 < band.uncertain_from < band.keep_from:
            raise ValueError("pseudo_labels: uncertain_from in (0, keep_from)")
        return band


@dataclass(frozen=True)
class AuditConfig:
    """The hand-corrected sample of the pseudo-labelled split.

    Attributes:
        per_match: frames drawn from each match of the split.
        seed: seed of the draw.
        iou: least IoU at which a label of the rule finds a hand-labelled person.
        ball_radius_diameters: a ball label finds a hand-labelled ball when its centre lies
            within this many ball diameters (the centre rule of R2).
        pass_rule: least value per audit metric (``person_precision``, ...) on the kept
            audit frames; None while the owner has not set it.
    """

    per_match: int
    seed: int
    iou: float
    ball_radius_diameters: float
    pass_rule: Mapping[str, float | None]

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AuditConfig:
        audit = cls(
            per_match=int(d["per_match"]),
            seed=int(d["seed"]),
            iou=float(d["iou"]),
            ball_radius_diameters=float(d["ball_radius_diameters"]),
            pass_rule={str(k): None if v is None else float(v) for k, v in d["pass_rule"].items()},
        )
        if audit.per_match < 1:
            raise ValueError("pseudo_labels.audit.per_match is at least 1")
        if not 0 < audit.iou <= 1:
            raise ValueError("pseudo_labels.audit.iou in (0, 1]")
        known = {f"{line}_{m}" for line in AUDIT_LINES for m in ("precision", "recall")}
        unknown = sorted(set(audit.pass_rule) - known)
        if unknown:
            raise ValueError(f"pseudo_labels.audit.pass_rule: unknown metric {unknown}")
        return audit


@dataclass(frozen=True)
class PseudoLabelConfig:
    """The ``pseudo_labels`` section of a ``dataset:`` config.

    Attributes:
        split: the split the teachers label (``train``).
        frozen: True once the owner has confirmed the values; only then is the label file
            of the split written.
        score_floor: boxes under this score are not cached.
        person: band of the Soccana person boxes.
        agree_iou: least IoU at which a second-opinion box speaks for a Soccana box.
        promote_from: an uncertain Soccana person box whose second-opinion score is from
            here up is a label.
        background_under: one whose second-opinion score is under this gets no box.
        ball: band of the best Soccana ball box.
        merge: class name to the class it is labelled as.
        second_opinion: the second teacher's section as read (backend, weights,
            resolution, class names), for the adapter that loads it.
        second_class_names: the second teacher's class id to name; every name is a
            person.
        audit: the hand-corrected sample, None without one.
    """

    split: str
    frozen: bool
    score_floor: float
    person: Band
    agree_iou: float
    promote_from: float
    background_under: float
    ball: Band
    merge: Mapping[str, str]
    second_opinion: Mapping[str, Any]
    second_class_names: Mapping[int, str]
    audit: AuditConfig | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], classes: Sequence[str]) -> PseudoLabelConfig:
        second = d["teachers"][SECOND]
        if "keep_from" in second:
            raise ValueError(
                "pseudo_labels.teachers.second_opinion.keep_from belongs to the frame rule of "
                "2026-11-20; the box rule reads person.promote_from and person.background_under"
            )
        person = d["person"]
        cfg = cls(
            split=str(d["split"]),
            frozen=bool(d["frozen"]),
            score_floor=float(d["score_floor"]),
            person=Band.from_dict(person),
            agree_iou=float(person["agree_iou"]),
            promote_from=float(person["promote_from"]),
            background_under=float(person["background_under"]),
            ball=Band.from_dict(d["ball"]),
            merge={str(k): str(v) for k, v in (d.get("merge") or {}).items()},
            second_opinion=second,
            second_class_names={int(k): str(v) for k, v in second["class_names"].items()},
            audit=None if d.get("audit") is None else AuditConfig.from_dict(d["audit"]),
        )
        if cfg.split not in SPLITS:
            raise ValueError(f"pseudo_labels.split is one of {SPLITS}")
        if not 0 < cfg.background_under < cfg.promote_from <= 1:
            raise ValueError("pseudo_labels.person: 0 < background_under < promote_from <= 1")
        lowest = min(cfg.person.uncertain_from, cfg.ball.uncertain_from, cfg.background_under)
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
        """What fixes the label file: the values of the rule. The audit is not part of
        it: it scores the labels and changes none."""
        return {
            "split": self.split,
            "score_floor": self.score_floor,
            "person": {
                "keep_from": self.person.keep_from,
                "uncertain_from": self.person.uncertain_from,
                "agree_iou": self.agree_iou,
                "promote_from": self.promote_from,
                "background_under": self.background_under,
            },
            "ball": {"keep_from": self.ball.keep_from, "uncertain_from": self.ball.uncertain_from},
            "merge": dict(self.merge),
        }


def second_scores(people: pd.DataFrame, second: pd.DataFrame, iou: float) -> np.ndarray:
    """The second opinion on each Soccana person box.

    Each box of the second opinion speaks for the one Soccana box it overlaps most (the
    first in the given order on a tie), and only if that IoU reaches ``iou``. A Soccana
    box's score is the best score among the boxes that speak for it, 0 without one. So a
    weak Soccana box doubling a kept one does not borrow that player's second-opinion box,
    and in a duel each player's box goes to its own Soccana box.

    Args:
        people: Soccana person boxes (``COORDS``), in falling score order.
        second: second-opinion boxes (``COORDS`` and ``score``).
        iou: least IoU.

    Returns:
        ``(len(people),)`` scores in [0, 1].
    """
    scores = np.zeros(len(people))
    if len(people) == 0 or len(second) == 0:
        return scores
    overlap = box_iou(people[COORDS].to_numpy(float), second[COORDS].to_numpy(float))
    owner = overlap.argmax(axis=0)
    speaks = overlap[owner, np.arange(len(second))] >= iou
    np.maximum.at(scores, owner[speaks], second["score"].to_numpy(float)[speaks])
    return scores


def decide_frame(
    soccana: pd.DataFrame, second: pd.DataFrame, cfg: PseudoLabelConfig
) -> tuple[dict[str, bool], pd.DataFrame, dict[str, int]]:
    """The rule on one frame.

    Args:
        soccana: Soccana's boxes of the frame, lines ``person`` and ``ball``, with
            ``class``, ``score`` and ``COORDS``.
        second: the second opinion's boxes of the frame, line ``person``.
        cfg: the rule.

    Returns:
        The reasons, each True if it holds; the labels of the frame (``class`` and
        ``COORDS``): the person labels in falling Soccana score, then at most one ball;
        and the uncertain boxes promoted and left boxless (``n_promoted``,
        ``n_background``). The labels are returned for a dropped frame too.
    """
    people = soccana[soccana["line"] == PERSON].sort_values("score", ascending=False, kind="stable")
    people = people[people["score"] >= cfg.person.uncertain_from]
    others = second[second["line"] == PERSON]
    opinion = second_scores(people, others, cfg.agree_iou)
    score = people["score"].to_numpy(float)
    uncertain = score < cfg.person.keep_from
    promoted = uncertain & (opinion >= cfg.promote_from)
    background = uncertain & (opinion < cfg.background_under)
    ambiguous = uncertain & ~promoted & ~background

    balls = soccana[soccana["line"] == BALL].sort_values("score", ascending=False, kind="stable")
    best = balls.iloc[:1]
    best_score = float(best["score"].iloc[0]) if len(best) else -1.0
    reasons = {
        "person_ambiguous": bool(ambiguous.any()),
        "ball_uncertain": cfg.ball.uncertain_from <= best_score < cfg.ball.keep_from,
    }
    ball = best if best_score >= cfg.ball.keep_from else best.iloc[:0]
    labels = pd.concat([people[~uncertain | promoted], ball], ignore_index=True)
    labels = labels[["class", *COORDS]]
    labels["class"] = labels["class"].map(lambda c: cfg.merge.get(c, c))
    counts = {"n_promoted": int(promoted.sum()), "n_background": int(background.sum())}
    return reasons, labels, counts


def rule_labels(
    frames: pd.DataFrame,
    soccana: pd.DataFrame,
    second: pd.DataFrame,
    cfg: PseudoLabelConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rule on every frame given, dropped frames included.

    Args:
        frames: rows of the frame list (``bfcv.dataset.FRAME_COLUMNS``).
        soccana, second: the cached boxes of the two teachers on those frames
            (``bfcv.eval.detector_round.PRED_COLUMNS``).
        cfg: the rule.

    Returns:
        The labels the rule gives every frame (``BOX_COLUMNS``), in frame list order, and
        one decision row per frame (``DECISION_COLUMNS``).
    """
    by_soccana = dict(tuple(soccana.groupby("image", sort=False)))
    by_second = dict(tuple(second.groupby("image", sort=False)))
    labels: list[pd.DataFrame] = []
    rows: list[dict[str, Any]] = []
    for f in frames.itertuples(index=False):
        reasons, boxes, counts = decide_frame(
            by_soccana.get(f.image, soccana.iloc[:0]), by_second.get(f.image, second.iloc[:0]), cfg
        )
        n_ball = int((boxes["class"] == "ball").sum())
        rows.append(
            {
                "split": f.split,
                "match": f.match,
                "image": f.image,
                "kept": not any(reasons.values()),
                **reasons,
                "n_person": len(boxes) - n_ball,
                "n_ball": n_ball,
                **counts,
            }
        )
        if len(boxes):
            labels.append(boxes.assign(split=f.split, image=f.image)[BOX_COLUMNS])
    table = pd.concat(labels, ignore_index=True) if labels else pd.DataFrame(columns=BOX_COLUMNS)
    return table, pd.DataFrame(rows, columns=DECISION_COLUMNS)


def pseudo_label(
    frames: pd.DataFrame,
    soccana: pd.DataFrame,
    second: pd.DataFrame,
    cfg: PseudoLabelConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rule on every frame of the split: the labels of the kept frames
    (``BOX_COLUMNS``), in frame list order, and one decision row per frame."""
    labels, decisions = rule_labels(frames, soccana, second, cfg)
    kept = set(decisions.loc[decisions["kept"], "image"])
    return labels[labels["image"].isin(kept)].reset_index(drop=True), decisions


def kept_per_match(decisions: pd.DataFrame) -> pd.DataFrame:
    """Per match: frames, kept frames, the share kept, the frames each reason holds for
    (a frame can have several) and the uncertain boxes promoted and left boxless, then a
    ``total`` row."""
    counted = [*REASONS, "n_promoted", "n_background"]
    columns = ["frames", "kept", *counted]

    def count(rows: pd.DataFrame) -> dict[str, float]:
        return {"frames": len(rows), "kept": int(rows["kept"].sum())} | {
            c: int(rows[c].sum()) for c in counted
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


def audit_frames(frames: pd.DataFrame, audit: AuditConfig) -> pd.DataFrame:
    """The audit sample: ``per_match`` frames of every match, evenly spaced in frame list
    order with a seeded offset (``even_cut``), kept and dropped frames alike, so the
    sample does not depend on the values of the rule.

    Args:
        frames: the frame list rows of the pseudo-labelled split.
        audit: the audit section.

    Returns:
        The drawn rows, in frame list order.
    """
    drawn: list[str] = []
    for _, rows in frames.groupby("match", sort=True):
        names = rows["image"].tolist()
        drawn += [names[i] for i in even_cut(len(names), audit.per_match, audit.seed)]
    return frames[frames["image"].isin(set(drawn))].reset_index(drop=True)


def _audit_line(boxes: pd.DataFrame, line: str) -> pd.DataFrame:
    if line == PERSON:
        return boxes[boxes["class"] != BALL]
    return boxes[boxes["class"] == line]


def audit_scores(
    truth: pd.DataFrame,
    labels: pd.DataFrame,
    decisions: pd.DataFrame,
    cfg: PseudoLabelConfig,
) -> pd.DataFrame:
    """The rule's labels against the hand-corrected audit frames.

    People are matched one to one at ``audit.iou`` as in R2 (``count_matches``), the ball
    by the centre rule (``ball_counts``). ``merge`` is applied to the hand labels too, so
    a hand-labelled goalkeeper is a player. Lines: ``person`` (every class but the ball,
    class not judged), ``player``, ``referee``, ``ball``.

    Args:
        truth: the hand labels of the audit frames (``BOX_COLUMNS``).
        labels: the rule's labels of the audit frames, dropped frames included
            (``rule_labels``).
        decisions: the rule's decision rows of the audit frames.
        cfg: the rule, with its audit section.

    Returns:
        ``AUDIT_COLUMNS``: for the kept frames and for all audit frames, per source
        (``all``, ``wyscout``, ``streams``) and line.
    """
    assert cfg.audit is not None
    truth = truth.assign(**{"class": truth["class"].map(lambda c: cfg.merge.get(c, c))})
    source = {str(r["image"]): str(r["match"]).split("/")[0] for r in decisions.to_dict("records")}
    groups = {
        "kept": set(decisions.loc[decisions["kept"], "image"]),
        "all": set(decisions["image"]),
    }
    rows: list[dict[str, Any]] = []
    for frames, images in groups.items():
        for src in ("all", *sorted(set(source.values()))):
            chosen = {i for i in images if src == "all" or source[i] == src}
            gt = truth[truth["image"].isin(chosen)]
            pred = labels[labels["image"].isin(chosen)].assign(score=1.0)
            for line in AUDIT_LINES:
                g, p = _audit_line(gt, line), _audit_line(pred, line)
                if line == BALL:
                    c = ball_counts(g, p, 0.0, cfg.audit.ball_radius_diameters)
                else:
                    c = count_matches(g, p, cfg.audit.iou, 0.0)
                rows.append(
                    {
                        "frames": frames,
                        "source": src,
                        "line": line,
                        "n_frames": len(chosen),
                        "tp": c.tp,
                        "fp": c.fp,
                        "fn": c.fn,
                        "precision": c.precision,
                        "recall": c.recall,
                    }
                )
    return pd.DataFrame(rows, columns=AUDIT_COLUMNS)


def audit_verdict(scores: pd.DataFrame, audit: AuditConfig) -> list[tuple[str, float, float, bool]]:
    """The pass rule on the kept audit frames of both sources: ``(metric, value, least,
    met)`` for every metric with a value set."""
    pooled = scores[(scores["frames"] == "kept") & (scores["source"] == "all")]
    pooled = pooled.set_index("line")
    out: list[tuple[str, float, float, bool]] = []
    for metric, least in audit.pass_rule.items():
        if least is None:
            continue
        line, name = metric.rsplit("_", 1)
        value = float(pooled.loc[line, name])
        out.append((metric, value, least, bool(value >= least)))
    return out
