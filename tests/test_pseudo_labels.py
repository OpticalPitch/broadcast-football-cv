"""A6, PR 8: the box rule of the pseudo-labels and its audit, on scripted boxes."""

from typing import Any

import pandas as pd
import pytest
from test_dataset import CLASSES

from bfcv.dataset import BOX_COLUMNS, FRAME_COLUMNS
from bfcv.eval.detector_round import PRED_COLUMNS
from bfcv.pseudo_labels import (
    AUDIT_COLUMNS,
    DECISION_COLUMNS,
    PseudoLabelConfig,
    audit_frames,
    audit_scores,
    audit_verdict,
    band_counts,
    decide_frame,
    kept_per_match,
    pseudo_label,
    rule_labels,
    score_bins,
    second_scores,
)


def pseudo_section(**changes: Any) -> dict[str, Any]:
    """The section as proposed on 2026-11-21 (box rule), with a scripted second opinion
    and no audit."""
    section: dict[str, Any] = {
        "split": "train",
        "frozen": False,
        "score_floor": 0.01,
        "merge": {"goalkeeper": "player"},
        "person": {
            "keep_from": 0.5,
            "uncertain_from": 0.25,
            "agree_iou": 0.5,
            "promote_from": 0.5,
            "background_under": 0.1,
        },
        "ball": {"keep_from": 0.5, "uncertain_from": 0.25},
        "teachers": {
            "second_opinion": {
                "backend": "rfdetr",
                "weights": {"file": "rf-detr-medium.pth", "sha256": None},
                "resolution": None,
                "class_names": {1: "person"},
            }
        },
    }
    for key, value in changes.items():
        section[key] = value
    return section


def audit_section(**pass_rule: float | None) -> dict[str, Any]:
    return {
        "per_match": 2,
        "seed": 7,
        "iou": 0.5,
        "ball_radius_diameters": 1.0,
        "pass_rule": pass_rule or {"person_precision": None},
    }


def _person(**changes: float) -> dict[str, float]:
    return pseudo_section()["person"] | changes


def _cfg(**changes: Any) -> PseudoLabelConfig:
    return PseudoLabelConfig.from_dict(pseudo_section(**changes), CLASSES)


def _boxes(rows: list[tuple[str, str, float, float]], image: str = "a.jpg") -> pd.DataFrame:
    """``(line, class, score, x)``: a box 10 px wide and 30 px high at ``x``."""
    return pd.DataFrame(
        [
            ["train", image, line, name, score, x, 10.0, x + 10, 40.0]
            for line, name, score, x in rows
        ],
        columns=PRED_COLUMNS,
    )


def test_the_config_reads_the_proposed_values() -> None:
    cfg = _cfg()
    assert (cfg.person.keep_from, cfg.person.uncertain_from, cfg.agree_iou) == (0.5, 0.25, 0.5)
    assert (cfg.promote_from, cfg.background_under) == (0.5, 0.1)
    assert (cfg.ball.keep_from, cfg.ball.uncertain_from) == (0.5, 0.25)
    assert cfg.second_class_names == {1: "person"} and cfg.audit is None
    assert cfg.frozen is False and cfg.merge == {"goalkeeper": "player"}
    assert cfg.settings()["person"] == _person()
    # The audit scores the labels and changes none: it is not part of the settings.
    audited = _cfg(audit=audit_section(person_precision=0.95))
    assert audited.audit is not None and audited.audit.per_match == 2
    assert audited.settings() == cfg.settings()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"score_floor": 0.2}, "score_floor"),
        ({"person": _person(uncertain_from=0.6)}, "uncertain"),
        ({"person": _person(background_under=0.5)}, "background_under < promote_from"),
        ({"ball": {"keep_from": 0.5}}, "uncertain_from"),
        ({"merge": {"goalkeeper": "keeper"}}, "merge"),
        ({"split": "holdout"}, "split"),
        ({"audit": audit_section(person_f1=0.9)}, "unknown metric"),
        ({"audit": {**audit_section(), "per_match": 0}}, "per_match"),
    ],
)
def test_the_config_refuses_values_the_rule_cannot_use(
    change: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _cfg(**change)


def test_the_keep_from_of_the_frame_rule_is_refused() -> None:
    section = pseudo_section()
    section["teachers"]["second_opinion"]["keep_from"] = 0.5
    with pytest.raises(ValueError, match="frame rule"):
        PseudoLabelConfig.from_dict(section, CLASSES)


def test_a_clean_frame_is_kept_with_soccanas_boxes_and_one_ball() -> None:
    soccana = _boxes(
        [
            ("person", "player", 0.9, 0),
            ("person", "referee", 0.7, 50),
            ("person", "player", 0.1, 200),  # under the uncertain band: ignored
            ("ball", "ball", 0.8, 100),
            ("ball", "ball", 0.6, 150),  # a second ball from 0.5: only the best is kept
        ]
    )
    # Kept boxes need no second opinion: the referee at 50 has none.
    reasons, labels, counts = decide_frame(soccana, _boxes([("person", "person", 0.9, 1)]), _cfg())
    assert not any(reasons.values()) and counts == {"n_promoted": 0, "n_background": 0}
    assert labels["class"].tolist() == ["player", "referee", "ball"]
    assert labels["x1_px"].tolist() == [0.0, 50.0, 100.0]


@pytest.mark.parametrize(
    ("second_score", "outcome"),
    [
        (0.8, "promoted"),  # the second opinion is sure: a label
        (0.5, "promoted"),  # promote_from is inclusive
        (0.3, "ambiguous"),  # in between: the frame is dropped
        (0.1, "ambiguous"),  # background_under is exclusive
        (0.05, "background"),  # neither teacher is sure: no person
        (None, "background"),  # the second opinion has no box there
    ],
)
def test_an_uncertain_box_is_settled_by_the_second_opinion(
    second_score: float | None, outcome: str
) -> None:
    soccana = _boxes([("person", "player", 0.9, 0), ("person", "referee", 0.3, 50)])
    rows = [("person", "person", 0.9, 0)]
    if second_score is not None:
        rows.append(("person", "person", second_score, 51))
    reasons, labels, counts = decide_frame(soccana, _boxes(rows), _cfg())
    assert reasons["person_ambiguous"] is (outcome == "ambiguous")
    assert counts == {
        "n_promoted": int(outcome == "promoted"),
        "n_background": int(outcome == "background"),
    }
    expected = ["player", "referee"] if outcome == "promoted" else ["player"]
    assert labels["class"].tolist() == expected


def test_a_weak_double_of_a_kept_box_does_not_borrow_its_second_opinion() -> None:
    # Soccana boxes one player twice; the second opinion has one box, closest to the kept one.
    soccana = _boxes([("person", "player", 0.9, 0), ("person", "player", 0.3, 2)])
    reasons, labels, counts = decide_frame(soccana, _boxes([("person", "person", 0.9, 0)]), _cfg())
    assert not reasons["person_ambiguous"] and counts["n_background"] == 1
    assert labels["x1_px"].tolist() == [0.0]


def test_in_a_duel_each_second_opinion_box_speaks_for_its_own_player() -> None:
    soccana = _boxes([("person", "player", 0.9, 0), ("person", "player", 0.3, 4)])
    second = _boxes([("person", "person", 0.9, 0), ("person", "person", 0.8, 4)])
    scores = second_scores(soccana, second, 0.5)
    assert scores.tolist() == [0.9, 0.8]
    _, labels, counts = decide_frame(soccana, second, _cfg())
    assert counts["n_promoted"] == 1 and labels["x1_px"].tolist() == [0.0, 4.0]


def test_people_only_the_second_opinion_sees_do_not_drop_the_frame() -> None:
    soccana = _boxes([("person", "player", 0.9, 0)])
    second = _boxes([("person", "person", 0.9, 0), ("person", "person", 0.95, 300)])
    reasons, labels, _ = decide_frame(soccana, second, _cfg())
    assert not any(reasons.values()) and labels["class"].tolist() == ["player"]


def test_the_best_ball_in_the_uncertain_band_drops_the_frame() -> None:
    soccana = _boxes([("person", "player", 0.9, 0), ("ball", "ball", 0.4, 100)])
    reasons, labels, _ = decide_frame(soccana, soccana.iloc[:0], _cfg())
    assert [r for r, holds in reasons.items() if holds] == ["ball_uncertain"]
    weak = _boxes([("person", "player", 0.9, 0), ("ball", "ball", 0.2, 100)])
    reasons, labels, _ = decide_frame(weak, weak.iloc[:0], _cfg())
    assert not any(reasons.values()) and labels["class"].tolist() == ["player"]


def test_goalkeepers_are_labelled_as_players() -> None:
    soccana = _boxes([("person", "goalkeeper", 0.9, 0)])
    _, labels, _ = decide_frame(soccana, soccana.iloc[:0], _cfg())
    assert labels["class"].tolist() == ["player"]


def _frames(names: list[str]) -> pd.DataFrame:
    rows = [
        ["train", f"wyscout/m{i % 2}", "a.mp4", 1, i + 1, name, 160, 96, "0" * 64]
        for i, name in enumerate(names)
    ]
    return pd.DataFrame(rows, columns=FRAME_COLUMNS)


def test_the_split_keeps_the_labels_of_kept_frames_only() -> None:
    frames = _frames(["a.jpg", "b.jpg", "c.jpg"])
    soccana = pd.concat(
        [
            _boxes([("person", "player", 0.9, 0), ("ball", "ball", 0.9, 100)], "a.jpg"),
            _boxes([("person", "player", 0.3, 0)], "b.jpg"),
            # c.jpg: no box at all, kept as a frame without labels.
        ],
        ignore_index=True,
    )
    second = _boxes([("person", "person", 0.3, 0)], "b.jpg")  # b: ambiguous
    labels, decisions = pseudo_label(frames, soccana, second, _cfg())
    assert list(decisions.columns) == DECISION_COLUMNS
    assert decisions["kept"].tolist() == [True, False, True]
    assert decisions["person_ambiguous"].tolist() == [False, True, False]
    assert list(labels.columns) == BOX_COLUMNS
    assert labels["image"].tolist() == ["a.jpg", "a.jpg"]
    assert labels["class"].tolist() == ["player", "ball"]
    # rule_labels gives the dropped frame its labels too, for the audit.
    every, _ = rule_labels(frames, soccana, second, _cfg())
    assert every["image"].tolist() == ["a.jpg", "a.jpg"]  # b's box is not a label either

    table = kept_per_match(decisions)
    assert table.loc["total", "frames"] == 3 and table.loc["total", "kept"] == 2
    assert table.loc["wyscout/m1", "person_ambiguous"] == 1
    assert table.loc["wyscout/m0", "kept_share"] == 1.0


def test_score_bins_count_every_box_once_per_band() -> None:
    boxes = pd.concat(
        [
            _boxes([("person", "player", s, 0) for s in (0.02, 0.3, 0.3, 0.5, 0.99)], "a.jpg"),
            _boxes([("ball", "ball", 1.0, 0)], "b.jpg"),
        ],
        ignore_index=True,
    )
    edges = [round(i / 100, 2) for i in range(101)]
    sources = {"a.jpg": "wyscout", "b.jpg": "streams"}
    scores = score_bins(boxes, "soccana", sources, edges)
    assert scores["n_boxes"].sum() == 6  # a score of 1.0 lies in the closed last bin
    bands = band_counts(scores, [0.25, 0.5])
    assert bands.loc[("soccana", "person", "player", "wyscout")].tolist() == [1, 2, 2]
    assert bands.loc[("soccana", "ball", "ball", "streams")].tolist() == [0, 0, 1]


def test_the_audit_sample_takes_frames_of_every_match_whatever_the_rule_keeps() -> None:
    frames = _frames([f"{i}.jpg" for i in range(10)])  # m0 and m1, 5 frames each
    cfg = _cfg(audit=audit_section())
    assert cfg.audit is not None
    drawn = audit_frames(frames, cfg.audit)
    assert drawn["match"].value_counts().to_dict() == {"wyscout/m0": 2, "wyscout/m1": 2}
    assert drawn["image"].tolist() == audit_frames(frames, cfg.audit)["image"].tolist()
    assert list(drawn.columns) == list(frames.columns)


def _truth(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Hand labels ``(image, class, x)``: boxes 10 px wide (balls 4 px) and 30 px high."""
    return pd.DataFrame(
        [
            ["train", image, name, x, 10.0, x + (4 if name == "ball" else 10), 40.0]
            for image, name, x in rows
        ],
        columns=BOX_COLUMNS,
    )


def test_the_audit_scores_the_rules_labels_against_the_hand_labels() -> None:
    frames = _frames(["a.jpg", "b.jpg"])  # a in m0, b in m1
    soccana = pd.concat(
        [
            _boxes(
                [
                    ("person", "player", 0.9, 0),
                    ("person", "player", 0.8, 50),  # a steward the hand labels leave out
                    ("ball", "ball", 0.9, 100),
                ],
                "a.jpg",
            ),
            _boxes([("person", "player", 0.9, 0), ("person", "player", 0.3, 50)], "b.jpg"),
        ],
        ignore_index=True,
    )
    second = _boxes([("person", "person", 0.3, 50)], "b.jpg")  # b is dropped
    cfg = _cfg(audit=audit_section(person_precision=0.9, ball_precision=0.9))
    labels, decisions = rule_labels(frames, soccana, second, cfg)
    truth = _truth(
        [
            ("a.jpg", "goalkeeper", 0),  # merged into player: a class match
            ("a.jpg", "player", 200),  # a player both teachers missed
            ("a.jpg", "ball", 101),
            ("b.jpg", "player", 0),
            ("b.jpg", "player", 50),
        ]
    )
    scores = audit_scores(truth, labels, decisions, cfg)
    assert list(scores.columns) == AUDIT_COLUMNS
    kept = scores[(scores["frames"] == "kept") & (scores["source"] == "all")].set_index("line")
    assert kept.loc["person", ["n_frames", "tp", "fp", "fn"]].tolist() == [1, 1, 1, 1]
    assert kept.loc["player", "precision"] == 0.5 and kept.loc["ball", "recall"] == 1.0
    every = scores[(scores["frames"] == "all") & (scores["source"] == "all")].set_index("line")
    assert every.loc["person", ["tp", "fp", "fn"]].tolist() == [2, 1, 2]
    assert set(scores["source"]) == {"all", "wyscout"}

    verdict = audit_verdict(scores, cfg.audit)
    assert verdict == [("person_precision", 0.5, 0.9, False), ("ball_precision", 1.0, 0.9, True)]
