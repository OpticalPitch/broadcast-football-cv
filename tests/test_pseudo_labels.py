"""A6, PR 8: the keep, drop and merge rules of the pseudo-labels, on scripted boxes."""

from typing import Any

import pandas as pd
import pytest
from test_dataset import CLASSES

from bfcv.dataset import BOX_COLUMNS, FRAME_COLUMNS
from bfcv.eval.detector_round import PRED_COLUMNS
from bfcv.pseudo_labels import (
    DECISION_COLUMNS,
    PseudoLabelConfig,
    band_counts,
    decide_frame,
    kept_per_match,
    pseudo_label,
    score_bins,
)


def pseudo_section(**changes: Any) -> dict[str, Any]:
    """The section as proposed on 2026-11-20, with a scripted second opinion."""
    section: dict[str, Any] = {
        "split": "train",
        "frozen": False,
        "score_floor": 0.01,
        "merge": {"goalkeeper": "player"},
        "person": {"keep_from": 0.5, "uncertain_from": 0.25, "agree_iou": 0.5},
        "ball": {"keep_from": 0.5, "uncertain_from": 0.25},
        "teachers": {
            "second_opinion": {
                "backend": "rfdetr",
                "weights": {"file": "rf-detr-medium.pth", "sha256": None},
                "resolution": None,
                "class_names": {1: "person"},
                "keep_from": 0.5,
            }
        },
    }
    for key, value in changes.items():
        section[key] = value
    return section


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
    assert (cfg.ball.keep_from, cfg.ball.uncertain_from) == (0.5, 0.25)
    assert cfg.second_band.keep_from == 0.5 and cfg.second_class_names == {1: "person"}
    assert cfg.frozen is False and cfg.merge == {"goalkeeper": "player"}
    assert cfg.settings()["person"] == {"keep_from": 0.5, "uncertain_from": 0.25, "agree_iou": 0.5}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"score_floor": 0.3}, "score_floor"),
        ({"person": {"keep_from": 0.5, "uncertain_from": 0.6, "agree_iou": 0.5}}, "uncertain"),
        ({"ball": {"keep_from": 0.5}}, "uncertain_from"),
        ({"merge": {"goalkeeper": "keeper"}}, "merge"),
        ({"split": "holdout"}, "split"),
    ],
)
def test_the_config_refuses_values_the_rule_cannot_use(
    change: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _cfg(**change)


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
    second = _boxes([("person", "person", 0.9, 1), ("person", "person", 0.6, 51)])
    reasons, labels = decide_frame(soccana, second, _cfg())
    assert not any(reasons.values())
    assert labels["class"].tolist() == ["player", "referee", "ball"]
    assert labels["x1_px"].tolist() == [0.0, 50.0, 100.0]


@pytest.mark.parametrize(
    ("soccana", "second", "reason"),
    [
        # A person box in the uncertain band.
        ([("person", "player", 0.9, 0), ("person", "player", 0.3, 50)], [0], "person_uncertain"),
        # A kept Soccana box the second opinion does not see.
        ([("person", "player", 0.9, 0), ("person", "player", 0.8, 50)], [0], "person_unconfirmed"),
        # A person the second opinion sees and Soccana does not (the crowd, a coach).
        ([("person", "player", 0.9, 0)], [0, 300], "second_unmatched"),
        # The best ball in the uncertain band.
        ([("person", "player", 0.9, 0), ("ball", "ball", 0.4, 100)], [0], "ball_uncertain"),
    ],
)
def test_each_reason_drops_the_frame(
    soccana: list[tuple[str, str, float, float]], second: list[float], reason: str
) -> None:
    others = _boxes([("person", "person", 0.9, x) for x in second])
    reasons, _ = decide_frame(_boxes(soccana), others, _cfg())
    assert [r for r, holds in reasons.items() if holds] == [reason]


def test_low_boxes_of_the_second_opinion_and_a_weak_ball_do_not_drop_the_frame() -> None:
    soccana = _boxes([("person", "player", 0.9, 0), ("ball", "ball", 0.2, 100)])
    second = _boxes([("person", "person", 0.9, 0), ("person", "person", 0.4, 300)])
    reasons, labels = decide_frame(soccana, second, _cfg())
    assert not any(reasons.values())
    assert labels["class"].tolist() == ["player"]  # no ball under the uncertain band


def test_matching_is_one_to_one() -> None:
    # Two Soccana boxes on one person of the second opinion: one is unconfirmed.
    soccana = _boxes([("person", "player", 0.9, 0), ("person", "referee", 0.8, 1)])
    reasons, _ = decide_frame(soccana, _boxes([("person", "person", 0.9, 0)]), _cfg())
    assert reasons["person_unconfirmed"] and not reasons["second_unmatched"]


def test_goalkeepers_are_labelled_as_players() -> None:
    soccana = _boxes([("person", "goalkeeper", 0.9, 0)])
    _, labels = decide_frame(soccana, _boxes([("person", "person", 0.9, 0)]), _cfg())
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
    second = _boxes([("person", "person", 0.9, 0)], "a.jpg")
    labels, decisions = pseudo_label(frames, soccana, second, _cfg())
    assert list(decisions.columns) == DECISION_COLUMNS
    assert decisions["kept"].tolist() == [True, False, True]
    assert decisions["person_uncertain"].tolist() == [False, True, False]
    assert list(labels.columns) == BOX_COLUMNS
    assert labels["image"].tolist() == ["a.jpg", "a.jpg"]
    assert labels["class"].tolist() == ["player", "ball"]

    table = kept_per_match(decisions)
    assert table.loc["total", "frames"] == 3 and table.loc["total", "kept"] == 2
    assert table.loc["wyscout/m1", "person_uncertain"] == 1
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
