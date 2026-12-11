"""Phase 2 detector seeds: referee seeds from person boxes no MOT box covers, ball seeds
moved onto a detected ball, the detection run and the seeds in the label set."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from test_soccertrack_labels import _synthetic

from bfcv import research_cli as cli
from bfcv.soccertrack_labels import SoccerTrackLabelsConfig
from bfcv.soccertrack_seeds import (
    DETECTION_COLUMNS,
    DetectorSeeds,
    SeedDetectionConfig,
    detection_rows,
    moved_ball_seeds,
    on_grown_pitch,
    referee_seeds,
)
from bfcv.tiling import TileConfig

REPO = cli.WORKSPACE  # the real repo; tests point cli.WORKSPACE at a temp folder
RULE = DetectorSeeds(Path("d.parquet"), person_score=0.3, mot_iou=0.3, pitch_margin_m=4,
                     max_per_frame=3, ball_score=0.2, ball_radius_px=50)  # fmt: skip


def _box(image: str, cls: str, x1: float, y1: float, x2: float, y2: float, score: float):
    return ("train", "m", image, 1, cls, x1, y1, x2, y2, score)


def test_a_referee_seed_is_a_free_person_on_or_beside_the_pitch() -> None:
    persons = pd.DataFrame(
        [
            _box("a", "person", 100, 100, 110, 130, 0.9),  # on a MOT player
            _box("a", "person", 300, 100, 310, 130, 0.9),  # free, on the pitch
            _box("a", "person", 500, 100, 510, 130, 0.1),  # free, too low a score
            _box("a", "person", 700, 100, 710, 130, 0.9),  # free, far off the pitch
            _box("b", "person", 300, 100, 310, 130, 0.5),  # free; frame b has no MOT box
        ],
        columns=DETECTION_COLUMNS,
    )
    mot = pd.DataFrame({"image": ["a"], "x1_px": [101.0], "y1_px": [100.0], "x2_px": [111.0],
                        "y2_px": [130.0]})  # fmt: skip

    def to_pitch(px: np.ndarray) -> np.ndarray:
        # x = u / 5 metres: u = 305 is at 61 m, on the pitch; u = 705 at 141 m, off it.
        px = np.asarray(px, dtype=np.float64)
        return np.c_[px[:, 0] / 5, np.full(len(px), 6.8)]

    found = referee_seeds(persons, mot, to_pitch, RULE)
    assert found["image"].tolist() == ["a", "b"] and (found["class"] == "referee").all()
    assert found["x1_px"].tolist() == [300, 300]
    capped = referee_seeds(
        persons, mot, to_pitch, DetectorSeeds(**{**RULE.__dict__, "max_per_frame": 1})
    )
    assert capped["image"].tolist() == ["a", "b"]
    many = pd.concat([persons.iloc[[1]]] * 5, ignore_index=True)
    assert len(referee_seeds(many, mot, to_pitch, RULE)) == 3
    assert on_grown_pitch(np.array([[-3.9, 0.0], [109.0, 34.0], [50.0, 72.1]]), 4).tolist() == [
        True,
        True,
        False,
    ]


def test_a_ball_seed_moves_onto_the_best_detected_ball_nearby() -> None:
    seeds = pd.DataFrame(
        {"split": "train", "match": "m", "image": ["a", "b"], "class": "ball",
         "x1_px": [100.0, 100.0], "y1_px": [100.0, 100.0], "x2_px": [104.0, 104.0],
         "y2_px": [104.0, 104.0]}
    )  # fmt: skip
    balls = pd.DataFrame(
        [
            _box("a", "ball", 130, 100, 136, 106, 0.4),  # 31 px off, the better score
            _box("a", "ball", 110, 100, 116, 106, 0.3),
            _box("a", "ball", 102, 102, 108, 108, 0.1),  # too low a score
            _box("b", "ball", 300, 100, 306, 106, 0.9),  # too far
        ],
        columns=DETECTION_COLUMNS,
    )
    moved, n = moved_ball_seeds(seeds, balls, RULE)
    assert n == 1
    assert moved.iloc[0][["x1_px", "x2_px"]].tolist() == [130, 136]
    assert moved.iloc[1][["x1_px", "x2_px"]].tolist() == [100, 104]


def test_detection_rows_and_the_config() -> None:
    rows = detection_rows("train", "m", "a", 7, np.array([[1, 2, 3, 4]]), np.array([0.5]),
                          np.array([1]), {0: "person", 1: "ball"})  # fmt: skip
    assert rows.iloc[0][["class", "frame_idx", "x2_px"]].tolist() == ["ball", 7, 3.0]
    raw = yaml.safe_load((REPO / "configs" / "soccertrack_label_seeds.yaml").read_text())
    cfg = SeedDetectionConfig.from_dict("soccertrack_label_seeds", raw)
    assert cfg.detections == Path("outputs/soccertrack_label_seeds/detections.parquet")
    raw["soccertrack_seeds"]["resolution"] = 600
    with pytest.raises(ValueError, match="divisible"):
        SeedDetectionConfig.from_dict("x", raw)
    labels = yaml.safe_load((REPO / "configs" / "soccertrack_labels.yaml").read_text())
    assert (
        SoccerTrackLabelsConfig.from_dict("soccertrack_labels", labels).detector_seeds is not None
    )
    labels["soccertrack_labels"].pop("ball")
    with pytest.raises(ValueError, match="detector_seeds need"):
        SoccerTrackLabelsConfig.from_dict("x", labels)


class _FakeModel:
    """Stands in for RF-DETR: on every tile one person and one sports ball (COCO 1, 37)."""

    def predict(self, images: Any, threshold: float = 0.5, **kwargs: Any) -> Any:
        return SimpleNamespace(
            xyxy=np.array([[10.0, 10.0, 20.0, 40.0], [30.0, 30.0, 34.0, 34.0]]),
            confidence=np.array([0.9, 0.6]),
            class_id=np.array([1, 37]),
        )


def test_the_seed_run_and_the_label_set_with_its_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic(tmp_path, monkeypatch)
    s = raw["soccertrack_labels"]
    s["ball"] = {"file": "ball/{match}_{half}_ball.npz", "size_ratio": 0.125, "nearest": 3,
                 "min_px": 4}  # fmt: skip
    assert (
        cli._run_soccertrack_labels(SoccerTrackLabelsConfig.from_dict("soccertrack_labels", raw))
        == 0
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "soccertrack_labels.yaml").write_text(yaml.safe_dump(raw))
    seeds_raw = yaml.safe_load((REPO / "configs" / "soccertrack_label_seeds.yaml").read_text())
    seeds_raw["soccertrack_seeds"]["out_dir"] = "out/soccertrack_label_seeds"
    seeds_raw["soccertrack_seeds"]["tiles"]["tile_px"] = 600
    monkeypatch.setattr(cli, "resolve_rfdetr_weights", lambda w, root: tmp_path / "w.pth")
    monkeypatch.setattr(cli, "rfdetr_weights_root", lambda env=None: tmp_path)
    monkeypatch.setattr(cli, "load_rfdetr", lambda path, device, res: _FakeModel())
    cfg = SeedDetectionConfig.from_dict("soccertrack_label_seeds", seeds_raw)
    assert cli._run_soccertrack_seeds(cfg) == 0
    table = pd.read_parquet(tmp_path / "out" / "soccertrack_label_seeds" / "detections.parquet")
    frames = pd.read_parquet(tmp_path / "out" / "soccertrack_labels" / "frames.parquet")
    assert set(table["image"]) == set(frames["image"])
    assert set(table["class"]) == {"person", "ball"}
    # Run again: every match is kept from its part.
    assert cli._run_soccertrack_seeds(cfg) == 0
    assert "kept from" in capsys.readouterr().out

    # The label set with the seeds: a referee seed per free person on the pitch.
    s["detector_seeds"] = {"detections": "out/soccertrack_label_seeds/detections.parquet",
                           "person_score": 0.3, "mot_iou": 0.3, "pitch_margin_m": 100,
                           "max_per_frame": 3,
                           "ball_score": 0.2, "ball_radius_px": 5000}  # fmt: skip
    labels = SoccerTrackLabelsConfig.from_dict("soccertrack_labels", raw)
    assert cli._run_soccertrack_labels(labels) == 0
    prelabels = pd.read_parquet(tmp_path / "out" / "soccertrack_labels" / "prelabels.parquet")
    assert (prelabels["class"] == "referee").sum() > 0
    first = prelabels[prelabels["image"] == prelabels["image"].iloc[0]]
    assert first["class"].iloc[-1] == "ball" and "referee" in set(first["class"])
    checks = json.loads((tmp_path / "out" / "soccertrack_labels" / "checks.json").read_text())
    assert checks["900001"]["ball_seeds_moved_share"] == 1.0

    # Without the detections the label set refuses to run.
    (tmp_path / "out" / "soccertrack_label_seeds" / "detections.parquet").unlink()
    assert cli._run_soccertrack_labels(labels) == 1
    assert "is missing" in capsys.readouterr().err


def test_a_fine_tuned_seed_config_names_its_classes() -> None:
    raw = yaml.safe_load((REPO / "configs" / "soccertrack_label_seeds.yaml").read_text())
    assert SeedDetectionConfig.from_dict("soccertrack_label_seeds", raw).class_names is None
    s = raw["soccertrack_seeds"]
    s["agnostic_nms_iou"] = 0.7
    with pytest.raises(ValueError, match="needs class_names"):
        SeedDetectionConfig.from_dict("x", raw)
    s["class_names"] = {0: "player", 1: "goalkeeper", 2: "referee"}
    with pytest.raises(ValueError, match="ball class"):
        SeedDetectionConfig.from_dict("x", raw)
    s["class_names"][3] = "ball"
    s["matches"] = ["128057"]
    cfg = SeedDetectionConfig.from_dict("x", raw)
    assert cfg.class_names == {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}
    assert cfg.matches == ("128057",) and cfg.agnostic_nms_iou == 0.7
    assert DetectorSeeds.from_dict({**RULE.__dict__, "detections": "d"}).referee_class == "person"
    t2 = SeedDetectionConfig.from_dict(
        "soccertrack_label_seeds_t2",
        yaml.safe_load((REPO / "configs" / "soccertrack_label_seeds_t2.yaml").read_text()),
    )
    r3 = yaml.safe_load((REPO / "configs" / "soccertrack_detector_round_r3.yaml").read_text())[
        "panorama_round"
    ]
    judged = r3["systems"][r3["judged"]]
    # The seeds run T2 as round R3 ran it.
    assert (t2.weights, t2.sha256) == (judged["weights"]["file"], judged["weights"]["sha256"])
    assert t2.resolution == judged["resolution"]
    assert t2.class_names == {int(k): v for k, v in judged["class_names"].items()}
    assert t2.agnostic_nms_iou == judged["agnostic_nms_iou"]
    assert t2.tiles == TileConfig.from_dict(r3["tiles"])
    assert t2.matches == ("128057", "132831")


class _FakeFineTuned:
    """Stands in for a fine-tuned RF-DETR: per tile a player, a referee and a ball (0, 2, 3)."""

    def predict(self, images: Any, threshold: float = 0.5, **kwargs: Any) -> Any:
        return SimpleNamespace(
            xyxy=np.array(
                [[10.0, 10.0, 20.0, 40.0], [50.0, 10.0, 60.0, 40.0], [30.0, 30.0, 34.0, 34.0]]
            ),  # fmt: skip
            confidence=np.array([0.9, 0.8, 0.6]),
            class_id=np.array([0, 2, 3]),
        )


def test_a_pilot_takes_its_own_seeds_from_a_fine_tuned_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic(tmp_path, monkeypatch)
    s = raw["soccertrack_labels"]
    s["ball"] = {"file": "ball/{match}_{half}_ball.npz", "size_ratio": 0.125, "nearest": 3,
                 "min_px": 4}  # fmt: skip
    assert (
        cli._run_soccertrack_labels(SoccerTrackLabelsConfig.from_dict("soccertrack_labels", raw))
        == 0
    )
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "soccertrack_labels.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(cli, "resolve_rfdetr_weights", lambda w, root: tmp_path / "w.pth")
    monkeypatch.setattr(cli, "rfdetr_weights_root", lambda env=None: tmp_path)
    # The config's seeds from the COCO run, on every match.
    coco_raw = yaml.safe_load((REPO / "configs" / "soccertrack_label_seeds.yaml").read_text())
    coco_raw["soccertrack_seeds"] |= {"out_dir": "out/coco"}
    coco_raw["soccertrack_seeds"]["tiles"]["tile_px"] = 600
    monkeypatch.setattr(cli, "load_rfdetr", lambda path, device, res: _FakeModel())
    assert cli._run_soccertrack_seeds(SeedDetectionConfig.from_dict("coco", coco_raw)) == 0
    # The fine-tuned run, on the test match only.
    t2_raw = yaml.safe_load((REPO / "configs" / "soccertrack_label_seeds_t2.yaml").read_text())
    t2_raw["soccertrack_seeds"] |= {"out_dir": "out/t2", "matches": ["900003"]}
    t2_raw["soccertrack_seeds"]["tiles"]["tile_px"] = 600
    monkeypatch.setattr(cli, "load_rfdetr", lambda path, device, res: _FakeFineTuned())
    assert cli._run_soccertrack_seeds(SeedDetectionConfig.from_dict("t2", t2_raw)) == 0
    table = pd.read_parquet(tmp_path / "out" / "t2" / "detections.parquet")
    assert set(table["match"]) == {"900003"}
    assert set(table["class"]) == {"player", "referee", "ball"}

    rule = {"person_score": 0.3, "mot_iou": 0.3, "pitch_margin_m": 100, "max_per_frame": 3,
            "ball_score": 0.2, "ball_radius_px": 5000}  # fmt: skip
    s["detector_seeds"] = {"detections": "out/coco/detections.parquet", **rule}
    s["pilots"] = [
        {"name": "pilot_valid", "match": "900002", "frames": 3, "cut": "even", "seed": 0},
        {"name": "test_900003", "match": "900003", "frames": 3, "cut": "even", "seed": 0,
         "detector_seeds": {"detections": "out/t2/detections.parquet", "referee_class": "referee",
                            **rule}},
    ]  # fmt: skip
    labels = SoccerTrackLabelsConfig.from_dict("soccertrack_labels", raw)
    assert cli._run_soccertrack_labels(labels) == 0
    assert "test_900003: own seeds from out/t2/detections.parquet" in capsys.readouterr().out
    out = tmp_path / "out" / "soccertrack_labels"
    test = pd.read_parquet(out / "test_900003" / "prelabels.parquet")
    refs = test[test["class"] == "referee"]
    # Every referee seed is one of T2's referee boxes, none a COCO person box.
    coords = ["image", "x1_px", "y1_px", "x2_px", "y2_px"]
    as_set = lambda df: set(map(tuple, df[coords].to_numpy()))  # noqa: E731
    coco = pd.read_parquet(tmp_path / "out" / "coco" / "detections.parquet")
    assert len(refs) > 0
    assert as_set(refs) <= as_set(table[table["class"] == "referee"])
    assert not as_set(refs) & as_set(coco[coco["class"] == "person"])
    every = pd.read_parquet(out / "prelabels.parquet")
    # The other pilot keeps the config's seeds: its own table equals the config's rows.
    valid = pd.read_parquet(out / "pilot_valid" / "prelabels.parquet")
    same = every[every["image"].isin(set(valid["image"]))].reset_index(drop=True)
    pd.testing.assert_frame_equal(valid.reset_index(drop=True), same)

    # A pilot whose table lacks its match is refused before anything is written.
    s["pilots"][1]["match"] = "900002"
    assert cli._run_soccertrack_labels(SoccerTrackLabelsConfig.from_dict("x", raw)) == 1
    assert "have no detections" in capsys.readouterr().err
