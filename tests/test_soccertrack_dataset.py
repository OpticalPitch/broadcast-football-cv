"""Round R3's dataset: the referee cleaning rules, the tiles and the run on a synthetic
label set."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from test_soccertrack_labels import _synthetic

from bfcv import research_cli as cli
from bfcv.dataset import BOX_COLUMNS
from bfcv.soccertrack_dataset import (
    SoccerTrackDatasetConfig,
    clean_referees,
    distinct_origins,
    tile_boxes,
)
from bfcv.soccertrack_labels import SoccerTrackLabelsConfig
from bfcv.tiling import tile_origins
from bfcv.training import TrainRunConfig, check_dataset

REPO = cli.WORKSPACE  # the real repo; tests point cli.WORKSPACE at a temp folder


def _boxes(rows: list[tuple[str, str, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame([("train", *r) for r in rows], columns=BOX_COLUMNS)


def test_overlapping_referees_keep_the_hand_box_and_one_on_a_player_goes() -> None:
    boxes = _boxes(
        [
            ("a", "referee", 100, 100, 110, 130),  # the seed
            ("a", "referee", 101, 101, 111, 131),  # a track laid over it: kept
            ("a", "referee", 300, 100, 310, 130),  # alone
            ("a", "player", 500, 100, 530, 140),
            ("a", "referee", 505, 105, 515, 135),  # inside the player: dropped
            ("b", "referee", 100, 100, 110, 130),  # two hand boxes, no seed: the
            ("b", "referee", 100, 100, 110, 129),  # later one goes
        ]
    )
    seeds = pd.DataFrame({"image": ["a"], "x1_px": [100.2], "y1_px": [100.0],
                          "x2_px": [110.0], "y2_px": [130.0]})  # fmt: skip
    kept, counts = clean_referees(boxes, seeds, 0.3, 0.5, 0.5)
    assert counts == {"referee_merged": 2, "referee_inside_player": 1}
    assert kept.index.tolist() == [1, 2, 3, 5]


def test_a_box_goes_to_a_tile_clipped_if_enough_of_it_lies_inside() -> None:
    boxes = _boxes(
        [
            ("a", "player", 90, 10, 110, 50),  # half inside the tile from x = 100
            ("a", "player", 70, 10, 110, 50),  # a quarter inside
            ("a", "ball", 10, 10, 14, 14),  # outside
        ]
    )
    tiled = tile_boxes(boxes, 100, 0, 200, 0.4)
    assert tiled.index.tolist() == [0]
    assert tiled.iloc[0][["x1_px", "y1_px", "x2_px", "y2_px"]].tolist() == [0, 10, 10, 50]


def test_a_tile_row_that_adds_almost_nothing_is_left_out() -> None:
    # The dataset is cut with the layout before W2 (research_cli, balanced=False).
    origins = tile_origins(4096, 1084, 1080, 0.12, balanced=False)
    assert sorted({int(y) for y in origins[:, 1]}) == [0, 4]
    kept = distinct_origins(origins, 1080, 0.1)
    assert kept[:, 1].tolist() == [0] * 5 and kept[:, 0].tolist() == [0, 950, 1900, 2850, 3016]
    tall = distinct_origins(tile_origins(3840, 1906, 1080, 0.12, balanced=False), 1080, 0.1)
    assert len(tall) == 8


def test_the_config() -> None:
    raw = yaml.safe_load((REPO / "configs" / "soccertrack_detector_dataset.yaml").read_text())
    cfg = SoccerTrackDatasetConfig.from_dict("soccertrack_detector_dataset", raw)
    assert cfg.valid == ("val_118578",) and cfg.split_frozen
    raw["soccertrack_dataset"]["valid"] = ["pilot"]
    with pytest.raises(ValueError, match="in train and in valid"):
        SoccerTrackDatasetConfig.from_dict("x", raw)
    train = yaml.safe_load((REPO / "configs" / "soccertrack_detector_train_t2.yaml").read_text())
    t = TrainRunConfig.from_dict("soccertrack_detector_train_t2", train)
    assert t.dataset == Path("outputs/soccertrack_detector_dataset") and t.resolution == 1120


def test_the_run_writes_tiles_the_training_run_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic(tmp_path, monkeypatch)
    s = raw["soccertrack_labels"]
    s["pilots"] = [
        {"name": "tr", "match": "900001", "frames": 3, "seed": 0},
        {"name": "va", "match": "900002", "frames": 2, "seed": 0},
    ]
    labels = SoccerTrackLabelsConfig.from_dict("soccertrack_labels", raw)
    assert cli._run_soccertrack_labels(labels) == 0
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "soccertrack_labels.yaml").write_text(yaml.safe_dump(raw))
    d = yaml.safe_load((REPO / "configs" / "soccertrack_detector_dataset.yaml").read_text())
    d["soccertrack_dataset"] |= {
        "train": ["tr"],
        "valid": ["va"],
        "out_dir": "out/soccertrack_detector_dataset",
    }
    d["soccertrack_dataset"]["tiles"]["tile_px"] = 600
    cfg = SoccerTrackDatasetConfig.from_dict("soccertrack_detector_dataset", d)

    assert cli._run_soccertrack_dataset(cfg) == 1  # nothing exported yet
    assert "is missing" in capsys.readouterr().err
    out = tmp_path / "out" / "soccertrack_labels"
    for name in ("tr", "va"):
        coco = json.loads((out / name / "prelabels.json").read_text())
        ref = {"id": 3, "name": "referee"}
        assert ref in coco["categories"]
        first = coco["images"][0]["id"]
        coco["annotations"] += [
            {"id": 900, "image_id": first, "category_id": 3, "bbox": [5, 5, 10, 30]},
            {"id": 901, "image_id": first, "category_id": 3, "bbox": [5, 5, 10, 29]},
        ]
        if name == "va":
            ignore = next(c["id"] for c in coco["categories"] if c["name"] == "ignore")
            coco["annotations"].append(
                {"id": 902, "image_id": first, "category_id": ignore, "bbox": [0, 0, 50, 50]}
            )
        (out / name / "corrected.json").write_text(json.dumps(coco))

    assert cli._run_soccertrack_dataset(cfg) == 0
    ds = tmp_path / "out" / "soccertrack_detector_dataset"
    manifest = json.loads((ds / "manifest.json").read_text())
    assert manifest["cleaning"]["tr"]["referee_merged"] == 1
    tiles = pd.read_parquet(ds / "tiles.parquet")
    assert (tiles.groupby("source").size() == 4).all()  # 1000 by 800 in 600 px tiles
    train = json.loads((ds / "train" / "_annotations.coco.json").read_text())
    assert len(train["images"]) == 12 and all((ds / "train" / i["file_name"]).is_file()
                                               for i in train["images"])  # fmt: skip
    assert all(i["width"] == 600 and i["height"] == 600 for i in train["images"])
    whole = json.loads((ds / "frames" / "valid.json").read_text())
    regions = json.loads((ds / "ignore" / "valid.json").read_text())
    assert len(whole["images"]) == 2 and len(regions["annotations"]) == 1
    assert not any(c["name"] == "ignore" for c in whole["categories"])

    # The train: kind takes the dataset once its checksum is pinned.
    t = yaml.safe_load((REPO / "configs" / "soccertrack_detector_train_t2.yaml").read_text())
    t["train"] |= {
        "dataset": "out/soccertrack_detector_dataset",
        "dataset_sha256": manifest["dataset_sha256"],
    }
    assert check_dataset(TrainRunConfig.from_dict("t", t), tmp_path)["split_frozen"] is True
    # Built again, the same checksum.
    assert cli._run_soccertrack_dataset(cfg) == 0
    again = json.loads((ds / "manifest.json").read_text())["dataset_sha256"]
    assert again == manifest["dataset_sha256"]
    # A train pilot with an ignore region is refused.
    coco = json.loads((out / "tr" / "corrected.json").read_text())
    ignore = next(c["id"] for c in coco["categories"] if c["name"] == "ignore")
    first = coco["images"][0]["id"]
    coco["annotations"].append(
        {"id": 903, "image_id": first, "category_id": ignore, "bbox": [0, 0, 9, 9]}
    )
    (out / "tr" / "corrected.json").write_text(json.dumps(coco))
    capsys.readouterr()
    assert cli._run_soccertrack_dataset(cfg) == 1
    assert "has ignore regions" in capsys.readouterr().err
