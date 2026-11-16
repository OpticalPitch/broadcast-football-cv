"""A6: the dataset builder, frame sampling, the split by match and the COCO round trip."""

import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
from test_shots import GRASS, _write

from bfcv.dataset import (
    BOX_COLUMNS,
    FRAME_COLUMNS,
    DatasetRunConfig,
    SamplingConfig,
    candidate_frames,
    coco_dict,
    dataset_checksum,
    even_cut,
    frames_checksum,
    grey_signature,
    image_name,
    import_corrected,
    keep_distinct,
    label_changes,
    read_boxes,
    scan_candidates,
    stride_frames,
    write_images,
)
from bfcv.shots import Shot

CLASSES = ("player", "goalkeeper", "referee", "ball")
# 0.4 s is 10 frames at the 25 fps of the synthetic clips.
SAMPLING = SamplingConfig(stride_s=0.4, min_diff=6.0, diff_size=(64, 36), per_match=4, seed=0)


def test_candidates_are_a_stride_apart_and_start_inside_the_shot() -> None:
    assert candidate_frames(1, 100, 25) == [13, 38, 63, 88]
    assert candidate_frames(41, 50, 25) == [45]  # a shot shorter than the stride gives its middle
    assert candidate_frames(7, 7, 25) == [7]


def test_a_static_stretch_keeps_one_frame() -> None:
    a, b = np.full((36, 64), 100, np.uint8), np.full((36, 64), 140, np.uint8)
    assert keep_distinct([a, a, a, b, b], 6.0) == [True, False, False, True, False]
    # The difference is taken to the last kept frame, so a slow drift adds up.
    drift = [np.full((36, 64), v, np.uint8) for v in (0, 3, 6, 9, 12)]
    assert keep_distinct(drift, 6.0) == [True, False, True, False, True]
    assert keep_distinct([], 6.0) == []


def test_grey_signature_is_a_small_grey_image() -> None:
    image = np.zeros((108, 192, 3), np.uint8)
    image[:, 96:] = 255
    sig = grey_signature(image, (64, 36))
    assert sig.shape == (36, 64) and sig.dtype == np.uint8
    assert sig[:, :30].max() < 10 and sig[:, 34:].min() > 245


def test_the_even_cut_is_spread_seeded_and_stable() -> None:
    cut = even_cut(100, 10, seed=0)
    assert len(cut) == 10 and cut == sorted(set(cut)) and 0 <= cut[0] and cut[-1] < 100
    assert all(5 <= b - a <= 15 for a, b in zip(cut, cut[1:], strict=False))
    assert even_cut(100, 10, seed=0) == cut
    assert even_cut(3, 10, seed=0) == [0, 1, 2]  # fewer candidates than asked: all of them
    assert even_cut(0, 10, seed=0) == []


def test_image_names_are_safe_and_carry_match_file_and_frame() -> None:
    assert image_name("2026-03-01 Brann v Molde", "clips/corner 1.mp4", 37) == (
        "2026-03-01_Brann_v_Molde__corner_1__000037.jpg"
    )


def _raw(matches: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    cut = {
        "width_px": 80,
        "bins": [16, 4, 4],
        "threshold": 0.3,
        "ratio": 3.0,
        "window": 12,
        "min_shot_frames": 8,
    }
    main_camera = {
        "sample_frames": 3,
        "green_lo": [35, 40, 40],
        "green_hi": [85, 255, 255],
        "green_share_min": 0.5,
        "box_height_lo": None,
        "box_height_hi": None,
        "min_boxes": None,
    }
    predict = {"conf": 0.25, "imgsz": 1280, "augment": False, "agnostic_nms": True}
    if matches is None:
        matches = [
            {"folder": "m1", "competition": "Eliteserien", "snow": False, "split": "train"},
            {"folder": "m2", "competition": "League One", "snow": False, "split": "valid"},
            {"folder": "m3", "competition": "Eliteserien", "snow": True, "split": "test"},
        ]
    return {
        "device": "cpu",
        "weights": {"repo_id": "r", "filename": "f", "revision": "v"},
        "dataset": {
            "root": "wyscout",
            "glob": "*.avi",
            "out_dir": "out/ds",
            "results_dir": "out/eval",
            "jpeg_quality": 95,
            "classes": list(CLASSES),
            "split_frozen": False,
            "matches": matches,
            "shots": {"cut": cut, "main_camera": main_camera, "detector": None},
            "sampling": {
                "stride_s": 0.4,
                "min_diff": 6.0,
                "diff_size": [64, 36],
                "per_match": 4,
                "seed": 0,
            },
            "prelabel": {
                "player": {"classes": [0, 2], **predict},
                "ball": {"classes": [1], **predict, "tiles": None},
                "class_names": {0: "player", 1: "ball", 2: "referee"},
            },
        },
    }


def test_the_config_reads_matches_split_and_paths() -> None:
    cfg = DatasetRunConfig.from_dict("ds", _raw())
    assert [(m.folder, m.split, m.snow) for m in cfg.matches] == [
        ("m1", "train", False),
        ("m2", "valid", False),
        ("m3", "test", True),
    ]
    assert cfg.classes == CLASSES and not cfg.split_frozen
    assert cfg.frames == Path("out/ds/frames.parquet")
    assert cfg.prelabels("train") == Path("out/ds/prelabels/train.json")
    assert cfg.corrected("test") == Path("out/ds/corrected/test.json")
    assert cfg.annotations("valid") == Path("out/ds/valid/_annotations.coco.json")
    assert cfg.class_names == {0: "player", 1: "ball", 2: "referee"}
    assert cfg.sampling == SAMPLING


def test_the_config_checks_the_split() -> None:
    base = _raw()["dataset"]["matches"]
    bad = [
        ([], "names no match"),
        ([*base, {**base[0], "split": "valid"}], "listed twice"),
        ([{**base[0], "split": "val"}, *base[1:]], "train, valid or test"),
        (base[:2], "no match in test"),
    ]
    for matches, message in bad:
        with pytest.raises(ValueError, match=message):
            DatasetRunConfig.from_dict("ds", _raw(matches))
    raw = _raw()
    raw["dataset"]["prelabel"]["class_names"] = {0: "person"}
    with pytest.raises(ValueError, match="not one of the classes"):
        DatasetRunConfig.from_dict("ds", raw)
    raw = _raw()
    raw["dataset"]["out_dir"] = "data/ds"
    assert DatasetRunConfig.from_dict("ds", raw).written()[0] == Path("data/ds")


def test_scan_takes_main_camera_shots_only_and_drops_near_duplicates(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    # Each scene is flat with a small block moving a pixel per frame: near duplicates.
    _write(video, [(GRASS, 40), ((150, 60, 30), 30), (GRASS, 40)])
    shots = [
        Shot(1, 40, 0.9, float("nan"), float("nan"), True),
        Shot(41, 70, 0.0, float("nan"), float("nan"), False),
        Shot(71, 110, 0.9, float("nan"), float("nan"), True),
    ]
    # One frame per main-camera shot: the first candidate; the rest look the same.
    assert scan_candidates(video, shots, SAMPLING) == [(1, 6), (3, 76)]
    # Without the filter: every stride step of the two main-camera shots.
    loose = SamplingConfig(stride_s=0.4, min_diff=0.0, diff_size=(64, 36), per_match=4, seed=0)
    assert scan_candidates(video, shots, loose) == [
        (1, 6),
        (1, 16),
        (1, 26),
        (1, 36),
        (3, 76),
        (3, 86),
        (3, 96),
        (3, 106),
    ]


def test_the_stride_is_a_time_and_becomes_frames_at_the_rate_of_the_file() -> None:
    assert stride_frames(1.0, 25.0) == 25
    assert stride_frames(1.0, 30000 / 1001) == 30
    assert stride_frames(1.0, 60.0) == 60
    assert stride_frames(0.01, 25.0) == 1  # never under one frame


def test_scan_spaces_candidates_by_time_not_by_frames(tmp_path: Path) -> None:
    loose = SamplingConfig(stride_s=0.4, min_diff=0.0, diff_size=(64, 36), per_match=4, seed=0)
    shots = [Shot(1, 80, 0.9, float("nan"), float("nan"), True)]
    slow, fast = tmp_path / "slow.avi", tmp_path / "fast.avi"
    _write(slow, [(GRASS, 80)])  # 25 fps: 0.4 s is 10 frames
    _write(fast, [(GRASS, 80)], fps=50)  # 50 fps: 0.4 s is 20 frames
    assert [f for _, f in scan_candidates(slow, shots, loose)] == [6, 16, 26, 36, 46, 56, 66, 76]
    assert [f for _, f in scan_candidates(fast, shots, loose)] == [11, 31, 51, 71]


def test_a_match_can_carry_its_own_frame_count() -> None:
    raw = _raw()
    raw["dataset"]["matches"][0]["frames"] = 2
    cfg = DatasetRunConfig.from_dict("ds", raw)
    assert [cfg.cap(m) for m in cfg.matches] == [2, 4, 4]
    # The count is part of what fixes the frame list.
    assert [m["frames"] for m in cfg.settings()["matches"]] == [2, 4, 4]
    raw["dataset"]["matches"][0]["frames"] = 0
    with pytest.raises(ValueError, match="frames"):
        DatasetRunConfig.from_dict("ds", raw)


def test_a_match_folder_can_lie_in_a_source_directory() -> None:
    raw = _raw()
    raw["dataset"]["root"] = "."
    sources = ("wyscout", "wyscout", "streams")
    for match, source in zip(raw["dataset"]["matches"], sources, strict=True):
        match["folder"] = f"{source}/{match['folder']}"
    cfg = DatasetRunConfig.from_dict("ds", raw)
    assert [m.folder for m in cfg.matches] == ["wyscout/m1", "wyscout/m2", "streams/m3"]
    for folder in ("../m1", "/abs/m1", "wyscout/../m1"):
        raw["dataset"]["matches"][0]["folder"] = folder
        with pytest.raises(ValueError, match="folder"):
            DatasetRunConfig.from_dict("ds", raw)


def test_write_images_gives_size_and_checksum(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write(video, [(GRASS, 20)])
    targets = [tmp_path / "out" / "a.jpg", tmp_path / "out" / "b.jpg"]
    info = write_images(video, [3, 15], targets, 95)
    assert [(w, h) for w, h, _ in info] == [(160, 96)] * 2
    assert all(t.is_file() for t in targets) and len({sha for _, _, sha in info}) == 2
    assert cv2.imread(str(targets[0])).shape == (96, 160, 3)
    with pytest.raises(ValueError, match="frame 99"):
        write_images(video, [99], [tmp_path / "c.jpg"], 95)


def _frames() -> pd.DataFrame:
    rows = [
        ("train", "m1", "a.avi", 1, 6, "m1__a__000006.jpg", 160, 96, "aa"),
        ("train", "m1", "a.avi", 3, 76, "m1__a__000076.jpg", 160, 96, "bb"),
        ("test", "m3", "c.avi", 1, 6, "m3__c__000006.jpg", 160, 96, "cc"),
    ]
    return pd.DataFrame(rows, columns=FRAME_COLUMNS)


def _boxes() -> pd.DataFrame:
    rows = [
        ("train", "m1__a__000006.jpg", "player", 10.0, 20.0, 20.0, 50.0),
        ("train", "m1__a__000006.jpg", "player", 60.0, 20.0, 70.0, 50.0),
        ("train", "m1__a__000006.jpg", "referee", 100.0, 30.0, 108.0, 55.0),
        ("train", "m1__a__000076.jpg", "ball", 80.0, 40.0, 84.0, 44.0),
    ]
    return pd.DataFrame(rows, columns=BOX_COLUMNS)


def test_coco_export_has_the_four_categories_and_xywh_boxes() -> None:
    frames = _frames()
    coco = coco_dict(frames[frames["split"] == "train"], _boxes(), CLASSES)
    assert coco["categories"] == [
        {"id": 1, "name": "player"},
        {"id": 2, "name": "goalkeeper"},
        {"id": 3, "name": "referee"},
        {"id": 4, "name": "ball"},
    ]
    assert coco["images"] == [
        {"id": 1, "file_name": "m1__a__000006.jpg", "width": 160, "height": 96},
        {"id": 2, "file_name": "m1__a__000076.jpg", "width": 160, "height": 96},
    ]
    assert [(a["id"], a["image_id"], a["category_id"]) for a in coco["annotations"]] == [
        (1, 1, 1),
        (2, 1, 1),
        (3, 1, 3),
        (4, 2, 4),
    ]
    first = coco["annotations"][0]
    assert first["bbox"] == [10.0, 20.0, 10.0, 30.0] and first["area"] == 300.0
    assert first["iscrowd"] == 0


def _corrected() -> dict[str, Any]:
    """The export as an annotation tool might hand it back: other category ids and order,
    a path in front of the file names, and four edits."""
    frames = _frames()
    coco = copy.deepcopy(coco_dict(frames[frames["split"] == "train"], _boxes(), CLASSES))
    coco["categories"] = [
        {"id": 7, "name": "ball"},
        {"id": 3, "name": "goalkeeper"},
        {"id": 5, "name": "player"},
        {"id": 9, "name": "referee"},
    ]
    for image in coco["images"]:
        image["file_name"] = "images/train/" + image["file_name"]
    new_id = {1: 5, 2: 3, 3: 9, 4: 7}
    for a in coco["annotations"]:
        a["category_id"] = new_id[a["category_id"]]
    coco["annotations"][1]["category_id"] = 3  # the second player is the goalkeeper
    coco["annotations"][0]["bbox"] = [10.0, 20.0, 10.0, 15.0]  # the first player is redrawn
    del coco["annotations"][2]  # the referee was a false box
    ball = {"id": 9, "image_id": 1, "category_id": 7, "bbox": [50.0, 60.0, 4.0, 4.0]}
    coco["annotations"].append(ball)  # a ball the detector missed
    return coco


def test_the_corrected_file_comes_back_as_boxes() -> None:
    frames = _frames()
    boxes, problems = import_corrected(_corrected(), frames[frames["split"] == "train"], CLASSES)
    assert problems == []
    assert list(boxes.columns) == BOX_COLUMNS
    assert boxes.values.tolist() == [
        ["train", "m1__a__000006.jpg", "player", 10.0, 20.0, 20.0, 35.0],
        ["train", "m1__a__000006.jpg", "goalkeeper", 60.0, 20.0, 70.0, 50.0],
        ["train", "m1__a__000006.jpg", "ball", 50.0, 60.0, 54.0, 64.0],
        ["train", "m1__a__000076.jpg", "ball", 80.0, 40.0, 84.0, 44.0],
    ]


def test_label_changes_count_the_edits() -> None:
    frames = _frames()
    boxes, _ = import_corrected(_corrected(), frames[frames["split"] == "train"], CLASSES)
    assert label_changes(_boxes(), boxes, match_iou=0.5, same_iou=0.9) == {
        "kept": 1,
        "moved": 1,
        "reclassified": 1,
        "added": 1,
        "removed": 1,
    }
    assert label_changes(_boxes(), _boxes(), 0.5, 0.9) == {
        "kept": 4,
        "moved": 0,
        "reclassified": 0,
        "added": 0,
        "removed": 0,
    }


def test_the_importer_rejects_what_does_not_fit_the_frame_list() -> None:
    train = _frames()[_frames()["split"] == "train"]

    def broken(edit: Any) -> dict[str, Any]:
        coco = _corrected()
        edit(coco)
        return coco

    cases = [
        (
            lambda c: c["images"].append({"id": 3, "file_name": "x.jpg", "width": 1, "height": 1}),
            "not in the frame list",
        ),
        (lambda c: c["images"].pop(), "missing from the file"),
        (lambda c: c["categories"].append({"id": 11, "name": "coach"}), "unknown category"),
        (lambda c: c["images"][0].update(width=1920), "size"),
        (lambda c: c["annotations"][0].update(image_id=99), "unknown image"),
    ]
    for edit, message in cases:
        with pytest.raises(ValueError, match=message):
            import_corrected(broken(edit), train, CLASSES)


def test_the_importer_clips_boxes_and_flags_two_balls() -> None:
    train = _frames()[_frames()["split"] == "train"]
    coco = _corrected()
    coco["annotations"][0]["bbox"] = [150.0, 80.0, 30.0, 30.0]  # runs over the right and bottom
    coco["annotations"].append({"id": 10, "image_id": 1, "category_id": 7, "bbox": [5, 5, 4, 4]})
    coco["annotations"].append({"id": 11, "image_id": 1, "category_id": 5, "bbox": [200, 5, 4, 4]})
    boxes, problems = import_corrected(coco, train, CLASSES)
    assert boxes.iloc[0][["x1_px", "y1_px", "x2_px", "y2_px"]].tolist() == [
        150.0,
        80.0,
        160.0,
        96.0,
    ]
    assert len(boxes) == 5  # the box outside the image is dropped
    assert any("2 balls" in p for p in problems)
    assert any("outside the image" in p for p in problems)
    assert any("clipped" in p for p in problems)


def test_checksums_follow_the_content_not_the_row_order() -> None:
    frames = _frames()
    first = frames_checksum(frames)
    assert frames_checksum(frames.iloc[::-1]) == first
    changed = frames.copy()
    changed.loc[0, "sha256"] = "zz"
    assert frames_checksum(changed) != first
    labels = {"train": "11", "test": "22"}
    assert dataset_checksum(first, labels) == dataset_checksum(
        first, dict(reversed(labels.items()))
    )
    assert dataset_checksum(first, {**labels, "train": "33"}) != dataset_checksum(first, labels)


def _raw_with_ignore(splits: list[str]) -> dict[str, Any]:
    raw = _raw()
    raw["dataset"]["ignore"] = {"name": "ignore", "splits": splits}
    return raw


def test_a_config_can_name_an_ignore_label_for_the_evaluation_splits() -> None:
    plain = DatasetRunConfig.from_dict("ds", _raw())
    assert plain.ignore_class is None and plain.label_names == CLASSES
    cfg = DatasetRunConfig.from_dict("ds", _raw_with_ignore(["valid", "test"]))
    assert cfg.ignore_class == "ignore" and cfg.ignore_splits == ("valid", "test")
    assert cfg.label_names == (*CLASSES, "ignore") and cfg.classes == CLASSES
    assert cfg.ignore_regions("test") == Path("out/ds/ignore/test.json")
    # The ignore label does not change which frames are sampled.
    assert cfg.settings() == plain.settings()
    with pytest.raises(ValueError, match="ignore.splits"):
        DatasetRunConfig.from_dict("ds", _raw_with_ignore([]))
    with pytest.raises(ValueError, match="ignore.splits"):
        DatasetRunConfig.from_dict("ds", _raw_with_ignore(["holdout"]))
    clash = _raw_with_ignore(["test"])
    clash["dataset"]["ignore"]["name"] = "referee"
    with pytest.raises(ValueError, match="one of the classes"):
        DatasetRunConfig.from_dict("ds", clash)


def test_the_importer_takes_ignore_boxes_only_when_the_label_is_named() -> None:
    frames = _frames()
    train = frames[frames["split"] == "train"]
    coco = _corrected()
    coco["categories"].append({"id": 11, "name": "ignore"})
    region = {"id": 10, "image_id": 2, "category_id": 11, "bbox": [0.0, 0.0, 160.0, 20.0]}
    coco["annotations"].append(region)
    with pytest.raises(ValueError, match="unknown category 'ignore'"):
        import_corrected(coco, train, CLASSES)
    boxes, problems = import_corrected(coco, train, CLASSES, "ignore")
    assert problems == []
    assert boxes.values.tolist()[-1] == ["train", "m1__a__000076.jpg", "ignore", 0, 0, 160, 20]
    assert (boxes["class"] == "ignore").sum() == 1 and len(boxes) == 5


def test_boxes_written_as_coco_read_back_as_the_same_table() -> None:
    frames = _frames()
    coco = coco_dict(frames[frames["split"] == "train"], _boxes(), CLASSES)
    pd.testing.assert_frame_equal(read_boxes(coco, "train"), _boxes())


def test_ignore_regions_enter_the_dataset_checksum() -> None:
    labels = {"train": "11", "valid": "22", "test": "33"}
    plain = dataset_checksum("ff", labels)
    assert dataset_checksum("ff", labels, {}) == plain  # as before without regions
    with_regions = dataset_checksum("ff", labels, {"valid": "aa", "test": "bb"})
    assert with_regions != plain
    assert with_regions == dataset_checksum("ff", labels, {"test": "bb", "valid": "aa"})
    assert with_regions != dataset_checksum("ff", labels, {"valid": "aa", "test": "cc"})
