"""A6: the ``dataset:`` run kind end to end on synthetic files, with a fake detector."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from test_dataset import CLASSES, _raw
from test_shots import GRASS, STAND, _write

from bfcv import research_cli as cli
from bfcv.dataset import ANNOTATIONS_FILE, BOX_COLUMNS, FRAME_COLUMNS, DatasetRunConfig
from bfcv.eval.results import Revision
from bfcv.interfaces import Detections

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "fedcba9876543210fedcba9876543210fedcba98"


class FakeDetector:
    """The same boxes on every frame, and a count of the frames it saw."""

    def __init__(self, boxes: list[tuple[int, float, float, float, float]]) -> None:
        self._boxes = boxes
        self.calls = 0

    def detect(self, image: np.ndarray, frame_idx: int) -> Detections:
        self.calls += 1
        n = len(self._boxes)
        return Detections(
            frame_idx=np.full(n, frame_idx, dtype=np.int64),
            bbox_xyxy_px=np.array([b[1:] for b in self._boxes], dtype=np.float64).reshape(n, 4),
            score=np.full(n, 0.9),
            class_id=np.array([b[0] for b in self._boxes], dtype=np.int64),
        )


def _config() -> dict[str, Any]:
    raw = _raw()
    raw["dataset"]["sampling"]["min_diff"] = 0.0  # the synthetic scenes barely move
    return raw


@pytest.fixture
def footage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Three matches under a video directory, a repo root, and fake pre-label detectors."""
    videos = tmp_path / "videos" / "wyscout"
    for match in ("m1", "m2", "m3"):
        (videos / match).mkdir(parents=True)
    _write(videos / "m1" / "a.avi", [(GRASS, 40), (STAND, 30), (GRASS, 40)])  # 8 candidates
    _write(videos / "m1" / "b.avi", [(GRASS, 30)])  # 3
    _write(videos / "m2" / "c.avi", [(GRASS, 20)])  # 2: fewer than per_match
    _write(videos / "m3" / "d.avi", [(GRASS, 50)])  # 5
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(cli, "WORKSPACE", repo)
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(tmp_path / "videos"))
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    return repo


@pytest.fixture
def detectors(monkeypatch: pytest.MonkeyPatch) -> list[FakeDetector]:
    players = FakeDetector([(0, 10, 20, 20, 50), (0, 60, 20, 70, 50), (2, 100, 30, 108, 55)])
    ball = FakeDetector([(1, 80, 40, 84, 44)])
    monkeypatch.setattr(cli, "_prelabel_detectors", lambda cfg, weights, device: [players, ball])
    return [players, ball]


def test_run_dataset_samples_frames_and_writes_prelabels(
    footage: Path, detectors: list[FakeDetector], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli._run_dataset("ds", _config()) == 0
    out = footage / "out" / "ds"
    frames = pd.read_parquet(out / "frames.parquet")
    assert list(frames.columns) == FRAME_COLUMNS
    # The same cap for every match; a match with fewer candidates gives what it has.
    assert frames.groupby("match").size().to_dict() == {"m1": 4, "m2": 2, "m3": 4}
    assert frames.groupby("match")["split"].first().to_dict() == {
        "m1": "train",
        "m2": "valid",
        "m3": "test",
    }
    # The cut is spread over both files of the match, and no frame comes from the stand.
    assert set(frames[frames["match"] == "m1"]["file"]) == {"a.avi", "b.avi"}
    assert not frames[(frames["file"] == "a.avi")]["frame_idx"].between(41, 70).any()
    for f in frames.itertuples():
        path = out / f.split / f.image
        assert hashlib.sha256(path.read_bytes()).hexdigest() == f.sha256
        assert (f.width_px, f.height_px) == (160, 96)

    assert [d.calls for d in detectors] == [10, 10]
    boxes = pd.read_parquet(out / "prelabels.parquet")
    assert list(boxes.columns) == [*BOX_COLUMNS, "score"] and len(boxes) == 4 * 10
    assert set(boxes["class"]) == {"player", "referee", "ball"}
    coco = json.loads((out / "prelabels" / "train.json").read_text())
    assert [c["name"] for c in coco["categories"]] == list(CLASSES)
    assert [i["file_name"] for i in coco["images"]] == frames[frames["split"] == "train"][
        "image"
    ].tolist()
    assert len(coco["annotations"]) == 4 * 4
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["n_frames"] == {"train": 4, "valid": 2, "test": 4}
    printed = capsys.readouterr().out
    assert "m2: 1 files" in printed and "short by 2" in printed


def test_a_match_with_its_own_frame_count_gives_that_many(
    footage: Path, detectors: list[FakeDetector]
) -> None:
    raw = _config()
    raw["dataset"]["matches"][0]["frames"] = 2
    assert cli._run_dataset("ds", raw) == 0
    frames = pd.read_parquet(footage / "out" / "ds" / "frames.parquet")
    assert frames.groupby("match").size().to_dict() == {"m1": 2, "m2": 2, "m3": 4}


def _two_sources(tmp_path: Path) -> dict[str, Any]:
    """The matches of the fixture under ``wyscout/`` and one more under ``streams/``."""
    _write(tmp_path / "videos" / "streams" / "s1" / "e.avi", [(GRASS, 30)])
    (tmp_path / "videos" / "notes").mkdir()  # a directory no match lies in is not looked at
    raw = _config()
    raw["dataset"]["root"] = "."
    for match in raw["dataset"]["matches"]:
        match["folder"] = f"wyscout/{match['folder']}"
    raw["dataset"]["matches"].append(
        {"folder": "streams/s1", "competition": "x", "snow": False, "split": "train", "frames": 2}
    )
    return raw


def test_matches_from_two_source_directories_make_one_dataset(
    footage: Path, tmp_path: Path, detectors: list[FakeDetector]
) -> None:
    (tmp_path / "videos" / "streams" / "s1").mkdir(parents=True)
    assert cli._run_dataset("ds", _two_sources(tmp_path)) == 0
    out = footage / "out" / "ds"
    frames = pd.read_parquet(out / "frames.parquet")
    assert frames.groupby("match").size().to_dict() == {
        "streams/s1": 2,
        "wyscout/m1": 4,
        "wyscout/m2": 2,
        "wyscout/m3": 4,
    }
    stream = frames[frames["match"] == "streams/s1"]
    assert set(stream["split"]) == {"train"}
    assert all(name.startswith("streams_s1__e__") for name in stream["image"])
    assert all((out / "train" / name).is_file() for name in stream["image"])


def test_an_unlisted_folder_in_a_source_directory_stops_the_run(
    footage: Path, tmp_path: Path, detectors: list[FakeDetector], capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "videos" / "streams" / "s1").mkdir(parents=True)
    (tmp_path / "videos" / "streams" / "s2").mkdir()
    assert cli._run_dataset("ds", _two_sources(tmp_path)) == 1
    assert "not listed in dataset.matches: ['streams/s2']" in capsys.readouterr().err


def test_a_second_run_keeps_the_frame_list(footage: Path, detectors: list[FakeDetector]) -> None:
    assert cli._run_dataset("ds", _config()) == 0
    out = footage / "out" / "ds"
    frames = pd.read_parquet(out / "frames.parquet")
    first = out / frames["split"].iloc[0] / frames["image"].iloc[0]
    stamp = first.stat().st_mtime_ns
    assert cli._run_dataset("ds", _config()) == 0
    assert first.stat().st_mtime_ns == stamp
    assert [d.calls for d in detectors] == [10, 10]
    pd.testing.assert_frame_equal(pd.read_parquet(out / "frames.parquet"), frames)


def test_other_settings_do_not_resample_a_frozen_frame_list(
    footage: Path, detectors: list[FakeDetector], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli._run_dataset("ds", _config()) == 0
    for change in ("stride", "split"):
        raw = _config()
        if change == "stride":
            raw["dataset"]["sampling"]["stride_s"] = 0.2
        else:
            raw["dataset"]["matches"][0]["split"] = "test"
            raw["dataset"]["matches"][2]["split"] = "train"
        capsys.readouterr()
        assert cli._run_dataset("ds", raw) == 1
        assert "frozen" in capsys.readouterr().err


def test_a_folder_that_is_not_listed_stops_the_run(
    footage: Path, tmp_path: Path, detectors: list[FakeDetector], capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "videos" / "wyscout" / "m4").mkdir()
    assert cli._run_dataset("ds", _config()) == 1
    assert "not listed in dataset.matches: ['m4']" in capsys.readouterr().err
    raw = _config()
    shutil.rmtree(tmp_path / "videos" / "wyscout" / "m4")
    raw["dataset"]["matches"].append(
        {"folder": "m9", "competition": "x", "snow": False, "split": "train"}
    )
    assert cli._run_dataset("ds", raw) == 1
    assert "listed but not found: ['m9']" in capsys.readouterr().err


def test_run_dataset_writes_nothing_under_data(
    footage: Path, detectors: list[FakeDetector], capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _config()
    raw["dataset"]["out_dir"] = "data/ds"
    assert cli._run_dataset("ds", raw) == 1
    assert cli._eval_dataset("ds", raw) == 1
    assert capsys.readouterr().err.count("writes nothing under data/") == 2


def _correct(out: Path, split: str) -> None:
    """Hand back the pre-labels of a split with the first referee box removed."""
    coco = json.loads((out / "prelabels" / f"{split}.json").read_text())
    referee = next(c["id"] for c in coco["categories"] if c["name"] == "referee")
    drop = next(a["id"] for a in coco["annotations"] if a["category_id"] == referee)
    coco["annotations"] = [a for a in coco["annotations"] if a["id"] != drop]
    (out / "corrected").mkdir(exist_ok=True)
    (out / "corrected" / f"{split}.json").write_text(json.dumps(coco))


def test_eval_dataset_waits_for_every_split(
    footage: Path, detectors: list[FakeDetector], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli._run_dataset("ds", _config()) == 0
    out = footage / "out" / "ds"
    _correct(out, "train")
    capsys.readouterr()
    assert cli._eval_dataset("ds", _config()) == 1
    printed = capsys.readouterr()
    assert "valid: not corrected yet" in printed.out and "test: not corrected yet" in printed.out
    assert (out / "train" / ANNOTATIONS_FILE).is_file()
    assert json.loads((out / "manifest.json").read_text())["dataset_sha256"] is None


def test_eval_dataset_checks_the_labels_and_writes_the_training_layout(
    footage: Path, detectors: list[FakeDetector], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli._run_dataset("ds", _config()) == 0
    out = footage / "out" / "ds"
    for split in ("train", "valid", "test"):
        _correct(out, split)
    assert cli._eval_dataset("ds", _config()) == 0

    labels = pd.read_parquet(out / "labels.parquet")
    assert list(labels.columns) == BOX_COLUMNS and len(labels) == 4 * 10 - 3
    for split, n_frames in (("train", 4), ("valid", 2), ("test", 4)):
        coco = json.loads((out / split / ANNOTATIONS_FILE).read_text())
        assert len(coco["images"]) == n_frames and len(coco["annotations"]) == 4 * n_frames - 1
        assert all((out / split / i["file_name"]).is_file() for i in coco["images"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["labels_sha256"]) == {"train", "valid", "test"}
    assert len(manifest["dataset_sha256"]) == 64
    assert manifest["split_frozen"] is False  # as the config says; training reads this

    results = pd.read_parquet(footage / "out" / "eval" / f"ds__{SHA[:12]}.parquet")
    train = results[results["variant"] == "train"].set_index("metric")["value"]
    assert train["frames"] == 4 and train["boxes_player"] == 8 and train["boxes_referee"] == 3
    assert train["boxes_ball"] == 4 and train["boxes_goalkeeper"] == 0
    assert train["prelabel_boxes"] == 16 and train["removed"] == 1 and train["kept"] == 15
    assert "dataset checksum" in capsys.readouterr().out

    # The same labels give the same checksum; an edit gives another.
    assert cli._eval_dataset("ds", _config()) == 0
    again = json.loads((out / "manifest.json").read_text())
    assert again["dataset_sha256"] == manifest["dataset_sha256"]
    _correct(out, "train")
    coco = json.loads((out / "corrected" / "train.json").read_text())
    coco["annotations"].pop()
    (out / "corrected" / "train.json").write_text(json.dumps(coco))
    assert cli._eval_dataset("ds", _config()) == 0
    changed = json.loads((out / "manifest.json").read_text())
    assert changed["dataset_sha256"] != manifest["dataset_sha256"]


def test_eval_dataset_stops_on_a_changed_image_or_a_bad_file(
    footage: Path, detectors: list[FakeDetector], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli._run_dataset("ds", _config()) == 0
    out = footage / "out" / "ds"
    for split in ("train", "valid", "test"):
        _correct(out, split)
    coco = json.loads((out / "corrected" / "valid.json").read_text())
    coco["categories"].append({"id": 99, "name": "coach"})
    (out / "corrected" / "valid.json").write_text(json.dumps(coco))
    capsys.readouterr()
    assert cli._eval_dataset("ds", _config()) == 1
    assert "unknown category 'coach'" in capsys.readouterr().err
    assert not (out / "valid" / ANNOTATIONS_FILE).exists()

    frames = pd.read_parquet(out / "frames.parquet")
    victim = out / frames["split"].iloc[0] / frames["image"].iloc[0]
    victim.write_bytes(victim.read_bytes() + b"x")
    assert cli._eval_dataset("ds", _config()) == 1
    assert "differs from the frame list" in capsys.readouterr().err


def _config_with_ignore() -> dict[str, Any]:
    raw = _config()
    raw["dataset"]["ignore"] = {"name": "ignore", "splits": ["valid", "test"]}
    return raw


def _add_region(out: Path, split: str) -> None:
    """Draw one ignore region on the first frame of a corrected split."""
    path = out / "corrected" / f"{split}.json"
    coco = json.loads(path.read_text())
    category = next(c["id"] for c in coco["categories"] if c["name"] == "ignore")
    coco["annotations"].append(
        {"id": 999, "image_id": 1, "category_id": category, "bbox": [0.0, 0.0, 160.0, 10.0]}
    )
    path.write_text(json.dumps(coco))


def test_ignore_regions_stay_out_of_the_training_layout(
    footage: Path, detectors: list[FakeDetector], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli._run_dataset("ds", _config_with_ignore()) == 0
    out = footage / "out" / "ds"
    for split in ("train", "valid", "test"):
        # The annotation tool is told about the label, in every split.
        prelabels = json.loads((out / "prelabels" / f"{split}.json").read_text())
        assert [c["name"] for c in prelabels["categories"]] == [*CLASSES, "ignore"]
        _correct(out, split)
    _add_region(out, "valid")
    plain = json.loads((out / "manifest.json").read_text())
    capsys.readouterr()
    assert cli._eval_dataset("ds", _config_with_ignore()) == 0
    assert "test: no ignore region in the file" in capsys.readouterr().out

    for split, n_frames in (("train", 4), ("valid", 2), ("test", 4)):
        coco = json.loads((out / split / ANNOTATIONS_FILE).read_text())
        assert [c["name"] for c in coco["categories"]] == list(CLASSES)
        assert len(coco["annotations"]) == 4 * n_frames - 1
    regions = json.loads((out / "ignore" / "valid.json").read_text())
    assert [c["name"] for c in regions["categories"]] == ["ignore"]
    assert [a["bbox"] for a in regions["annotations"]] == [[0.0, 0.0, 160.0, 10.0]]
    assert json.loads((out / "ignore" / "test.json").read_text())["annotations"] == []
    assert not (out / "ignore" / "train.json").exists()

    labels = pd.read_parquet(out / "labels.parquet")
    assert (labels["class"] == "ignore").sum() == 1 and len(labels) == 4 * 10 - 3 + 1
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["ignore_sha256"]) == {"valid", "test"}
    assert plain["dataset_sha256"] is None and len(manifest["dataset_sha256"]) == 64
    results = pd.read_parquet(footage / "out" / "eval" / f"ds__{SHA[:12]}.parquet")
    valid = results[results["variant"] == "valid"].set_index("metric")["value"]
    # A region is no added box: the correction is counted on the classes alone.
    assert valid["boxes_ignore"] == 1 and valid["added"] == 0 and valid["removed"] == 1

    # Another region is another dataset.
    _add_region(out, "test")
    assert cli._eval_dataset("ds", _config_with_ignore()) == 0
    changed = json.loads((out / "manifest.json").read_text())
    assert changed["dataset_sha256"] != manifest["dataset_sha256"]
    assert changed["labels_sha256"] == manifest["labels_sha256"]


def test_an_ignore_region_in_train_stops_the_eval(
    footage: Path, detectors: list[FakeDetector], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli._run_dataset("ds", _config_with_ignore()) == 0
    out = footage / "out" / "ds"
    for split in ("train", "valid", "test"):
        _correct(out, split)
    _add_region(out, "train")
    capsys.readouterr()
    assert cli._eval_dataset("ds", _config_with_ignore()) == 1
    assert "1 ignore boxes, which only valid, test may carry" in capsys.readouterr().err
    assert json.loads((out / "manifest.json").read_text())["dataset_sha256"] is None


def test_the_dataset_config_of_the_repo_holds_the_frozen_split() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "detector_dataset_s2.yaml").read_text())
    cfg = DatasetRunConfig.from_dict("detector_dataset_s2", raw)
    assert cfg.split_frozen is True
    # Option A of 2026-11-21: Rosenborg in valid and test, an EFL match in test.
    wyscout = {m.folder.removeprefix("wyscout/"): m for m in cfg.matches if "wyscout/" in m.folder}
    held_out = {name: (m.split, cfg.cap(m)) for name, m in wyscout.items() if m.split != "train"}
    assert held_out == {
        "Sverre Nypan vs HamKam 10_11_2024": ("valid", 100),
        "Sverre Nypan vs Kristiansund 01_12_2024": ("test", 100),
        "Sverre Nypan vs Sarpsborg 23_11_2024": ("test", 100),
        "Richard Kone vs Northampton Town 25_01_2025": ("test", 100),
    }
    assert len(wyscout) == 12 and {cfg.cap(m) for m in wyscout.values() if m.split == "train"} == {
        200
    }
    assert [name for name, m in wyscout.items() if m.snow] == [
        "Sverre Nypan vs Sarpsborg 23_11_2024"
    ]
    assert "Rosenborg" not in {m.team for m in wyscout.values() if m.split == "train"}
    # The 19 stream channels: train only, 50 frames each.
    streams = [m for m in cfg.matches if m.folder.startswith("streams/")]
    assert len(streams) == 19 and len(cfg.matches) == 31
    assert {(m.split, cfg.cap(m)) for m in streams} == {("train", 50)}
    assert sum(cfg.cap(m) for m in cfg.matches) == 2950
    assert cfg.classes == CLASSES and cfg.sampling.per_match == 200 and cfg.sampling.stride_s == 1.0
    assert cfg.out_dir == Path("outputs/detector_dataset_s2") and cfg.root == Path(".")
    assert set(cfg.class_names.values()) == {"player", "referee", "ball"}
    assert cfg.ignore_class == "ignore" and cfg.ignore_splits == ("valid", "test")


def test_the_pseudo_labels_of_the_repo_config_are_frozen_as_audited() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "detector_dataset_s2.yaml").read_text())
    cfg = DatasetRunConfig.from_dict("detector_dataset_s2", raw)
    pseudo = cli._pseudo_config(cfg, raw)
    # Frozen by the owner on 2026-11-21 after the audit, values unchanged.
    assert pseudo is not None and pseudo.split == "train" and pseudo.frozen is True
    # The box rule as proposed on 2026-11-21.
    assert pseudo.settings() == {
        "split": "train",
        "score_floor": 0.01,
        "person": {
            "keep_from": 0.5,
            "uncertain_from": 0.25,
            "agree_iou": 0.5,
            "promote_from": 0.5,
            "background_under": 0.1,
        },
        "ball": {"keep_from": 0.5, "uncertain_from": 0.25},
        "merge": {"goalkeeper": "player"},
    }
    # The audit: two frames of each of the 27 train matches; the pass rule as the owner
    # set it on 2026-11-21, before any audit frame was corrected.
    assert pseudo.audit is not None and pseudo.audit.per_match == 2
    assert pseudo.audit.pass_rule == {
        "person_precision": 0.95,
        "person_recall": 0.90,
        "ball_precision": 0.90,
    }
    # The second opinion is S1 of the round, on the same checkpoint.
    r2 = yaml.safe_load((REPO_ROOT / "configs" / "detector_round_r2.yaml").read_text())
    s1 = r2["detector_round"]["systems"]["S1"]
    assert pseudo.second_opinion["weights"] == s1["weights"]
    # The section is not part of what fixes the frame list: a sampled list stays valid.
    without = {**raw, "dataset": {k: v for k, v in raw["dataset"].items() if k != "pseudo_labels"}}
    assert DatasetRunConfig.from_dict("detector_dataset_s2", without).settings() == cfg.settings()


class ScriptedDetector:
    """Boxes ``(class_id, score, x1)`` per call, in frame list order; 10 by 30 px boxes."""

    def __init__(self, per_call: list[list[tuple[int, float, float]]]) -> None:
        self._per_call = per_call
        self.calls = 0

    def detect(self, image: np.ndarray, frame_idx: int) -> Detections:
        boxes = self._per_call[self.calls % len(self._per_call)]
        self.calls += 1
        n = len(boxes)
        return Detections(
            frame_idx=np.full(n, frame_idx, dtype=np.int64),
            bbox_xyxy_px=np.array([[x, 10, x + 10, 40] for _, _, x in boxes], float).reshape(n, 4),
            score=np.array([s for _, s, _ in boxes], dtype=np.float64),
            class_id=np.array([c for c, _, _ in boxes], dtype=np.int64),
        )


def _pseudo_config(frozen: bool = False) -> dict[str, Any]:
    from test_pseudo_labels import pseudo_section

    raw = _config_with_ignore()
    raw["dataset"]["pseudo_labels"] = pseudo_section(frozen=frozen)
    return raw


@pytest.fixture
def teachers(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, ScriptedDetector]]:
    """The 4 train frames of the fixture: 1 clean, 2 an ambiguous player, 3 an uncertain
    ball, 4 clean without a ball."""
    scripted = {
        "soccana": {
            "person": ScriptedDetector(
                [
                    [(0, 0.9, 0), (2, 0.8, 50)],
                    [(0, 0.9, 0), (0, 0.3, 80)],
                    [(0, 0.9, 0)],
                    [(0, 0.9, 0)],
                ]
            ),
            "ball": ScriptedDetector([[(1, 0.8, 100)], [], [(1, 0.4, 100)], [(1, 0.1, 100)]]),
        },
        "second_opinion": {
            "person": ScriptedDetector(
                [
                    [(1, 0.9, 0), (1, 0.7, 50)],
                    [(1, 0.9, 0), (1, 0.3, 80)],
                    [(1, 0.9, 0)],
                    [(1, 0.9, 0)],
                ]
            )
        },
    }
    monkeypatch.setattr(
        cli, "_teacher_detectors", lambda teacher, cfg, pseudo, weights, device: scripted[teacher]
    )
    return scripted


def test_the_teachers_report_without_writing_labels_until_the_values_are_frozen(
    footage: Path,
    detectors: list[FakeDetector],
    teachers: dict[str, dict[str, ScriptedDetector]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli._run_dataset("ds", _pseudo_config()) == 0
    out = footage / "out" / "ds"
    # The teachers see the train frames only.
    assert (
        teachers["soccana"]["person"].calls == 4 and teachers["second_opinion"]["person"].calls == 4
    )
    decisions = pd.read_parquet(out / "pseudo" / "decisions.parquet")
    assert decisions["kept"].tolist() == [True, False, False, True]
    assert decisions["person_ambiguous"].tolist() == [False, True, False, False]
    assert decisions["ball_uncertain"].tolist() == [False, False, True, False]
    scores = pd.read_parquet(out / "pseudo" / "scores.parquet")
    assert scores.groupby("teacher")["n_boxes"].sum().to_dict() == {
        "second_opinion": 6,
        "soccana": 9,
    }
    printed = capsys.readouterr().out
    assert "kept_share" in printed and "not frozen" in printed
    assert "next: correct valid, test" in printed
    assert not (out / "corrected" / "train.json").exists()

    # A second run keeps the teachers' boxes; another teacher setting is refused.
    assert cli._run_dataset("ds", _pseudo_config()) == 0
    assert teachers["soccana"]["person"].calls == 4
    raw = _pseudo_config()
    raw["dataset"]["pseudo_labels"]["teachers"]["second_opinion"]["resolution"] = 704
    assert cli._run_dataset("ds", raw) == 1
    assert "second_opinion" in capsys.readouterr().err
    # The values of the rule are not part of the cache.
    raw = _pseudo_config()
    raw["dataset"]["pseudo_labels"]["person"]["keep_from"] = 0.6
    assert cli._run_dataset("ds", raw) == 0


def test_frozen_pseudo_labels_pass_the_importer_and_leave_dropped_frames_out(
    footage: Path,
    detectors: list[FakeDetector],
    teachers: dict[str, dict[str, ScriptedDetector]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _pseudo_config(frozen=True)
    assert cli._run_dataset("ds", raw) == 0
    out = footage / "out" / "ds"
    frames = pd.read_parquet(out / "frames.parquet")
    train = frames[frames["split"] == "train"]["image"].tolist()
    coco = json.loads((out / "corrected" / "train.json").read_text())
    assert [i["file_name"] for i in coco["images"]] == [train[0], train[3]]
    assert [c["name"] for c in coco["categories"]] == [*CLASSES, "ignore"]
    names = {c["id"]: c["name"] for c in coco["categories"]}
    assert [names[a["category_id"]] for a in coco["annotations"]] == [
        "player",
        "referee",
        "ball",
        "player",
    ]
    dropped = json.loads((out / "corrected" / "train.dropped.json").read_text())
    assert dropped["images"] == [train[1], train[2]]
    assert dropped["reasons"] == {train[1]: ["person_ambiguous"], train[2]: ["ball_uncertain"]}

    # Rerun: the file is kept; a file the teachers did not write is not overwritten.
    assert cli._run_dataset("ds", raw) == 0
    assert "pseudo-labels kept" in capsys.readouterr().out
    other = _pseudo_config(frozen=True)
    other["dataset"]["pseudo_labels"]["ball"]["keep_from"] = 0.9
    assert cli._run_dataset("ds", other) == 1
    assert "move it away" in capsys.readouterr().err

    _correct_with_regions(out, "valid")
    _correct_with_regions(out, "test")
    assert cli._eval_dataset("ds", raw) == 0
    layout = json.loads((out / "train" / ANNOTATIONS_FILE).read_text())
    assert [i["file_name"] for i in layout["images"]] == [train[0], train[3]]
    assert [c["name"] for c in layout["categories"]] == list(CLASSES)
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(manifest["dataset_sha256"]) == 64
    assert manifest["pseudo_labels"]["rule"]["person"]["keep_from"] == 0.5
    assert manifest["pseudo_labels"]["kept"] == 2
    results = pd.read_parquet(footage / "out" / "eval" / f"ds__{SHA[:12]}.parquet")
    numbers = results[results["variant"] == "train"].set_index("metric")["value"]
    assert numbers["frames"] == 2 and numbers["frames_dropped"] == 2
    assert numbers["boxes_player"] == 2 and numbers["boxes_ball"] == 1


def test_only_the_pseudo_labelled_split_may_leave_frames_out(
    footage: Path,
    detectors: list[FakeDetector],
    teachers: dict[str, dict[str, ScriptedDetector]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = _pseudo_config(frozen=True)
    assert cli._run_dataset("ds", raw) == 0
    out = footage / "out" / "ds"
    _correct_with_regions(out, "valid")
    _correct_with_regions(out, "test")
    frames = pd.read_parquet(out / "frames.parquet")
    valid = frames[frames["split"] == "valid"]["image"].tolist()
    (out / "corrected" / "valid.dropped.json").write_text(json.dumps({"images": valid[:1]}))
    capsys.readouterr()
    assert cli._eval_dataset("ds", raw) == 1
    assert "only the pseudo-labelled split" in capsys.readouterr().err
    # A list that names a frame outside the split is refused.
    (out / "corrected" / "valid.dropped.json").unlink()
    (out / "corrected" / "train.dropped.json").write_text(json.dumps({"images": [valid[0]]}))
    assert cli._eval_dataset("ds", raw) == 1
    assert "not in the frame list of train" in capsys.readouterr().err


def test_the_pseudo_labels_never_label_a_split_with_ignore_regions() -> None:
    raw = _pseudo_config()
    raw["dataset"]["pseudo_labels"]["split"] = "valid"
    with pytest.raises(ValueError, match="corrected by hand"):
        cli._run_dataset("ds", raw)


def _correct_with_regions(out: Path, split: str) -> None:
    """Correct an evaluation split by hand and draw its ignore region."""
    _correct(out, split)
    _add_region(out, split)


def _audit_config(**pass_rule: float | None) -> dict[str, Any]:
    from test_pseudo_labels import audit_section

    raw = _pseudo_config()
    raw["dataset"]["pseudo_labels"]["audit"] = audit_section(**pass_rule)
    return raw


def test_the_audit_sample_is_drawn_once_and_scored_only_under_a_pass_rule(
    footage: Path,
    detectors: list[FakeDetector],
    teachers: dict[str, dict[str, ScriptedDetector]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli._run_dataset("ds", _audit_config()) == 0
    out = footage / "out" / "ds"
    audit = out / "audit"
    card = json.loads((audit / "frames.json").read_text())
    assert len(card["images"]) == 2 and card["split"] == "train"
    assert sorted(p.name for p in (audit / "images").iterdir()) == sorted(card["images"])
    pre = json.loads((audit / "prelabels.json").read_text())
    assert [i["file_name"] for i in pre["images"]] == card["images"]
    assert [c["name"] for c in pre["categories"]] == list(CLASSES)
    assert "frames to correct by hand" in capsys.readouterr().out

    # The hand correction is there, the pass rule is not: nothing is scored.
    (audit / "corrected.json").write_text(json.dumps(pre))
    assert cli._run_dataset("ds", _audit_config()) == 0
    assert "audit not scored" in capsys.readouterr().out
    assert not (out / "pseudo" / "audit.parquet").exists()

    # With the pass rule set, the run scores the rule's labels and prints the verdict.
    raw = _audit_config(person_precision=0.9, person_recall=0.9)
    assert cli._run_dataset("ds", raw) == 0
    printed = capsys.readouterr().out
    assert "person_precision" in printed and "person_recall" in printed
    scores = pd.read_parquet(out / "pseudo" / "audit.parquet")
    assert set(scores["frames"]) == {"kept", "all"}

    # The sample is frozen: another seed is refused, an ignore region too.
    other = _audit_config(person_precision=0.9)
    other["dataset"]["pseudo_labels"]["audit"]["seed"] = 8
    assert cli._run_dataset("ds", other) == 1
    assert "frozen" in capsys.readouterr().err
    pre["categories"].append({"id": 9, "name": "ignore"})
    pre["annotations"].append({"id": 999, "image_id": 1, "category_id": 9, "bbox": [0, 0, 9, 9]})
    (audit / "corrected.json").write_text(json.dumps(pre))
    assert cli._run_dataset("ds", raw) == 1
    assert "no ignore regions" in capsys.readouterr().err
