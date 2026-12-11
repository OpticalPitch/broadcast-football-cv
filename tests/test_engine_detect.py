"""The detection stage and its benchmark (bfcv.engine.detect, bfcv.engine.bench_detection):
arm parameters, kept boxes, shot ids, the stage on a synthetic video with a stand-in
detector, the GSR truth, leave-one-game-out thresholds, metrics and the prediction cache."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
from test_engine_ingest_shots import GREEN_PARAMS, write_segments
from test_engine_run import VIDEO, WEIGHTS_SHA, write_registry

from bfcv import registry
from bfcv.engine import bench_detection as bench
from bfcv.engine import detect, schema
from bfcv.engine.__main__ import load_bench_config
from bfcv.engine.run import EngineConfig, EngineError, available_stages, plan_stages, run_engine
from bfcv.eval.detection import gt_found
from bfcv.eval.results import Revision
from bfcv.interfaces import Detections

REVISION = Revision(commit="0" * 40, dirty=False)
ROOT = Path(__file__).resolve().parents[1]

RFDETR_ARM: dict[str, Any] = {
    "backend": "rfdetr",
    "weights": "$RFDETR_WEIGHTS_DIR/model.pth",
    "sha256": WEIGHTS_SHA,
    "class_names": {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"},
    "score_floor": 0.05,
    "resolution": 1120,
    "agnostic_nms_iou": 0.7,
}
ULTRALYTICS_ARM: dict[str, Any] = {
    "backend": "ultralytics",
    "weights": "~/w/best.pt",
    "sha256": WEIGHTS_SHA,
    "class_names": {0: "player", 1: "ball", 2: "referee"},
    "score_floor": 0.01,
    "imgsz": 1280,
    "passes": [
        {"classes": [0, 2], "augment": True, "agnostic_nms": True},
        {"classes": [1], "augment": False, "agnostic_nms": False},
    ],
}


def dets(boxes: list[list[float]], scores: list[float], classes: list[int]) -> Detections:
    return Detections(
        frame_idx=np.zeros(len(boxes), dtype=np.int64),
        bbox_xyxy_px=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
        score=np.asarray(scores, dtype=np.float64),
        class_id=np.asarray(classes, dtype=np.int64),
    )


# Arm parameters ------------------------------------------------------------------------


def test_both_backends_parse() -> None:
    arm = detect.Arm.from_dict(RFDETR_ARM)
    assert arm.class_names[3] == "ball" and arm.resolution == 1120
    yolo = detect.Arm.from_dict(ULTRALYTICS_ARM)
    assert [p.classes for p in yolo.ultralytics_passes()] == [(0, 2), (1,)]


def test_one_pass_over_every_class_when_none_is_set() -> None:
    arm = detect.Arm.from_dict({**ULTRALYTICS_ARM, "passes": None})
    assert arm.ultralytics_passes() == (detect.UltralyticsPass((0, 1, 2), False, False),)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"colour": 1}, "unknown keys"),
        ({"backend": "yolo"}, "backend must be"),
        ({"imgsz": 640}, "do not apply to backend rfdetr"),
        ({"sha256": "xyz"}, "64 hex"),
        ({"class_names": {0: "person"}}, "not in"),
        ({"score_floor": 1.0}, "score_floor"),
        ({"agnostic_nms_iou": 0}, "agnostic_nms_iou"),
    ],
)
def test_bad_rfdetr_arms_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        detect.Arm.from_dict({**RFDETR_ARM, **change})


def test_bad_ultralytics_arms_are_refused() -> None:
    no_size = {k: v for k, v in ULTRALYTICS_ARM.items() if k != "imgsz"}
    with pytest.raises(EngineError, match="imgsz is required"):
        detect.Arm.from_dict(no_size)
    unmapped = [{"classes": [5], "augment": False, "agnostic_nms": False}]
    with pytest.raises(EngineError, match="mapped in class_names"):
        detect.Arm.from_dict({**ULTRALYTICS_ARM, "passes": unmapped})
    with pytest.raises(EngineError, match="exactly the keys"):
        detect.Arm.from_dict({**ULTRALYTICS_ARM, "passes": [{"classes": [0]}]})


def test_the_stage_checks_its_parameters_and_gates_its_weights() -> None:
    with pytest.raises(EngineError, match="arm is required"):
        detect.check_params({})
    with pytest.raises(EngineError, match="reader"):
        detect.check_params({"arm": RFDETR_ARM, "reader": "fast"})
    assert detect.weights({"arm": {**RFDETR_ARM, "sha256": "AB" * 32}}) == ("ab" * 32,)


def test_weights_paths_expand_variables_and_check_the_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.pth"
    path.write_bytes(b"weights")
    monkeypatch.setenv("RFDETR_WEIGHTS_DIR", str(tmp_path))
    arm = detect.Arm.from_dict({**RFDETR_ARM, "sha256": registry.file_sha256(path)})
    assert detect.weights_path(arm) == path
    with pytest.raises(registry.RegistryError, match="SHA-256"):
        detect.weights_path(detect.Arm.from_dict(RFDETR_ARM))
    monkeypatch.delenv("RFDETR_WEIGHTS_DIR")
    with pytest.raises(EngineError, match="unset variable"):
        detect.weights_path(arm)


# Kept boxes, shots, the table --------------------------------------------------------------


def test_frame_boxes_keep_mapped_classes_over_the_floor_best_first() -> None:
    found = dets(
        [[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3], [3, 3, 4, 4]],
        [0.3, 0.9, 0.02, 0.8],
        [0, 3, 0, 9],
    )
    kept = detect.frame_boxes(found, {0: "player", 3: "ball"}, 0.05)
    assert kept.cls == ["ball", "player"]
    assert kept.scores.tolist() == [0.9, 0.3]
    assert kept.boxes.tolist() == [[1, 1, 2, 2], [0, 0, 1, 1]]


def test_every_frame_takes_its_shot() -> None:
    frames = pd.DataFrame({"frame": [1, 2, 3, 4]})
    shots = pd.DataFrame({"shot_id": [0, 1], "first_frame": [1, 3], "last_frame": [2, 4]})
    assert detect.shot_of_frames(frames, shots).tolist() == [0, 0, 1, 1]
    with pytest.raises(EngineError, match="without a shot"):
        detect.shot_of_frames(frames, shots.iloc[:1])


def test_the_table_meets_its_contract() -> None:
    frames = pd.DataFrame({"frame": [1, 2], "source_frame": [0, 2], "t_s": [0.0, 0.08]})
    kept = detect.frame_boxes(
        dets([[0, 0, 5, 9], [1, 1, 2, 2]], [0.5, 0.7], [0, 3]), RFDETR_ARM["class_names"], 0.05
    )
    empty = detect.frame_boxes(dets([], [], []), RFDETR_ARM["class_names"], 0.05)
    table = detect.detections_table("r", frames, [0, 1], [kept, empty], WEIGHTS_SHA)
    schema.validate("detections", table)
    assert table["det_id"].tolist() == [0, 1]
    assert table["cls"].tolist() == ["ball", "player"]
    none = detect.detections_table("r", frames, [0, 1], [empty, empty], WEIGHTS_SHA)
    schema.validate("detections", none)
    assert none.empty


# The stage on a synthetic video ------------------------------------------------------------


class FakeDetector:
    """A player box whose score is the frame's mean red level, and a ball box."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, image: np.ndarray) -> Detections:
        self.calls += 1
        red = float(image[..., 2].mean()) / 255
        return dets([[1, 2, 10, 30], [20, 20, 23, 23]], [red, 0.6], [0, 3])


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    workspace, videos = tmp_path / "ws", tmp_path / "videos"
    write_segments(videos / VIDEO)
    write_registry(workspace / registry.REGISTRY_DIR)
    fake = FakeDetector()
    monkeypatch.setattr(detect, "build_detector", lambda arm, device: fake)
    return {"workspace": workspace, "videos": videos, "fake": fake}


def run(ws: dict[str, Any], arm: dict[str, Any]):
    stages = {"ingest": {}, "shots": GREEN_PARAMS, "detect": {"arm": arm}}
    cfg = EngineConfig.from_dict("synthetic", {"video": VIDEO, "stages": stages})
    return run_engine(cfg, ws["workspace"], ws["videos"], available_stages(), REVISION)


def test_the_stage_is_registered() -> None:
    assert available_stages()["detect"] is detect.DETECT


def test_detections_cover_every_frame_with_its_shot(ws: dict[str, Any]) -> None:
    result = run(ws, RFDETR_ARM)
    table = schema.read_table("detections", result.run_dir / "detect")
    frames = schema.read_table("frames", result.run_dir / "ingest")
    # Green, red, green shots: a player box only where the red level clears the floor.
    red = table[table["cls"] == "player"]
    assert sorted(red["frame"]) == list(range(21, 36))
    assert set(red["shot_id"]) == {1}
    balls = table[table["cls"] == "ball"]
    assert balls["frame"].tolist() == frames["frame"].tolist()
    assert set(balls["source_frame"]) == set(frames["source_frame"])
    # In a red frame the player box (0.78) outranks the ball (0.6).
    first = table[table["frame"] == 21].sort_values("det_id")
    assert first["cls"].tolist() == ["player", "ball"]
    assert set(table["detector_sha"]) == {WEIGHTS_SHA}
    card = json.loads((result.run_dir / "run.json").read_text())
    assert [w["weights_id"] for w in card["registry"]["weights"]] == ["test_detector"]


def test_a_changed_floor_reruns_detection_only(ws: dict[str, Any]) -> None:
    run(ws, RFDETR_ARM)
    calls = ws["fake"].calls
    result = run(ws, {**RFDETR_ARM, "score_floor": 0.7})
    assert [r.cache_hit for r in result.stages] == [True, True, False]
    assert ws["fake"].calls == 2 * calls
    table = schema.read_table("detections", result.run_dir / "detect")
    assert set(table["cls"]) == {"player"}


def test_unregistered_weights_stop_the_run(ws: dict[str, Any]) -> None:
    with pytest.raises(registry.RegistryError, match="no row in the weights registry"):
        run(ws, {**RFDETR_ARM, "sha256": "cd" * 32})
    assert ws["fake"].calls == 0


def test_both_readers_give_the_same_frames(tmp_path: Path) -> None:
    path = tmp_path / VIDEO
    write_segments(path)
    wanted = [0, 2, 39, 40, 118]
    seq = list(detect.read_frames(path, wanted, "sequential"))
    seek = list(detect.read_frames(path, wanted, "seek"))
    assert len(seq) == len(seek) == len(wanted)
    assert all(np.array_equal(a, b) for a, b in zip(seq, seek, strict=True))


def test_detection_needs_ingest_and_shots_first() -> None:
    cfg = EngineConfig.from_dict("x", {"video": VIDEO, "stages": {"detect": {"arm": RFDETR_ARM}}})
    with pytest.raises(EngineError, match="needs"):
        plan_stages(cfg, available_stages())


# Matching helper -------------------------------------------------------------------------


def test_gt_found_marks_the_boxes_a_prediction_takes() -> None:
    gt = pd.DataFrame(
        {
            "image": ["a", "a", "b"],
            "x1_px": [0, 50, 0],
            "y1_px": [0, 0, 0],
            "x2_px": [10, 60, 10],
            "y2_px": [10, 10, 10],
        }
    )
    pred = pd.DataFrame(
        {
            "image": ["a", "b", "b"],
            "score": [0.9, 0.2, 0.8],
            "x1_px": [50, 0, 30],
            "y1_px": [0, 0, 30],
            "x2_px": [60, 10, 40],
            "y2_px": [10, 10, 40],
        }
    )
    assert gt_found(gt, pred, 0.5, 0.5).tolist() == [False, True, False]
    assert gt_found(gt, pred, 0.5, 0.1).tolist() == [False, True, True]


# Benchmark: GSR truth, thresholds, metrics, cache -------------------------------------------

PERSON_BOX = (100, 100, 30, 80)  # x, y, w, h
BALL_BOX = (400, 300, 10, 10)


def gsr_clip(root: Path, clip: str, game: str, n_frames: int, other: bool = False) -> None:
    clip_dir = root / clip
    (clip_dir / "img1").mkdir(parents=True)
    images, annotations = [], []
    for f in range(1, n_frames + 1):
        image_id = f"{game}{clip[-3:]}{f:06d}"
        cv2.imwrite(str(clip_dir / "img1" / f"{f:06d}.jpg"), np.zeros((540, 960, 3), np.uint8))
        images.append({"image_id": image_id, "file_name": f"{f:06d}.jpg", "is_labeled": f != 2})
        boxes = [(1, PERSON_BOX), (4, BALL_BOX)] + ([(7, (700, 100, 40, 80))] if other else [])
        for category, (x, y, w, h) in boxes:
            annotations.append(
                {
                    "image_id": image_id,
                    "category_id": category,
                    "bbox_image": {"x": x, "y": y, "w": w, "h": h},
                }
            )
    labels = {"info": {"game_id": game}, "images": images, "annotations": annotations}
    (clip_dir / "Labels-GameState.json").write_text(json.dumps(labels))


def test_clip_truth_samples_labelled_frames_and_maps_classes(tmp_path: Path) -> None:
    gsr_clip(tmp_path, "SNGS-001", "7", 6, other=True)
    truth = bench.load_truth(tmp_path, 2)
    # Frames 1, 3, 5: frame 3 is the step after 1; frame 2 is not labelled anyway.
    assert truth.frames["frame"].tolist() == [1, 3, 5]
    assert set(truth.frames["game"]) == {"7"}
    assert truth.boxes["class"].value_counts().to_dict() == {"player": 3, "ball": 3, "other": 3}
    first = truth.boxes[(truth.boxes["frame"] == 1) & (truth.boxes["class"] == "player")]
    assert first[["x1_px", "y1_px", "x2_px", "y2_px"]].values.tolist() == [[100, 100, 130, 180]]


def bench_cfg(**change: Any) -> bench.BenchConfig:
    raw = yaml_bench()
    raw.update(change)
    return bench.BenchConfig.from_dict("bench_test", raw)


def yaml_bench() -> dict[str, Any]:
    return {
        "dataset": "gamestate-2024/valid",
        "frame_step": 1,
        "registry_dir": "data/registry",
        "out_dir": "outputs/bench",
        "results_dir": "outputs/eval",
        "device": "cpu",
        "match_iou": 0.5,
        "ignore_min_share": 0.5,
        "ball": {"radius_diameters": 1.0, "size_bins_px": [8, 12, 20]},
        "person_height_bins_px": [50, 100],
        "grid": {"lo": 0.1, "hi": 0.9, "step": 0.1},
        "arms": {"A": RFDETR_ARM},
    }


def truth_of(games: dict[str, int]) -> bench.Truth:
    """One frame per entry; each frame has one person and one ball box."""
    frames, boxes = [], []
    for image, game in ((f"{g}/{i}", g) for g, n in games.items() for i in range(n)):
        frames.append([image, game, image.split("/")[0], 1, ""])
        x, y, w, h = PERSON_BOX
        boxes.append([image, game, "c", 1, "player", x, y, x + w, y + h])
        x, y, w, h = BALL_BOX
        boxes.append([image, game, "c", 1, "ball", x, y, x + w, y + h])
    return bench.Truth(
        pd.DataFrame(frames, columns=["image", "game", "clip", "frame", "path"]),
        pd.DataFrame(boxes, columns=bench.TRUTH_COLUMNS),
    )


def pred_rows(rows: list[tuple[str, str, float, tuple[float, ...]]]) -> pd.DataFrame:
    return pd.DataFrame(
        [[image, cls, score, *box] for image, cls, score, box in rows], columns=bench.PRED_COLUMNS
    )


def test_a_perfect_arm_scores_one() -> None:
    truth = truth_of({"1": 2, "2": 2})
    person = (100, 100, 130, 180)
    ball = (401, 301, 411, 311)
    pred = pred_rows(
        [(img, "player", 0.9, person) for img in truth.frames["image"]]
        + [(img, "ball", 0.8, ball) for img in truth.frames["image"]]
    )
    metrics = bench.arm_metrics(bench_cfg(), detect.Arm.from_dict(RFDETR_ARM), truth, pred)
    pooled = metrics["pooled"]
    for name in (
        "ap50_person",
        "person_recall",
        "person_precision",
        "player_recall",
        "ball_recall",
        "ball_precision",
        "person_recall_h50-99px",
    ):
        assert pooled[name] == pytest.approx(1.0), name
    assert np.isnan(pooled["person_recall_h<50px"])
    assert pooled["n_ball_8-11px"] == 4
    assert set(metrics) == {"1", "2", "pooled"}


def test_thresholds_leave_the_scored_game_out() -> None:
    # Game 1's true box scores 0.35 with a false box at 0.25; game 2's true box 0.85 with
    # a false box at 0.75. Chosen on the other game: 0.8 for game 1 (misses its box),
    # 0.3 for game 2 (takes its false box too).
    truth = truth_of({"1": 1, "2": 1})
    person, wrong = (100, 100, 130, 180), (600, 100, 630, 180)
    pred = pred_rows(
        [
            ("1/0", "player", 0.35, person),
            ("1/0", "player", 0.25, wrong),
            ("2/0", "player", 0.85, person),
            ("2/0", "player", 0.75, wrong),
        ]
    )
    cfg = bench_cfg()
    chosen = bench.logo_thresholds(cfg, truth, pred)
    assert chosen["1"]["person"] == pytest.approx(0.8)
    assert chosen["2"]["person"] == pytest.approx(0.3)
    metrics = bench.arm_metrics(cfg, detect.Arm.from_dict(RFDETR_ARM), truth, pred)
    assert metrics["1"]["person_recall"] == 0
    assert metrics["2"]["person_precision"] == 0.5
    assert metrics["pooled"]["person_recall"] == 0.5


def test_an_unmatched_box_in_an_other_region_is_ignored() -> None:
    truth = truth_of({"1": 1, "2": 1})
    region = pd.DataFrame(
        [["1/0", "1", "c", 1, "other", 600, 100, 640, 180]], columns=bench.TRUTH_COLUMNS
    )
    truth = bench.Truth(truth.frames, pd.concat([truth.boxes, region], ignore_index=True))
    person, staff = (100, 100, 130, 180), (602, 102, 636, 178)
    pred = pred_rows(
        [
            ("1/0", "player", 0.9, person),
            ("1/0", "player", 0.9, staff),
            ("2/0", "player", 0.9, person),
        ]
    )
    pooled = bench.arm_metrics(bench_cfg(), detect.Arm.from_dict(RFDETR_ARM), truth, pred)
    assert pooled["pooled"]["person_precision"] == 1.0


def test_the_committed_bench_config_parses() -> None:
    cfg = load_bench_config(str(ROOT / "configs" / "bench_detection.yaml"), ROOT)
    assert sorted(cfg.arms) == ["S0", "S1", "S2", "T2"]
    assert cfg.grid[0] == 0.05 and cfg.grid[-1] == 0.95 and len(cfg.grid) == 91


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"colour": 1}, "unknown keys"),
        ({"grid": {"lo": 0.5, "hi": 0.1, "step": 0.1}}, "grid must"),
        ({"ball": {"radius_diameters": 1}}, "ball needs"),
        ({"arms": {}}, "at least one arm"),
        ({"frame_step": 0}, "frame_step"),
    ],
)
def test_bad_bench_configs_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        bench_cfg(**change)


@pytest.fixture
def gsr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    workspace, gsr_dir = tmp_path / "ws", tmp_path / "gsr"
    split = gsr_dir / "gamestate-2024" / "valid"
    gsr_clip(split, "SNGS-001", "1", 3)
    gsr_clip(split, "SNGS-002", "2", 3)
    write_registry(workspace / registry.REGISTRY_DIR)
    with (workspace / registry.REGISTRY_DIR / registry.FOOTAGE_FILE).open("a", newline="") as f:
        row = {c: "" for c in registry.footage_columns()}
        row.update(
            source_id="gsr_valid",
            root="SOCCERNET_LOCAL_DIR",
            local_path="gamestate-2024/valid",
            camera_type="broadcast",
            analysis="owner-research-decision",
            training="no",
            redistribution="no",
            permission_evidence="test fixture",
        )
        csv.DictWriter(f, fieldnames=registry.footage_columns()).writerow(row)
    calls: list[str] = []

    def build(arm: detect.Arm, device: str) -> Any:
        calls.append(arm.sha256)
        x, y, w, h = PERSON_BOX
        return lambda image: dets([[x, y, x + w, y + h]], [0.9], [0])

    monkeypatch.setattr(detect, "build_detector", build)
    return {"workspace": workspace, "gsr": gsr_dir, "calls": calls}


def test_the_bench_predicts_once_and_scores_when_every_arm_has_boxes(
    gsr: dict[str, Any],
) -> None:
    cfg = bench_cfg(arms={"A": RFDETR_ARM, "B": {**RFDETR_ARM, "score_floor": 0.5}})
    first = bench.run_bench(cfg, gsr["workspace"], gsr["gsr"], REVISION, ["A"], log=lambda _: None)
    assert first.ran == ("A",) and first.missing == ("B",) and first.results is None
    done = bench.run_bench(cfg, gsr["workspace"], gsr["gsr"], REVISION, log=lambda _: None)
    assert done.ran == ("B",) and done.missing == ()
    assert len(gsr["calls"]) == 2
    results = pd.read_parquet(done.results)
    pooled = results[results["variant"] == "A/pooled"].set_index("metric")["value"]
    assert pooled["person_recall"] == 1.0 and pooled["n_frames"] == 4
    assert pooled["ball_recall"] == 0.0
    card = json.loads((gsr["workspace"] / cfg.out_dir / "bench.json").read_text())
    assert card["registry"]["footage"][0]["source_id"] == "gsr_valid"
    table = bench.summary_table(done.rows)
    assert list(table.index) == ["A", "B"]
    again = bench.run_bench(cfg, gsr["workspace"], gsr["gsr"], REVISION, log=lambda _: None)
    assert again.ran == () and len(gsr["calls"]) == 2


def test_the_bench_gate_refuses_unregistered_weights(gsr: dict[str, Any]) -> None:
    cfg = bench_cfg(arms={"A": {**RFDETR_ARM, "sha256": "cd" * 32}})
    with pytest.raises(registry.RegistryError, match="no row in the weights registry"):
        bench.run_bench(cfg, gsr["workspace"], gsr["gsr"], REVISION, log=lambda _: None)
    assert gsr["calls"] == []


def test_the_bench_refuses_an_unknown_arm(gsr: dict[str, Any]) -> None:
    with pytest.raises(EngineError, match="unknown arms"):
        bench.run_bench(bench_cfg(), gsr["workspace"], gsr["gsr"], REVISION, ["Z"])
