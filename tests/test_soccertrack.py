"""A5, SoccerTrack v2 step 1: alignment of the MOT boxes, the arms and their scoring."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from fake_rfdetr import PERSON, FakeRfDetr
from test_video import _write_video_at

from bfcv import research_cli as cli
from bfcv import soccertrack
from bfcv.eval.results import Revision
from bfcv.interfaces import Detections
from bfcv.soccertrack import (
    PRED_COLUMNS,
    PanoramaDetectionConfig,
    align,
    gsr_feet,
    load_mot,
    read_frames,
    run_arms,
    score_rows,
    taken_boxes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
# Three players walking right, 10 px per frame, feet at y = 30, 40, 50.
FEET_Y = (30.0, 40.0, 50.0)


def _feet(frame: int) -> list[tuple[float, float]]:
    return [(5.0 + 10 * i + frame, y) for i, y in enumerate(FEET_Y)]


def _gsr(path: Path, n_frames: int, shift: int, dx: float = 0.0) -> None:
    """GSR of a half whose frame f shows the players of MOT frame f - 1 - shift, moved
    ``dx`` px to the right."""
    images, annotations = [], []
    for f in range(1, n_frames + 1):
        image_id = f"39{f:06d}"
        images.append({"image_id": image_id, "file_name": f"{f:06d}.jpg"})
        for x, y in _feet(f - 1 - shift):
            annotations.append(
                {"image_id": image_id, "supercategory": "object",
                 "bbox_image": {"x": x + dx - 20, "y": y - 43, "w": 40, "h": 43}}
            )  # fmt: skip
        annotations.append({"image_id": image_id, "supercategory": "pitch", "lines": {}})
    path.write_text(json.dumps({"images": images, "annotations": annotations}))


def _mot(path: Path, n_frames: int) -> None:
    rows = [
        f"{m},{i + 1},{x - 4:.2f},{y - 20:.2f},8.00,20.00,-1,-1,-1,-1"
        for m in range(n_frames)
        for i, (x, y) in enumerate(_feet(m))
    ]
    path.write_text("\n".join(rows) + "\n")


def test_mot_and_gsr_read_as_boxes_and_feet(tmp_path: Path) -> None:
    _mot(tmp_path / "mot.txt", 2)
    mot = load_mot(tmp_path / "mot.txt")
    assert mot.iloc[0].tolist() == [0, 1, 1.0, 10.0, 9.0, 30.0]
    _gsr(tmp_path / "gsr.json", 5, 0)
    feet = gsr_feet(tmp_path / "gsr.json", 3)
    assert sorted(feet["frame"].unique()) == [1, 2, 3]
    assert feet[feet["frame"] == 1][["x_px", "y_px"]].values.tolist() == [
        [5.0, 30.0],
        [15.0, 40.0],
        [25.0, 50.0],
    ]


def test_the_alignment_finds_the_half_and_the_offset(tmp_path: Path) -> None:
    _mot(tmp_path / "mot.txt", 30)
    mot = load_mot(tmp_path / "mot.txt")
    _gsr(tmp_path / "a.json", 60, 3, dx=500)  # the other half: the players elsewhere
    _gsr(tmp_path / "b.json", 60, 3)  # the half the boxes belong to: off by 3
    feet_of = {"1st": gsr_feet(tmp_path / "a.json", 60), "2nd": gsr_feet(tmp_path / "b.json", 60)}
    found = align(mot, feet_of, (-5, 5), 10)
    assert (found.half, found.offset, found.median_px) == ("2nd", 3, 0.0)
    assert found.tried["2nd"][2] == pytest.approx(1.0)  # one frame off: 1 px


def test_read_frames_gives_the_named_frames(tmp_path: Path) -> None:
    _write_video_at(tmp_path / "v.avi", 12, 25.0)
    frames = read_frames(tmp_path / "v.avi", [3, 1, 3])
    assert sorted(frames) == [1, 3] and abs(frames[3].mean() - 20) <= 2
    with pytest.raises(ValueError, match="frames not in the video"):
        read_frames(tmp_path / "v.avi", [20])


def _boxes(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["image", "x1_px", "y1_px", "x2_px", "y2_px"])


def test_scoring_counts_per_arm_and_iou_and_by_height() -> None:
    gt = _boxes([(0, 0, 0, 10, 10), (0, 20, 0, 30, 30), (0, 40, 0, 50, 60), (1, 0, 0, 10, 10)])
    pred = pd.DataFrame(
        [
            ("full", 0, 0, 0, 10, 10, 0.9, 0),  # small box found
            ("full", 0, 100, 0, 110, 10, 0.8, 0),  # a false one
            ("full", 0, 40, 0, 50, 60, 0.5, 2),  # a referee box: not scored
            ("tiles", 0, 0, 0, 10, 10, 0.9, 0),
            ("tiles", 0, 20, 2, 30, 30, 0.9, 0),  # IoU 0.93
            ("tiles", 0, 40, 0, 50, 60, 0.7, 0),
            ("tiles", 1, 0, 0, 10, 12, 0.6, 0),  # IoU 0.83
        ],
        columns=PRED_COLUMNS,
    )
    rows = score_rows(gt, pred, [0.5], 0)
    value = {(r["variant"], r["metric"]): r["value"] for r in rows}
    assert (value[("full iou0.5", "tp")], value[("full iou0.5", "fp")]) == (1, 1)
    assert value[("full iou0.5", "recall")] == 0.25 and value[("full iou0.5", "precision")] == 0.5
    assert value[("tiles iou0.5", "recall")] == 1.0
    # Heights 10, 30, 60, 10: cut at 10 and 30, so the two 10 px boxes form the middle
    # third and the lowest third is empty.
    full = {m: v for (a, m), v in value.items() if a == "full iou0.5" and m.startswith("recall_h")}
    assert sorted(full) == ["recall_h10-30", "recall_h<10", "recall_h>=30"]
    assert np.isnan(full["recall_h<10"])
    assert (full["recall_h10-30"], full["recall_h>=30"]) == (0.5, 0.0)


def test_band_matching_agrees_with_the_counts() -> None:
    gt = _boxes([(0, 0, 0, 10, 10), (0, 2, 0, 12, 10)])
    pred = _boxes([(0, 1, 0, 11, 10)]).assign(score=0.9)
    assert taken_boxes(gt, pred, 0.5).tolist() == [True, False]


def test_run_arms_runs_every_arm_on_every_frame() -> None:
    def one(image: np.ndarray, frame: int) -> Detections:
        return Detections(np.array([frame]), np.array([[1.0, 2.0, 3.0, 4.0]]), np.array([0.5]),
                          np.array([0]))  # fmt: skip

    table = run_arms({5: np.zeros((4, 4, 3)), 1: np.zeros((4, 4, 3))}, {"a": one, "b": one})
    assert table[["arm", "image"]].values.tolist() == [["a", 1], ["a", 5], ["b", 1], ["b", 5]]


def _config(tmp_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_detection.yaml").read_text())
    p = raw["panorama_detection"]
    p["halves"] = [
        {"name": "1st", "video": "a.avi", "gsr": "a.json"},
        {"name": "2nd", "video": "b.avi", "gsr": "b.json"},
    ]
    p["mot"] = "mot.txt"
    p["frames"] = {"first": 0, "last": 20, "every": 10}
    p["alignment"] = {"every": 10, "offsets": [-3, 3], "max_median_px": 20}
    p["out_dir"] = "out/st2"
    raw["score"]["results_dir"] = "out/eval"
    return raw


def test_run_and_eval_on_a_synthetic_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    match = tmp_path / "videos" / "soccertrack_v2" / "117093"
    match.mkdir(parents=True)
    _mot(match / "mot.txt", 21)
    _gsr(match / "a.json", 30, 0, dx=500)
    _gsr(match / "b.json", 30, 2)
    for name in ("a.avi", "b.avi"):
        _write_video_at(match / name, 30, 25.0)
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "video_root", lambda env=None: tmp_path / "videos")
    monkeypatch.setattr(cli, "rfdetr_weights_root", lambda env=None: tmp_path)
    monkeypatch.setattr(cli, "resolve_rfdetr_weights", lambda w, r: tmp_path / w.file)
    monkeypatch.setattr(
        cli,
        "load_rfdetr",
        lambda path, device, resolution: FakeRfDetr(0, 64, 48, boxes=[(PERSON, 1, 10, 9, 30, 0.9)]),
    )
    monkeypatch.setattr(cli, "set_num_threads", lambda n: None)
    monkeypatch.setattr(cli, "git_revision", lambda repo: Revision("c" * 40, False))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "pipeline_rfdetr_s2.yaml").write_text(
        (REPO_ROOT / "configs" / "pipeline_rfdetr_s2.yaml").read_text()
    )
    raw = _config(tmp_path)
    raw["panorama_detection"]["tiles"] = {"tile_px": 32, "overlap": 0.12, "nms_iou": 0.7}
    cfg = PanoramaDetectionConfig.from_dict("st2", raw)

    assert cli._eval_panorama_detection(cfg) == 1  # nothing to score yet
    assert cli._run_panorama_detection(cfg) == 0
    out = capsys.readouterr().out
    assert "MOT frame m is video frame m + 1 + 2 of the 2nd half, median foot distance 0.0" in out
    alignment = json.loads((tmp_path / "out" / "st2" / "alignment.json").read_text())
    assert (alignment["half"], alignment["offset"]) == ("2nd", 2)
    pred = pd.read_parquet(tmp_path / "out" / "st2" / "predictions.parquet")
    assert set(pred["arm"]) == {"full", "tiles"} and sorted(pred["image"].unique()) == [0, 10, 20]

    assert cli._eval_panorama_detection(cfg) == 0
    out = capsys.readouterr().out
    assert "3 frames, 9 MOT boxes" in out
    results = pd.read_parquet(tmp_path / "out" / "eval" / f"st2__{'c' * 12}.parquet")
    assert {"full iou0.5", "tiles iou0.3"} <= set(results["variant"])

    raw["panorama_detection"]["alignment"]["max_median_px"] = -1
    assert cli._run_panorama_detection(PanoramaDetectionConfig.from_dict("st2", raw)) == 1
    assert "no half and offset" in capsys.readouterr().err


def test_the_timing_slope_finds_how_many_frames_the_video_lags() -> None:
    speeds = (-2.0, 0.0, 1.0, 3.0)
    rows = [
        (m, i + 1, 100 * i + v * m - 4, 0.0, 100 * i + v * m + 4, 20.0)
        for m in range(0, 40)
        for i, v in enumerate(speeds)
    ]
    mot = pd.DataFrame(rows, columns=["mot_frame", "track_id", "x1_px", "y1_px", "x2_px", "y2_px"])
    # The video shows each player 3 frames later than the MOT box of the same frame.
    pred = mot[mot["mot_frame"].isin([10, 20, 30])].copy()
    shift = np.array([speeds[t - 1] * 3 for t in pred["track_id"]])
    pred = pred.assign(x1_px=pred["x1_px"] + shift, x2_px=pred["x2_px"] + shift)
    pred = pred.rename(columns={"mot_frame": "image"}).assign(arm="tiles", score=0.9, class_id=0)
    pairs = soccertrack.timing_pairs(mot, pred[PRED_COLUMNS], 30, 2)
    assert len(pairs) == 12 and sorted(pairs["speed_px"].unique()) == list(speeds)
    assert soccertrack.timing_slope(pairs, "gap_px", "speed_px") == pytest.approx(3.0)
    assert np.isnan(soccertrack.timing_slope(pairs[pairs["track_id"] == 3], "gap_px", "speed_px"))
    # Boxes without the speed span, and pairs over the distance, are left out.
    assert soccertrack.timing_pairs(mot, pred[PRED_COLUMNS], 0.0, 2).empty
    assert (
        soccertrack.timing_pairs(mot, pred[PRED_COLUMNS], 30, 15)["mot_frame"].tolist() == [20] * 4
    )


def test_step_1b_corrects_the_offset_before_the_scored_frames_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    match = tmp_path / "videos" / "soccertrack_v2" / "117093"
    match.mkdir(parents=True)
    _mot(match / "mot.txt", 21)
    _gsr(match / "a.json", 30, 0, dx=500)
    _gsr(match / "b.json", 30, 2)
    for name in ("a.avi", "b.avi"):
        _write_video_at(match / name, 30, 25.0)
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "video_root", lambda env=None: tmp_path / "videos")
    monkeypatch.setattr(cli, "rfdetr_weights_root", lambda env=None: tmp_path)
    monkeypatch.setattr(cli, "resolve_rfdetr_weights", lambda w, r: tmp_path / w.file)
    monkeypatch.setattr(
        cli,
        "load_rfdetr",
        lambda path, device, resolution: FakeRfDetr(0, 64, 48, boxes=[(PERSON, 1, 10, 9, 30, 0.9)]),
    )
    monkeypatch.setattr(cli, "set_num_threads", lambda n: None)
    read: list[list[int]] = []
    real_read = soccertrack.read_frames

    def reading(path: Path, frames: list[int]) -> Any:
        read.append(sorted(frames))
        return real_read(path, frames)

    monkeypatch.setattr(soccertrack, "read_frames", reading)
    monkeypatch.setattr(soccertrack, "timing_slope", lambda pairs, gap, speed: 2.4)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "pipeline_rfdetr_s2.yaml").write_text(
        (REPO_ROOT / "configs" / "pipeline_rfdetr_s2.yaml").read_text()
    )
    raw = _config(tmp_path)
    raw["panorama_detection"]["tiles"] = {"tile_px": 32, "overlap": 0.12, "nms_iou": 0.7}
    shipped = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_detection_1b.yaml").read_text())
    by_detections = shipped["panorama_detection"]["alignment"]["by_detections"]
    raw["panorama_detection"]["alignment"]["by_detections"] = by_detections | {
        "frames": {"first": 5, "last": 15, "every": 10},
        "min_pairs": 1,
    }
    cfg = PanoramaDetectionConfig.from_dict("st2_1b", raw)
    assert cfg.refine is not None and cfg.refine.frames == (5, 15)

    assert cli._run_panorama_detection(cfg) == 0
    assert "slope 2.40 frames: MOT frame m is video frame m + 1 + 0" in capsys.readouterr().out
    alignment = json.loads((tmp_path / "out" / "st2" / "alignment.json").read_text())
    assert (alignment["gsr_offset"], alignment["offset"], alignment["pairs"]) == (2, 0, 6)
    assert read == [[8, 18], [1, 11, 21]]  # calibration frames at the GSR offset, then d = 0
    assert (tmp_path / "out" / "st2" / "refine_predictions.parquet").is_file()

    raw["panorama_detection"]["alignment"]["by_detections"]["min_pairs"] = 100
    assert cli._run_panorama_detection(PanoramaDetectionConfig.from_dict("st2_1b", raw)) == 1
    assert "under 100 pairs" in capsys.readouterr().err
