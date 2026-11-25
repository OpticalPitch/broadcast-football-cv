"""A5, SoccerTrack v2 step 2: the released calibration, its keypoint correction, the GSR
positions and the scoring of detected feet on the pitch."""

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest

from bfcv.soccertrack import timing_slope
from bfcv.soccertrack_positions import (
    GSR_COLUMNS,
    FisheyeCalibration,
    calibration_arms,
    gsr_frame_count,
    gsr_positions,
    gsr_velocity,
    keypoint_corrected,
    keypoint_errors,
    load_keypoints,
    load_released,
    match_frame,
    position_pairs,
    position_score_rows,
    scored_frames,
    third_labels,
    timing_gaps,
)

# A fisheye camera, and a homography of 10 px per metre plus a shift: pitch (x, y) m is
# pixel (10 x + 20, 10 y + 30) of the undistorted image.
K = np.array([[500.0, 0.0, 600.0], [0.0, 500.0, 400.0], [0.0, 0.0, 1.0]])
D = np.array([[-0.05], [0.02], [0.0], [0.0]])
H = np.array([[10.0, 0.0, 20.0], [0.0, 10.0, 30.0], [0.0, 0.0, 1.0]])


def _video_px(pitch: np.ndarray) -> np.ndarray:
    """Video pixels of pitch points: the homography, then the fisheye distortion."""
    pitch = np.asarray(pitch, dtype=np.float64).reshape(-1, 2)
    undistorted = np.c_[10 * pitch[:, 0] + 20, 10 * pitch[:, 1] + 30]
    normalised = (undistorted - K[:2, 2]) / K[0, 0]
    return cv2.fisheye.distortPoints(normalised.reshape(-1, 1, 2), K, D).reshape(-1, 2)


def _calibration(tmp_path: Path) -> tuple[Path, Path, Path]:
    intrinsics, homography, keypoints = (
        tmp_path / "intrinsics.npz",
        tmp_path / "h.npy",
        tmp_path / "keypoints.json",
    )
    # rvecs as the released file has it: a pickled object array that must never be loaded.
    rvecs = np.empty(2, dtype=object)
    rvecs[:] = [np.zeros(3), np.ones(3)]
    np.savez(intrinsics, K=K, D=D, Knew=K, rvecs=rvecs, rms=np.float64(1.0))
    np.save(homography, H)
    grid = [(x, y) for x in (0.0, 30.0, 52.5, 75.0, 105.0) for y in (0.0, 20.0, 48.0, 68.0)]
    # The keypoints sit 1 m further right in x than the released mapping puts them.
    keypoints.write_text(
        json.dumps({f"({x:g},{y:g})": _video_px([x - 1, y])[0].tolist() for x, y in grid})
    )
    return intrinsics, homography, keypoints


def test_the_released_calibration_maps_pixels_to_the_pitch(tmp_path: Path) -> None:
    intrinsics, homography, _ = _calibration(tmp_path)
    released = load_released(intrinsics, homography)
    assert isinstance(released, FisheyeCalibration)
    pitch = released.to_pitch(_video_px([[0.0, 0.0], [105.0, 68.0]]))
    np.testing.assert_allclose(pitch, [[0.0, 0.0], [105.0, 68.0]], atol=1e-6)
    assert released.to_pitch(np.zeros((0, 2))).shape == (0, 2)


def test_the_keypoint_arm_corrects_the_released_mapping(tmp_path: Path) -> None:
    intrinsics, homography, keypoints = _calibration(tmp_path)
    pitch, px = load_keypoints(keypoints)
    assert pitch.shape == px.shape == (20, 2) and pitch[1].tolist() == [0.0, 20.0]
    arms = calibration_arms(intrinsics, homography, keypoints, 0.0)
    errors = keypoint_errors(arms, keypoints)
    np.testing.assert_allclose(errors["released"], 1.0, atol=1e-6)
    np.testing.assert_allclose(errors["keypoints"], 0.0, atol=1e-6)
    # Between the keypoints too: the residual is a constant shift.
    between = arms["keypoints"](_video_px([40.0, 33.0]))
    np.testing.assert_allclose(between, [[41.0, 33.0]], atol=1e-6)
    corrected = keypoint_corrected(arms["released"], pitch, px, 0.0)
    assert corrected.to_pitch(np.zeros((0, 2))).shape == (0, 2)


def _labels(n_frames: int) -> dict[str, Any]:
    images, annotations = [], []
    for f in range(1, n_frames + 1):
        image_id = f"39{f:06d}"
        images.append({"image_id": image_id, "file_name": f"{f:06d}.jpg"})
        for track, role, x in (
            (1, "player", -52.5 + f),
            (2, "goalkeeper", 50.0),
            (3, "referee", 0.0),
        ):
            annotations.append(
                {"image_id": image_id, "supercategory": "object", "track_id": track,
                 "attributes": {"role": role},
                 "bbox_pitch": {"x_bottom_middle": x, "y_bottom_middle": -34.0 + f}}
            )  # fmt: skip
        annotations.append({"image_id": image_id, "supercategory": "pitch", "lines": {}})
    return {"images": images, "annotations": annotations}


def test_gsr_positions_move_to_the_corner_origin() -> None:
    labels = _labels(12)
    assert gsr_frame_count(labels) == 12
    gsr = gsr_positions(labels, "1st", [2, 5], ("player", "goalkeeper"))
    assert list(gsr.columns) == GSR_COLUMNS
    assert gsr.values.tolist() == [
        ["1st", 2, 1, "player", 2.0, 2.0],
        ["1st", 2, 2, "goalkeeper", 102.5, 2.0],
        ["1st", 5, 1, "player", 5.0, 5.0],
        ["1st", 5, 2, "goalkeeper", 102.5, 5.0],
    ]
    assert scored_frames(67_625, 1000, 5) == list(range(1000, 67_001, 1000))
    assert len(scored_frames(70_475, 1000, 5)) == 70


def test_matching_is_one_to_one_and_drops_far_pairs() -> None:
    # Greedy would give det 0 to gt 0 (1.0 m) and leave det 1 at 2.9 m from gt 1 unmatched
    # under 2.5 m; the least total distance pairs det 0 with gt 1 and det 1 with gt 0.
    det = np.array([[10.0, 10.0], [8.5, 10.0]])
    gt = np.array([[9.0, 10.0], [11.0, 10.0]])
    pairs = match_frame(det, gt, 2.5)
    assert sorted(pairs) == [(0, 1, 1.0), (1, 0, 0.5)]
    assert match_frame(det, gt, 0.4) == []
    assert match_frame(np.zeros((0, 2)), gt, 3.0) == []


def _gsr(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=GSR_COLUMNS)


def test_position_pairs_and_their_scores() -> None:
    gsr = _gsr(
        [
            ("1st", 1000, 1, "player", 10.0, 10.0),
            ("1st", 1000, 2, "player", 50.0, 30.0),
            ("1st", 1000, 3, "player", 90.0, 60.0),
            ("2nd", 1000, 1, "player", 20.0, 20.0),
        ]
    )
    feet = pd.DataFrame(
        {
            "half": ["1st", "1st", "1st", "1st", "2nd"],
            "frame": [1000] * 5,
            "x_m": [10.5, 52.0, 80.0, 50.0, 20.0],
            "y_m": [10.0, 30.0, 60.0, -5.0, 20.0],  # the fourth is off the pitch
        }
    )
    pairs = position_pairs(feet, gsr, 3.0, 2.0)
    assert sorted(pairs["kind"]) == ["false", "missed", "pair", "pair", "pair"]
    assert pairs.loc[pairs["kind"] == "pair", "error_m"].tolist() == [0.5, 2.0, 0.0]
    rows = position_score_rows({"released": pairs}, (1.0, 3.0), (35.0, 70.0))
    value = {r["metric"]: r["value"] for r in rows}
    assert (value["gsr_players"], value["detections"], value["matched"], value["false"]) == (
        4, 4, 3, 1,
    )  # fmt: skip
    assert value["precision"] == 0.75 and value["recall_1m"] == 0.5 and value["recall_3m"] == 0.75
    assert value["error_median_m"] == 0.5
    assert value["recall_3m_x>=70"] == 0.0 and value["false_x>=70"] == 1
    assert value["recall_1m_x<35"] == 1.0 and value["error_median_m_x35-70"] == 2.0
    assert third_labels(np.array([34.9, 35.0, 70.0]), (35.0, 70.0)).tolist() == [
        "x<35", "x35-70", "x>=70",
    ]  # fmt: skip


def test_the_timing_gap_follows_the_gsr_velocity() -> None:
    # Two players; the detections show each one 4 frames ahead of its GSR position.
    rows, feet = [], []
    for f in range(90, 111):
        for track, (vx, vy) in ((1, (0.2, 0.0)), (2, (0.0, -0.3))):
            x, y = 30.0 + vx * f, 40.0 + vy * f
            rows.append(("1st", f, track, "player", x, y))
            if f == 100:
                feet.append(("1st", f, x + 4 * vx, y + 4 * vy))
    gsr = _gsr(rows)
    feet_df = pd.DataFrame(feet, columns=["half", "frame", "x_m", "y_m"])
    pairs = position_pairs(feet_df, gsr[gsr["frame"] == 100], 3.0, 2.0)
    velocity = gsr_velocity(gsr, [("1st", 100)], 5)
    np.testing.assert_allclose(velocity[["vx_m", "vy_m"]].to_numpy(), [[0.2, 0.0], [0.0, -0.3]])
    gaps = timing_gaps(pairs, velocity, 0.05)
    np.testing.assert_allclose(gaps["gap_m"], [0.8, 1.2])
    assert timing_slope(gaps, "gap_m", "speed_m") == pytest.approx(4.0)
    assert timing_gaps(pairs, velocity, 0.25)["speed_m"].tolist() == pytest.approx([0.3])
    assert gsr_velocity(gsr, [("1st", 108)], 5).empty  # frame 113 is not there


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_run_and_eval_on_a_synthetic_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yaml
    from fake_rfdetr import PERSON, FakeRfDetr
    from test_video import _write_video_at

    from bfcv import cli
    from bfcv.eval.results import Revision
    from bfcv.soccertrack_positions import PanoramaPositionsConfig

    match = tmp_path / "videos" / "soccertrack_v2" / "117093"
    (match / "raw").mkdir(parents=True)
    intrinsics, homography, keypoints = _calibration(match / "raw")
    for half in ("a", "b"):
        (match / f"{half}.json").write_text(json.dumps(_labels(30)))
        _write_video_at(match / f"{half}.avi", 30, 25.0)
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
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
    (tmp_path / "configs" / "l1_rfdetr_medium_a6.yaml").write_text(
        (REPO_ROOT / "configs" / "l1_rfdetr_medium_a6.yaml").read_text()
    )
    raw = yaml.safe_load((REPO_ROOT / "configs" / "st2_positions.yaml").read_text())
    p = raw["panorama_positions"]
    p["halves"] = [
        {"name": "1st", "video": "a.avi", "gsr": "a.json"},
        {"name": "2nd", "video": "b.avi", "gsr": "b.json"},
    ]
    p["calibration"] |= {
        "intrinsics": "raw/intrinsics.npz",
        "homography": "raw/h.npy",
        "keypoints": "raw/keypoints.json",
    }
    p["frames"] = {"every": 10}
    p["timing"]["span"] = 2
    p["tiles"] = {"tile_px": 32, "overlap": 0.12, "nms_iou": 0.7}
    p["out_dir"] = "out/st2"
    raw["score"]["results_dir"] = "out/eval"
    cfg = PanoramaPositionsConfig.from_dict("st2_pos", raw)

    assert cli._eval_panorama_positions(cfg) == 1  # nothing to score yet
    # Nobody moves in the image, so no pair is ever near a moving GSR player: no slope.
    assert cli._run_panorama_positions(cfg) == 1
    err = capsys.readouterr().err
    assert "the GSR timing is off by more than 2" in err
    gsr = pd.read_parquet(tmp_path / "out" / "st2" / "gsr.parquet")
    assert sorted(gsr["frame"].unique()) == [8, 10, 12, 18, 20, 22]
    feet = pd.read_parquet(tmp_path / "out" / "st2" / "feet.parquet")
    assert sorted(set(zip(feet["half"], feet["frame"], strict=True))) == [
        ("1st", 10), ("1st", 20), ("2nd", 10), ("2nd", 20),
    ]  # fmt: skip
    assert cli._eval_panorama_positions(cfg) == 1
    assert "the GSR timing check failed" in capsys.readouterr().err

    timing = tmp_path / "out" / "st2" / "timing.json"
    timing.write_text(json.dumps(json.loads(timing.read_text()) | {"ok": True}))
    assert cli._eval_panorama_positions(cfg) == 0
    assert "4 frames" in capsys.readouterr().out
    results = pd.read_parquet(tmp_path / "out" / "eval" / f"st2_pos__{'c' * 12}.parquet")
    assert set(results["variant"]) == {"released", "keypoints"}
    value = results.set_index(["variant", "metric"])["value"]
    assert value[("keypoints", "gsr_players")] == 8  # two GSR players on each of 4 frames
