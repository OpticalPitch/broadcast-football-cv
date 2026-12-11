"""A5, SoccerTrack v2 step 2: the released calibration, its keypoint correction, the GSR
positions and the scoring of detected feet on the pitch."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from fake_rfdetr import PERSON, FakeRfDetr
from test_video import _write_video_at

from bfcv import research_cli as cli
from bfcv.eval.results import Revision
from bfcv.interfaces import TeamLabels, Tracks
from bfcv.pitch_control import PitchControlConfig, PitchGrid
from bfcv.soccertrack import timing_slope
from bfcv.soccertrack_positions import (
    GSR_COLUMNS,
    FisheyeCalibration,
    PanoramaPositionsConfig,
    calibration_arms,
    choose_smoothing,
    fit_pairs,
    gsr_frame_count,
    gsr_positions,
    gsr_velocity,
    keypoint_corrected,
    keypoint_errors,
    load_keypoints,
    load_released,
    match_frame,
    name_teams,
    pitch_control_rows,
    position_pairs,
    position_score_rows,
    scored_frames,
    spline_corrected,
    team_purity,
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
                 "attributes": {"role": role, "team": "left" if track == 1 else "right"},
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
        ["1st", 2, 1, "player", "left", 2.0, 2.0],
        ["1st", 2, 2, "goalkeeper", "right", 102.5, 2.0],
        ["1st", 5, 1, "player", "left", 5.0, 5.0],
        ["1st", 5, 2, "goalkeeper", "right", 102.5, 5.0],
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
    """GSR rows; rows without a side get ``left``."""
    full = [r if len(r) == 7 else (*r[:4], "left", *r[4:]) for r in rows]
    return pd.DataFrame(full, columns=GSR_COLUMNS)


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
PC = PitchControlConfig("t", 21, 14, 5.0, 0.7, 0.45)


def _mot_from_gsr(gsr: pd.DataFrame, offset: int, shift_m: float) -> pd.DataFrame:
    """MOT boxes of the GSR players, MOT frame m at GSR frame m + 1 + offset, with track
    ids 10 + the GSR id, their feet drawn ``shift_m`` metres to the left of the player."""
    rows = []
    for _, r in gsr.iterrows():
        u, v = _video_px([r["x_m"] - shift_m, r["y_m"]])[0]
        rows.append(
            (int(r["frame"]) - 1 - offset, 10 + int(r["track_id"]), u - 4, v - 20, u + 4, v)
        )
    return pd.DataFrame(rows, columns=["mot_frame", "track_id", "x1_px", "y1_px", "x2_px", "y2_px"])


def test_the_gsr_fit_ties_the_tracks_and_learns_the_shift(tmp_path: Path) -> None:
    intrinsics, homography, _ = _calibration(tmp_path)
    released = load_released(intrinsics, homography).to_pitch
    rows = [
        ("1st", f, k, "player", 10.0 + 8 * k + 0.3 * f, 5.0 + 7 * k + 0.1 * (f % 7))
        for f in range(2, 102)
        for k in range(1, 7)
    ]
    gsr = _gsr(rows)
    mot = _mot_from_gsr(gsr, 1, 1.0)
    pairs, ties = fit_pairs(mot, gsr, range(0, 100, 5), 1, released)
    assert ties == {10 + k: k for k in range(1, 7)}
    assert len(pairs) == 20 * 6 and (pairs["frame"] == pairs["mot_frame"] + 2).all()
    smoothing, table = choose_smoothing(pairs, released, (0.1, 1000.0), 4)
    assert set(table["fold"]) == {-1, 0, 1, 2, 3} and smoothing in (0.1, 1000.0)
    px = pairs[["x_px", "y_px"]].to_numpy(float)
    fitted = spline_corrected(released, px, pairs[["gt_x_m", "gt_y_m"]].to_numpy(float), smoothing)
    # The foot of a player at (30, 20), between the fitted ones, is drawn at (29, 20): the
    # fitted arm adds the metre back, the released one does not.
    probe = _video_px([[29.0, 20.0]])
    np.testing.assert_allclose(released(probe), [[29.0, 20.0]], atol=1e-6)
    np.testing.assert_allclose(fitted.to_pitch(probe), [[30.0, 20.0]], atol=0.05)


def test_teams_are_named_after_the_sides_by_majority() -> None:
    pairs = pd.DataFrame(
        {
            "kind": ["pair", "pair", "pair", "pair", "missed", "pair", "pair"],
            "half": ["1st", "1st", "1st", "1st", "1st", "2nd", "2nd"],
            "side": ["left", "right", "left", "left", "left", "left", "right"],
            "team": [1, 0, 1, 0, -1, 0, 1],
        }
    )
    names = name_teams(pairs)
    assert names == {
        ("1st", 1): "left",
        ("1st", 0): "right",
        ("2nd", 0): "left",
        ("2nd", 1): "right",
    }
    assert team_purity(pairs, names) == pytest.approx(5 / 6)


def test_pitch_control_from_the_detections_against_the_gsr_players() -> None:
    gsr = _gsr(
        [
            ("1st", 7, 1, "player", "left", 20.0, 30.0),
            ("1st", 7, 2, "player", "right", 80.0, 30.0),
            ("1st", 8, 1, "player", "left", 20.0, 30.0),
            ("1st", 8, 2, "player", "right", 80.0, 30.0),
        ]
    )
    feet = pd.DataFrame(
        {
            "half": ["1st"] * 5,
            "frame": [7, 7, 8, 8, 8],
            "x_m": [20.0, 80.0, 20.0, 80.0, 50.0],
            "y_m": [30.0, 30.0, 30.0, 30.0, 90.0],  # the last is off the pitch
            "team": [0, 1, 1, 0, 0],  # frame 8 has the teams swapped
        }
    )
    grid = PitchGrid.build(PC.grid_nx, PC.grid_ny)
    rows = pitch_control_rows(feet, gsr, {("1st", 0): "left", ("1st", 1): "right"}, grid, PC, 2.0)
    assert rows["frame"].tolist() == [7, 8]
    assert rows.loc[0, ["mae_grid", "mae_box_left", "share_diff"]].tolist() == [0.0, 0.0, 0.0]
    assert rows.loc[1, "mae_grid"] > 0.5 and rows.loc[1, "mae_box_left"] > 0.9


class _SidesByX:
    """A team stage that puts every box left of x = 32 px in cluster 1."""

    def assign(self, tracks: Tracks, images: Any) -> TeamLabels:
        x = tracks.detections.bbox_xyxy_px[:, 0]
        return TeamLabels(np.where(x < 32, 1, 0).astype(np.int64), np.zeros((len(x), 0)))


def _synthetic_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    match = tmp_path / "videos" / "soccertrack_v2" / "117093"
    (match / "raw").mkdir(parents=True)
    _calibration(match / "raw")
    for half in ("a", "b"):
        (match / f"{half}.json").write_text(json.dumps(_labels(30)))
        _write_video_at(match / f"{half}.avi", 30, 25.0)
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
    raw = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_positions.yaml").read_text())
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
    return raw


def _pass_timing(tmp_path: Path) -> None:
    timing = tmp_path / "out" / "st2" / "timing.json"
    timing.write_text(json.dumps(json.loads(timing.read_text()) | {"ok": True}))


def test_run_and_eval_on_a_synthetic_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = PanoramaPositionsConfig.from_dict("st2_pos", _synthetic_match(tmp_path, monkeypatch))
    assert cfg.gsr_fit is None and not cfg.teams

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
    assert (feet["team"] == -1).all()
    assert cli._eval_panorama_positions(cfg) == 1
    assert "the GSR timing check failed" in capsys.readouterr().err

    _pass_timing(tmp_path)
    assert cli._eval_panorama_positions(cfg) == 0
    assert "4 frames" in capsys.readouterr().out
    results = pd.read_parquet(tmp_path / "out" / "eval" / f"st2_pos__{'c' * 12}.parquet")
    assert set(results["variant"]) == {"released", "keypoints"}
    value = results.set_index(["variant", "metric"])["value"]
    assert value[("keypoints", "gsr_players")] == 8  # two GSR players on each of 4 frames


def test_steps_2b_and_3_fit_the_arm_and_score_teams_and_pitch_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _synthetic_match(tmp_path, monkeypatch)
    shipped = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_pitch_control.yaml").read_text())
    p = raw["panorama_positions"]
    p["calibration"]["gsr_fit"] = shipped["panorama_positions"]["calibration"]["gsr_fit"] | {
        "mot": "mot.txt",
        "every": 2,
        "smoothings": [1.0, 10.0],
        "folds": 2,
        "score_after_frame": 10,
    }
    p["teams"] = shipped["panorama_positions"]["teams"]
    match = tmp_path / "videos" / "soccertrack_v2" / "117093"
    labels = json.loads((match / "a.json").read_text())
    gsr = gsr_positions(labels, "1st", range(2, 31), ("player", "goalkeeper"))
    mot = _mot_from_gsr(gsr, 1, 0.5)
    (match / "mot.txt").write_text(
        "\n".join(
            f"{r.mot_frame},{r.track_id},{r.x1_px:.3f},{r.y1_px:.3f},"
            f"{r.x2_px - r.x1_px:.3f},{r.y2_px - r.y1_px:.3f},-1,-1,-1,-1"
            for r in mot.itertuples()
        )
        + "\n"
    )
    monkeypatch.setattr(cli, "team_assigner", lambda team, local_files_only: _SidesByX())
    cfg = PanoramaPositionsConfig.from_dict("st2_pc", raw)
    assert cfg.gsr_fit is not None and cfg.teams

    assert cli._run_panorama_positions(cfg) == 1  # the timing, as above
    out = capsys.readouterr().out
    assert "2 tracks tied" in out and "chose" in out
    card = json.loads((tmp_path / "out" / "st2" / "gsr_fit.json").read_text())
    assert card["ties"] == {"11": 1, "12": 2} and card["smoothing"] in (1.0, 10.0)
    feet = pd.read_parquet(tmp_path / "out" / "st2" / "feet.parquet")
    # Frames of the fitted half up to 10 are not scored.
    assert sorted(set(zip(feet["half"], feet["frame"], strict=True))) == [
        ("1st", 20), ("2nd", 10), ("2nd", 20),
    ]  # fmt: skip
    assert set(feet.loc[feet["class_id"] == 0, "team"]) <= {0, 1}

    _pass_timing(tmp_path)
    assert cli._eval_panorama_positions(cfg) == 0
    results = pd.read_parquet(tmp_path / "out" / "eval" / f"st2_pc__{'c' * 12}.parquet")
    assert set(results["variant"]) == {"released", "keypoints", "gsr_fit"}
    checks = results.groupby("check")["metric"].apply(set).to_dict()
    assert "purity" in checks["teams"] and "pc_mae_grid_median" in checks["pitch_control"]


def test_majority_naming_names_each_cluster_and_drops_the_unmatched() -> None:
    pairs = pd.DataFrame(
        {
            "kind": ["pair"] * 6 + ["false"],
            "half": ["1st"] * 7,
            "side": ["left", "left", "right", "right", "left", "right", None],
            "team": [0, 0, 1, 1, 2, 2, 3],
        }
    )
    names = name_teams(pairs, "majority")
    # Cluster 2 is a tie (left on a tie); cluster 3 has only a false detection: no name.
    assert names == {("1st", 0): "left", ("1st", 1): "right", ("1st", 2): "left"}
    assert team_purity(pairs, names) == pytest.approx(5 / 6)
    assert team_purity(pairs.assign(team=3), names) != team_purity(pairs.assign(team=3), names)
    with pytest.raises(ValueError, match="naming"):
        name_teams(pairs, "vote")


def test_the_lab_stage_clusters_boxes_by_their_torso_colour() -> None:
    from bfcv.interfaces import Detections
    from bfcv.soccertrack_positions import LabKMeansTeams, TeamStage
    from bfcv.team import HsvKMeansConfig

    image = np.zeros((100, 200, 3), np.uint8)
    image[:, :100] = (240, 240, 240)  # light kits on the left half of the frame
    image[:, 100:] = (120, 20, 20)  # dark saturated kits on the right half
    boxes = np.array([[x, 10.0, x + 20, 60.0] for x in (10, 40, 70, 110, 140, 170)])
    tracks = Tracks(
        Detections(np.ones(6, np.int64), boxes, np.full(6, 0.9), np.zeros(6, np.int64)),
        np.arange(6, dtype=np.int64),
    )
    thesis = yaml.safe_load((REPO_ROOT / "configs" / "thesis_baseline.yaml").read_text())
    team = HsvKMeansConfig.from_dict(
        thesis["team"] | {"kmeans": thesis["team"]["kmeans"] | {"n_clusters": 2}}
    )
    stage = TeamStage.from_value({"stage": "lab", "team_config": "configs/thesis_baseline.yaml"})
    assert stage is not None and stage.naming == "majority"
    labels = stage.build(team).assign(tracks, {1: image})
    assert isinstance(stage.build(team), LabKMeansTeams)
    assert len(set(labels.team[:3])) == 1 and len(set(labels.team[3:])) == 1
    assert labels.team[0] != labels.team[3]
    assert TeamStage.from_value(True) == TeamStage("pipeline", None, "swap")
    assert TeamStage.from_value(None) is None
    with pytest.raises(ValueError, match="teams.stage"):
        TeamStage.from_value({"stage": "jersey", "team_config": "x"})


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("soccertrack_teams_hsv", "HsvKMeansTeamAssigner"),
        ("soccertrack_teams_lab", "LabKMeansTeams"),
    ],
)
def test_the_step_3b_configs_build_their_team_stage(
    name: str, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())
    cfg = PanoramaPositionsConfig.from_dict(name, raw)
    assert cfg.teams is not None and cfg.teams.naming == "majority"
    assert cfg.gsr_fit is not None and cfg.gsr_fit.score_after_frame == 6000
    monkeypatch.setattr(cli, "WORKSPACE", REPO_ROOT)
    assigner = cli._panorama_team_stage(cfg.teams, cfg.pipeline_config)
    assert type(assigner).__name__ == kind


def test_a_window_runs_around_its_frame_inside_the_half() -> None:
    from bfcv.soccertrack_positions import ByTrack

    by = ByTrack.from_dict({"half_window": 50, "step": 5, "frame_rate": 5})
    assert by.frames(1000, 70_000) == list(range(950, 1051, 5)) and len(by.frames(1000, 9**9)) == 21
    assert by.frames(30, 60) == list(range(5, 61, 5))  # clipped to frames 1 to 60
    with pytest.raises(ValueError, match="multiple of step"):
        ByTrack.from_dict({"half_window": 52, "step": 5, "frame_rate": 5})


def test_iter_frames_decodes_once_in_order(tmp_path: Path) -> None:
    from bfcv.soccertrack import iter_frames

    _write_video_at(tmp_path / "v.avi", 12, 25.0)
    assert [f for f, _ in iter_frames(tmp_path / "v.avi", [9, 2, 5, 2])] == [2, 5, 9]
    with pytest.raises(ValueError, match="frames not in the video"):
        list(iter_frames(tmp_path / "v.avi", [3, 40]))


def _tracks(frame: int, rows: list[tuple[int, int, float]]) -> Tracks:
    """Tracks of one frame from ``(track id, class, x1)``; boxes 20 by 50 px."""
    from bfcv.interfaces import Detections

    boxes = np.array([[x, 10.0, x + 20, 60.0] for _, _, x in rows]).reshape(-1, 4)
    return Tracks(
        Detections(
            np.full(len(rows), frame, np.int64),
            boxes,
            np.full(len(rows), 0.9),
            np.array([c for _, c, _ in rows], np.int64),
        ),
        np.array([t for t, _, _ in rows], np.int64),
    )


def test_window_samples_give_each_track_its_samples_and_the_scored_rows_their_ids() -> None:
    from bfcv.soccertrack_positions import window_samples
    from bfcv.team import HsvCrop

    image = np.zeros((100, 200, 3), np.uint8)
    image[:, :100] = (240, 240, 240)
    image[:, 100:] = (120, 20, 20)
    tracked = [
        (5, _tracks(5, [(7, 0, 10.0), (8, 0, 120.0)])),
        (10, _tracks(10, [(7, 0, 12.0), (8, 0, 122.0), (-1, 0, 150.0), (9, 2, 60.0)])),
        (15, _tracks(15, [(7, 0, 14.0)])),
    ]
    crop = HsvCrop(0.25, 0.75, 0.15, 0.45)
    samples, rows, uids, nxt = window_samples(
        tracked, {5: image, 10: image, 15: image}, crop, 0, 10, 100
    )
    # Tracks 7 and 8 become 100 and 101; the untracked box 102; the referee 103 with no sample.
    assert uids.tolist() == [100, 101, 102, 103] and nxt == 104
    assert {u: len(s) for u, s in samples.items()} == {100: 3, 101: 2, 102: 1}
    assert rows.detections.frame_idx.tolist() == [10] * 4
    with pytest.raises(ValueError, match="not in its window"):
        window_samples(tracked, {5: image, 10: image, 15: image}, crop, 0, 11, 0)


def test_step_3c_takes_the_team_of_each_boxs_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from test_tracking_bytetrack import _Boxes, _InnerStub

    from bfcv.tracking import ByteTrackTracker

    raw = _synthetic_match(tmp_path, monkeypatch)
    (tmp_path / "configs" / "thesis_baseline.yaml").write_text(
        (REPO_ROOT / "configs" / "thesis_baseline.yaml").read_text()
    )
    shipped = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_teams_track.yaml").read_text())
    teams = shipped["panorama_positions"]["teams"]
    assert teams["by_track"] == {"half_window": 50, "step": 5, "frame_rate": 5}
    raw["panorama_positions"]["teams"] = teams | {
        "by_track": {"half_window": 4, "step": 2, "frame_rate": 5}
    }
    rates: list[float] = []

    def stubbed(detector: Any, config: Any) -> ByteTrackTracker:
        rates.append(config.frame_rate)
        return ByteTrackTracker(detector, config, new_tracker=_InnerStub, new_detections=_Boxes)

    monkeypatch.setattr(cli, "ByteTrackTracker", stubbed)
    cfg = PanoramaPositionsConfig.from_dict("st2_track", raw)
    assert cfg.teams is not None and cfg.teams.by_track is not None
    assert cli._run_panorama_positions(cfg) == 1  # the timing, as above
    assert "teams by track 1st: 2 windows" in capsys.readouterr().out
    assert rates == [5.0, 5.0]  # one tracker per half, at the sampled rate
    feet = pd.read_parquet(tmp_path / "out" / "st2" / "feet.parquet")
    assert sorted(set(zip(feet["half"], feet["frame"], strict=True))) == [
        ("1st", 10), ("1st", 20), ("2nd", 10), ("2nd", 20),
    ]  # fmt: skip
    assert (feet.loc[feet["class_id"] == 0, "team"] >= 0).all()


def test_a_goalkeeper_takes_the_cluster_defending_its_end() -> None:
    from bfcv.soccertrack_positions import goalkeeper_clusters

    field_x = np.array([100.0, 900.0, 1200.0, 3000.0, 3500.0, 2600.0])
    field_team = np.array([1, 1, 1, 0, 0, -1])  # cluster 1 stands left on average
    assert goalkeeper_clusters(field_x, field_team, np.array([50.0, 4000.0]), 4096).tolist() == [
        1, 0,
    ]  # fmt: skip
    assert goalkeeper_clusters(field_x, np.full(6, 0), np.array([50.0]), 4096).tolist() == [-1]


def test_the_step_3d_config_keeps_the_goalkeepers_apart() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_teams_goalkeepers.yaml").read_text())
    cfg = PanoramaPositionsConfig.from_dict("soccertrack_teams_goalkeepers", raw)
    assert cfg.teams is not None and cfg.teams.by_track is not None
    assert (cfg.teams.n_clusters, cfg.teams.goalkeeper_model_class) == (2, 1)
    from bfcv.soccertrack_positions import TeamStage

    with pytest.raises(ValueError, match="goalkeepers needs"):
        TeamStage.from_value(raw["panorama_positions"]["teams"] | {"n_clusters": 3})


def test_step_3d_writes_goalkeepers_as_players_with_their_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_tracking_bytetrack import _Boxes, _InnerStub

    from bfcv.tracking import ByteTrackTracker

    raw = _synthetic_match(tmp_path, monkeypatch)
    (tmp_path / "configs" / "thesis_baseline.yaml").write_text(
        (REPO_ROOT / "configs" / "thesis_baseline.yaml").read_text()
    )
    shipped = yaml.safe_load(
        (REPO_ROOT / "configs" / "soccertrack_teams_goalkeepers.yaml").read_text()
    )
    raw["panorama_positions"]["teams"] = shipped["panorama_positions"]["teams"] | {
        "by_track": {"half_window": 4, "step": 2, "frame_rate": 5}
    }
    monkeypatch.setattr(
        cli,
        "ByteTrackTracker",
        lambda d, c: ByteTrackTracker(d, c, new_tracker=_InnerStub, new_detections=_Boxes),
    )
    cfg = PanoramaPositionsConfig.from_dict("st2_gk", raw)
    assert cli._run_panorama_positions(cfg) == 1  # the timing, as above
    feet = pd.read_parquet(tmp_path / "out" / "st2" / "feet.parquet")
    # The fake model answers with class 1, the goalkeeper class: every box is a
    # goalkeeper, written as a player; with no field players there is no side to take.
    assert feet["goalkeeper"].all() and (feet["class_id"] == 0).all()
    assert (feet["team"] == -1).all()


def _keeper_feet() -> pd.DataFrame:
    # Half 1st: over the half, cluster 0 stands left on average, cluster 1 right.
    rows = [
        (1, 30.0, 20.0, 0), (1, 70.0, 40.0, 1), (1, 28.0, 50.0, 0), (1, 72.0, 10.0, 1),
        (1, 3.0, 34.0, 1),  # left goal, nearest its line: the goalkeeper, made cluster 0
        (1, 10.0, 34.0, 1),  # in the area, farther from the line
        (1, 2.0, 5.0, 1),  # near the line, outside the area's width
        (1, 104.0, 30.0, 0),  # right goal: the goalkeeper, made cluster 1
        (2, -1.5, 34.0, 1),  # behind the line within the margin: the goalkeeper
        (2, -3.0, 34.0, 1),  # too far behind
        (2, 5.0, 34.0, 1),
        (2, 50.0, 34.0, 0),  # no box in the right area: no goalkeeper there
    ] + [(3, 20.0, 34.0, 0)] * 6 + [(3, 85.0, 34.0, 1)] * 6  # fmt: skip
    return pd.DataFrame(
        [("1st", f, x, y, c) for f, x, y, c in rows],
        columns=["half", "frame", "x_m", "y_m", "team"],
    )


def test_each_goals_goalkeeper_is_the_box_nearest_its_line_in_the_area() -> None:
    from bfcv.soccertrack_positions import KeeperArea, goalkeepers_by_position

    feet = _keeper_feet()
    out = goalkeepers_by_position(feet, KeeperArea(16.5, 40.32), behind_m=2.0)
    assert out["keeper"].tolist() == [
        False, False, False, False, True, False, False, True, True, False, False, False,
    ] + [False] * 12  # fmt: skip
    assert out.loc[out["keeper"], "team"].tolist() == [0, 1, 0]
    unpicked = ~out["keeper"]
    assert out.loc[unpicked, "team"].tolist() == feet.loc[unpicked, "team"].tolist()
    # A half without both clusters gives no side: the picked boxes keep their own.
    one = goalkeepers_by_position(feet.assign(team=1), KeeperArea(16.5, 40.32), 2.0)
    assert (one["team"] == 1).all() and one["keeper"].sum() == 3
    with pytest.raises(ValueError, match="out of the pitch"):
        KeeperArea.from_dict({"depth_m": 60, "width_m": 40})


def test_the_keeper_rule_is_scored_against_the_gsr_roles() -> None:
    from bfcv.soccertrack_positions import keeper_score_rows

    feet = pd.DataFrame(
        {
            "half": "1st",
            "frame": 1,
            "x_m": [3.0, 104.0, 50.0, 60.0],
            "y_m": [34.0, 30.0, 34.0, 20.0],
            "keeper": [True, True, False, False],
        }
    )
    pairs = pd.DataFrame(
        {
            "kind": ["pair", "pair", "pair", "missed"],
            "half": "1st",
            "frame": 1,
            "track_id": [1, 2, 3, 4],
            "x_m": [3.0, 104.0, 50.0, np.nan],
            "y_m": [34.0, 30.0, 34.0, np.nan],
        }
    )
    roles = pd.DataFrame(
        {
            "half": "1st",
            "frame": 1,
            "track_id": [1, 2, 3, 4],
            "role": ["goalkeeper", "player", "goalkeeper", "goalkeeper"],
        }
    )
    values = {r["metric"]: r["value"] for r in keeper_score_rows("a", feet, pairs, roles)}
    # Picked: a goalkeeper and a field player; matched goalkeepers 1 and 3, one picked.
    assert values == {"keeper_picked": 2.0, "keeper_precision": 0.5, "keeper_recall": 0.5}


def test_the_step_3e_config_is_step_3d_with_the_position_rule() -> None:
    gk = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_teams_goalkeepers.yaml").read_text())
    pos = yaml.safe_load(
        (REPO_ROOT / "configs" / "soccertrack_teams_goalkeeper_position.yaml").read_text()
    )
    area = pos["panorama_positions"]["teams"]["goalkeepers"].pop("by_position")
    assert pos == gk  # the same run and the same tables
    cfg = PanoramaPositionsConfig.from_dict("soccertrack_teams_goalkeeper_position", yaml.safe_load(
        (REPO_ROOT / "configs" / "soccertrack_teams_goalkeeper_position.yaml").read_text()
    ))  # fmt: skip
    assert cfg.teams is not None and cfg.teams.keeper_area is not None
    assert (cfg.teams.keeper_area.depth_m, cfg.teams.keeper_area.width_m) == (16.5, 40.32)
    assert area == {"depth_m": 16.5, "width_m": 40.32}


def test_teams_from_gsr_give_each_matched_box_its_players_side() -> None:
    from bfcv.soccertrack_positions import gsr_teams

    feet = pd.DataFrame(
        {
            "half": "1st",
            "frame": 1,
            "x_m": [3.0, 104.0, 50.0],
            "y_m": [34.0, 30.0, 34.0],
            "team": [1, 1, 1],  # a team stage's clusters, replaced
        }
    )
    pairs = pd.DataFrame(
        {
            "kind": ["pair", "pair", "false"],
            "half": "1st",
            "frame": 1,
            "side": ["left", "right", None],
            "x_m": [3.0, 104.0, 50.0],
            "y_m": [34.0, 30.0, 34.0],
        }
    )
    assert gsr_teams(feet, pairs)["team"].tolist() == [0, 1, -1]


def test_the_gsr_teams_config_is_scored_only_on_step_3ds_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from bfcv.soccertrack_positions import TeamStage

    raw = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_teams_gsr.yaml").read_text())
    gk = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_teams_goalkeepers.yaml").read_text())
    assert raw["panorama_positions"].pop("teams") == {"stage": "gsr"}
    gk["panorama_positions"].pop("teams")
    assert raw == gk  # the same frames, boxes and tables
    raw = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_teams_gsr.yaml").read_text())
    cfg = PanoramaPositionsConfig.from_dict("soccertrack_teams_gsr", raw)
    assert cfg.teams is not None and cfg.teams.stage == "gsr"
    # A gsr config runs only into an empty out_dir: on step 3d's tables it is scored only.
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    (tmp_path / cfg.feet).parent.mkdir(parents=True)
    (tmp_path / cfg.feet).touch()
    assert cli._run_panorama_positions(cfg) == 1
    assert "holds tables already" in capsys.readouterr().err
    (tmp_path / cfg.feet).unlink()
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(tmp_path / "nowhere"))
    cli._run_panorama_positions(cfg)  # goes on to the match (missing here)
    assert "holds tables already" not in capsys.readouterr().err
    with pytest.raises(ValueError, match="no other key"):
        TeamStage.from_value({"stage": "gsr", "n_clusters": 2})


def test_the_chain_arms_differ_only_by_the_detector() -> None:
    """Step 6a: per test match, the T2 and S2 configs are the same but for the pipeline
    config and the out_dir; the T2 pipeline is S2's but for its weights and paths."""
    for match in ("128057", "132831"):
        t2 = yaml.safe_load(
            (REPO_ROOT / "configs" / f"soccertrack_chain_t2_{match}.yaml").read_text()
        )
        s2 = yaml.safe_load(
            (REPO_ROOT / "configs" / f"soccertrack_chain_s2_{match}.yaml").read_text()
        )
        assert t2["panorama_positions"].pop("pipeline_config") == "configs/pipeline_rfdetr_t2.yaml"
        assert s2["panorama_positions"].pop("pipeline_config") == "configs/pipeline_rfdetr_s2.yaml"
        assert t2["panorama_positions"].pop("out_dir") != s2["panorama_positions"].pop("out_dir")
        assert t2 == s2
        assert "gsr_fit" not in t2["panorama_positions"]["calibration"]
    new = yaml.safe_load((REPO_ROOT / "configs" / "pipeline_rfdetr_t2.yaml").read_text())
    old = yaml.safe_load((REPO_ROOT / "configs" / "pipeline_rfdetr_s2.yaml").read_text())
    r3 = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_detector_round_r3.yaml").read_text())[
        "panorama_round"
    ]
    assert new["detector"].pop("weights") == r3["systems"]["T2"]["weights"]
    old["detector"].pop("weights")
    for cfg in (new, old):
        cfg.pop("outputs")
        cfg["pitch_control"].pop("track")
    assert new == old


def _kit() -> Any:
    from bfcv.soccertrack_positions import KeeperKit

    return KeeperKit((35.0, 70.0), 95.0, True)


def test_step_7_picks_the_goalkeeper_by_kit_in_its_third() -> None:
    from bfcv.soccertrack_positions import kit_keepers

    centroids = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    # 200 field tracks near their centres (as many as a half has), two in neither kit.
    means = {u: np.array([float(u % 5), 0.0, 0.0]) for u in range(100)}
    means |= {u: np.array([100.0 - u % 5, 0.0, 0.0]) for u in range(100, 200)}
    means[500] = np.array([50.0, 80.0, 0.0])
    means[501] = np.array([50.0, 80.0, 0.0])
    labels = {u: int(u >= 100) for u in range(200)} | {500: 0, 501: 1}
    windows = {
        10: {1: 10.0, 101: 20.0, 500: 3.0, 501: 50.0},  # 500 in the left third; 501 mid-pitch
        20: {2: 80.0, 501: 101.0, 3: 2.0},  # 501 in the right third; only kit 0 in the left
    }
    picked, threshold = kit_keepers(means, centroids, labels, windows, _kit())
    assert picked == {10: {0: 500}, 20: {1: 501}}
    assert 0 < threshold < 10
    none, at = kit_keepers(means, centroids[:1], labels, windows, _kit())
    assert none == {} and np.isnan(at)  # one cluster: no team to tell a goalkeeper from


def test_step_7_the_deepest_outfield_player_votes_for_the_defender() -> None:
    from bfcv.soccertrack_positions import defending_clusters

    rows = pd.DataFrame(
        {
            "frame": [1, 1, 1, 2, 2, 2, 3, 3],
            "x_m": [5.0, 50.0, 100.0, 10.0, 60.0, 90.0, 20.0, 80.0],
            "team": [1, 0, 0, 1, 1, 0, 0, 0],
        }
    )
    vote = defending_clusters(rows)
    # Goal 0: frames vote 1, 1, 0; goal 1: 0, 0, 0.
    assert vote["defender"] == {0: 1, 1: 0} and vote["consistent"]
    assert vote["share"] == {0: pytest.approx(2 / 3), 1: 1.0}
    same = defending_clusters(rows.assign(team=0))
    assert same["defender"] == {0: 0, 1: 1} and not same["consistent"]
    assert defending_clusters(rows.assign(team=-1))["defender"] == {}


def test_step_7_defender_check_and_pass_rule() -> None:
    from bfcv.soccertrack_positions import defender_right, kit_pass_rows

    gsr = pd.DataFrame(
        {
            "half": ["1st"] * 4,
            "role": ["goalkeeper", "goalkeeper", "player", "goalkeeper"],
            "side": ["right", "left", "left", "right"],
            "x_m": [100.0, 3.0, 2.0, 98.0],
        }
    )
    card = {"1st": {"defender": {"0": 1, "1": 0}}, "2nd": {"defender": {}}}
    right = defender_right(card, gsr, {("1st", 1): "left", ("1st", 0): "right"})
    assert right["1st"] == 1.0 and np.isnan(right["2nd"])
    assert defender_right(card, gsr, {("1st", 1): "right"})["1st"] == 0.0
    rule = {"arm": "keypoints", "purity_player_min": 0.9, "purity_goalkeeper_min": 0.85,
            "pc_grid_above_gsr_max": 0.05}  # fmt: skip
    rows = [
        {"check": "teams", "variant": "keypoints", "metric": "purity_player", "value": 0.93},
        {"check": "teams", "variant": "keypoints", "metric": "purity_goalkeeper", "value": 0.9},
        {"check": "pitch_control", "variant": "keypoints", "metric": "pc_mae_grid_median",
         "value": 0.12},
        {"check": "pitch_control", "variant": "keypoints_gsr_teams",
         "metric": "pc_mae_grid_median", "value": 0.08},
    ]  # fmt: skip
    out = {r["metric"]: r["value"] for r in kit_pass_rows(rows, rule)}
    assert out["met"] == 1.0 and out["pc_grid_above_gsr"] == pytest.approx(0.04)
    rows[2]["value"] = 0.14
    assert {r["metric"]: r["value"] for r in kit_pass_rows(rows, rule)}["met"] == 0.0
    assert {r["metric"]: r["value"] for r in kit_pass_rows(rows[:1], rule)}["met"] == 0.0


def test_the_step_7_configs_differ_only_by_match() -> None:
    from bfcv.soccertrack_positions import TeamStage

    t2 = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_teams_t2_128057.yaml").read_text())
    cfg = PanoramaPositionsConfig.from_dict("soccertrack_teams_t2_128057", t2)
    assert cfg.teams is not None and cfg.teams.keeper_kit == _kit()
    assert cfg.teams.n_clusters == 2 and cfg.teams.goalkeeper_model_class is None
    assert cfg.pipeline_config == Path("configs/pipeline_rfdetr_t2.yaml")
    assert cfg.pass_rule == {
        "arm": "keypoints",
        "purity_player_min": 0.9,
        "purity_goalkeeper_min": 0.85,
        "pc_grid_above_gsr_max": 0.05,
    }
    chain = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_chain_t2_128057.yaml").read_text())
    for key in (
        "halves",
        "frames",
        "calibration",
        "timing",
        "pipeline_config",
        "tiles",
        "player_class",
        "match_dir",
    ):
        assert t2["panorama_positions"][key] == chain["panorama_positions"][key], key
    gk = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_teams_goalkeepers.yaml").read_text())
    ours, theirs = t2["panorama_positions"]["teams"], gk["panorama_positions"]["teams"]
    assert {k: v for k, v in ours.items() if k != "goalkeepers"} == {
        k: v for k, v in theirs.items() if k != "goalkeepers"}  # fmt: skip
    for match in ("117093", "118578", "132831"):
        other = yaml.safe_load(
            (REPO_ROOT / "configs" / f"soccertrack_teams_t2_{match}.yaml").read_text()
        )
        assert other["panorama_positions"]["teams"] == ours
        assert other["score"] == t2["score"]
    with pytest.raises(ValueError, match="no model_class"):
        TeamStage.from_value(ours | {"goalkeepers": {"by_kit": ours["goalkeepers"]["by_kit"],
                                                     "model_class": 1}})  # fmt: skip


def test_step_7_writes_teams_and_its_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_tracking_bytetrack import _Boxes, _InnerStub

    from bfcv.tracking import ByteTrackTracker

    raw = _synthetic_match(tmp_path, monkeypatch)
    (tmp_path / "configs" / "thesis_baseline.yaml").write_text(
        (REPO_ROOT / "configs" / "thesis_baseline.yaml").read_text()
    )
    shipped = yaml.safe_load(
        (REPO_ROOT / "configs" / "soccertrack_teams_t2_128057.yaml").read_text()
    )
    raw["panorama_positions"]["teams"] = shipped["panorama_positions"]["teams"] | {
        "by_track": {"half_window": 4, "step": 2, "frame_rate": 5}
    }
    monkeypatch.setattr(
        cli,
        "ByteTrackTracker",
        lambda d, c: ByteTrackTracker(d, c, new_tracker=_InnerStub, new_detections=_Boxes),
    )
    cfg = PanoramaPositionsConfig.from_dict("st2_kit", raw)
    assert cli._run_panorama_positions(cfg) == 1  # the timing, as above
    card = json.loads((tmp_path / "out" / "st2" / "teams_card.json").read_text())
    assert set(card) == {"1st", "2nd"}
    assert {"colour_threshold", "defender", "vote_share", "votes_consistent"} <= set(card["1st"])
    feet = pd.read_parquet(tmp_path / "out" / "st2" / "feet.parquet")
    assert "goalkeeper" in feet.columns


def test_step_8c_configs_differ_from_step_7_only_in_the_goalkeeper_rule() -> None:
    from bfcv.soccertrack_positions import KeeperFeature

    card = json.loads((REPO_ROOT / "weights/teams/st2_team_feature_b.json").read_text()) if (
        REPO_ROOT / "weights/teams/st2_team_feature_b.json").is_file() else None  # fmt: skip
    for match in ("117093", "118578", "128057", "132831"):
        ours = yaml.safe_load(
            (REPO_ROOT / "configs" / f"soccertrack_teams_feature_{match}.yaml").read_text()
        )
        step7 = yaml.safe_load(
            (REPO_ROOT / "configs" / f"soccertrack_teams_t2_{match}.yaml").read_text()
        )
        a, b = ours["panorama_positions"], step7["panorama_positions"]
        assert a["out_dir"] == f"outputs/soccertrack_teams_feature_{match}"
        assert {k: v for k, v in a.items() if k not in ("teams", "out_dir")} == {
            k: v for k, v in b.items() if k not in ("teams", "out_dir")}  # fmt: skip
        assert {k: v for k, v in a["teams"].items() if k != "goalkeepers"} == {
            k: v for k, v in b["teams"].items() if k != "goalkeepers"}  # fmt: skip
        assert ours["score"] == step7["score"]
        cfg = PanoramaPositionsConfig.from_dict(f"soccertrack_teams_feature_{match}", ours)
        assert cfg.teams is not None and cfg.teams.keeper_kit is None
        feature = cfg.teams.keeper_feature
        assert isinstance(feature, KeeperFeature)
        assert feature.config == Path("configs/soccertrack_team_feature_train_b.yaml")
        assert feature.tau == 0.16 and feature.thirds_m == (35.0, 70.0) and feature.refit
        if card is not None:
            assert feature.sha256 == card["sha256"] and feature.tau == card["tau"]


def test_step_8c_writes_teams_with_the_learned_goalkeeper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from test_tracking_bytetrack import _Boxes, _InnerStub

    from bfcv import team_feature as tf
    from bfcv.tracking import ByteTrackTracker

    raw = _synthetic_match(tmp_path, monkeypatch)
    for name in ("thesis_baseline.yaml", "soccertrack_team_feature_train_b.yaml"):
        (tmp_path / "configs" / name).write_text((REPO_ROOT / "configs" / name).read_text())
    tf_raw = yaml.safe_load(
        (tmp_path / "configs" / "soccertrack_team_feature_train_b.yaml").read_text()
    )
    tf_cfg = tf.TeamFeatureConfig.from_dict("soccertrack_team_feature_train_b", tf_raw)
    weights = tmp_path / tf_cfg.weights
    weights.parent.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save(tf.TeamFeatureNet(tf_cfg.channels, tf_cfg.dim).state_dict(), weights)
    sha = tf.sha256_file(weights)
    (tmp_path / tf_cfg.card).write_text(json.dumps({"sha256": sha, "tau": 0.16}))
    shipped = yaml.safe_load(
        (REPO_ROOT / "configs" / "soccertrack_teams_feature_128057.yaml").read_text()
    )
    teams = shipped["panorama_positions"]["teams"]
    teams["goalkeepers"]["by_feature"]["sha256"] = sha
    raw["panorama_positions"]["teams"] = teams | {
        "by_track": {"half_window": 4, "step": 2, "frame_rate": 5}
    }
    monkeypatch.setattr(
        cli,
        "ByteTrackTracker",
        lambda d, c: ByteTrackTracker(d, c, new_tracker=_InnerStub, new_detections=_Boxes),
    )
    cfg = PanoramaPositionsConfig.from_dict("st2_feat", raw)
    assert cli._run_panorama_positions(cfg) == 1  # the timing, as in step 7's test
    card = json.loads((tmp_path / "out" / "st2" / "teams_card.json").read_text())
    assert set(card) == {"1st", "2nd"}
    assert {"tau", "defender", "vote_share", "votes_consistent"} <= set(card["1st"])
    assert card["1st"]["tau"] == 0.16
    feet = pd.read_parquet(tmp_path / "out" / "st2" / "feet.parquet")
    assert "goalkeeper" in feet.columns


def test_step_8c_refuses_a_model_other_than_the_pinned_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from bfcv import team_feature as tf
    from bfcv.pilot.models import keeper_feature_model
    from bfcv.soccertrack_positions import KeeperFeature

    (tmp_path / "configs").mkdir()
    name = "soccertrack_team_feature_train_b.yaml"
    (tmp_path / "configs" / name).write_text((REPO_ROOT / "configs" / name).read_text())
    tf_cfg = tf.TeamFeatureConfig.from_dict(
        "soccertrack_team_feature_train_b",
        yaml.safe_load((tmp_path / "configs" / name).read_text()),
    )
    weights = tmp_path / tf_cfg.weights
    weights.parent.mkdir(parents=True)
    torch.save(tf.TeamFeatureNet(tf_cfg.channels, tf_cfg.dim).state_dict(), weights)
    sha = tf.sha256_file(weights)
    (tmp_path / tf_cfg.card).write_text(json.dumps({"sha256": sha, "tau": 0.16}))
    good = KeeperFeature(Path("configs") / name, sha, 0.16, (35.0, 70.0), True)
    assert keeper_feature_model(good, "cpu", tmp_path)[0].name == "soccertrack_team_feature_train_b"
    with pytest.raises(ValueError, match="sha256"):
        keeper_feature_model(replace(good, sha256="0" * 64), "cpu", tmp_path)
    with pytest.raises(ValueError, match="tau"):
        keeper_feature_model(replace(good, tau=0.2), "cpu", tmp_path)
