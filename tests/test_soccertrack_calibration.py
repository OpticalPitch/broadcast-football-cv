"""A5, SoccerTrack v2 step 4: a calibration from the keypoints alone."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_soccertrack_positions import D, H, K, _calibration, _gsr, _mot_from_gsr, _video_px

from bfcv import research_cli as cli
from bfcv.eval.results import Revision
from bfcv.soccertrack_calibration import (
    Bound,
    PanoramaCalibrationConfig,
    Refit,
    keypoint_groups,
    keypoint_rows,
    keypoint_score_rows,
    position_score_rows,
    refit,
    refit_arms,
    to_video,
)
from bfcv.soccertrack_positions import FisheyeCalibration

REPO_ROOT = Path(__file__).resolve().parents[1]
SETTINGS = Refit("soft_l1", 5.0, 5000)
GRID = np.array([(x, y) for x in np.linspace(0, 105, 8) for y in np.linspace(0, 68, 6)])


def _true() -> FisheyeCalibration:
    return FisheyeCalibration(K, D, K, H)


def test_to_video_is_the_inverse_of_to_pitch() -> None:
    cal = _true()
    np.testing.assert_allclose(to_video(cal, GRID), _video_px(GRID), atol=1e-6)
    np.testing.assert_allclose(cal.to_pitch(to_video(cal, GRID)), GRID, atol=1e-6)
    assert to_video(cal, np.zeros((0, 2))).shape == (0, 2)


def test_refit_recovers_a_camera_from_its_keypoints() -> None:
    # Start from a camera that is off in focal length, distortion and homography.
    start = FisheyeCalibration(
        K * np.array([[1.05], [0.97], [1.0]]),
        D + np.array([[0.03], [-0.01], [0.0], [0.0]]),
        K,
        H @ np.array([[1.0, 0.01, 2.0], [0.0, 0.99, -3.0], [0.0, 0.0, 1.0]]),
    )
    px = _video_px(GRID)
    assert np.linalg.norm(start.to_pitch(px) - GRID, axis=1).max() > 0.5
    fitted = refit(start, GRID, px, SETTINGS)
    np.testing.assert_allclose(to_video(fitted, GRID), px, atol=0.05)
    between = np.array([[40.0, 33.0], [80.0, 10.0]])
    np.testing.assert_allclose(fitted.to_pitch(_video_px(between)), between, atol=0.05)
    np.testing.assert_allclose(fitted.new_camera, K)  # Knew stays the start's


def test_the_arms_their_leave_one_out_and_card() -> None:
    # The keypoints sit 1 m further right than the true camera puts them: a shift only
    # the keypoint arms learn.
    px = _video_px(GRID - [1.0, 0.0])
    arms, loo, card = refit_arms(_true(), GRID, px, SETTINGS, 0.0, (0.1, 1000.0))
    assert set(arms) == {"released", "keypoints", "refit", "refit_tps"}
    assert set(loo) == {"keypoints", "refit", "refit_tps"}
    np.testing.assert_allclose(arms["released"](px), GRID - [1.0, 0.0], atol=1e-6)
    for arm in ("keypoints", "refit", "refit_tps"):
        assert np.median(np.linalg.norm(arms[arm](px) - GRID, axis=1)) < 0.1, arm
        assert np.median(loo[arm]) < 0.5, arm
    assert card["tps_smoothing"] in (0.1, 1000.0)
    assert card["reprojection_px_median"] < card["released_reprojection_px_median"]


def test_keypoints_fall_into_groups_by_the_first_rule() -> None:
    pitch = np.array([[0, 0], [52.5, 68], [0, 30], [105, 13.84], [52.5, 34], [16.5, 54.16]])
    assert keypoint_groups(pitch).tolist() == [
        "far_line", "near_line", "left_goal", "right_goal", "middle", "left_goal",
    ]  # fmt: skip


def test_keypoint_scores_carry_the_signed_error_per_group() -> None:
    pitch = np.array([[10.0, 0.0], [60.0, 0.0], [50.0, 34.0]])
    px = np.zeros((3, 2))
    arms = {"a": lambda q: pitch + [0.0, -2.0]}  # 2 m beyond the far line, everywhere
    rows = keypoint_score_rows(keypoint_rows("m", arms, {}, pitch, px))
    value = {r["metric"]: r["value"] for r in rows}
    assert value["dy_median_m_far_line"] == -2.0 and value["error_median_m_middle"] == 2.0
    assert "loo_median_m_all" not in value  # no leave-one-out for this arm


def _positions(errors_by_third: dict[float, float], match: str = "m") -> pd.DataFrame:
    rows = []
    for gt_x, dx in errors_by_third.items():
        for k in range(10):
            off = dx if k < 9 else 5.0  # one in ten 5 m off
            rows.append((match, "refit", k, k, 0.0, 0.0, gt_x, 30.0, gt_x + off, 30.0))
    return pd.DataFrame(
        rows,
        columns=[
            "match", "arm", "frame", "gsr_track", "x_px", "y_px", "gt_x_m", "gt_y_m",
            "x_m", "y_m",
        ],
    )  # fmt: skip


def test_position_scores_and_the_bound() -> None:
    positions = _positions({10.0: 0.5, 50.0: -1.5, 90.0: 2.5})
    rows = position_score_rows(positions, (1.0, 3.0), (35.0, 70.0))
    value = {r["metric"]: r["value"] for r in rows if r["variant"] == "m/refit"}
    assert value["within_3m"] == pytest.approx(0.9)
    assert value["dx_median_m_x35-70"] == -1.5 and value["within_1m_x<35"] == pytest.approx(0.9)
    bound = Bound(("refit",), 3.0, 0.9)
    assert bound.worst_thirds(positions, (35.0, 70.0))["refit"] == pytest.approx(0.9)
    # Over matches: the median of each match's worst third.
    worse = _positions({10.0: 4.0, 50.0: 0.0, 90.0: 0.0}, "n")
    both = pd.concat([positions, worse, _positions({10.0: 0.0, 50.0: 0.0, 90.0: 0.0}, "o")])
    assert bound.worst_thirds(both, (35.0, 70.0))["refit"] == pytest.approx(0.9)


def test_the_shipped_config_reads() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_calib_117093.yaml").read_text())
    cfg = PanoramaCalibrationConfig.from_dict("soccertrack_calib_117093", raw)
    assert [m.name for m in cfg.matches] == ["117093"] and cfg.matches[0].gsr_fit
    assert cfg.bound == Bound(("refit", "refit_tps"), 3.0, 0.9)
    raw["panorama_calibration"]["matches"] *= 2
    with pytest.raises(ValueError, match="a match twice"):
        PanoramaCalibrationConfig.from_dict("x", raw)


def _step4_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """A synthetic match with MOT boxes and GSR, and step 4's config on it."""
    match = tmp_path / "videos" / "soccertrack_v2" / "117093"
    (match / "raw").mkdir(parents=True)
    _calibration(match / "raw")
    rows = [
        ("1st", f, k, "player", 10.0 + 12 * k + 0.2 * f, 5.0 + 8 * k + 0.1 * (f % 7))
        for f in range(2, 202)
        for k in range(1, 8)
    ]
    gsr = _gsr(rows)
    mot = _mot_from_gsr(gsr, 1, 0.0)
    (match / "mot").mkdir()
    with open(match / "mot" / "m.txt", "w") as f:
        for r in mot.itertuples():
            w, h = r.x2_px - r.x1_px, r.y2_px - r.y1_px
            f.write(f"{r.mot_frame},{r.track_id},{r.x1_px},{r.y1_px},{w},{h},1,-1,-1,-1\n")
    images = [{"image_id": str(n), "file_name": f"{n:06d}.jpg"} for n in range(1, 202)]
    annotations = [
        {
            "image_id": str(int(r.frame)),
            "track_id": int(r.track_id),
            "supercategory": "object",
            "attributes": {"role": "player", "team": "left"},
            "bbox_pitch": {"x_bottom_middle": r.x_m - 52.5, "y_bottom_middle": r.y_m - 34.0},
        }
        for r in gsr.itertuples()
    ]
    (match / "g.json").write_text(json.dumps({"images": images, "annotations": annotations}))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "video_root", lambda env=None: tmp_path / "videos")
    monkeypatch.setattr(cli, "git_revision", lambda repo: Revision("c" * 40, False))
    raw = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_calib_117093.yaml").read_text())
    raw["panorama_calibration"]["matches"][0] |= {
        "gsr": "g.json",
        "mot": "mot/m.txt",
        "intrinsics": "raw/intrinsics.npz",
        "homography": "raw/h.npy",
        "keypoints": "raw/keypoints.json",
    }
    raw["panorama_calibration"]["out_dir"] = "out/calib"
    raw["score"]["results_dir"] = "out/eval"
    return raw


def test_run_and_eval_on_a_synthetic_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _step4_match(tmp_path, monkeypatch)
    cfg = PanoramaCalibrationConfig.from_dict("st2_calib", raw)
    assert cli._eval_panorama_calibration(cfg) == 1  # nothing to score yet
    assert cli._run_panorama_calibration(cfg) == 0
    positions = pd.read_parquet(tmp_path / "out" / "calib" / "positions.parquet")
    assert set(positions["arm"]) == {"released", "keypoints", "refit", "refit_tps"}
    keypoints = pd.read_parquet(tmp_path / "out" / "calib" / "keypoints.parquet")
    assert "gsr_fit" in set(keypoints["arm"])  # its keypoint errors, not its positions
    card = json.loads((tmp_path / "out" / "calib" / "calibration.json").read_text())
    assert card["117093"]["tracks_tied"] == 7
    # MOT feet are drawn where the true camera puts the players, which is `released`.
    released = positions[positions["arm"] == "released"]
    err = np.hypot(released["x_m"] - released["gt_x_m"], released["y_m"] - released["gt_y_m"])
    assert err.max() < 1e-6
    assert cli._eval_panorama_calibration(cfg) == 0
    out = capsys.readouterr().out
    assert "bound (90% within 3 m in every third, median over 1 match(es))" in out
    assert "(one match: informative only)" in out
    results = pd.read_parquet(tmp_path / "out" / "eval" / f"st2_calib__{'c' * 12}.parquet")
    assert {"positions", "keypoints", "bound"} <= set(results["check"])


def test_clicked_marks_are_scored_by_the_arm_fitted_without_them() -> None:
    from bfcv.soccertrack_calibration import ClickBound, click_rows, held_out_arms

    # Keypoints sit 1 m right of the truth, except one 5 m off: held out, it is scored
    # by arms that never saw it.
    truth = _true()
    pitch = GRID.copy()
    shown = pitch - [1.0, 0.0]
    shown[10] -= [4.0, 0.0]
    px = _video_px(shown)
    held = held_out_arms(truth, pitch, px, SETTINGS, 0.0, 1000.0)
    assert {k: len(v) for k, v in held.items()} == {
        "keypoints": len(pitch), "refit": len(pitch), "refit_tps": len(pitch),
    }  # fmt: skip
    arms, _, _ = refit_arms(truth, pitch, px, SETTINGS, 0.0, (1000.0,))
    clicks = pd.DataFrame(
        {
            "mark": ["k10", "spot"],
            "x_m": [pitch[10, 0], 11.0],
            "y_m": [pitch[10, 1], 34.0],
            # The owner clicks the true marks: 1 m right of where the keypoints sit.
            "x_px": _video_px([pitch[10] - [1.0, 0.0], [10.0, 34.0]])[:, 0],
            "y_px": _video_px([pitch[10] - [1.0, 0.0], [10.0, 34.0]])[:, 1],
        }
    )
    rows = click_rows("m", clicks, pitch, arms, held)
    k = rows[rows["arm"] == "keypoints"].set_index("mark")
    assert k.loc["k10", "held_out"] and not k.loc["spot", "held_out"]
    assert k.loc["spot", "group"] == "penalty_spot"
    # In sample the spline would follow the 5 m slip; held out it puts the click near
    # the truth.
    assert k.loc["k10", "error_m"] < 1.0
    assert rows[rows["arm"] == "released"]["held_out"].sum() == 0
    bound = ClickBound(("keypoints",), 1.0)
    assert bound.medians(rows)["keypoints"] == pytest.approx(k["error_m"].median())


def test_the_click_bound_needs_clicks_for_every_match() -> None:
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "soccertrack_calib_clicks_117093.yaml").read_text()
    )
    cfg = PanoramaCalibrationConfig.from_dict("soccertrack_calib_clicks_117093", raw)
    assert cfg.click_bound is not None and cfg.click_bound.max_median_m == 1.0
    assert cfg.matches[0].clicks == Path("data/clicks/soccertrack_117093_marks.csv")
    del raw["panorama_calibration"]["matches"][0]["clicks"]
    with pytest.raises(ValueError, match="needs a clicks file"):
        PanoramaCalibrationConfig.from_dict("x", raw)


def test_run_and_eval_score_the_clicks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from bfcv.soccertrack_marks import save_clicks

    raw = _step4_match(tmp_path, monkeypatch)
    raw["panorama_calibration"]["matches"][0]["clicks"] = "clicks.csv"
    raw["score"]["click_bound"] = {"arms": ["keypoints", "refit_tps"], "max_median_m": 1.0}
    cfg = PanoramaCalibrationConfig.from_dict("st2_calib", raw)
    assert cli._run_panorama_calibration(cfg) == 1  # the clicks file has no rows yet
    assert "no clicks of 117093" in capsys.readouterr().err
    # Two clicks where the true camera draws a keypoint and a penalty spot.
    rows = [
        {"match": "117093", "frame": 1, "mark": name, "x_m": x, "y_m": y,
         "x_px": _video_px([x, y])[0, 0], "y_px": _video_px([x, y])[0, 1]}
        for name, x, y in (("corner", 0.0, 0.0), ("spot", 11.0, 34.0))
    ]  # fmt: skip
    save_clicks(tmp_path / "clicks.csv", "117093", rows)
    assert cli._run_panorama_calibration(cfg) == 0
    clicks = pd.read_parquet(tmp_path / "out" / "calib" / "clicks.parquet")
    assert len(clicks) == 2 * 5 and clicks["held_out"].sum() == 3  # the corner, 3 arms
    assert cli._eval_panorama_calibration(cfg) == 0
    out = capsys.readouterr().out
    assert "[reported; the step's bound is against the clicks]" in out
    assert "click bound (median of the held-out clicked marks at most 1 m" in out


def _other_venue() -> FisheyeCalibration:
    """A camera of another venue: off in focal length, distortion and homography."""
    return FisheyeCalibration(
        K * np.array([[1.08], [0.94], [1.0]]),
        D + np.array([[0.04], [-0.02], [0.0], [0.0]]),
        K,
        H @ np.array([[1.0, 0.02, 5.0], [0.0, 0.98, -4.0], [0.0, 0.0, 1.0]]),
    )


def test_marks_fit_calibrates_a_new_venue_from_its_marks_alone() -> None:
    from bfcv.soccertrack_calibration import marks_fit

    px = _video_px(GRID)
    f = marks_fit(_other_venue(), GRID, px, SETTINGS, 1000.0)
    between = np.array([[11.0, 34.0], [94.0, 34.0], [40.0, 20.0]])
    np.testing.assert_allclose(f(_video_px(between)), between, atol=0.05)


def test_marks_arm_holds_out_each_clicked_mark_and_all_its_clicks() -> None:
    from bfcv.soccertrack_calibration import mark_means, marks_click_rows

    marks = [("spot_l", 11.0, 34.0), ("spot_r", 94.0, 34.0), ("box", 16.5, 13.84)]
    rows = []
    for frame in (1, 2):
        for name, x, y in marks:
            u, v = _video_px([x, y])[0] + (frame - 1.5)  # half a pixel either way
            rows.append({"mark": name, "x_m": x, "y_m": y, "x_px": u, "y_px": v})
    clicks = pd.DataFrame(rows)
    means = mark_means(clicks)
    assert len(means) == 3
    np.testing.assert_allclose(means.set_index("mark").loc["spot_l", ["x_px", "y_px"]],
                               _video_px([11.0, 34.0])[0])  # fmt: skip
    out = marks_click_rows("m", clicks, GRID, _video_px(GRID), _other_venue(), SETTINGS, 1000.0)
    assert len(out) == 6 and out["held_out"].all() and set(out["arm"]) == {"marks"}
    assert out.groupby("mark")["error_m"].max().max() < 0.3
    assert out.set_index("mark").loc["spot_l", "group"].iloc[0] == "penalty_spot"


def test_the_marks_config_reads_and_refuses_what_it_cannot_fit() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_calib_marks.yaml").read_text())
    cfg = PanoramaCalibrationConfig.from_dict("soccertrack_calib_marks", raw)
    assert cfg.marks is not None and (cfg.marks.start, cfg.marks.smoothing) == ("other", 1000.0)
    assert "marks" in cfg.click_bound.arms  # type: ignore[union-attr]
    for key, value, message in (("start", "neighbour", "other or own"), ("smoothing", 0, "over 0")):
        bad = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_calib_marks.yaml").read_text())
        bad["panorama_calibration"]["marks"][key] = value
        with pytest.raises(ValueError, match=message):
            PanoramaCalibrationConfig.from_dict("x", bad)
    one = yaml.safe_load((REPO_ROOT / "configs" / "soccertrack_calib_marks.yaml").read_text())
    one["panorama_calibration"]["matches"] = one["panorama_calibration"]["matches"][:1]
    with pytest.raises(ValueError, match="needs two matches"):
        PanoramaCalibrationConfig.from_dict("x", one)
