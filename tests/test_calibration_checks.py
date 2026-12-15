"""W4: the prior on the marks refit, the held-out mark check and the set-piece drift check."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from test_soccertrack_positions import D, H, K, _calibration, _video_px

from bfcv.soccertrack_calibration import (
    CalibrationRefused,
    DriftCheck,
    MarkCheck,
    Prior,
    Refit,
    _pack,
    check_marks,
    drift_m,
    mark_check_rows,
    mark_means,
    mark_shifts,
    refit,
)
from bfcv.soccertrack_positions import FisheyeCalibration
from bfcv.team_review import MarksCalibration, TeamReviewConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
SETTINGS = Refit("soft_l1", 5.0, 5000)
HELD = dataclasses.replace(SETTINGS, prior=Prior(0.2, 20.0, 0.02))
GRID = np.array([(x, y) for x in np.linspace(0, 105, 8) for y in np.linspace(0, 68, 6)])
MARKS = [("centre_spot", 52.5, 34.0), ("spot_l", 11.0, 34.0), ("spot_r", 94.0, 34.0),
         ("box_l_near", 16.5, 54.16), ("box_l_far", 16.5, 13.84), ("box_r_near", 88.5, 54.16),
         ("box_r_far", 88.5, 13.84), ("half_near", 52.5, 68.0), ("half_far", 52.5, 0.0),
         ("corner_l", 0.0, 0.0), ("corner_r", 105.0, 0.0)]  # fmt: skip


def _start() -> FisheyeCalibration:
    """The camera the fit starts from: near, but not at, the true one."""
    return FisheyeCalibration(
        K * np.array([[1.03], [0.98], [1.0]]),
        D + np.array([[0.01], [-0.005], [0.0], [0.0]]),
        K,
        H @ np.array([[1.0, 0.01, 2.0], [0.0, 0.99, -3.0], [0.0, 0.0, 1.0]]),
    )


def _means(noise_px: float = 0.0, seed: int = 0) -> pd.DataFrame:
    pitch = np.array([(x, y) for _, x, y in MARKS])
    px = _video_px(pitch) + np.random.default_rng(seed).normal(0, noise_px, (len(MARKS), 2))
    return pd.DataFrame({"mark": [m for m, _, _ in MARKS], "x_m": pitch[:, 0],
                         "y_m": pitch[:, 1], "x_px": px[:, 0], "y_px": px[:, 1]})  # fmt: skip


# The prior ---------------------------------------------------------------------------------


def test_the_prior_holds_a_fit_on_few_marks_near_its_start() -> None:
    """Five marks around one penalty box, clicked a pixel or two off: unheld, the camera
    runs off from where it started; held, it stays near it."""
    pitch = np.array([[11.0, 34.0], [16.5, 13.84], [16.5, 54.16], [0.0, 30.34], [5.5, 37.66]])
    px = _video_px(pitch) + np.random.default_rng(1).normal(0, 1.5, (5, 2))
    start = _start()
    x0 = _pack(start)
    free, held = _pack(refit(start, pitch, px, SETTINGS)), _pack(refit(start, pitch, px, HELD))
    off = lambda x: np.abs(x[:8] - x0[:8]) / HELD.prior.sigmas(start)  # noqa: E731
    assert off(held).max() < 2.0  # within two sigmas of the start
    assert off(free).max() > 2 * off(held).max()


def test_with_marks_all_over_the_pitch_the_prior_costs_little() -> None:
    m = _means()
    pitch, px = m[["x_m", "y_m"]].to_numpy(), m[["x_px", "y_px"]].to_numpy()
    fitted = refit(_start(), pitch, px, HELD)
    between = np.array([[40.0, 33.0], [80.0, 10.0], [30.0, 60.0]])
    np.testing.assert_allclose(fitted.to_pitch(_video_px(between)), between, atol=0.3)


def test_the_refit_settings_read_the_prior_and_refuse_what_they_do_not_know() -> None:
    base = {"loss": "soft_l1", "f_scale_px": 5, "max_nfev": 5000}
    assert Refit.from_dict(base).prior is None
    held = Refit.from_dict(base | {"prior": {"focal_rel": 0.2, "principal_px": 20,
                                             "distortion": 0.02}})  # fmt: skip
    assert held == HELD
    np.testing.assert_allclose(HELD.prior.sigmas(_start())[:4],
                               [0.2 * 1.03 * 500, 0.2 * 0.98 * 500, 20, 20])  # fmt: skip
    with pytest.raises(ValueError, match="unknown keys"):
        Refit.from_dict(base | {"lr": 1})
    with pytest.raises(ValueError, match="unknown keys"):
        Refit.from_dict(base | {"prior": {"focal_rel": 0.2, "principal_px": 20, "k": 0.02}})
    with pytest.raises(ValueError, match="sigma"):
        Refit.from_dict(base | {"prior": {"focal_rel": 0, "principal_px": 20, "distortion": 1}})


# Held-out marks ----------------------------------------------------------------------------


def test_held_out_marks_of_a_good_click_set_land_near_their_place() -> None:
    rows = mark_check_rows(_means(noise_px=0.3), _start(), HELD, 1000.0)
    assert list(rows.columns) == ["mark", "group", "x_m", "y_m", "loo_m"]
    assert len(rows) == len(MARKS) and rows["loo_m"].median() < 0.3
    check_marks(rows, MarkCheck(median_m=0.5, max_m=2.0))  # passes


def test_a_calibration_over_its_check_is_refused_naming_the_worst_mark() -> None:
    rows = pd.DataFrame({"mark": ["a", "b", "c"], "loo_m": [0.4, 0.6, 9.0]})
    check_marks(rows, MarkCheck(median_m=1.0, max_m=10.0))
    with pytest.raises(CalibrationRefused, match=r"9\.00 m at c"):
        check_marks(rows, MarkCheck(median_m=1.0, max_m=8.0))
    with pytest.raises(CalibrationRefused, match=r"0\.60 m off in the median"):
        check_marks(rows, MarkCheck(median_m=0.5, max_m=10.0))
    with pytest.raises(ValueError, match="median_m <= max_m"):
        MarkCheck.from_dict({"median_m": 2.0, "max_m": 1.0})
    with pytest.raises(ValueError, match="unknown keys"):
        MarkCheck.from_dict({"median_m": 1.0, "max_m": 2.0, "p90_m": 1.5})


# Drift -------------------------------------------------------------------------------------


def _texture(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (60, 80), dtype=np.uint8)
    return cv2.cvtColor(cv2.resize(small, (800, 600), interpolation=cv2.INTER_CUBIC),
                        cv2.COLOR_GRAY2BGR)  # fmt: skip


def test_marks_are_found_where_the_camera_moved_them() -> None:
    ref = _texture()
    moved = np.roll(ref, shift=(-2, 3), axis=(0, 1))  # 3 px right, 2 px up
    marks = np.array([[200.0, 200.0], [400.0, 300.0], [600.0, 400.0], [10.0, 300.0]])
    shift, score = mark_shifts(ref, moved, marks, 24, 8)
    np.testing.assert_array_equal(shift[:3], [[3, -2]] * 3)
    assert (score[:3] > 0.99).all()
    assert np.isnan(shift[3]).all() and np.isnan(score[3])  # too near the edge
    flat = np.full_like(ref, 128)
    assert np.isnan(mark_shifts(flat, flat, marks[:1], 24, 8)[1]).all()  # nothing to match


def test_drift_is_the_median_move_on_the_pitch_of_the_marks_found() -> None:
    check = DriftCheck("ref.mp4", min_marks=2, min_score=0.6)
    to_pitch = lambda px: np.asarray(px, float) / 10.0  # noqa: E731  10 px a metre
    marks = np.array([[100.0, 100.0], [200.0, 100.0], [300.0, 100.0]])
    shift = np.array([[3.0, 4.0], [3.0, 4.0], [30.0, 40.0]])
    half = pytest.approx(0.5)
    assert drift_m(to_pitch, marks, shift, np.array([0.9, 0.9, 0.9]), check) == (half, 3)
    # a mark hidden by a player (low score) is left out
    assert drift_m(to_pitch, marks, shift, np.array([0.9, 0.9, 0.2]), check) == (half, 2)
    d, n = drift_m(to_pitch, marks, shift, np.array([0.9, np.nan, 0.2]), check)
    assert np.isnan(d) and n == 1


def test_the_drift_check_reads_and_refuses_what_it_cannot_do() -> None:
    d = DriftCheck.from_dict({"reference_video": "v.mp4", "max_m": 0.3})
    assert (d.patch_px, d.search_px, d.min_score, d.min_marks, d.max_m) == (24, 24, 0.6, 4, 0.3)
    with pytest.raises(ValueError, match="unknown keys"):
        DriftCheck.from_dict({"reference_video": "v.mp4", "frame": 3})
    with pytest.raises(ValueError, match="patch_px"):
        DriftCheck.from_dict({"reference_video": "v.mp4", "patch_px": 2})
    with pytest.raises(ValueError, match="min_score"):
        DriftCheck.from_dict({"reference_video": "v.mp4", "min_score": 1.5})


# In the review run -------------------------------------------------------------------------


def _club_review(tmp_path: Path, check: MarkCheck | None, drift: DriftCheck | None):
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "setpiece_team_check_118578_club.yaml").read_text()
    )
    cfg = TeamReviewConfig.from_dict("club", raw)
    intrinsics, homography, _ = _calibration(tmp_path)
    m = _means(noise_px=0.3)
    clicks = m.assign(match="x", frame=40)[["match", "frame", "mark", "x_m", "y_m", "x_px",
                                            "y_px"]]  # fmt: skip
    clicks.to_csv(tmp_path / "marks.csv", index=False)
    marks = MarksCalibration(Path("marks.csv"), intrinsics.name, homography.name, 1000.0, HELD,
                             check, drift)  # fmt: skip
    return dataclasses.replace(cfg, marks=marks, match_dir=".")


def test_the_club_config_turns_the_checks_on() -> None:
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "setpiece_team_check_118578_club.yaml").read_text()
    )
    marks = TeamReviewConfig.from_dict("club", raw).marks
    assert marks is not None and marks.refit.prior is not None
    assert marks.check is not None and marks.drift is not None
    bad = raw["team_review"]["calibration"]["marks"] | {"weights": 1}
    with pytest.raises(ValueError, match="unknown keys"):
        MarksCalibration.from_dict(bad)


def test_review_arm_writes_the_held_out_marks_and_refuses_over_the_check(
    tmp_path: Path,
) -> None:
    from bfcv.pilot.camera import review_arm

    report = tmp_path / "out" / "calibration_marks.csv"
    cfg = _club_review(tmp_path, MarkCheck(0.5, 2.0), None)
    arm = review_arm(cfg, tmp_path, tmp_path, report)
    np.testing.assert_allclose(arm(_video_px([[40.0, 20.0]])), [[40.0, 20.0]], atol=0.3)
    assert len(pd.read_csv(report)) == len(MARKS)
    strict = _club_review(tmp_path, MarkCheck(0.001, 0.002), None)
    with pytest.raises(CalibrationRefused):
        review_arm(strict, tmp_path, tmp_path, report)


def test_the_calibration_key_follows_the_clicks_and_the_settings(tmp_path: Path) -> None:
    from bfcv.pilot.camera import calibration_key

    cfg = _club_review(tmp_path, None, None)
    key = calibration_key(cfg, tmp_path)
    assert calibration_key(cfg, tmp_path) == key
    assert calibration_key(dataclasses.replace(cfg, marks=dataclasses.replace(
        cfg.marks, smoothing=10.0)), tmp_path) != key  # fmt: skip
    clicks = pd.read_csv(tmp_path / "marks.csv")
    clicks.loc[0, "x_px"] += 1.0
    clicks.to_csv(tmp_path / "marks.csv", index=False)
    assert calibration_key(cfg, tmp_path) != key


def test_the_drift_reference_is_the_clicked_frame_of_the_reference_video(
    tmp_path: Path,
) -> None:
    from bfcv.pilot.camera import drift_reference

    frames = [_texture(seed) for seed in range(45)]
    writer = cv2.VideoWriter(str(tmp_path / "ref.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25,
                             (800, 600))  # fmt: skip
    if not writer.isOpened():
        pytest.skip("no MJPG writer")
    for f in frames:
        writer.write(f)
    writer.release()
    cfg = _club_review(tmp_path, None, DriftCheck("ref.avi"))
    image, marks_px = drift_reference(cfg, tmp_path, tmp_path)
    # the clicks' frame 40 is 1-based: the 40th frame written
    errs = [np.abs(image.astype(int) - f.astype(int)).mean() for f in frames]
    assert int(np.argmin(errs)) == 39
    np.testing.assert_allclose(marks_px, mark_means(pd.read_csv(tmp_path / "marks.csv"))[
        ["x_px", "y_px"]].to_numpy())  # fmt: skip
    assert drift_reference(_club_review(tmp_path, None, None), tmp_path, tmp_path) is None
