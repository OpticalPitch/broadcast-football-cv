"""A5, SoccerTrack v2, the arbiter of step 4: pitch marks clicked by hand."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_soccertrack_calibration import _step4_match
from test_soccertrack_positions import _video_px
from test_video import _write_video_at

from bfcv import research_cli as cli
from bfcv.soccertrack_marks import (
    Display,
    Mark,
    MarkSession,
    PanoramaMarksConfig,
    compare_rows,
    compare_score_rows,
    load_clicks,
    loupe,
    mark_groups,
    save_clicks,
    seek_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MARKS = (Mark("centre_spot", 52.5, 34.0), Mark("corner", 0.0, 0.0), Mark("spot", 11.0, 34.0))


def test_a_session_places_accepts_skips_and_goes_back() -> None:
    s = MarkSession("m", MARKS, (10, 20))
    s.accept()  # nothing placed: nothing happens
    assert s.index == 0 and not s.clicks
    s.place(5.0, 6.0)
    s.place(5.5, 6.5)  # refined in the loupe
    s.accept()
    assert s.clicks == {"centre_spot": (10, 5.5, 6.5)} and s.mark == MARKS[1]
    s.next_frame()
    s.place(1.0, 2.0)
    s.accept()
    s.skip()
    assert s.mark is None and set(s.clicks) == {"centre_spot", "corner"}
    s.back()
    s.skip()  # skipping a mark again drops nothing it did not have
    assert [r["mark"] for r in s.rows()] == ["centre_spot", "corner"]
    assert s.rows()[1] == {
        "match": "m", "frame": 20, "mark": "corner", "x_m": 0.0, "y_m": 0.0,
        "x_px": 1.0, "y_px": 2.0,
    }  # fmt: skip


def test_clicks_are_saved_per_match(tmp_path: Path) -> None:
    path = tmp_path / "clicks" / "marks.csv"
    assert load_clicks(path, "m") == {}
    s = MarkSession("m", MARKS, (10,))
    s.place(5.0, 6.0)
    s.accept()
    save_clicks(path, "m", s.rows())
    save_clicks(path, "n", [r | {"match": "n"} for r in s.rows()])
    save_clicks(path, "m", [])  # rewrites m only
    assert load_clicks(path, "m") == {} and load_clicks(path, "n") == {"centre_spot": (10, 5, 6)}


def test_the_loupe_magnifies_around_the_click_inside_the_frame() -> None:
    image = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    big, x0, y0 = loupe(image, (5.0, 95.0), Display(0.5, 10, 4))
    assert (x0, y0) == (0, 80) and big.shape == (80, 80, 3)
    np.testing.assert_array_equal(big[::4, ::4], image[80:100, 0:20])


def test_marks_are_grouped_as_the_keypoints_and_the_penalty_spots_apart() -> None:
    clicks = pd.DataFrame({"x_m": [52.5, 0.0, 11.0, 94.0], "y_m": [34.0, 0.0, 34.0, 34.0]})
    assert mark_groups(clicks).tolist() == ["middle", "far_line", "penalty_spot", "penalty_spot"]


def test_clicks_are_compared_with_the_keypoints_and_taken_to_the_pitch() -> None:
    clicks = pd.DataFrame(
        {
            "mark": ["centre_spot", "spot"],
            "x_m": [52.5, 11.0],
            "y_m": [34.0, 34.0],
            "x_px": [100.0, 10.0],
            "y_px": [50.0, 50.0],
        }
    )
    keypoints_pitch = np.array([[52.5, 34.0], [0.0, 0.0]])
    keypoints_px = np.array([[103.0, 54.0], [0.0, 0.0]])
    arms = {"a": lambda q: np.c_[q[:, 0] * 0 + [52.5, 11.0], q[:, 1] * 0 + [36.0, 34.0]]}
    compared = compare_rows(clicks, keypoints_pitch, keypoints_px, arms)
    assert compared["keypoint_px"].iloc[0] == 5.0 and np.isnan(compared["keypoint_px"].iloc[1])
    assert compared["dy_m"].tolist() == [2.0, 0.0]
    value = {r["metric"]: r["value"] for r in compare_score_rows(compared)}
    assert value["error_m_median_all"] == 1.0 and value["dy_m_median_middle"] == 2.0
    assert value["keypoint_px_median_all"] == 5.0


def test_the_shipped_config_reads_and_run_refuses_it() -> None:
    raw = yaml.safe_load(
        (REPO_ROOT / "configs" / "soccertrack_pitch_marks_117093.yaml").read_text()
    )
    cfg = PanoramaMarksConfig.from_dict("soccertrack_pitch_marks_117093", raw)
    assert cfg.match == "117093" and len(cfg.marks) == 19
    assert cfg.clicks.parts[:2] == ("data", "clicks")
    assert cli._run("soccertrack_pitch_marks_117093") == 1


def test_eval_compares_clicks_on_a_synthetic_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _step4_match(tmp_path, monkeypatch)
    (tmp_path / "configs").mkdir(exist_ok=True)
    (tmp_path / "configs" / "st2_calib.yaml").write_text(yaml.safe_dump(raw))
    assert cli._run("st2_calib") == 0
    marks = yaml.safe_load(
        (REPO_ROOT / "configs" / "soccertrack_pitch_marks_117093.yaml").read_text()
    )
    marks["panorama_marks"] |= {
        "calibration_config": "configs/st2_calib.yaml",
        "clicks": "out/clicks.csv",
    }
    marks["score"]["results_dir"] = "out/eval"
    cfg = PanoramaMarksConfig.from_dict("st2_marks", marks)
    assert cli._eval_panorama_marks(cfg) == 1  # no clicks yet
    # The owner clicks two marks exactly where the true camera draws them.
    s = MarkSession("117093", cfg.marks, cfg.frames)
    # The corner is a synthetic keypoint (drawn 1 m off); the other two are not.
    for name in ("centre_spot", "corner_left_far", "penalty_spot_left"):
        s.index = [m.name for m in cfg.marks].index(name)
        mark = cfg.marks[s.index]
        s.place(*_video_px([mark.x_m, mark.y_m])[0])
        s.accept()
    save_clicks(tmp_path / "out" / "clicks.csv", "117093", s.rows())
    assert cli._eval_panorama_marks(cfg) == 0
    out = capsys.readouterr().out
    assert "3 of 19 marks clicked" in out
    results = pd.read_parquet(next((tmp_path / "out" / "eval").glob("st2_marks__*.parquet")))
    value = results.set_index(["variant", "metric"])["value"]
    # MOT feet and clicks follow the true camera, which the synthetic `released` is.
    assert value[("released", "error_m_median_all")] < 1e-6
    assert value[("gsr_fit", "error_m_median_all")] < 0.1
    assert {"released", "keypoints", "refit_tps", "gsr_fit", "clicks"} <= set(results["variant"])
    assert value[("clicks", "keypoint_px_median_all")] > 1.0


def test_seek_frame_reads_a_frame_of_the_video(tmp_path: Path) -> None:
    _write_video_at(tmp_path / "v.avi", 30, 25.0)
    assert seek_frame(tmp_path / "v.avi", 12).ndim == 3
    with pytest.raises(ValueError, match="no frame at 99"):
        seek_frame(tmp_path / "v.avi", 99)
