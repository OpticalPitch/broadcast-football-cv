"""The painted-line check of a calibration (``bfcv.line_check``), on a synthetic camera."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from test_soccertrack_positions import D, H, K, _video_px

from bfcv import line_check as lc
from bfcv.pilot.camera import kick_frame_lines, line_card, saved_line_worst
from bfcv.soccertrack_positions import FisheyeCalibration
from bfcv.team_review import TeamReviewConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
TRUE = FisheyeCalibration(K, D, K, H).to_pitch
SHAPE = (760, 1120, 3)
GRASS_BGR = (50, 140, 60)


def _draw(image: np.ndarray, pitch: np.ndarray) -> None:
    px = _video_px(pitch).round().astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [px], False, (245, 245, 245), 2, cv2.LINE_AA)


def _pitch_image(extra_y_m: float | None = None, seed: int = 0) -> np.ndarray:
    """The pitch's painted lines on grass, as the synthetic camera sees them; with
    ``extra_y_m`` another line along the pitch there (a multi-use pitch)."""
    rng = np.random.default_rng(seed)
    image = np.clip(np.array(GRASS_BGR) + rng.normal(0, 4, SHAPE), 0, 255).astype(np.uint8)
    segments, arcs = lc.painted_lines()
    for s in segments:
        t = np.linspace(s.lo, s.hi, 200)
        at = np.full_like(t, s.at)
        _draw(image, np.c_[at, t] if s.axis == "x" else np.c_[t, at])
    for a in arcs:
        angle = np.linspace(0, 2 * np.pi, 400)
        pts = np.c_[a.cx + a.r * np.cos(angle), a.cy + a.r * np.sin(angle)]
        if a.side:
            pts = pts[(pts[:, 0] - a.keep_x) * a.side > 0]
            pts = pts[np.argsort(pts[:, 1])]
        _draw(image, pts)
    if extra_y_m is not None:
        t = np.linspace(0, 105, 200)
        _draw(image, np.c_[t, np.full_like(t, extra_y_m)])
    return image


def _lines(to_pitch: lc.ToPitch, images: list[np.ndarray]) -> dict[str, float]:
    return kick_frame_lines(images, to_pitch, lc.LineCheck())


# The samples -------------------------------------------------------------------------------


def test_samples_keep_clear_of_other_marks_and_stop_short_of_them() -> None:
    samples = lc.line_samples()
    by_line = {}
    for s in samples:
        by_line.setdefault(s.line, []).append(s)
    goal = by_line["left goal line"]
    assert all(s.t >= lc.CLEAR_M for s in goal)
    # beside the goal area the profile stops short of the 6-yard line 5.5 m away
    assert max(s.window for s in goal if 25 < s.t < 43) == pytest.approx(5.5 / 2 - 0.3, abs=0.1)
    middle = [s for s in by_line["far touchline"] if 30 < s.t < 40]
    assert {s.window for s in middle} == {lc.MAX_WINDOW_M}
    # beside the box the profile stops short of its line 13.84 m away
    beside = [s for s in by_line["far touchline"] if 3 < s.t < 14]
    assert max(s.window for s in beside) == pytest.approx(13.84 / 2 - 0.3, abs=0.1)
    # no sample of the halfway line within CLEAR_M of the centre circle
    circle = [s for s in by_line["halfway line"] if abs(abs(s.t - 34.0) - lc.CIRCLE_M) < lc.CLEAR_M]
    assert circle == []
    groups = lc.stretches(samples)
    assert all(len({samples[k].line for k in g}) == 1 for g in groups)
    assert all(samples[g[-1]].t - samples[g[0]].t < lc.STRETCH_M for g in groups)


# The check ---------------------------------------------------------------------------------


def test_a_calibration_on_the_lines_passes() -> None:
    lines = _lines(TRUE, [_pitch_image(seed=k) for k in range(3)])
    judged = {k: v for k, v in lines.items() if np.isfinite(v)}
    assert {"far touchline", "near touchline", "left goal line", "halfway line"} <= set(judged)
    assert lc.worst_m(lines) <= 0.3
    assert lc.line_flags(lines, lc.LineCheck()) == []


def test_a_calibration_off_the_lines_is_flagged_by_how_far() -> None:
    def shifted(px: np.ndarray) -> np.ndarray:  # puts every point 4 m nearer the far side
        return TRUE(px) - np.array([0.0, 4.0])

    lines = _lines(shifted, [_pitch_image(seed=k) for k in range(3)])
    assert lines["far touchline"] == pytest.approx(4.0, abs=0.3)
    assert lines["near touchline"] == pytest.approx(4.0, abs=0.3)
    assert lines["left goal line"] <= 0.3  # a shift along a line does not move it
    flags = lc.line_flags(lines, lc.LineCheck(max_m=2.0))
    assert any(f.startswith("far touchline 4.") for f in flags)
    assert lc.line_flags(lines, lc.LineCheck(max_m=5.0)) == []


def test_another_marking_farther_off_is_not_taken_for_the_line() -> None:
    lines = _lines(TRUE, [_pitch_image(extra_y_m=6.0)])
    assert lines["far touchline"] <= 0.3


def test_a_line_found_in_too_few_stretches_is_not_judged() -> None:
    samples = lc.line_samples()
    groups = lc.stretches(samples)
    names = [samples[g[0]].line for g in groups]
    frames = np.full((2, len(groups)), np.nan)
    far = [i for i, n in enumerate(names) if n == "far touchline"]
    frames[:, far[:2]] = 5.0
    halfway = [i for i, n in enumerate(names) if n == "halfway line"]
    frames[0, halfway] = -0.5
    lines = lc.line_offsets(frames, samples, min_stretches=3)
    assert np.isnan(lines["far touchline"]) and lines["halfway line"] == 0.5
    assert lc.worst_m(lines) == 0.5
    assert np.isnan(lc.worst_m({"a": float("nan")}))


def test_a_frame_without_the_pitch_is_not_judged() -> None:
    lines = _lines(TRUE, [np.full(SHAPE, GRASS_BGR, np.uint8)])
    assert np.isnan(lc.worst_m(lines))
    assert _lines(TRUE, []) == {}


# The settings and the card -----------------------------------------------------------------


def test_the_line_check_settings_refuse_unknown_keys_and_bad_values() -> None:
    assert lc.LineCheck.from_dict(None) == lc.LineCheck()
    assert lc.LineCheck.from_dict({"max_m": 1.5}).max_m == 1.5
    with pytest.raises(ValueError, match="unknown keys"):
        lc.LineCheck.from_dict({"max": 1.5})
    with pytest.raises(ValueError, match="max_m > 0"):
        lc.LineCheck.from_dict({"max_m": 0})


def test_a_review_calibration_with_an_unknown_key_is_refused() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "setpiece_team_check_132831.yaml").read_text())
    assert TeamReviewConfig.from_dict("x", raw).line_check == lc.LineCheck(max_m=3.0)
    raw["team_review"]["calibration"]["lines_check"] = {}
    with pytest.raises(ValueError, match="calibration: unknown keys"):
        TeamReviewConfig.from_dict("x", raw)


def test_the_card_and_the_report_read_it_back(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "setpiece_team_check_132831.yaml").read_text())
    raw["team_review"]["out_dir"] = "out"
    cfg = TeamReviewConfig.from_dict("x", raw)
    halves = {"1st": {"far touchline": 8.3, "halfway line": 0.0, "left box far": np.nan},
              "2nd": {"far touchline": 0.5}}  # fmt: skip
    card = line_card(cfg, tmp_path, halves)
    assert card["halves"]["1st"] == {
        "lines": {"far touchline": 8.3, "halfway line": 0.0, "left box far": None},
        "worst_m": 8.3,
        "flagged": ["far touchline 8.3 m"],
    }
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "line_check.json").write_text(json.dumps(card))
    logged: list[str] = []
    assert saved_line_worst(cfg, tmp_path, logged.append) == {"1st": 8.3, "2nd": 0.5}
    assert len(logged) == 1 and "far touchline 8.3 m" in logged[0]
    raw["team_review"]["calibration"]["smoothing"] = 2.0
    other = TeamReviewConfig.from_dict("x", raw)
    logged.clear()
    assert saved_line_worst(other, tmp_path, logged.append) == {}
    assert "another calibration" in logged[0]
    assert saved_line_worst(cfg, tmp_path / "none", logged.append) == {}
