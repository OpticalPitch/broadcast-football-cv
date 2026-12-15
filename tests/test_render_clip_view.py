"""The clip viewer's loading, overlays and annotated MP4 (``bfcv.render.clip_view``;
``docs/plans/ACTIVE.md`` section 5.14): every rendered frame is the table frame it
claims to be."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from clip_fixture import (
    BALL_BRIDGED,
    BALL_MISSING,
    NO_CALIB,
    SHOTS,
    SIZE,
    VIDEO,
    ball_px,
    decode_index,
    make_run,
)

from bfcv.engine import exports, schema
from bfcv.engine.run import RUN_FILE, SOURCE_FILE
from bfcv.eval.results import Revision
from bfcv.registry import RegistryError
from bfcv.render import clip_view as cv
from bfcv.render.theme import DARK

REVISION = Revision(commit="1" * 40, dirty=False)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory):
    return make_run(tmp_path_factory.mktemp("clip"))


@pytest.fixture(scope="module")
def view(run) -> cv.RunView:
    result, videos, reg = run
    return cv.load_run(result.run_dir, videos, reg)


def decode_video(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        out.append(img)
    cap.release()
    return out


# ---------------------------------------------------------------------------------------
# Loading


def test_load_run_reads_every_table_and_export(view: cv.RunView) -> None:
    assert view.run_id == "clip_run"
    assert view.fps == 25.0
    assert len(view.frames) == 75
    assert list(view.shots["shot_type"]) == [s[2] for s in SHOTS]
    assert view.tracks is not None and view.ball is not None
    assert view.possession is not None and len(view.possession) == 75
    assert view.calibration_valid is not None
    assert not view.calibration_valid.loc[list(NO_CALIB)].any()
    assert view.spans is not None and view.stats is not None and view.quality is not None
    assert view.commercial_status == "research-only"
    assert view.redistribution == "no"
    assert {"ingest/frames.parquet", "possession/possession.parquet", exports.SPANS_FILE} <= set(
        view.read
    )
    assert all(len(sha) == 64 for sha in view.read.values())


def test_a_run_without_possession_loads_without_it(tmp_path: Path) -> None:
    result, videos, reg = make_run(tmp_path, possession=False)
    v = cv.load_run(result.run_dir, videos, reg)
    assert v.possession is None and v.spans is None and v.stats is None and v.quality is None
    assert v.tracks is not None


def test_a_folder_that_is_not_a_run_is_refused(tmp_path: Path, run) -> None:
    _, videos, reg = run
    with pytest.raises(cv.ViewError, match="run.json"):
        cv.load_run(tmp_path, videos, reg)


def test_a_changed_video_is_refused(tmp_path: Path) -> None:
    result, videos, reg = make_run(tmp_path)
    with (videos / VIDEO).open("ab") as f:
        f.write(b"\0" * 16)
    with pytest.raises(cv.ViewError, match="fingerprint"):
        cv.load_run(result.run_dir, videos, reg)


def test_a_stale_export_is_refused(tmp_path: Path) -> None:
    result, videos, reg = make_run(tmp_path)
    path = result.run_dir / exports.STATS_FILE
    path.write_text(path.read_text().replace("match_stats", "match_stats "))
    with pytest.raises(cv.ViewError, match="stale"):
        cv.load_run(result.run_dir, videos, reg)


def test_a_missing_required_table_is_refused(tmp_path: Path) -> None:
    result, videos, reg = make_run(tmp_path)
    (result.run_dir / "shots" / "shots.parquet").unlink()
    with pytest.raises(cv.ViewError, match="shots"):
        cv.load_run(result.run_dir, videos, reg)


def test_an_unregistered_video_is_refused(tmp_path: Path) -> None:
    result, videos, reg = make_run(tmp_path)
    (reg / "footage.csv").write_text((reg / "footage.csv").read_text().splitlines()[0] + "\n")
    with pytest.raises(RegistryError):
        cv.load_run(result.run_dir, videos, reg)


def test_the_source_card_names_the_video(view: cv.RunView) -> None:
    source = json.loads((view.run_dir / SOURCE_FILE).read_text())
    assert view.video.as_posix().endswith(source["path"])
    assert json.loads((view.run_dir / RUN_FILE).read_text())["run_id"] == view.run_id


# ---------------------------------------------------------------------------------------
# Range


def test_frame_range_defaults_to_the_whole_run(view: cv.RunView) -> None:
    assert cv.frame_range(view, None, None) == (1, 75)


def test_frame_range_takes_times_half_open(view: cv.RunView) -> None:
    t = view.frames.set_index("frame")["t_s"]
    first, last = cv.frame_range(view, float(t[10]), float(t[20]))
    assert (first, last) == (10, 19)


def test_frame_range_clips_the_end_to_the_run(view: cv.RunView) -> None:
    assert cv.frame_range(view, 1.0, 1e6)[1] == 75


@pytest.mark.parametrize("bounds", [(2.0, 1.0), (1.0, 1.0), (10.0, None), (-5.0, -1.0)])
def test_an_empty_range_is_refused(view: cv.RunView, bounds) -> None:
    with pytest.raises(cv.ViewError, match="run spans"):
        cv.frame_range(view, *bounds)


# ---------------------------------------------------------------------------------------
# Overlays


def test_one_overlay_per_frame_in_order(view: cv.RunView) -> None:
    ovs = cv.overlays(view, 1, 75)
    assert [o.frame for o in ovs] == list(range(1, 76))
    src = view.frames.set_index("frame")["source_frame"]
    assert [o.source_frame for o in ovs] == [int(src[f]) for f in range(1, 76)]
    assert [o.shot_type for o in ovs[29:31]] == ["main_wide", "close"]


def test_overlays_carry_possession_and_ball(view: cv.RunView) -> None:
    ovs = {o.frame: o for o in cv.overlays(view, 1, 75)}
    assert ovs[10].team_possession == "A" and ovs[10].controller is not None
    assert ovs[35].view_state == "other_view" and ovs[35].team_possession == "none"
    assert ovs[BALL_MISSING[0]].ball_state == "missing" and ovs[BALL_MISSING[0]].ball_x is None
    assert ovs[BALL_BRIDGED[0]].ball_state == "bridged"
    assert ovs[10].ball_x == pytest.approx(ball_px(10)[0])


def test_no_pitch_position_without_calibration(view: cv.RunView) -> None:
    ovs = {o.frame: o for o in cv.overlays(view, 1, 75)}
    bad = ovs[NO_CALIB[0]]
    assert bad.calib_valid is False
    assert bad.people and all(p.pitch_x is None for p in bad.people)
    assert bad.ball_pitch is None
    good = ovs[10]
    assert good.calib_valid is True and all(p.pitch_x is not None for p in good.people)
    assert good.ball_pitch is not None


def test_a_ball_rejected_by_possession_is_marked_rejected(view: cv.RunView) -> None:
    poss = view.possession.copy()
    poss.loc[poss["frame"] == 12, "ball_obs"] = "rejected"
    v = dataclasses.replace(view, possession=poss)
    ovs = {o.frame: o for o in cv.overlays(v, 1, 75)}
    assert ovs[12].ball_obs == "rejected" and ovs[11].ball_obs == "observed"


def test_overlays_without_possession_leave_its_fields_empty(tmp_path: Path) -> None:
    result, videos, reg = make_run(tmp_path, possession=False)
    v = cv.load_run(result.run_dir, videos, reg)
    ovs = cv.overlays(v, 1, 75)
    assert all(o.team_possession is None and o.controller is None for o in ovs)
    assert ovs[0].calib_valid is True


def test_interpolated_rows_are_flagged(view: cv.RunView) -> None:
    ovs = {o.frame: o for o in cv.overlays(view, 1, 75)}
    assert any(p.interpolated for p in ovs[10].people)
    assert not any(p.interpolated for p in ovs[11].people)


# ---------------------------------------------------------------------------------------
# Drawing and the MP4


def test_draw_frame_scales_the_picture_under_a_strip(view: cv.RunView) -> None:
    ov = cv.overlays(view, 10, 10)[0]
    img = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    out = cv.draw_frame(img, ov, 640, DARK)
    strip = cv.strip_height(640)
    assert out.shape == (strip + 360, 640, 3)
    assert out.shape[0] % 2 == 0


def test_the_ball_marker_sits_on_the_ball(view: cv.RunView) -> None:
    ov = cv.overlays(view, 10, 10)[0]
    img = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    out = cv.draw_frame(img, dataclasses.replace(ov, people=()), 640, DARK)
    strip = cv.strip_height(640)
    x, y = ball_px(10)
    s = 640 / SIZE[0]
    cx, cy = round(x * s), round(y * s) + strip
    r = cv.ball_radius(ov.ball_d, s)
    ring = out[cy - r - 3 : cy + r + 4, cx - r - 3 : cx + r + 4]
    assert ring.max() > 200  # the white ring is drawn around the ball
    far = out[strip + 10 : strip + 40, 10:40]
    assert far.max() == 0  # nothing drawn away from people and ball


def test_render_mp4_gives_each_table_frame_once(view: cv.RunView, tmp_path: Path) -> None:
    ovs = cv.overlays(view, 1, 75)
    out = tmp_path / "clip.mp4"
    n = cv.render_mp4(view, ovs, out, 640)
    assert n == 75
    decoded = decode_video(out)
    assert len(decoded) == 75
    strip = cv.strip_height(640)
    got = [decode_index(img[strip:]) for img in decoded]
    assert got == [o.source_frame for o in ovs]
    cap = cv2.VideoCapture(str(out))
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(25.0)
    cap.release()


def ring_max(pic: np.ndarray, x: float, r: int) -> int:
    """The brightest pixel around a ring of radius ``r`` at source x (picture scale 2, y 200)."""
    cx, cy = round(x * 2), 200
    return int(pic[cy - r - 2 : cy + r + 3, cx - r - 2 : cx + r + 3].max())


def test_each_frame_carries_its_own_overlay(view: cv.RunView, tmp_path: Path) -> None:
    # The ball jumps between the left and the right of the picture every frame, so an
    # overlay drawn on a neighbouring frame's picture puts the ring on the wrong side.
    ball = view.ball.copy()
    seen = ball["ball_state"] != "missing"
    ball.loc[seen, "x_px"] = np.where(ball.loc[seen, "frame"] % 2 == 0, 60.0, 260.0)
    ball.loc[seen, "y_px"] = 100.0
    v = dataclasses.replace(view, ball=ball, tracks=None)
    ovs = [o for o in cv.overlays(v, 1, 75) if o.ball_x is not None]
    out = tmp_path / "jump.mp4"
    cv.render_mp4(v, ovs, out, 640)
    strip = cv.strip_height(640)
    for ov, img in zip(ovs, decode_video(out), strict=True):
        pic = cv2.cvtColor(img[strip:], cv2.COLOR_BGR2GRAY)
        r = cv.ball_radius(ov.ball_d, 2.0)

        here, there = (60.0, 260.0) if ov.frame % 2 == 0 else (260.0, 60.0)
        assert ring_max(pic, here, r) > 200 and ring_max(pic, there, r) < 160, ov.frame


def test_render_mp4_of_a_range_starts_at_its_first_frame(view: cv.RunView, tmp_path: Path) -> None:
    ovs = cv.overlays(view, 28, 48)  # across both cuts
    out = tmp_path / "part.mp4"
    assert cv.render_mp4(view, ovs, out, 320) == 21
    strip = cv.strip_height(320)
    got = [decode_index(img[strip:]) for img in decode_video(out)]
    assert got == [o.source_frame for o in ovs]


def test_write_view_writes_three_files_and_their_card(view: cv.RunView, tmp_path: Path) -> None:
    out_dir = tmp_path / "view"
    card_path = cv.write_view(view, 1, 75, out_dir, 320, REVISION)
    card = json.loads(card_path.read_text())
    for name in (cv.CLIP_FILE, cv.PAGE_FILE):
        assert card["outputs"][name] == cv.sha256_file(out_dir / name)
    last_t = float(view.frames.set_index("frame")["t_s"][75])
    assert card["range"] == {
        "first_frame": 1,
        "last_frame": 75,
        "n_frames": 75,
        "start_t_s": 0.0,
        "end_t_s": pytest.approx(last_t + 1 / 25),  # the last frame lasts one period
    }
    assert card["read"] == view.read
    assert card["commit"] == REVISION.commit
    assert card["video"]["fingerprint"] == view.source["fingerprint"]
    assert card["commercial_status"] == "research-only"
    assert schema.SCHEMA_VERSION == card["schema_version"]


# ---------------------------------------------------------------------------------------
# Entry point


def test_main_view_renders_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from bfcv.engine import __main__ as engine_main

    result, videos, _ = make_run(tmp_path)
    monkeypatch.setenv("BFCV_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(videos))
    rel = result.run_dir.relative_to(tmp_path / "ws")
    assert engine_main.main(["view", str(rel), "--from", "1.0", "--width", "320"]) == 0
    out = result.run_dir / cv.VIEW_DIR
    card = json.loads((out / cv.CARD_FILE).read_text())
    assert card["range"]["first_frame"] == 26  # t_s 1.0 is processed frame 26
    assert (out / cv.CLIP_FILE).is_file() and (out / cv.PAGE_FILE).is_file()
    assert "page:" in capsys.readouterr().out


def test_main_view_reports_an_empty_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from bfcv.engine import __main__ as engine_main

    result, videos, _ = make_run(tmp_path)
    monkeypatch.setenv("BFCV_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(videos))
    assert engine_main.main(["view", str(result.run_dir), "--from", "50"]) == 2
    assert "run spans" in capsys.readouterr().err
