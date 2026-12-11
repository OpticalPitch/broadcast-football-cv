"""A5: plain video files as pipeline input, the live TVCalib run, the video run command."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from test_pipeline import _make_clip, _stages

from bfcv import research_cli as cli
from bfcv.calibration import (
    CACHE_COLUMNS,
    TVCalibCache,
    TVCalibRunConfig,
    add_to_cache,
    cached_clip_ids,
    calibrate,
    parse_tvcalib,
    tvcalib_command,
    tvcalib_root,
)
from bfcv.io import ClipInfo, frame_path
from bfcv.pipeline import PipelineConfig, VideoRunConfig, load_config, run_clip
from bfcv.shots import Shot
from bfcv.video import (
    NO_ACTION,
    VIDEO_SPLIT,
    ClipCut,
    VideoClip,
    clip_info,
    extract_frame_range,
    extract_frames,
    frame_range,
    plan_clips,
    probe,
    resample_indices,
    video_root,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "thesis_baseline.yaml"
RUN = TVCalibRunConfig(
    max_frame=3, optim_steps=10, batch_size_seg=2, batch_size_calib=4, device="cpu"
)
WIDTH, HEIGHT, FPS = 64, 48, 25.0


def _write_video(path: Path, n_frames: int) -> None:
    """Frame i is a flat image of brightness 10 * (i + 1); lossless enough to tell apart."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(np.full((HEIGHT, WIDTH, 3), 10 * (i + 1), dtype=np.uint8))
    writer.release()


def test_probe_reads_size_rate_and_length(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write_video(video, 12)
    info = probe(video)
    assert (info.width_px, info.height_px, info.n_frames) == (WIDTH, HEIGHT, 12)
    assert info.fps == pytest.approx(FPS)
    assert frame_range(info, 0.2, None) == (5, 12)
    assert frame_range(info, 0.0, 0.2) == (0, 5)
    assert frame_range(info, 0.0, 99.0) == (0, 12)
    with pytest.raises(ValueError, match="cannot open video"):
        probe(tmp_path / "missing.avi")


def test_extract_frames_writes_the_range_one_based(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write_video(video, 12)
    clip_dir = tmp_path / "frames" / "clip"
    assert extract_frames(video, clip_dir, 0.2, 0.4, 95) == 5
    assert sorted(p.name for p in (clip_dir / "img1").glob("*.jpg")) == [
        f"{i:06d}.jpg" for i in range(1, 6)
    ]
    # Frame 1 of the clip is frame 5 (0-based) of the file: brightness 60.
    first = cv2.imread(str(frame_path(clip_dir, 1)))
    assert first.shape == (HEIGHT, WIDTH, 3) and abs(int(first.mean()) - 60) <= 2
    last = cv2.imread(str(frame_path(clip_dir, 5)))
    assert abs(int(last.mean()) - 100) <= 2


def test_extract_frames_is_idempotent_and_follows_the_range(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write_video(video, 12)
    clip_dir = tmp_path / "clip"
    extract_frames(video, clip_dir, 0.0, None, 95)
    stamp = frame_path(clip_dir, 1).stat().st_mtime_ns
    frame_path(clip_dir, 12).unlink()  # a second call with the same source touches nothing
    assert extract_frames(video, clip_dir, 0.0, None, 95) == 12
    assert frame_path(clip_dir, 1).stat().st_mtime_ns == stamp
    assert not frame_path(clip_dir, 12).is_file()
    # Another range rewrites the directory and leaves no frame of the old one behind.
    assert extract_frames(video, clip_dir, 0.0, 0.12, 95) == 3
    assert len(list((clip_dir / "img1").glob("*.jpg"))) == 3
    with pytest.raises(ValueError, match="no frame between"):
        extract_frames(video, tmp_path / "empty", 5.0, None, 95)


def test_video_root_needs_the_variable_and_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("")
    monkeypatch.delenv("VIDEO_LOCAL_DIR", raising=False)
    with pytest.raises(RuntimeError, match="VIDEO_LOCAL_DIR is not set"):
        video_root(env)
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(tmp_path / "nowhere"))
    with pytest.raises(RuntimeError, match="not found"):
        video_root(env)
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(tmp_path))
    assert video_root(env) == tmp_path


def _video_sections(clips: list[dict]) -> dict:
    return {
        "videos": {
            "frames_dir": "out/frames",
            "work_dir": "out/tv",
            "jpeg_quality": 95,
            "clips": clips,
        },
        "calibration": {
            "max_frame": 3,
            "optim_steps": 10,
            "batch_size_seg": 2,
            "batch_size_calib": 4,
            "device": "cpu",
        },
    }


def test_video_run_config_checks_its_clips() -> None:
    actions = ["Corner"]
    ok = VideoRunConfig.from_dict(_video_sections([{"clip_id": "a", "file": "a.mp4"}]), actions)
    assert ok.clips[0] == VideoClip("a", Path("a.mp4"), 0.0, None, NO_ACTION, VIDEO_SPLIT)
    assert clip_info(ok.clips[0], Path("/f/a")) == ClipInfo(
        VIDEO_SPLIT, "a", Path("/f/a"), NO_ACTION, 1
    )
    bad = [
        ([], "at least one clip"),
        ([{"clip_id": "a", "file": "a.mp4"}, {"clip_id": "a", "file": "b.mp4"}], "unique"),
        ([{"clip_id": "a__b", "file": "a.mp4"}], "must not contain"),
        ([{"clip_id": "a", "file": "a.mp4", "action_class": "Throw-in"}], "action_class"),
        ([{"clip_id": "a", "file": "a.mp4", "start_s": 2, "end_s": 1}], "end_s after"),
    ]
    for clips, message in bad:
        with pytest.raises(ValueError, match=message):
            VideoRunConfig.from_dict(_video_sections(clips), actions)


def test_the_round_trip_config_is_pipeline_ball_click_fallback_on_video() -> None:
    def raw(name: str) -> dict:
        return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())

    base, trip = raw("pipeline_ball_click_fallback"), raw("pipeline_video_roundtrip")
    changed = {k for k in base.keys() | trip.keys() if base.get(k) != trip.get(k)}
    assert changed == {"paths", "outputs", "eval", "videos", "calibration"}
    assert {k for k in base["eval"] if base["eval"][k] != trip["eval"][k]} == {"cohort"}
    cfg = PipelineConfig.from_dict("pipeline_video_roundtrip", trip)
    video = VideoRunConfig.from_dict(trip, cfg.actions)
    assert len(video.clips) == 8
    assert sorted(c.action_class for c in video.clips) == ["Corner"] * 4 + ["Direct free-kick"] * 4
    assert video.calibration.max_frame == 2 * cfg.frame_window + 1


def _calib_json(clip: ClipInfo, frames: list[int]) -> dict:
    return {
        f"{clip.split}__{clip.clip_id}__{f:06d}.jpg": {
            "H_world_to_image": (np.eye(3) * f).tolist(),
            "loss_ndc_total": 0.01 * f,
        }
        for f in frames
    }


def test_parse_tvcalib_gives_cache_rows() -> None:
    clip = ClipInfo("video", "a", Path("/x"), NO_ACTION, 1)
    results = _calib_json(clip, [2, 1]) | {
        "stray.jpg": {"H_world_to_image": np.eye(3).tolist()},
        "video__a__000003.jpg": {"H_world_to_image": [[1.0, 2.0]]},
    }
    table = parse_tvcalib(results)
    assert list(table.columns) == CACHE_COLUMNS
    assert list(table["frame_idx"]) == [1, 2]
    assert table["h00"].tolist() == [1.0, 2.0] and table["h01"].tolist() == [0.0, 0.0]
    assert table["loss_ndc_total"].tolist() == pytest.approx([0.01, 0.02])
    assert parse_tvcalib({}).empty


def test_tvcalib_command_carries_the_frame_size() -> None:
    cmd = tvcalib_command(Path("/tv"), Path("/in"), Path("/out"), (1280, 720), RUN)
    assert cmd[:2] == ["/tv/.venv/bin/python", "/tv/run_inference.py"]
    assert cmd[cmd.index("--image_width") + 1] == "1280"
    assert cmd[cmd.index("--image_height") + 1] == "720"
    assert cmd[cmd.index("--optim_steps") + 1] == "10"
    assert cmd[cmd.index("--device") + 1] == "cpu"


def test_tvcalib_root_needs_a_runnable_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("")
    monkeypatch.delenv("TVCALIB_DIR", raising=False)
    with pytest.raises(RuntimeError, match="TVCALIB_DIR is not set"):
        tvcalib_root(env)
    monkeypatch.setenv("TVCALIB_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="has no"):
        tvcalib_root(env)
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "python").write_text("")
    (tmp_path / "run_inference.py").write_text("")
    assert tvcalib_root(env) == tmp_path


def _frames(clip_dir: Path, n: int) -> None:
    (clip_dir / "img1").mkdir(parents=True)
    for f in range(1, n + 1):
        cv2.imwrite(str(frame_path(clip_dir, f)), np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))


def test_calibrate_stages_the_first_frames_and_reads_the_result(tmp_path: Path) -> None:
    clip = ClipInfo("video", "a", tmp_path / "a", NO_ACTION, 1)
    _frames(clip.clip_path, 5)
    calls = []

    def fake_run(cmd: list[str], cwd: Path, check: bool) -> None:
        images = Path(cmd[cmd.index("--images_path") + 1])
        out = Path(cmd[cmd.index("--output_dir") + 1])
        calls.append((sorted(p.name for p in images.iterdir()), cwd, check))
        (out / "calib.json").write_text(json.dumps(_calib_json(clip, [1, 2, 3])))

    work = tmp_path / "work"
    (work / "out").mkdir(parents=True)
    (work / "out" / "calib.json").write_text("stale")
    table = calibrate(clip, (WIDTH, HEIGHT), tmp_path / "tv", work, RUN, run=fake_run)
    staged = [f"video__a__{f:06d}.jpg" for f in (1, 2, 3)]  # max_frame 3 of 5 frames
    assert calls == [(staged, tmp_path / "tv", True)]
    assert list(table["frame_idx"]) == [1, 2, 3] and set(table["clip_id"]) == {"a"}


def test_calibrate_stages_the_frames_given_that_exist(tmp_path: Path) -> None:
    clip = ClipInfo("video", "a", tmp_path / "a", NO_ACTION, 1)
    _frames(clip.clip_path, 5)
    staged: list[list[str]] = []

    def fake_run(cmd: list[str], cwd: Path, check: bool) -> None:
        images = Path(cmd[cmd.index("--images_path") + 1])
        out = Path(cmd[cmd.index("--output_dir") + 1])
        staged.append(sorted(p.name for p in images.iterdir()))
        (out / "calib.json").write_text(json.dumps(_calib_json(clip, [2, 5])))

    table = calibrate(
        clip, (WIDTH, HEIGHT), tmp_path / "tv", tmp_path / "w", RUN, fake_run, [2, 5, 8]
    )
    assert staged == [[f"video__a__{f:06d}.jpg" for f in (2, 5)]]  # frame 8 does not exist
    assert list(table["frame_idx"]) == [2, 5]


def test_calibrate_fails_loudly(tmp_path: Path) -> None:
    empty = ClipInfo("video", "a", tmp_path / "a", NO_ACTION, 1)
    with pytest.raises(RuntimeError, match="no frame to calibrate"):
        calibrate(empty, (WIDTH, HEIGHT), tmp_path, tmp_path / "w", RUN, run=lambda *a, **k: None)
    _frames(empty.clip_path, 2)
    with pytest.raises(RuntimeError, match="wrote no calib.json"):
        calibrate(empty, (WIDTH, HEIGHT), tmp_path, tmp_path / "w", RUN, run=lambda *a, **k: None)


def test_add_to_cache_replaces_only_the_named_clips(tmp_path: Path) -> None:
    cache = tmp_path / "out" / "h.parquet"
    assert cached_clip_ids(cache) == set()
    a = parse_tvcalib(_calib_json(ClipInfo("video", "a", Path("/x"), NO_ACTION, 1), [1, 2]))
    b = parse_tvcalib(_calib_json(ClipInfo("video", "b", Path("/x"), NO_ACTION, 1), [1]))
    add_to_cache(cache, a, ["a"])
    add_to_cache(cache, b, ["b"])
    assert cached_clip_ids(cache) == {"a", "b"}
    add_to_cache(cache, a.iloc[:1], ["a"])
    table = pd.read_parquet(cache)
    assert sorted(zip(table["clip_id"], table["frame_idx"], strict=True)) == [("a", 1), ("b", 1)]
    served = TVCalibCache(cache).homographies("a")
    assert list(served.frame_idx) == [1] and served.valid.all()


def _labelled_and_bare(tmp_path: Path) -> tuple[ClipInfo, ClipInfo, Path]:
    """A synthetic clip whose label file and JPEGs name the same frames, and its twin
    without the label file."""
    clip, cache_dir = _make_clip(tmp_path, 45, 1)
    # The label file has no entry for frame 5 and counts 44 images: drop both JPEGs.
    for frame in (5, 45):
        frame_path(clip.clip_path, frame).unlink()
    bare_path = tmp_path / "bare" / clip.clip_id
    bare_path.mkdir(parents=True)
    (clip.clip_path / "img1").rename(bare_path / "img1")
    (clip.clip_path / "img1").symlink_to(bare_path / "img1")
    return clip, replace(clip, clip_path=bare_path), cache_dir


def test_a_clip_without_a_label_file_runs_from_its_frames(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    clip, bare, cache_dir = _labelled_and_bare(tmp_path)
    with_labels = run_clip(clip, _stages(cfg, cache_dir, 1)[0], cfg)
    without = run_clip(bare, _stages(cfg, cache_dir, 1)[0], cfg)
    assert with_labels.skip_reason is None and without.skip_reason is None
    assert not with_labels.detections.empty
    pd.testing.assert_frame_equal(with_labels.detections, without.detections)
    pd.testing.assert_frame_equal(with_labels.ball, without.ball)
    pd.testing.assert_frame_equal(with_labels.pitch_control, without.pitch_control)


def test_a_clip_without_labels_and_frames_is_skipped(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    _, _, cache_dir = _labelled_and_bare(tmp_path)
    nothing = ClipInfo("valid", "SNGS-001", tmp_path / "nothing", "Corner", 1)
    run = run_clip(nothing, _stages(cfg, cache_dir, 1)[0], cfg)
    assert run.skip_reason is not None and run.skip_reason.startswith("labels:")


def test_a_clip_without_an_action_has_players_and_no_ball(tmp_path: Path) -> None:
    cfg = load_config(CONFIG)
    clip, bare, cache_dir = _labelled_and_bare(tmp_path)
    reference = run_clip(clip, _stages(cfg, cache_dir, 1)[0], cfg)
    run = run_clip(replace(bare, action_class=NO_ACTION), _stages(cfg, cache_dir, 1)[0], cfg)
    assert run.skip_reason is None
    assert run.ball.empty and run.pitch_control.empty and run.ball_track.empty
    expected = reference.detections.assign(action_class=NO_ACTION)
    pd.testing.assert_frame_equal(run.detections, expected)


def test_run_video_refuses_to_write_under_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "pipeline_video_roundtrip.yaml").read_text())
    raw["paths"]["homographies"] = "data/golden/homographies_tvcalib.parquet"
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    assert cli._run_video("x", raw) == 1
    assert "writes nothing under data/" in capsys.readouterr().err


SHOTS = {
    "cache_dir": "out/shots",
    "cut": {
        "width_px": 160,
        "bins": [16, 4, 4],
        "threshold": 0.3,
        "ratio": 3.0,
        "window": 12,
        "min_shot_frames": 12,
    },
    "main_camera": {
        "sample_frames": 5,
        "green_lo": [35, 40, 40],
        "green_hi": [85, 255, 255],
        "green_share_min": None,
        "box_height_lo": 0.03,
        "box_height_hi": 0.14,
        "min_boxes": 6,
    },
    "detector": {
        "classes": [0],
        "conf": 0.25,
        "imgsz": 1280,
        "augment": False,
        "agnostic_nms": True,
    },
}


def test_a_video_config_without_the_new_keys_reads_as_before() -> None:
    cfg = VideoRunConfig.from_dict(_video_sections([{"clip_id": "a", "file": "a.mp4"}]), ["Corner"])
    assert cfg.shots is None
    assert cfg.clips[0].anchor_frame is None
    for name in ("pipeline_video_pixabay", "pipeline_video_roundtrip"):
        raw = yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())
        video = VideoRunConfig.from_dict(raw, raw["cohort"]["actions"])
        assert video.shots is None and all(c.anchor_frame is None for c in video.clips)


def test_shots_and_anchor_frame_are_read_and_checked() -> None:
    sections = _video_sections([{"clip_id": "a", "file": "a.mp4", "anchor_frame": 137}])
    sections["videos"]["shots"] = SHOTS
    cfg = VideoRunConfig.from_dict(sections, ["Corner"])
    assert cfg.clips[0].anchor_frame == 137
    assert cfg.shots is not None
    assert cfg.shots.cache_dir == Path("out/shots")
    assert cfg.shots.config.main_camera.min_boxes == 6
    assert cfg.shots.detector == SHOTS["detector"]

    bad = [
        ({"anchor_frame": 0}, False, "anchor_frame must be at least 1"),
        ({"anchor_frame": 5, "start_s": 1.0}, False, "anchor_frame or start_s"),
        ({"anchor_frame": 5, "end_s": 9.0}, False, "anchor_frame or start_s"),
        ({"start_s": 1.0}, True, "videos.shots"),
    ]
    for extra, with_shots, message in bad:
        sections = _video_sections([{"clip_id": "a", "file": "a.mp4", **extra}])
        if with_shots:
            sections["videos"]["shots"] = SHOTS
        with pytest.raises(ValueError, match=message):
            VideoRunConfig.from_dict(sections, ["Corner"])


def test_extract_frame_range_puts_the_anchor_on_frame_one(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write_video(video, 12)
    clip_dir = tmp_path / "clip"
    # Frames 4 to 9 of the file (1-based): brightness 40 to 90.
    assert extract_frame_range(video, clip_dir, 4, 9, 95) == 6
    assert len(list((clip_dir / "img1").glob("*.jpg"))) == 6
    assert abs(int(cv2.imread(str(frame_path(clip_dir, 1))).mean()) - 40) <= 2
    assert abs(int(cv2.imread(str(frame_path(clip_dir, 6))).mean()) - 90) <= 2
    # Idempotent for the same range, rewritten for another; None runs to the end.
    stamp = frame_path(clip_dir, 1).stat().st_mtime_ns
    assert extract_frame_range(video, clip_dir, 4, 9, 95) == 6
    assert frame_path(clip_dir, 1).stat().st_mtime_ns == stamp
    assert extract_frame_range(video, clip_dir, 10, None, 95) == 3
    assert len(list((clip_dir / "img1").glob("*.jpg"))) == 3
    with pytest.raises(ValueError, match="no frame"):
        extract_frame_range(video, tmp_path / "empty", 13, None, 95)
    with pytest.raises(ValueError, match="first_frame"):
        extract_frame_range(video, tmp_path / "empty", 0, None, 95)


def _shot(first: int, last: int, main: bool) -> Shot:
    return Shot(first, last, green_share=0.7, box_height=0.08, n_boxes=14.0, main_camera=main)


def test_plan_clips_gives_one_clip_per_main_camera_shot() -> None:
    clip = VideoClip("WY-1", Path("m/a.mp4"), 0.0, None, NO_ACTION)
    shots = [_shot(1, 100, True), _shot(101, 140, False), _shot(141, 400, True)]
    cuts, skipped = plan_clips(clip, shots)
    assert skipped == []
    # The id carries the number of the shot in the file, not a count of the kept ones.
    assert [(c.clip.clip_id, c.first_frame, c.last_frame) for c in cuts] == [
        ("WY-1-s01", 1, 100),
        ("WY-1-s03", 141, 400),
    ]
    assert all(c.clip.file == clip.file and c.clip.action_class == NO_ACTION for c in cuts)


def test_plan_clips_starts_an_anchored_clip_on_its_anchor() -> None:
    shots = [_shot(1, 100, True), _shot(101, 140, False), _shot(141, 400, True)]
    clip = VideoClip("WY-1", Path("m/a.mp4"), 0.0, None, "Corner", anchor_frame=180)
    # With shots: from the anchor to the end of its shot, under the clip's own id.
    assert plan_clips(clip, shots) == ([ClipCut(clip, 180, 400)], [])
    # Without shots: from the anchor to the end of the file.
    assert plan_clips(clip, None) == ([ClipCut(clip, 180, None)], [])
    # An anchor outside the main camera, or past the file, is reported and gives no clip.
    cuts, skipped = plan_clips(
        VideoClip("x", Path("a.mp4"), 0.0, None, "Corner", "video", 120), shots
    )
    assert cuts == [] and "not main camera" in skipped[0]
    cuts, skipped = plan_clips(
        VideoClip("x", Path("a.mp4"), 0.0, None, "Corner", "video", 999), shots
    )
    assert cuts == [] and "past the last frame" in skipped[0]


def _write_video_at(path: Path, n_frames: int, fps: float) -> None:
    """Frame i has brightness 5 * i + 10, so up to 49 frames are told apart."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (WIDTH, HEIGHT))
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(np.full((HEIGHT, WIDTH, 3), 5 * i + 10, dtype=np.uint8))
    writer.release()


def _file_frame(clip_dir: Path, frame: int) -> int:
    """The 0-based frame of the file a clip frame was taken from, by its brightness."""
    return round((cv2.imread(str(frame_path(clip_dir, frame))).mean() - 10) / 5)


def test_resample_indices_takes_the_nearest_frame_from_the_first() -> None:
    assert resample_indices(4, 14, 50.0, 25.0) == [4, 6, 8, 10, 12]
    assert resample_indices(0, 8, 30.0, 25.0) == [0, 1, 2, 4, 5, 6, 7]
    assert resample_indices(3, 9, 25.0, 25.0) == list(range(3, 9))
    # A slower file than the output repeats a frame now and then.
    assert resample_indices(0, 14, 24.0, 25.0) == list(range(13)) + [12, 13]
    assert resample_indices(5, 5, 50.0, 25.0) == []
    with pytest.raises(ValueError, match="positive"):
        resample_indices(0, 5, 0.0, 25.0)


def test_extract_frame_range_resamples_with_the_anchor_on_frame_one(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write_video_at(video, 40, 50.0)
    clip_dir = tmp_path / "clip"
    # File frames 7 to 30 (1-based) at 50 fps, written at 25 fps: every second frame.
    assert extract_frame_range(video, clip_dir, 7, 30, 95, fps=25.0) == 12
    assert [_file_frame(clip_dir, k) for k in range(1, 13)] == list(range(6, 30, 2))
    card = json.loads((clip_dir / "source.json").read_text())
    assert card["fps_out"] == 25.0 and card["fps"] == pytest.approx(50.0)
    # The same range at the file's own rate is another clip and rewrites the directory.
    assert extract_frame_range(video, clip_dir, 7, 30, 95) == 24
    assert "fps_out" not in json.loads((clip_dir / "source.json").read_text())


def test_extract_frames_resamples_a_range_in_seconds(tmp_path: Path) -> None:
    video = tmp_path / "a.avi"
    _write_video_at(video, 30, 30.0)
    clip_dir = tmp_path / "clip"
    # 0.2 s to 0.6 s of a 30 fps file is frames 6 to 17; at 25 fps, 10 frames.
    assert extract_frames(video, clip_dir, 0.2, 0.6, 95, fps=25.0) == 10
    assert [_file_frame(clip_dir, k) for k in range(1, 11)] == [6, 7, 8, 10, 11, 12, 13, 14, 16, 17]


def test_a_video_config_reads_and_checks_its_frame_rate() -> None:
    clips = [{"clip_id": "a", "file": "a.mp4"}]
    assert VideoRunConfig.from_dict(_video_sections(clips), ["Corner"]).fps is None
    sections = _video_sections(clips)
    sections["videos"]["fps"] = 25
    assert VideoRunConfig.from_dict(sections, ["Corner"]).fps == 25.0
    sections["videos"]["fps"] = 0
    with pytest.raises(ValueError, match="videos.fps must be positive"):
        VideoRunConfig.from_dict(sections, ["Corner"])
