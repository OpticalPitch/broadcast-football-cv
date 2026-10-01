"""``run_pipeline``: per-clip runs combined into the three output tables, thesis order."""

from pathlib import Path

import pandas as pd
import pytest

from bfcv import pipeline
from bfcv.io import ClipInfo, OutputPaths
from bfcv.pipeline import BALL_COLUMNS, BALL_TRACK_COLUMNS, ClipRun, run_pipeline, write_run


def _clip(split: str, clip_id: str) -> ClipInfo:
    return ClipInfo(split, clip_id, Path("/nowhere") / clip_id, "Corner", 375)


def _fake_run(clip: ClipInfo, stages: object, cfg: object) -> ClipRun:
    if clip.clip_id == "SNGS-3":
        return ClipRun(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "no valid PC frames")
    key = {"split": clip.split, "clip_id": clip.clip_id}
    det = pd.DataFrame([key | {"frame_idx": f, "x_m": 1.0} for f in (1, 2)])
    if clip.clip_id == "SNGS-2":  # no ball: no ball row and no pitch control
        return ClipRun(det, pd.DataFrame(), pd.DataFrame(), None)
    ball = pd.DataFrame([key | {"x_pitch": 50.0}])
    pc = pd.DataFrame([key | {"frame_idx": f, "pc_mean": 0.5} for f in (2, 1)])
    track = pd.DataFrame([key | {"frame_idx": f, "ball_lost": False} for f in (1, 2)])
    return ClipRun(det, ball, pc, None, track)


@pytest.fixture
def clips(monkeypatch: pytest.MonkeyPatch) -> list[ClipInfo]:
    monkeypatch.setattr(pipeline, "run_clip", _fake_run)
    # Discovery order: train before challenge, as the thesis walks the splits.
    return [
        _clip("train", "SNGS-1"),
        _clip("train", "SNGS-2"),
        _clip("train", "SNGS-3"),
        _clip("challenge", "SNGS-4"),
    ]


def test_detections_and_ball_keep_discovery_order(clips: list[ClipInfo]) -> None:
    run = run_pipeline(clips, stages=None, cfg=None)
    assert list(run.detections["clip_id"]) == ["SNGS-1"] * 2 + ["SNGS-2"] * 2 + ["SNGS-4"] * 2
    assert list(run.detections.index) == list(range(6))
    assert list(run.ball["clip_id"]) == ["SNGS-1", "SNGS-4"]


def test_pitch_control_is_sorted_like_the_thesis(clips: list[ClipInfo]) -> None:
    run = run_pipeline(clips, stages=None, cfg=None)
    keys = list(
        zip(
            run.pitch_control["split"],
            run.pitch_control["clip_id"],
            run.pitch_control["frame_idx"],
            strict=True,
        )
    )
    assert keys == [
        ("challenge", "SNGS-4", 1),
        ("challenge", "SNGS-4", 2),
        ("train", "SNGS-1", 1),
        ("train", "SNGS-1", 2),
    ]
    assert list(run.pitch_control.index) == list(range(4))


def test_skipped_clips_are_reported(clips: list[ClipInfo]) -> None:
    run = run_pipeline(clips, stages=None, cfg=None)
    assert run.skipped == [("SNGS-3", "no valid PC frames")]


def test_run_without_ball_writes_empty_ball_table(tmp_path: Path, clips: list[ClipInfo]) -> None:
    run = run_pipeline(clips[1:3], stages=None, cfg=None)
    outputs = OutputPaths(Path("o/det.parquet"), Path("o/ball.parquet"), Path("o/pc.parquet"))
    written = write_run(run, outputs, tmp_path)
    assert written == [tmp_path / p for p in ("o/det.parquet", "o/ball.parquet", "o/pc.parquet")]
    assert list(pd.read_parquet(tmp_path / "o/ball.parquet").columns) == BALL_COLUMNS
    assert pd.read_parquet(tmp_path / "o/pc.parquet").empty
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "o/det.parquet"), run.detections)


def test_output_paths_from_config_section() -> None:
    outputs = OutputPaths.from_dict(
        {"detections": "a", "ball_positions": "b", "pitch_control": "c"}
    )
    assert outputs == OutputPaths(Path("a"), Path("b"), Path("c"))


def test_ball_track_keeps_discovery_order_and_is_written_when_configured(
    tmp_path: Path, clips: list[ClipInfo]
) -> None:
    run = run_pipeline(clips, stages=None, cfg=None)
    assert list(run.ball_track["clip_id"]) == ["SNGS-1"] * 2 + ["SNGS-4"] * 2

    outputs = OutputPaths(
        Path("o/det.parquet"), Path("o/ball.parquet"), Path("o/pc.parquet"), Path("o/bt.parquet")
    )
    written = write_run(run, outputs, tmp_path)
    assert written[-1] == tmp_path / "o/bt.parquet"
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "o/bt.parquet"), run.ball_track)


def test_run_without_track_rows_has_empty_ball_track_columns(clips: list[ClipInfo]) -> None:
    run = run_pipeline(clips[1:3], stages=None, cfg=None)
    assert run.ball_track.empty and list(run.ball_track.columns) == BALL_TRACK_COLUMNS


def test_output_paths_with_ball_track() -> None:
    outputs = OutputPaths.from_dict(
        {"detections": "a", "ball_positions": "b", "pitch_control": "c", "ball_track": "d"}
    )
    assert outputs.ball_track == Path("d")
    assert outputs.all() == [Path("a"), Path("b"), Path("c"), Path("d")]
