"""Ball position scoring against the ground-truth ball boxes, on synthetic arrays."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.interfaces import Detections, FrameMotion
from bfcv.io import ClipInfo
from bfcv.research_cli import main
from bfcv.touch.ball_boxes import top_box_positions
from bfcv.touch.ball_track import TRACK_COLUMNS
from bfcv.touch.ball_track_eval import count_clip, pass_rule_line, pool, summary_lines
from bfcv.touch.camera_motion import motion_rows
from bfcv.touch.config import BallTrackRunConfig, TrackPassRule, load_ball_track_run_config
from bfcv.touch.gt_boxes import GtBall

REPO_ROOT = Path(__file__).resolve().parents[1]
RULE = TrackPassRule(
    min_hit_rate=0.75, touch_radius=5, min_touch_hit_both_sides=0.85, max_off_rate=0.10
)
# Window 10..29, detector frames 5..34. GT ball at (100, 100), 10 px wide, frames 5..27.
WINDOW = (10, 29)
FRAMES = np.arange(5, 35)
GT = {f: GtBall(95.0, 95.0, 105.0, 105.0) for f in range(5, 28)}
TOUCHES = [10, 18]


def _box(cx: float, cy: float) -> list[float]:
    return [cx - 5, cy - 5, cx + 5, cy + 5]


def _detections() -> Detections:
    rows = [(f, _box(103, 100), 0.6) for f in range(8, 16)]  # on the ball, frames 8..15
    rows.append((12, _box(500, 500), 0.9))  # frame 12: a wrong box scores higher
    rows += [(f, _box(400, 400), 0.5) for f in range(22, 26)]  # only a wrong box, 22..25
    rows.append((20, _box(100, 100), 0.1))  # below the score floor
    return Detections(
        frame_idx=np.array([r[0] for r in rows]),
        bbox_xyxy_px=np.array([r[1] for r in rows], dtype=float),
        score=np.array([r[2] for r in rows]),
        class_id=np.ones(len(rows), dtype=np.int64),
    )


def _count(min_score: float = 0.25, observed: np.ndarray | None = None):
    xy = top_box_positions(_detections(), FRAMES, min_score)
    if observed is None:
        observed = ~np.isnan(xy[:, 0])
    return count_clip(WINDOW, FRAMES, xy, observed, GT, TOUCHES, 5, (2, 5))


def test_count_clip_counts_window_frames_hits_and_off_frames() -> None:
    c = _count()
    assert c.n_frames == 20
    assert c.n_tracked == 10  # 10..15 and 22..25
    assert c.n_gt == 18  # 10..27
    assert c.n_hit == 5  # 10, 11, 13, 14, 15; frame 12 takes the wrong box
    assert c.n_off == 5  # 12 and 22..25
    assert len(c.errors_px) == 10 and min(c.errors_px) == 3.0
    assert (c.n_observed, c.n_observed_hit, c.n_bridged, c.n_bridged_hit) == (10, 5, 0, 0)


def test_count_clip_counts_only_long_lost_runs() -> None:
    assert _count().n_lost_run == 6  # 16..21 counts, 26..29 is not longer than 5
    low = _count(min_score=0.05)  # frame 20 gets its box
    assert low.n_tracked == 11 and low.n_hit == 6 and low.n_lost_run == 0


def test_count_clip_scores_the_frames_around_the_touches() -> None:
    c = _count()
    assert c.n_touch == 2
    # touch 10: 8..12 all tracked; touch 18: 16..20 none
    assert (c.n_near[2], c.n_near_tracked[2]) == (10, 5)
    # touch 10: 5..15, tracked 8..15; touch 18: 13..23, tracked 13, 14, 15, 22, 23
    assert (c.n_near[5], c.n_near_tracked[5]) == (22, 13)
    assert c.n_both_tracked == {2: 1, 5: 2}
    assert c.n_both_hit == {2: 1, 5: 1}  # after touch 18 there are only wrong boxes


def test_count_clip_splits_observed_and_bridged_positions() -> None:
    observed = np.isin(FRAMES, [10, 11, 22, 23])
    c = _count(observed=observed)
    assert (c.n_observed, c.n_observed_hit) == (4, 2)
    assert (c.n_bridged, c.n_bridged_hit) == (6, 3)  # 12..15 (12 off) and 24, 25 (off)


def test_count_clip_ignores_positions_on_frames_without_ground_truth() -> None:
    xy = np.full((len(FRAMES), 2), np.nan)
    xy[FRAMES >= 28] = [100.0, 100.0]  # GT ends at 27
    c = count_clip(WINDOW, FRAMES, xy, ~np.isnan(xy[:, 0]), GT, [], 5, (2,))
    assert (c.n_tracked, c.n_hit, c.n_off, c.errors_px) == (2, 0, 0, [])
    assert c.n_both_hit == {2: 0} and c.n_near == {2: 0}


def test_pool_sums_counts_and_keeps_all_errors() -> None:
    c = _count()
    p = pool([c, c])
    assert (p.n_frames, p.n_hit, p.n_touch) == (40, 10, 4)
    assert p.n_both_hit == {2: 2, 5: 2} and len(p.errors_px) == 20
    assert _count().n_both_hit == {2: 1, 5: 1}  # pooling leaves its inputs alone
    assert pool([]).n_frames == 0


def test_pass_rule_line_reports_each_condition() -> None:
    line = pass_rule_line("Corner", _count(), RULE)
    assert line.startswith("pass rule Corner: hit 27.8% (>= 75%: no)")
    assert "hit both sides of the touch +-5 50.0% (>= 85%: no)" in line
    assert "off the ball 27.8% (<= 10%: no)" in line and line.endswith("NOT met")
    perfect = np.tile([100.0, 100.0], (len(FRAMES), 1))
    c = count_clip(WINDOW, FRAMES, perfect, np.ones(len(FRAMES), dtype=bool), GT, TOUCHES, 5, (5,))
    assert pass_rule_line("Corner", c, RULE).endswith("-> met")


def test_summary_lines_have_a_row_per_clip_action_and_all() -> None:
    runs = [
        (ClipInfo("train", "SNGS-1", Path("unused"), "Corner", 375), _count()),
        (ClipInfo("train", "SNGS-2", Path("unused"), "Direct free-kick", 375), _count()),
    ]
    lines = summary_lines(runs, (2, 5), RULE)
    assert lines[0].split()[:5] == ["scope", "frames", "track", "n_gt", "hit"]
    assert lines[0].split()[-7:] == ["near2", "near5", "both2", "both5", "bhit2", "bhit5", "touch"]
    assert [line.split()[0] for line in lines[1:3]] == ["SNGS-1", "SNGS-2"]
    assert lines[3].startswith("ALL Corner") and lines[4].startswith("ALL Direct free-kick")
    assert lines[5].split()[:4] == ["ALL", "40", "50.0%", "36"]
    assert [line[:16] for line in lines[6:]] == ["pass rule Corner", "pass rule Direct"]


def test_config_loads_and_checks_the_pass_rule_radius() -> None:
    path = REPO_ROOT / "configs" / "touch_ball_track.yaml"
    cfg = load_ball_track_run_config(path)
    assert cfg.variant == "tiles2x" and cfg.touch_radii == (2, 5) and cfg.lost_run == 5
    assert cfg.pass_rule == RULE and cfg.baseline_min_score == 0.25
    assert cfg.camera_motion is None
    stab = load_ball_track_run_config(REPO_ROOT / "configs" / "touch_ball_track_stab.yaml")
    assert stab.camera_motion == Path("outputs/touch_camera_motion/camera_motion.parquet")
    assert stab.track == cfg.track and stab.output != cfg.output
    assert "~" not in str(cfg.boxes_dir)
    with open(path) as f:
        raw = yaml.safe_load(f)
    raw["score"]["pass_rule"]["touch_radius"] = 3
    with pytest.raises(ValueError, match="touch_radius"):
        BallTrackRunConfig.from_dict("x", raw)


def _labels() -> dict:
    """Frames 1..8 with a 10 px ball at (100, 100) on frames 2..7."""
    box = {"x": 95, "y": 95, "w": 10, "h": 10}
    return {
        "images": [{"file_name": f"{f:06d}.jpg", "image_id": f"img{f}"} for f in range(1, 9)],
        "annotations": [
            {"image_id": f"img{f}", "category_id": 4, "bbox_image": dict(box)} for f in range(2, 8)
        ],
    }


def _repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: tuple[str, ...]) -> None:
    with open(REPO_ROOT / "configs" / "touch_ball_track.yaml") as f:
        config = yaml.safe_load(f)
    config["touch_labels"] = {
        "windows": "labels/touch_windows.csv",
        "touches": "labels/touches.csv",
    }
    config["ball_boxes"]["dir"] = str(tmp_path / "boxes")
    config["outputs"]["ball_track"] = "out/ball_track.parquet"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "track.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "labels").mkdir()
    pd.DataFrame(
        [{"split": "train", "clip_id": "SNGS-1", "start_frame": 3, "end_frame": 6}]
    ).to_csv(tmp_path / "labels" / "touch_windows.csv", index=False)
    pd.DataFrame(
        [
            {
                "split": "train",
                "clip_id": "SNGS-1",
                "frame_idx": 4,
                "track_id": 7,
                "x_px": 1.0,
                "y_px": 1.0,
                "body_part": "foot",
            }
        ]
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)
    (tmp_path / "boxes").mkdir()
    for clip_id in cached:
        np.savez(
            tmp_path / "boxes" / f"{clip_id}__tiles2x.npz",
            run_frames=np.arange(2, 8),
            det_frame=np.array([3, 4, 5]),
            det_bbox=np.array([_box(101, 100), _box(300, 300), _box(99, 100)]),
            det_score=np.array([0.5, 0.5, 0.5]),
        )
    clips = []
    for clip_id in ("SNGS-1", "SNGS-2"):  # SNGS-2 has no window
        (tmp_path / clip_id).mkdir()
        (tmp_path / clip_id / "Labels-GameState.json").write_text(json.dumps(_labels()))
        clips.append(ClipInfo("train", clip_id, tmp_path / clip_id, "Corner", 375))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)


def test_run_dispatches_a_ball_track_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _repo(tmp_path, monkeypatch, cached=("SNGS-1",))
    assert main(["run", "track"]) == 0
    out = capsys.readouterr().out
    assert "config track  clips 1  boxes tiles2x" in out
    assert "== raw boxes: best box per frame, score >= 0.25" in out
    row = next(line for line in out.splitlines() if line.startswith("SNGS-1 Corner"))
    # window 3..6: boxes on 3, 4, 5; hits on 3 and 5; one touch with a hit on both sides
    assert row.split()[2:7] == ["4", "75.0%", "4", "50.0%", "25.0%"]
    assert row.split()[-3:] == ["100.0%", "100.0%", "1"]
    assert "pass rule Corner: hit 50.0%" in out
    # The track: the boxes on 3 and 5 link over the lone wrong box on 4, which is bridged.
    assert "wrote: out/ball_track.parquet" in out
    track_out = out.split("== ball track")[1]
    row = next(line for line in track_out.splitlines() if line.startswith("SNGS-1 Corner"))
    assert row.split()[2:7] == ["4", "75.0%", "4", "75.0%", "0.0%"]
    table = pd.read_parquet(tmp_path / "out" / "ball_track.parquet")
    assert list(table.columns) == TRACK_COLUMNS
    assert table["frame_idx"].tolist() == [2, 3, 4, 5, 6, 7]
    assert table["lost"].tolist() == [True, False, False, False, True, True]
    assert table["observed"].tolist() == [False, True, False, True, False, False]


def test_run_with_camera_motion_reports_the_static_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _repo(tmp_path, monkeypatch, cached=("SNGS-1",))
    with open(tmp_path / "configs" / "track.yaml") as f:
        config = yaml.safe_load(f)
    config["paths"] = {"camera_motion": "out/camera_motion.parquet"}
    (tmp_path / "configs" / "stab.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "stab"]) == 1
    assert "no camera motion table: out/camera_motion.parquet" in capsys.readouterr().err

    frames = np.arange(2, 8)
    H = np.tile(np.eye(3), (6, 1, 1))
    valid = np.array([False, True, True, True, True, True])
    H[0] = np.nan
    clip = ClipInfo("train", "SNGS-1", tmp_path / "SNGS-1", "Corner", 375)
    (tmp_path / "out").mkdir()
    motion_rows(clip, FrameMotion("SNGS-1", frames, H, valid), np.full(6, 50)).to_parquet(
        tmp_path / "out" / "camera_motion.parquet", index=False
    )
    assert main(["run", "stab"]) == 0
    out = capsys.readouterr().out
    # One tracklet (boxes on 3 and 5, 2 px apart): stabilised, and static.
    assert "static test on stabilised positions: 1 of 1 tracklets stabilised, 1 static" in out
    assert "pass rule Corner: hit 75.0%" in out.split("== ball track")[1]


def test_run_refuses_a_ball_track_output_under_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(REPO_ROOT / "configs" / "touch_ball_track.yaml") as f:
        config = yaml.safe_load(f)
    config["outputs"]["ball_track"] = "data/labels/ball_track.parquet"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "track.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    assert main(["run", "track"]) == 1
    assert "must not be under data/" in capsys.readouterr().err


def test_run_names_a_clip_without_cached_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _repo(tmp_path, monkeypatch, cached=())
    assert main(["run", "track"]) == 1
    assert "no cached ball boxes for SNGS-1 (tiles2x)" in capsys.readouterr().err
