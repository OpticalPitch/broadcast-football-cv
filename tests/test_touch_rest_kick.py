"""The set-piece kick from the end of the ball's rest, on synthetic tracklets and clips."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.calibration import _H_COLUMNS, image_to_pitch, project_points
from bfcv.eval.results import Revision
from bfcv.interfaces import FrameMotion, Homographies
from bfcv.io import BallClick, ClipInfo
from bfcv.research_cli import main
from bfcv.touch.ball_track import Tracklet
from bfcv.touch.camera_motion import carry, join_motion, motion_rows
from bfcv.touch.config import (
    CameraMotionRunConfig,
    RestKickConfig,
    RestKickPassRule,
    RestKickRunConfig,
)
from bfcv.touch.contact import TOUCH_COLUMNS, touch_table
from bfcv.touch.contact_eval import Detection, count_clip, kick_recall, rest_kick_pass_line
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchLabel, TouchWindow
from bfcv.touch.rest_kick import (
    KICK_COLUMNS,
    Seed,
    kick_from_rest,
    kick_touch,
    merge_kick,
    seed_from_click,
    seed_from_pitch,
    tracklet_rest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "d" * 40
DIAM = 16.0
CFG = RestKickConfig(
    rest_diam=1.0,
    seed_boxes=5,
    min_rest_boxes=10,
    max_seed_dist_diam=3.0,
    seed_frames=(1, 2, 3),
    replace_radius=5,
)
CLIP = ClipInfo("train", "SNGS-1", Path("x"), "Corner", 375)


def _tracklet(frames: list[int], xy: np.ndarray) -> Tracklet:
    return Tracklet(list(frames), list(xy), [0.6] * len(frames), [DIAM] * len(frames))


def _resting(first: int, n_rest: int, at: tuple[float, float], n_flight: int = 0) -> Tracklet:
    """A ball at rest for ``n_rest`` frames, then flying right at 2 diameters per frame."""
    xy = np.tile(np.array(at, dtype=float), (n_rest + n_flight, 1))
    xy[n_rest:, 0] += 2 * DIAM * np.arange(1, n_flight + 1)
    return _tracklet(list(range(first, first + n_rest + n_flight)), xy)


def _still(first: int, last: int) -> FrameMotion:
    """A camera that does not move over the frames ``first`` to ``last``."""
    frames = np.arange(first, last + 1)
    valid = np.ones(len(frames), dtype=bool)
    valid[0] = False
    return FrameMotion("SNGS-1", frames, np.tile(np.eye(3), (len(frames), 1, 1)), valid)


def _pan(first: int, last: int, shift_px: float) -> FrameMotion:
    """A pan that moves the image by ``shift_px`` to the right on every frame."""
    motion = _still(first, last)
    H = motion.H.copy()
    H[:, 0, 2] = shift_px
    return FrameMotion("SNGS-1", motion.frame_idx, H, motion.valid)


def test_rest_lasts_until_the_ball_leaves_its_place() -> None:
    rest = tracklet_rest(_resting(20, 15, (500.0, 300.0), n_flight=6), None, CFG)
    assert (rest.start_frame, rest.end_frame, rest.n_boxes) == (20, 34, 15)
    np.testing.assert_allclose(rest.xy_px, [500.0, 300.0])
    np.testing.assert_allclose(rest.end_xy_px, [500.0, 300.0])
    assert rest.diameter_px == DIAM
    # A tracklet that never leaves rests to its end; half a diameter of jitter is rest.
    jitter = _resting(20, 12, (500.0, 300.0))
    jitter.xy_px[7] = jitter.xy_px[7] + np.array([0.5 * DIAM, 0.0])
    assert tracklet_rest(jitter, None, CFG).n_boxes == 12
    # A ball in flight from its first box has a rest of that box only.
    flying = _tracklet([5, 6, 7, 8], np.array([[0.0, 0.0], [40.0, 0.0], [80.0, 0.0], [120.0, 0.0]]))
    assert tracklet_rest(flying, None, CFG).n_boxes == 1


def test_a_pan_is_no_departure_once_the_camera_motion_is_taken_out() -> None:
    frames = list(range(20, 40))
    xy = np.stack([500.0 + 10.0 * np.arange(20), np.full(20, 300.0)], axis=1)  # resting, panned
    tracklet = _tracklet(frames, xy)
    assert tracklet_rest(tracklet, None, CFG).n_boxes < 10
    rest = tracklet_rest(tracklet, _pan(1, 60, 10.0), CFG)
    assert rest.n_boxes == 20 and rest.end_frame == 39
    np.testing.assert_allclose(rest.xy_px, [500.0, 300.0])  # pixels of the first frame
    np.testing.assert_allclose(rest.end_xy_px, [690.0, 300.0])  # pixels of its own frame


def test_carry_follows_the_camera_and_stops_at_a_pair_without_motion() -> None:
    motion = _pan(1, 30, 10.0)
    carried = carry(np.array([100.0, 50.0]), 5, motion)
    assert sorted(carried) == list(range(5, 31))
    np.testing.assert_allclose(carried[5], [100.0, 50.0])
    np.testing.assert_allclose(carried[30], [350.0, 50.0])
    valid = motion.valid.copy()
    valid[12] = False  # the pair into frame 13
    broken = carry(
        np.array([100.0, 50.0]), 5, FrameMotion("SNGS-1", motion.frame_idx, motion.H, valid)
    )
    assert sorted(broken) == list(range(5, 13))
    assert carry(np.array([100.0, 50.0]), 99, motion) == {}


def test_join_motion_puts_the_lead_in_before_the_window() -> None:
    lead, window = _pan(1, 20, 10.0), _pan(20, 60, 4.0)
    joined = join_motion(lead, window)
    assert joined.frame_idx.tolist() == list(range(1, 61))
    carried = carry(np.array([0.0, 0.0]), 1, joined)
    np.testing.assert_allclose(carried[20], [190.0, 0.0])
    np.testing.assert_allclose(carried[60], [190.0 + 40 * 4.0, 0.0])
    with pytest.raises(ValueError, match="not in the window"):
        join_motion(_pan(1, 15, 10.0), window)


def test_seed_from_pitch_inverts_the_homography_of_the_first_valid_frame() -> None:
    H = np.array([[0.05, 0.0, 10.0], [0.0, 0.05, 5.0], [0.0, 0.0, 1.0]])  # image to pitch
    frames = np.array([1, 2, 3])
    stack = np.stack([np.full((3, 3), np.nan), H, H])
    hom = Homographies("SNGS-1", frames, stack, np.array([False, True, True]))
    pitch = project_points(H, np.array([[500.0, 300.0]]))[0]
    seed = seed_from_pitch((float(pitch[0]), float(pitch[1])), hom, (1, 2, 3))
    assert seed is not None and seed.frame_idx == 2 and seed.source == "locator"
    np.testing.assert_allclose(seed.xy_px, [500.0, 300.0])
    assert seed_from_pitch((1.0, 1.0), hom, (1,)) is None
    click = seed_from_click(BallClick("train", "SNGS-1", 7, 12.0, 34.0))
    assert (click.frame_idx, click.xy_px.tolist(), click.source) == (7, [12.0, 34.0], "click")


def test_the_candidate_nearest_the_carried_seed_is_the_ball() -> None:
    motion = _pan(1, 80, 10.0)
    seed = Seed(1, np.array([310.0, 300.0]), "locator")  # on frame 20 it lies at x = 500
    ball = _resting(20, 15, (500.0 + 1.5 * DIAM, 300.0), n_flight=5)  # 1.5 diameters off
    for t in (ball,):
        t.xy_px[:] = [
            xy + np.array([10.0 * (f - 20), 0.0]) for f, xy in zip(t.frames, t.xy_px, strict=True)
        ]
    logo = _tracklet(
        list(range(20, 60)), np.stack([900.0 + 10.0 * np.arange(40), np.full(40, 100.0)], axis=1)
    )
    short = _tracklet(
        list(range(20, 25)), np.stack([500.0 + 10.0 * np.arange(5), np.full(5, 300.0)], axis=1)
    )
    kick = kick_from_rest([logo, short, ball], seed, motion, CFG)
    assert kick.status == "picked" and kick.n_candidates == 2  # the short one rests 5 boxes
    assert kick.seed_dist_diam == pytest.approx(1.5)
    assert kick.rest is not None and kick.rest.end_frame == 34 and kick.kick_frame == 35

    # Without the ball the nearest candidate is the logo, far beyond the bound.
    far = kick_from_rest([logo, short], seed, motion, CFG)
    assert far.status == "beyond bound" and far.kick_frame is None and far.seed_dist_diam > 3.0
    assert kick_from_rest([logo, ball], None, motion, CFG).status == "no seed"
    assert kick_from_rest([short], seed, motion, CFG).status == "no candidate"
    # A seed that cannot be carried to the tracklets: no candidate either.
    late = Seed(99, np.array([0.0, 0.0]), "locator")
    assert kick_from_rest([ball], late, motion, CFG).status == "no candidate"


def test_the_kick_goes_to_the_player_nearest_the_resting_ball() -> None:
    kick = kick_from_rest(
        [_resting(20, 15, (500.0, 300.0))],
        Seed(1, np.array([500.0, 300.0]), "click"),
        _still(1, 80),
        CFG,
    )
    boxes = {
        34: [
            GtBox(4, "player", 600.0, 200.0, 640.0, 310.0),
            GtBox(9, "player", 505.0, 210.0, 540.0, 305.0),
        ]
    }
    touch = kick_touch(CLIP, kick, boxes)
    assert list(touch.columns) == TOUCH_COLUMNS
    assert touch["frame_idx"].tolist() == [35] and touch["track_id"].tolist() == [9]
    assert touch["change_diam_per_frame"].isna().all() and touch["body_point"].isna().all()
    assert kick_touch(CLIP, kick, {})["track_id"].isna().all()
    none = kick_from_rest([], None, _still(1, 80), CFG)
    assert len(kick_touch(CLIP, none, boxes)) == 0


def _touch(frame: int, track_id: int = 3) -> dict:
    return {
        "split": "train",
        "clip_id": "SNGS-1",
        "action_class": "Corner",
        "frame_idx": frame,
        "track_id": track_id,
        "body_point": pd.NA,
        "dist_norm": np.nan,
        "change_diam_per_frame": 1.0,
    }


def test_merge_replaces_the_classifier_touches_near_the_kick() -> None:
    touches = touch_table([_touch(10), _touch(31), _touch(40), _touch(41), _touch(90)])
    kick = touch_table([{**_touch(35, track_id=9), "change_diam_per_frame": np.nan}])
    merged = merge_kick(touches, kick, replace_radius=5)
    assert merged["frame_idx"].tolist() == [10, 35, 41, 90]  # 31 and 40 are the kick
    assert merged["track_id"].tolist() == [3, 9, 3, 3]
    assert list(merged.columns) == TOUCH_COLUMNS and str(merged["track_id"].dtype) == "Int64"
    assert merge_kick(touches, touch_table([]), 5)["frame_idx"].tolist() == [10, 31, 40, 41, 90]
    assert merge_kick(touch_table([]), kick, 5)["frame_idx"].tolist() == [35]


def test_pass_line_checks_the_kicks_per_action_and_f1_against_the_baseline() -> None:
    window = TouchWindow("train", "SNGS-1", 100, 200)
    labels = [TouchLabel("train", "SNGS-1", f, 7, 0.0, 0.0, "foot") for f in (110, 140)]
    alone = count_clip(window, labels, [Detection(141, 7), Detection(180, 7)], (2, 5))
    merged = count_clip(
        window, labels, [Detection(111, 7), Detection(141, 7), Detection(180, 7)], (2, 5)
    )
    assert kick_recall(alone, 5) == (0, 1) and kick_recall(merged, 5) == (1, 1)
    rule = RestKickPassRule(5, {"Corner": 0.5})
    line = rest_kick_pass_line([(CLIP, merged)], [(CLIP, alone)], rule)
    assert line == "pass rule +-5: kick Corner 1/1 (>= 50.0%: yes), F1 80.0% (>= 50.0%: yes) -> met"
    back = rest_kick_pass_line([(CLIP, alone)], [(CLIP, merged)], rule)
    assert back.endswith("-> NOT met") and "kick Corner 0/1" in back and "(>= 80.0%: no)" in back


def test_configs_load_with_the_fixed_rule_and_pass_bounds() -> None:
    with open(REPO_ROOT / "configs" / "touch_classifier_trackball_kick.yaml") as f:
        raw = yaml.safe_load(f)
    cfg = RestKickRunConfig.from_dict("touch_classifier_trackball_kick", raw)
    assert cfg.rest_kick == RestKickConfig(1.0, 5, 10, 3.0, (1, 2, 3, 4, 5), 5)
    assert cfg.pass_rule == RestKickPassRule(5, {"Corner": 0.588, "Direct free-kick": 0.875})
    # 10 of 17 and 14 of 16 pass, one kick fewer does not.
    assert 10 / 17 >= 0.588 > 9 / 17 and 14 / 16 >= 0.875 > 13 / 16
    assert cfg.ball == "track" and (REPO_ROOT / cfg.ball_track_config).is_file()
    assert cfg.classifier_touches == Path("outputs/touch_classifier_trackball/touches.parquet")
    raw["score"]["pass_rule"]["radius"] = 3
    with pytest.raises(ValueError, match="pass_rule.radius"):
        RestKickRunConfig.from_dict("x", raw)
    with open(REPO_ROOT / "configs" / "touch_camera_motion_leadin.yaml") as f:
        lead_raw = yaml.safe_load(f)
    with open(REPO_ROOT / "configs" / "touch_camera_motion.yaml") as f:
        window_raw = yaml.safe_load(f)
    lead = CameraMotionRunConfig.from_dict("touch_camera_motion_leadin", lead_raw)
    window = CameraMotionRunConfig.from_dict("touch_camera_motion", window_raw)
    assert lead.lead_in_first_frame == 1 and window.lead_in_first_frame is None
    assert lead.motion == window.motion and lead.output != window.output


KICK = {"SNGS-1": 41, "SNGS-2": 51}  # the labelled kick; the rest ends one frame before
BALL = (500.0, 300.0)
WORLD_TO_IMAGE = np.array([[8.0, 0.5, 900.0], [0.3, 9.0, 500.0], [0.0, 0.0, 1.0]])


def _labels() -> dict:
    """Frames 1..120 with one player standing at the resting ball."""
    return {
        "info": {"game_id": "1"},
        "images": [{"file_name": f"{f:06d}.jpg", "image_id": f"img{f}"} for f in range(1, 121)],
        "annotations": [
            {
                "image_id": f"img{f}",
                "category_id": 1,
                "track_id": 7,
                "attributes": {"role": "player"},
                "bbox_image": {"x": 505, "y": 215, "w": 30, "h": 90},
            }
            for f in range(1, 121)
        ],
    }


@pytest.fixture
def kick_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with two clips: boxes on a ball that rests until its kick and is not
    seen after it, a logo that never moves, and every table the run reads."""
    with open(REPO_ROOT / "configs" / "touch_classifier_trackball_kick.yaml") as f:
        config = yaml.safe_load(f)
    with open(REPO_ROOT / "configs" / "touch_ball_track_stab.yaml") as f:
        track_config = yaml.safe_load(f)
    track_config["ball_boxes"]["dir"] = str(tmp_path / "boxes")
    track_config["paths"]["camera_motion"] = "out/window_motion.parquet"
    config["paths"] = {
        "ball_track_config": "configs/track.yaml",
        "lead_in_motion": "out/lead_motion.parquet",
        "ball_positions": "out/ball_positions.parquet",
        "homographies": "cache/homographies.parquet",
        "clicks": "labels/ball_clicks.csv",
        "classifier_touches": "out/classifier/touches.parquet",
    }
    config["touch_labels"] = {
        "windows": "labels/touch_windows.csv",
        "touches": "labels/touches.csv",
    }
    config["score"]["results_dir"] = "out/eval"
    config["score"]["pass_rule"] = {"radius": 5, "min_kick_recall": {"Corner": 1.0}}
    config["outputs"] = {"touches": "out/kick/touches.parquet", "kicks": "out/kick/kicks.parquet"}
    for folder in ("configs", "labels", "out", "out/classifier", "cache", "boxes"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "configs" / "kick.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "configs" / "track.yaml").write_text(yaml.safe_dump(track_config))

    clips, motion_tables, lead_tables, touch_rows, label_rows, window_rows = [], [], [], [], [], []
    for clip_id, kick in KICK.items():
        clip = ClipInfo("train", clip_id, tmp_path / clip_id, "Corner", 375)
        clips.append(clip)
        (tmp_path / clip_id).mkdir()
        (tmp_path / clip_id / "Labels-GameState.json").write_text(json.dumps(_labels()))
        # The detector ran on frames 20..110: the ball until the frame before the kick, a
        # logo on every frame.
        run_frames = np.arange(20, 111)
        ball_frames = np.arange(20, kick)
        det_frame = np.concatenate([ball_frames, run_frames])
        centre = np.concatenate(
            [np.tile(BALL, (len(ball_frames), 1)), np.tile((1200.0, 150.0), (len(run_frames), 1))]
        )
        np.savez(
            tmp_path / "boxes" / f"{clip_id}__tiles2x.npz",
            run_frames=run_frames,
            det_frame=det_frame,
            det_bbox=np.concatenate([centre - 8, centre + 8], axis=1),
            det_score=np.full(len(det_frame), 0.6),
        )
        for first, last, tables in ((20, 110, motion_tables), (1, 20, lead_tables)):
            frames = np.arange(first, last + 1)
            valid = np.ones(len(frames), dtype=bool)
            valid[0] = False
            motion = FrameMotion(clip_id, frames, np.tile(np.eye(3), (len(frames), 1, 1)), valid)
            tables.append(motion_rows(clip, motion, np.where(valid, 100, 0)))
        window_rows.append(
            {"split": "train", "clip_id": clip_id, "start_frame": 25, "end_frame": 105}
        )
        for frame in (kick, kick + 30):
            label_rows.append(
                {"split": "train", "clip_id": clip_id, "frame_idx": frame, "track_id": 7,
                 "x_px": 1.0, "y_px": 1.0, "body_part": "foot"}
            )  # fmt: skip
        # The classifier found the second touch, and for SNGS-2 a touch 3 frames off the kick.
        touch_rows.append({**_touch(kick + 30, 7), "clip_id": clip_id})
        if clip_id == "SNGS-2":
            touch_rows.append({**_touch(kick + 3, 5), "clip_id": clip_id})
    pd.concat(motion_tables).to_parquet(tmp_path / "out" / "window_motion.parquet", index=False)
    pd.concat(lead_tables).to_parquet(tmp_path / "out" / "lead_motion.parquet", index=False)
    pd.DataFrame(window_rows).to_csv(tmp_path / "labels" / "touch_windows.csv", index=False)
    pd.DataFrame(label_rows).to_csv(tmp_path / "labels" / "touches.csv", index=False)
    touch_table(touch_rows).to_parquet(
        tmp_path / "out" / "classifier" / "touches.parquet", index=False
    )
    # SNGS-1 has a position from the locator, SNGS-2 a click.
    pitch = project_points(image_to_pitch(WORLD_TO_IMAGE), np.array([BALL]))[0]
    pd.DataFrame(
        [{"split": "train", "clip_id": "SNGS-1", "action_class": "Corner", "x_pitch": pitch[0],
          "y_pitch": pitch[1], "n_raw_detections": 5, "n_interpolated": 0, "autonomous": True}]
    ).to_parquet(tmp_path / "out" / "ball_positions.parquet", index=False)  # fmt: skip
    cache = pd.DataFrame([WORLD_TO_IMAGE.ravel()] * 3, columns=_H_COLUMNS)
    cache.insert(0, "frame_idx", [1, 2, 3])
    cache.insert(0, "clip_id", "SNGS-1")
    cache.insert(0, "split", "train")
    cache.to_parquet(tmp_path / "cache" / "homographies.parquet", index=False)
    pd.DataFrame(
        [
            {
                "split": "train",
                "clip_id": "SNGS-2",
                "frame_idx": 4,
                "x_px": BALL[0] + 20,
                "y_px": BALL[1],
            }
        ]
    ).to_csv(tmp_path / "labels" / "ball_clicks.csv", index=False)
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    return tmp_path


def test_run_and_eval_the_kick_from_the_rest(
    kick_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", "kick"]) == 1
    assert "missing input: out/kick/kicks.parquet" in capsys.readouterr().err

    assert main(["run", "kick"]) == 0
    out = capsys.readouterr().out
    assert "config kick  clips 2  ball track" in out
    assert "train/SNGS-1: picked, seed locator, 2 candidates, nearest 0.0 diam" in out
    # The click is 20 px beside the ball: 1.2 diameters.
    assert "train/SNGS-2: picked, seed click, 2 candidates, nearest 1.2 diam" in out
    assert "2 classifier touches, 2 after the merge" in out
    assert "Corner: 2 clips, picked 2" in out

    kicks = pd.read_parquet(kick_repo / "out" / "kick" / "kicks.parquet")
    assert list(kicks.columns) == KICK_COLUMNS
    assert kicks["kick_frame"].tolist() == [41, 51] and kicks["track_id"].tolist() == [7, 7]
    assert kicks["n_rest_boxes"].tolist() == [21, 31] and kicks["seed_frame"].tolist() == [1, 4]
    touches = pd.read_parquet(kick_repo / "out" / "kick" / "touches.parquet")
    assert list(touches.columns) == TOUCH_COLUMNS
    # The classifier touch 3 frames off the kick of SNGS-2 is replaced by the kick.
    assert touches["frame_idx"].tolist() == [41, 71, 51, 81]
    assert touches["track_id"].tolist() == [7, 7, 7, 7]

    assert main(["eval", "kick"]) == 0
    out = capsys.readouterr().out
    assert f"config kick  commit {SHA[:12]}  ball track  classifier touches with the kick" in out
    assert "classifier alone: kicks Corner 1/2" in out
    assert "with the kick from the rest: kicks Corner 2/2" in out
    assert "also no touch before the kick: kicks Corner 2/2" in out
    # Alone 3 detections for 4 labels, all right; merged 4 of 4.
    assert (
        "pass rule +-5: kick Corner 2/2 (>= 100.0%: yes), F1 100.0% (>= 85.7%: yes) -> met"
    ) in out
    assert "self-check, labels scored against themselves: ok" in out
    results = pd.read_parquet(kick_repo / "out" / "eval" / f"kick__{SHA[:12]}.parquet")
    kick_rows = results[(results["variant"] == "All") & (results["metric"] == "recall_kick_5")]
    assert kick_rows["value"].tolist() == [1.0]


def test_run_keeps_the_classifier_touches_where_no_resting_ball_is_near_the_seed(
    kick_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clicks = pd.read_csv(kick_repo / "labels" / "ball_clicks.csv")
    clicks["x_px"] = BALL[0] + 100  # 6 diameters beside the ball
    clicks.to_csv(kick_repo / "labels" / "ball_clicks.csv", index=False)
    (kick_repo / "cache" / "homographies.parquet").unlink()
    pd.DataFrame(columns=["split", "clip_id", "frame_idx", *_H_COLUMNS]).astype(
        {"frame_idx": "int64"}
    ).to_parquet(kick_repo / "cache" / "homographies.parquet", index=False)
    assert main(["run", "kick"]) == 0
    out = capsys.readouterr().out
    assert "train/SNGS-1: no seed, seed none" in out
    assert "train/SNGS-2: beyond bound, seed click, 2 candidates, nearest 6.2 diam" in out
    assert "Corner: 2 clips, beyond bound 1, no seed 1" in out
    touches = pd.read_parquet(kick_repo / "out" / "kick" / "touches.parquet")
    assert touches["frame_idx"].tolist() == [71, 81, 54]  # the classifier touches as they were
    kicks = pd.read_parquet(kick_repo / "out" / "kick" / "kicks.parquet")
    assert kicks["kick_frame"].isna().all()
    assert main(["eval", "kick"]) == 0
    assert "-> NOT met" in capsys.readouterr().out


def test_run_needs_its_tables_and_refuses_an_output_under_data(
    kick_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (kick_repo / "out" / "lead_motion.parquet").unlink()
    assert main(["run", "kick"]) == 1
    assert "no lead-in camera motion table: out/lead_motion.parquet" in capsys.readouterr().err
    with open(kick_repo / "configs" / "kick.yaml") as f:
        config = yaml.safe_load(f)
    config["outputs"]["kicks"] = "data/kicks.parquet"
    (kick_repo / "configs" / "bad.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "bad"]) == 1
    assert "must not be under data/" in capsys.readouterr().err
