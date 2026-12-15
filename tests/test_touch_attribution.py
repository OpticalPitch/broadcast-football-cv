"""Learned attribution: candidate features, the held-out protocol, configs and the CLI."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.eval.results import Revision
from bfcv.io import ClipInfo
from bfcv.research_cli import main
from bfcv.touch.attribution import (
    ATTRIBUTION_FEATURE_GROUPS,
    ATTRIBUTION_FEATURES,
    CANDIDATE_COLUMNS,
    ClipAttribution,
    TouchCandidates,
    build_scene,
    candidate_features,
    held_out_attribution,
    pose_rule_pick,
    training_rows,
)
from bfcv.touch.ball_series import BallSeries
from bfcv.touch.config import (
    ATTRIBUTION_GROUP_NAMES,
    AttributionConfig,
    AttributionPassRule,
    AttributionRunConfig,
    ContactConfig,
    HistGbConfig,
    ProximityConfig,
)
from bfcv.touch.contact import TOUCH_COLUMNS, touch_table
from bfcv.touch.contact_eval import (
    Detection,
    attribution_line,
    attribution_pass_line,
    count_clip,
)
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchLabel, TouchWindow
from bfcv.touch.pose import HEAD, L_BIG_TOE, L_HEEL, N_KEYPOINTS, NECK, R_BIG_TOE, R_HEEL
from bfcv.touch.run import POSE_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "e" * 40
DIAM = 16.0
MODEL = HistGbConfig(30, 0.1, 4, 2, 0.0, "balanced", 0)
CFG = AttributionConfig(
    n_candidates=3,
    train_offsets=(-1, 0, 1),
    window_radius=2,
    trend_offset=3,
    pose_radius=2,
    near_height=0.5,
    ball_diameter_m=0.22,
    player_height_m=1.80,
    fold_by="clip",
    model=MODEL,
)
CONTACT = ContactConfig(
    half_window=5, min_samples=3, min_change=float("nan"), nms_radius=0, max_bridge=10
)
PROX = ProximityConfig(float("nan"), 0, 0.3, 0.6, 1.6)
COL = {name: i for i, name in enumerate(ATTRIBUTION_FEATURES)}


def _series(xy: np.ndarray, first_frame: int = 1) -> BallSeries:
    frames = np.arange(first_frame, first_frame + len(xy))
    return BallSeries("SNGS-1", frames, xy, np.full(len(xy), DIAM), np.ones(len(xy), dtype=bool))


def _box(track_id: int, x1: float, y_bottom: float = 400.0, height: float = 100.0) -> GtBox:
    return GtBox(track_id, "player", x1, y_bottom - height, x1 + 40.0, y_bottom)


def _pose_row(frame: int, track_id: int, foot_x: float, foot_y: float) -> list:
    """A 100 px player with the left foot at the given point."""
    kp = np.full((N_KEYPOINTS, 2), -1000.0)
    kp[L_HEEL], kp[L_BIG_TOE] = (foot_x - 5, foot_y), (foot_x + 5, foot_y)
    kp[R_HEEL], kp[R_BIG_TOE] = (foot_x - 45, foot_y), (foot_x - 35, foot_y)
    kp[HEAD], kp[NECK] = (foot_x, foot_y - 100), (foot_x, foot_y - 85)
    flat = np.concatenate([kp, np.full((N_KEYPOINTS, 1), 0.9)], axis=1)
    return ["train", "SNGS-1", "Corner", frame, track_id, 1, 0.0, 100.0, 100.0, *flat.ravel()]


def _crowd(first_frame: int = 1, id_shift: int = 0):
    """Frames 1..40: the ball rests at (500, 390) and leaves to the right from frame 21.
    Player 1's box holds the ball, player 2 stands 30 px to its right, player 3 60 px
    further, player 4 far away; only player 2 has a pose, with a foot 10 px from the ball."""
    t = np.arange(40.0)
    xy = np.stack([500.0 + np.where(t >= 20, 20.0 * (t - 19), 0.0), np.full(40, 390.0)], axis=1)
    series = _series(xy, first_frame)
    boxes = {
        int(f): [
            _box(4 + id_shift, 900.0),
            _box(2 + id_shift, 530.0),
            _box(1 + id_shift, 480.0, height=200.0),
            _box(3 + id_shift, 590.0),
        ]
        for f in series.frame_idx
    }
    pose = pd.DataFrame(
        [_pose_row(int(f), 2 + id_shift, 510.0, 390.0) for f in series.frame_idx[15:25]],
        columns=POSE_COLUMNS,
    )
    return build_scene(series, None, pose, boxes, CONTACT, PROX)


def test_feature_names_are_unique_and_grouped() -> None:
    assert len(set(ATTRIBUTION_FEATURES)) == len(ATTRIBUTION_FEATURES)
    assert list(ATTRIBUTION_FEATURE_GROUPS) == ["box", "size", "motion", "pose"]
    assert not any("frame" in name or "track" in name for name in ATTRIBUTION_FEATURES)


def test_candidates_are_the_nearest_boxes_with_their_box_features() -> None:
    found = candidate_features(_crowd(), 20, CFG)
    assert found is not None
    ids, x = found
    assert ids == [1, 2, 3] and x.shape == (3, len(ATTRIBUTION_FEATURES))
    assert x[:, COL["box_rank"]].tolist() == [1.0, 2.0, 3.0]
    # The ball is inside box 1 (480..520), 30 px left of box 2 and 90 px left of box 3.
    np.testing.assert_allclose(x[:, COL["box_dist"]], [0.0, 0.30, 0.90])
    np.testing.assert_allclose(x[:, COL["box_dist_gap"]], [0.0, 0.30, 0.90])
    assert x[:, COL["ball_inside"]].tolist() == [1.0, 0.0, 0.0]
    # Box 1 is 200 px high and ends 10 px under the ball, the others 100 px.
    np.testing.assert_allclose(x[:, COL["ball_height_in_box"]], [0.95, 0.90, 0.90])
    assert x[:, COL["n_near"]].tolist() == [2.0, 2.0, 2.0]  # boxes 1 and 2 within 0.5 heights
    # The ball rests over frames 18..20, is on the edge of box 1 on 21 and inside box 2 on 22.
    assert x[0, COL["nearest_share"]] == pytest.approx(4 / 5)
    assert x[1, COL["nearest_share"]] == pytest.approx(1 / 5)
    assert x[1, COL["box_dist_min"]] == pytest.approx(0.0)  # the ball enters box 2 on 22
    assert x[1, COL["box_dist_before"]] == pytest.approx(0.0)  # frame 17: still at rest
    assert x[0, COL["box_dist_after"]] == pytest.approx(40.0 / 200.0)  # frame 23: 40 px past


def test_size_motion_and_pose_features() -> None:
    ids, x = candidate_features(_crowd(), 20, CFG)
    # A 16 px ball: at its own depth for a player 131 px high. Box 1 is 200 px, the others 100.
    real = 0.22 / 1.80
    np.testing.assert_allclose(
        x[:, COL["size_ratio"]], [16 / 200 / real, 16 / 100 / real, 16 / 100 / real]
    )
    # The ball leaves to the right: away from player 1 (centre at 500), towards 2 and 3.
    assert x[0, COL["away_cos"]] < 0.5 < 1.0
    assert x[1, COL["away_cos"]] < 0 and x[2, COL["away_cos"]] < 0
    # Only player 2 has a pose: left foot 510..520 at the ball's height, 5 px from it.
    assert x[:, COL["has_pose"]].tolist() == [0.0, 1.0, 0.0]
    assert x[1, COL["foot_dist"]] == pytest.approx(0.05)
    assert x[1, COL["foot_dist_min"]] == pytest.approx(0.05)  # no nearer on the frames around
    assert x[1, COL["head_dist"]] > 0.5
    assert np.isnan(x[[0, 2]][:, [COL["foot_dist"], COL["head_dist"], COL["foot_dist_min"]]]).all()


def test_no_candidates_without_a_ball_position_or_a_box() -> None:
    scene = _crowd()
    assert candidate_features(scene, 99, CFG) is None  # not a frame of the series
    xy = scene.series.xy_px.copy()
    xy[19] = np.nan
    gone = build_scene(
        _series(xy), None, pd.DataFrame(columns=POSE_COLUMNS), scene.boxes, CONTACT, PROX
    )
    assert candidate_features(gone, 20, CFG) is None
    empty = build_scene(scene.series, None, pd.DataFrame(columns=POSE_COLUMNS), {}, CONTACT, PROX)
    assert candidate_features(empty, 20, CFG) is None


def test_features_do_not_depend_on_the_frame_index_or_the_player_ids() -> None:
    ids, x = candidate_features(_crowd(), 20, CFG)
    shifted_ids, shifted = candidate_features(_crowd(first_frame=301, id_shift=50), 320, CFG)
    assert shifted_ids == [i + 50 for i in ids]
    np.testing.assert_array_equal(shifted, x)


def test_training_rows_mark_the_labelled_player_on_the_shifted_frames() -> None:
    scene = _crowd()
    labels = [
        TouchLabel("train", "SNGS-1", 20, 2, 0.0, 0.0, "foot"),
        TouchLabel("train", "SNGS-1", 22, 4, 0.0, 0.0, "foot"),  # player 4 is no candidate there
        TouchLabel("train", "SNGS-1", 25, None, 0.0, 0.0, "foot"),  # no player id
    ]
    x, y = training_rows(scene, labels, CFG)
    assert x.shape == (9, len(ATTRIBUTION_FEATURES))  # 3 offsets, 3 candidates
    assert y.reshape(3, 3).tolist() == [[False, True, False]] * 3
    none_x, none_y = training_rows(scene, labels[1:], CFG)
    assert none_x.shape == (0, len(ATTRIBUTION_FEATURES)) and none_y.shape == (0,)


class Recorder:
    """Scores a candidate by its second feature and logs what it was fitted and used on."""

    log: list[tuple[frozenset[float], frozenset[float]]] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.fitted_on = frozenset(x[:, 0].tolist())
        self.n_features = x.shape[1]

    def score(self, x: np.ndarray) -> np.ndarray:
        Recorder.log.append((self.fitted_on, frozenset(x[:, 0].tolist())))
        return x[:, 1].copy()


def _clip(marker: int, group: str, scores: list[list[float]]) -> ClipAttribution:
    """Feature 0 is the clip's marker, feature 1 the score the fake model gives."""
    width = len(ATTRIBUTION_FEATURES)
    touches = []
    for index, row in enumerate(scores):
        x = np.zeros((len(row), width))
        x[:, 0], x[:, 1] = marker, row
        touches.append(
            TouchCandidates(index, 10 * index + 5, [100 + k for k in range(len(row))], x)
        )
    train_x = np.zeros((4, width))
    train_x[:, 0] = marker
    return ClipAttribution(
        f"SNGS-{marker}", group, train_x, np.array([True, False, False, False]), touches
    )


def test_held_out_attribution_picks_the_best_candidate_with_a_model_from_other_groups() -> None:
    Recorder.log = []
    clips = [
        _clip(1, "m1", [[0.1, 0.9, 0.2], [0.5, 0.5]]),
        _clip(2, "m1", [[0.3, 0.2]]),
        _clip(3, "m2", [[0.0, 0.1, 0.7]]),
    ]
    out = held_out_attribution(clips, Recorder)
    assert [a.track_id for a in out["SNGS-1"]] == [101, 100]  # a tie goes to the nearer box
    assert [a.index for a in out["SNGS-1"]] == [0, 1]
    assert [a.track_id for a in out["SNGS-2"]] == [100] and [a.track_id for a in out["SNGS-3"]] == [
        102
    ]
    np.testing.assert_array_equal(out["SNGS-3"][0].scores, [0.0, 0.1, 0.7])
    # Clips 1 and 2 share a match: neither is scored by a model fitted on the other.
    group = {1.0: "m1", 2.0: "m1", 3.0: "m2"}
    assert len(Recorder.log) == 4
    for fitted, scored in Recorder.log:
        assert not {group[m] for m in fitted} & {group[m] for m in scored}


def test_held_out_attribution_can_hide_feature_columns_and_needs_other_groups() -> None:
    seen = []

    class Narrow(Recorder):
        def fit(self, x: np.ndarray, y: np.ndarray) -> None:
            seen.append(x.shape[1])
            super().fit(x, y)

    clips = [_clip(1, "m1", [[0.1, 0.9]]), _clip(2, "m2", [[0.4, 0.2]])]
    held_out_attribution(clips, Narrow, columns=[0, 1, 2])
    assert seen == [3, 3]
    with pytest.raises(ValueError, match="no training rows outside"):
        held_out_attribution([_clip(1, "m1", [[0.1, 0.9]])], Recorder)


def test_pose_rule_takes_the_nearest_body_point_or_the_nearest_box() -> None:
    x = np.full((3, len(ATTRIBUTION_FEATURES)), np.nan)
    touch = TouchCandidates(0, 5, [7, 8, 9], x)
    assert pose_rule_pick(touch) == 7  # nobody has a pose
    x[1, COL["foot_dist_min"]], x[2, COL["head_dist_min"]] = 0.3, 0.1
    assert pose_rule_pick(touch) == 9


def test_attribution_lines() -> None:
    window = TouchWindow("train", "SNGS-1", 100, 200)
    labels = [TouchLabel("train", "SNGS-1", f, 7, 0.0, 0.0, "foot") for f in (110, 130, 150, 170)]
    frames = (110, 131, 150, 171)
    nearest = count_clip(
        window, labels, [Detection(f, t) for f, t in zip(frames, (7, 3, 3, 7), strict=True)], (2, 5)
    )
    learned = count_clip(
        window, labels, [Detection(f, t) for f, t in zip(frames, (7, 7, 3, 7), strict=True)], (2, 5)
    )
    assert attribution_line("nearest box", nearest, 5) == (
        "nearest box, right player at +-5: all 2/4 (50.0%); kick 1/1 (100.0%); "
        "first_contact 0/1 (0.0%); later 1/2 (50.0%)"
    )
    rule = AttributionPassRule(radius=5, min_gain=0.2)
    assert attribution_pass_line(learned, nearest, rule) == (
        "pass rule +-5: attribution 75.0% (>= 70.0%: yes), first contact right 1 (>= 0: yes) -> met"
    )
    assert attribution_pass_line(learned, nearest, AttributionPassRule(5, 0.3)).endswith("NOT met")
    # More right overall, but the first contact lost: not met.
    lost = attribution_pass_line(nearest, learned, AttributionPassRule(5, -0.5))
    assert "first contact right 0 (>= 1: no)" in lost and lost.endswith("NOT met")


def _config(name: str) -> dict:
    with open(REPO_ROOT / "configs" / f"touch_attr_{name}.yaml") as f:
        return yaml.safe_load(f)


def test_configs_load_and_differ_only_in_the_ball_and_the_inputs() -> None:
    gt = AttributionRunConfig.from_dict("touch_attr_gtball", _config("gtball"))
    track = AttributionRunConfig.from_dict("touch_attr_trackball", _config("trackball"))
    assert gt.ball == "gt" and gt.ball_track is None and gt.kicks is None
    assert track.ball == "track" and track.ball_track is not None
    assert track.kicks == Path("outputs/touch_classifier_trackball_kick/kicks.parquet")
    assert gt.input_touches == Path("outputs/touch_classifier_gtball/touches.parquet")
    assert track.input_touches == Path("outputs/touch_classifier_trackball_kick/touches.parquet")
    for field in ("contact", "proximity", "attribution", "touch_radii", "pass_rule"):
        assert repr(getattr(gt, field)) == repr(getattr(track, field)), field
    a = gt.attribution
    assert (a.n_candidates, a.train_offsets, a.fold_by) == (5, (-2, -1, 0, 1, 2), "match")
    assert a.model == HistGbConfig(200, 0.05, 8, 20, 1.0, "balanced", 0)
    assert gt.pass_rule == AttributionPassRule(radius=5, min_gain=0.03)


@pytest.mark.parametrize("ball", ["gt", "track"])
def test_step_2_configs_differ_from_step_1_only_in_the_pose_and_the_outputs(ball: str) -> None:
    one, two = _config(f"{ball}ball"), _config(f"{ball}ball_k5")
    assert two["paths"].pop("pose") == f"outputs/touch_pose_{ball}ball_k5/pose.parquet"
    assert two.pop("outputs") == {
        "touches": f"outputs/touch_attr_{ball}ball_k5/touches.parquet",
        "candidates": f"outputs/touch_attr_{ball}ball_k5/candidates.parquet",
    }
    del one["paths"]["pose"], one["outputs"]
    assert two == one
    AttributionRunConfig.from_dict(f"touch_attr_{ball}ball_k5", _config(f"{ball}ball_k5"))


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("ball", "source", "tiles", "ball.source must be gt or track"),
        ("attribution", "fold_by", "split", "fold_by must be one of"),
        ("attribution", "train_offsets", [1, 2], "train_offsets must contain 0"),
        ("attribution", "n_candidates", 1, "n_candidates must be at least 2"),
        ("paths", "ball_track", "x.parquet", "paths.ball_track is set if and only if"),
        ("attribution", "feature_groups", ["depth"], "feature_groups must be taken from"),
        ("attribution", "feature_groups", [], "feature_groups must be taken from"),
    ],
)
def test_config_errors(section: str, key: str, value: object, message: str) -> None:
    raw = _config("gtball")
    raw[section][key] = value
    with pytest.raises(ValueError, match=message):
        AttributionRunConfig.from_dict("x", raw)


def test_feature_groups_default_to_all_and_keep_the_table_order() -> None:
    assert ATTRIBUTION_GROUP_NAMES == tuple(ATTRIBUTION_FEATURE_GROUPS)
    raw = _config("gtball")
    assert AttributionRunConfig.from_dict("x", raw).attribution.feature_groups == (
        ATTRIBUTION_GROUP_NAMES
    )
    raw["attribution"]["feature_groups"] = ["motion", "box"]
    assert AttributionRunConfig.from_dict("x", raw).attribution.feature_groups == (
        "box",
        "motion",
    )
    raw["attribution"]["feature_groups"] = ["box", "pose"]
    del raw["paths"]["pose"]
    with pytest.raises(ValueError, match="need paths.pose"):
        AttributionRunConfig.from_dict("x", raw)
    raw["attribution"]["feature_groups"] = ["box", "size", "motion"]
    assert AttributionRunConfig.from_dict("x", raw).pose is None


CLIPS = {"SNGS-1": "1", "SNGS-2": "2", "SNGS-3": "3"}
TOUCHES = (20, 40)


def _labels(game_id: str) -> dict:
    """Frames 1..60: a 10 px ball that rests and is kicked to the right on frames 20 and 40.
    Player 5's box always holds the ball; player 7, the one who touches it, stands just
    beside it on the side the ball leaves from."""
    annotations = []
    x = 300.0
    for f in range(1, 61):
        if f > 20:
            x += 12.0 if f <= 30 or f > 40 else 0.0
        annotations.append(
            {"image_id": f"img{f}", "category_id": 4,
             "bbox_image": {"x": x - 5, "y": 395, "w": 10, "h": 10}}
        )  # fmt: skip
        for track_id, left, width in ((5, x - 20, 60), (7, x - 45, 30), (9, x + 400, 30)):
            annotations.append(
                {"image_id": f"img{f}", "category_id": 1, "track_id": track_id,
                 "attributes": {"role": "player"},
                 "bbox_image": {"x": left, "y": 320, "w": width, "h": 90}}
            )  # fmt: skip
    return {
        "info": {"game_id": game_id},
        "images": [{"file_name": f"{f:06d}.jpg", "image_id": f"img{f}"} for f in range(1, 61)],
        "annotations": annotations,
    }


@pytest.fixture
def attribution_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with three clips from three matches, their touches found on the labelled
    frames and given to the nearest box, which is always the wrong player."""
    config = _config("gtball")
    config["touch_labels"] = {
        "windows": "labels/touch_windows.csv",
        "touches": "labels/touches.csv",
    }
    config["paths"] = {"pose": "out/pose.parquet", "input_touches": "out/in/touches.parquet"}
    config["attribution"]["model"] = {
        "max_iter": 30, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 2,
        "l2_regularization": 0.0, "class_weight": "balanced", "random_state": 0,
    }  # fmt: skip
    config["score"]["results_dir"] = "out/eval"
    config["outputs"] = {
        "touches": "out/attr/touches.parquet",
        "candidates": "out/attr/candidates.parquet",
    }
    for folder in ("configs", "labels", "out/in"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "configs" / "attr.yaml").write_text(yaml.safe_dump(config))
    pd.DataFrame(columns=POSE_COLUMNS).to_parquet(tmp_path / "out" / "pose.parquet")
    pd.DataFrame(
        [{"split": "train", "clip_id": c, "start_frame": 8, "end_frame": 55} for c in CLIPS]
    ).to_csv(tmp_path / "labels" / "touch_windows.csv", index=False)
    pd.DataFrame(
        [
            {"split": "train", "clip_id": c, "frame_idx": f, "track_id": 7, "x_px": 1.0,
             "y_px": 1.0, "body_part": "foot"}
            for c in CLIPS
            for f in TOUCHES
        ]
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)  # fmt: skip
    touch_table(
        [
            {"split": "train", "clip_id": c, "action_class": "Corner", "frame_idx": f,
             "track_id": 5, "body_point": pd.NA, "dist_norm": np.nan,
             "change_diam_per_frame": 1.2}
            for c in CLIPS
            for f in TOUCHES
        ]
    ).to_parquet(tmp_path / "out" / "in" / "touches.parquet", index=False)  # fmt: skip
    clips = []
    for clip_id, game_id in CLIPS.items():
        (tmp_path / clip_id).mkdir()
        (tmp_path / clip_id / "Labels-GameState.json").write_text(json.dumps(_labels(game_id)))
        clips.append(ClipInfo("train", clip_id, tmp_path / clip_id, "Corner", 375))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    return tmp_path


def test_run_and_eval_an_attribution_config(
    attribution_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", "attr"]) == 1
    assert "missing input: out/attr/touches.parquet" in capsys.readouterr().err

    assert main(["run", "attr"]) == 0
    out = capsys.readouterr().out
    assert "config attr  clips 3  ball gt  candidates 5  held out by match" in out
    # 6 touches; 6 labels on 5 frames each with 3 candidates.
    assert "6 touches, 6 with candidates, 0 kicks from the rest kept" in out
    assert "90 training rows, 30 of the labelled player, 3 held-out groups" in out
    assert "player changed for 6 of 6 touches" in out
    assert "input touches (nearest box), right player at +-5: all 0/6 (0.0%)" in out
    assert "ranker, right player at +-5: all 6/6 (100.0%)" in out
    assert "plain pose rule, right player at +-5: all 0/6" in out  # no pose: the nearest box
    assert "ranker without the pose features, right player at +-5: all 6/6" in out

    touches = pd.read_parquet(attribution_repo / "out" / "attr" / "touches.parquet")
    assert list(touches.columns) == TOUCH_COLUMNS
    assert touches["track_id"].tolist() == [7] * 6
    assert touches["frame_idx"].tolist() == [20, 40] * 3
    assert (touches["change_diam_per_frame"] == 1.2).all()  # every other column as it was
    candidates = pd.read_parquet(attribution_repo / "out" / "attr" / "candidates.parquet")
    assert list(candidates.columns) == CANDIDATE_COLUMNS and len(candidates) == 18
    assert candidates.groupby(["clip_id", "frame_idx"])["picked"].sum().eq(1).all()
    assert candidates.loc[candidates["picked"], "track_id"].eq(7).all()

    assert main(["eval", "attr"]) == 0
    out = capsys.readouterr().out
    assert f"config attr  commit {SHA[:12]}  ball gt  attribution, held out by match" in out
    assert "learned attribution, right player at +-5: all 6/6 (100.0%)" in out
    assert "detections and matches as the input touches: yes" in out
    assert (
        "pass rule +-5: attribution 100.0% (>= 3.0%: yes), first contact right 3 (>= 0: yes) -> met"
    ) in out
    assert "self-check, labels scored against themselves: ok" in out


def test_a_run_without_the_pose_group_reads_no_pose_table(
    attribution_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(attribution_repo / "configs" / "attr.yaml") as f:
        config = yaml.safe_load(f)
    del config["paths"]["pose"]
    config["attribution"]["feature_groups"] = ["box", "size", "motion"]
    (attribution_repo / "configs" / "nopose.yaml").write_text(yaml.safe_dump(config))
    (attribution_repo / "out" / "pose.parquet").unlink()
    assert main(["run", "nopose"]) == 0
    out = capsys.readouterr().out
    assert "ranker, right player at +-5: all 6/6 (100.0%)" in out
    assert "plain pose rule" not in out
    touches = pd.read_parquet(attribution_repo / "out" / "attr" / "touches.parquet")
    assert touches["track_id"].tolist() == [7] * 6


def test_run_keeps_the_player_of_a_kick_from_the_rest(
    attribution_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(attribution_repo / "configs" / "attr.yaml") as f:
        config = yaml.safe_load(f)
    config["paths"]["kicks"] = "out/kicks.parquet"
    (attribution_repo / "configs" / "kept.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "kept"]) == 1
    assert "no kick table: out/kicks.parquet" in capsys.readouterr().err
    pd.DataFrame(
        {"clip_id": ["SNGS-1", "SNGS-2"], "kick_frame": pd.array([20, pd.NA], dtype="Int64")}
    ).to_parquet(attribution_repo / "out" / "kicks.parquet", index=False)
    assert main(["run", "kept"]) == 0
    assert "6 touches, 5 with candidates, 1 kicks from the rest kept" in capsys.readouterr().out
    touches = pd.read_parquet(attribution_repo / "out" / "attr" / "touches.parquet")
    assert touches["track_id"].tolist() == [5, 7, 7, 7, 7, 7]


def test_run_refuses_an_attribution_output_under_data(
    attribution_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(attribution_repo / "configs" / "attr.yaml") as f:
        config = yaml.safe_load(f)
    config["outputs"]["candidates"] = "data/candidates.parquet"
    (attribution_repo / "configs" / "bad.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "bad"]) == 1
    assert "must not be under data/" in capsys.readouterr().err
