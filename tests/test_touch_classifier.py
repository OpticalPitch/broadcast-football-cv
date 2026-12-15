"""The touch classifier's protocol, model adapter, configs and CLI, on synthetic data."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.eval.results import Revision
from bfcv.interfaces import FrameClassifier
from bfcv.io import ClipInfo
from bfcv.research_cli import main
from bfcv.touch.classifier import (
    SCORE_COLUMNS,
    ClipFrames,
    HistGbFrameClassifier,
    held_out_scores,
    inner_folds,
    pick_threshold,
    score_peaks,
    with_columns,
)
from bfcv.touch.config import (
    ClassifierConfig,
    ClassifierPassRule,
    ClassifierRunConfig,
    HistGbConfig,
)
from bfcv.touch.contact import TOUCH_COLUMNS
from bfcv.touch.contact_eval import (
    Detection,
    classifier_pass_line,
    count_clip,
    f1_rows,
    f1_score,
)
from bfcv.touch.labels import TouchLabel, TouchWindow
from bfcv.touch.run import POSE_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "c" * 40
MODEL = HistGbConfig(
    max_iter=20,
    learning_rate=0.1,
    max_leaf_nodes=4,
    min_samples_leaf=2,
    l2_regularization=0.0,
    class_weight="balanced",
    random_state=0,
)
CFG = ClassifierConfig(
    label_radius=1,
    nms_radius=2,
    fold_by="clip",
    feature_groups=("trajectory", "proximity"),
    inner_folds=2,
    threshold_grid=(0.2, 0.4, 0.6, 0.8),
    threshold_radius=2,
    model=MODEL,
    diagnostics=(),
)


def _clip(marker: int, group: str, touch_frames: list[int], peak: float = 0.9) -> ClipFrames:
    """Frames 1..40. Feature 0 is the clip's marker, feature 1 a ready-made score: ``peak``
    on the touch frames, 0.1 elsewhere."""
    frames = np.arange(1, 41)
    at_touch = np.isin(frames, touch_frames)
    x = np.stack([np.full(40, float(marker)), np.where(at_touch, peak, 0.1)], axis=1)
    clip_id = f"SNGS-{marker}"
    labels = [TouchLabel("train", clip_id, f, 7, 0.0, 0.0, "foot") for f in touch_frames]
    return ClipFrames(
        clip_id, group, TouchWindow("train", clip_id, 1, 40), labels, frames, x, at_touch
    )


class Recorder:
    """Scores a row by its feature 1 and logs which clips it was fitted and used on."""

    log: list[tuple[frozenset[float], frozenset[float]]] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.fitted_on = frozenset(x[:, 0].tolist())

    def score(self, x: np.ndarray) -> np.ndarray:
        Recorder.log.append((self.fitted_on, frozenset(x[:, 0].tolist())))
        return x[:, 1].copy()


@pytest.fixture
def recorder() -> type[Recorder]:
    Recorder.log = []
    return Recorder


def test_the_model_adapter_is_a_frame_classifier_and_learns_a_separable_table() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))  # fewer rows than histogram bins: every value its own bin
    x[::7, 2] = np.nan  # a missing feature is passed through
    y = x[:, 0] > 0.5
    model = HistGbFrameClassifier(MODEL)
    assert isinstance(model, FrameClassifier)
    with pytest.raises(RuntimeError, match="before fit"):
        model.score(x)
    model.fit(x, y)
    score = model.score(x)
    assert score.shape == (200,) and score.dtype == np.float64
    assert ((score >= 0) & (score <= 1)).all()
    assert score[y].min() > score[~y].max()
    again = HistGbFrameClassifier(MODEL)
    again.fit(x, y)
    np.testing.assert_array_equal(again.score(x), score)  # same seed, same scores


def test_score_peaks_are_local_maxima_at_the_threshold() -> None:
    frames = np.arange(10, 22)
    score = np.array([0.1, 0.9, 0.9, 0.9, 0.1, 0.1, 0.5, 0.8, 0.7, 0.2, 0.2, 0.6])
    # 11..13 is a plateau; 16 and 18 lie within 2 frames of the larger 17; 21 stands alone.
    assert frames[score_peaks(frames, score, 0.5, 2)].tolist() == [12, 17, 21]
    assert frames[score_peaks(frames, score, 0.7, 2)].tolist() == [12, 17]
    assert len(score_peaks(frames, score, 0.95, 2)) == 0


def test_pick_threshold_takes_the_best_f1_and_of_equal_ones_the_lowest() -> None:
    clip = _clip(1, "a", [10, 30])
    score = np.full(40, 0.1)
    score[[9, 29]] = 0.9, 0.5  # the touches on frames 10 and 30
    score[19] = 0.3  # a false peak on frame 20
    # 0.2: 3 detections, 2 right (F1 0.8). 0.4: 2 of 2 (1.0). 0.6 and 0.8: 1 of 1 (0.67).
    assert pick_threshold([clip], [score], CFG) == 0.4
    score[19] = 0.1
    assert pick_threshold([clip], [score], CFG) == 0.2  # 0.2 and 0.4 are both perfect
    assert pick_threshold([clip], [np.full(40, 0.0)], CFG) == 0.2  # nothing found at any


def test_inner_folds_deal_the_groups_in_sorted_order() -> None:
    assert inner_folds(["c", "a", "b", "a", "e", "d"], 2) == [["a", "c", "e"], ["b", "d"]]
    assert inner_folds(["b", "a"], 4) == [["a"], ["b"]]


def test_no_clip_is_scored_by_a_model_that_was_fitted_on_it(recorder: type[Recorder]) -> None:
    clips = [_clip(i, f"SNGS-{i}", [10, 30]) for i in range(1, 6)]
    out = held_out_scores(clips, recorder, CFG)
    assert [s.clip_id for s in out] == [c.clip_id for c in clips]
    assert [s.fold for s in out] == [c.group for c in clips]
    assert recorder.log and all(not fitted & scored for fitted, scored in recorder.log)
    # Per held-out clip: the other four clips are scored in two inner folds by a model
    # fitted on two of them, then the clip itself by a model fitted on all four.
    assert len(recorder.log) == 5 * 5
    assert sorted(len(fitted) for fitted, _ in recorder.log) == [2] * 20 + [4] * 5
    final = [(fitted, scored) for fitted, scored in recorder.log if len(fitted) == 4]
    assert sorted(next(iter(scored)) for _, scored in final) == [1.0, 2.0, 3.0, 4.0, 5.0]
    for clip, scores in zip(clips, out, strict=True):
        np.testing.assert_array_equal(scores.score, clip.x[:, 1])
        assert clip.frame_idx[scores.peaks].tolist() == [10, 30]


def test_the_threshold_of_a_clip_comes_from_the_other_clips_only(
    recorder: type[Recorder],
) -> None:
    # The touches of clips 1 to 4 score 0.9, with a false peak of 0.5 in each: the best
    # threshold on them is 0.6. Clip 5 alone would be best at 0.2.
    clips = [_clip(i, f"SNGS-{i}", [10, 30]) for i in range(1, 6)]
    for clip in clips[:4]:
        clip.x[19, 1] = 0.5
    clips[4].x[[9, 29], 1] = 0.3
    out = held_out_scores(clips, recorder, CFG)
    assert out[4].threshold == 0.6 and len(out[4].peaks) == 0
    # Changing the held-out clip changes its own result only.
    changed = [*clips[:4], _clip(5, "SNGS-5", [10, 30], peak=0.95)]
    again = held_out_scores(changed, recorder, CFG)
    assert again[4].threshold == 0.6 and len(again[4].peaks) == 2


def test_clips_of_one_group_are_held_out_together(recorder: type[Recorder]) -> None:
    groups = ["m1", "m1", "m2", "m2", "m3", "m3"]
    clips = [_clip(i + 1, g, [10, 30]) for i, g in enumerate(groups)]
    out = held_out_scores(clips, recorder, CFG)
    assert [s.fold for s in out] == groups
    marker_group = {float(i + 1): g for i, g in enumerate(groups)}
    for fitted, scored in recorder.log:
        assert not {marker_group[m] for m in fitted} & {marker_group[m] for m in scored}
    with pytest.raises(ValueError, match="three groups"):
        held_out_scores(clips[:4], recorder, CFG)


def test_with_columns_keeps_the_given_features_and_sets_the_group() -> None:
    clip = _clip(3, "SNGS-3", [10])
    cut = with_columns(clip, [1], "m1")
    assert cut.x.shape == (40, 1) and cut.group == "m1" and cut.clip_id == "SNGS-3"
    np.testing.assert_array_equal(cut.x[:, 0], clip.x[:, 1])


def test_f1_and_the_classifier_pass_line() -> None:
    assert f1_score(2, 3, 2) == pytest.approx(0.8)
    assert np.isnan(f1_score(0, 0, 0))
    window = TouchWindow("train", "SNGS-1", 100, 200)
    labels = [TouchLabel("train", "SNGS-1", f, 7, 0.0, 0.0, "foot") for f in (100, 120, 150, 180)]
    c = count_clip(window, labels, [Detection(101, 7), Detection(160, 7)], (2, 5))
    # 4 labels, 2 detections, 1 matched: precision 50%, recall 25%, F1 33.3%.
    line = classifier_pass_line(c, ClassifierPassRule(5, 0.30, 0.50, 0.30))
    assert line == (
        "pass rule All +-5: F1 33.3% (>= 30.0%: yes), precision 50.0% (>= 50.0%: yes), "
        "recall 25.0% (>= 30.0%: no) -> NOT met"
    )
    assert classifier_pass_line(c, ClassifierPassRule(5, 0.30, 0.50, 0.25)).endswith("-> met")
    empty = count_clip(window, [], [], (2, 5))
    assert classifier_pass_line(empty, ClassifierPassRule(5, 0.0, 0.0, 0.0)).endswith("NOT met")
    clip = ClipInfo("train", "SNGS-1", Path("x"), "Corner", 375)
    rows = f1_rows([(clip, c)], (2, 5))
    assert [(r["variant"], r["metric"]) for r in rows] == [
        ("Corner", "f1_2"), ("Corner", "f1_5"), ("All", "f1_2"), ("All", "f1_5"),
    ]  # fmt: skip
    assert rows[-1]["value"] == pytest.approx(1 / 3)


def _config(name: str) -> dict:
    with open(REPO_ROOT / "configs" / f"touch_classifier_{name}.yaml") as f:
        return yaml.safe_load(f)


def test_configs_load_and_carry_the_fixed_protocol_and_pass_rule() -> None:
    gt = ClassifierRunConfig.from_dict("touch_classifier_gtball", _config("gtball"))
    track = ClassifierRunConfig.from_dict("touch_classifier_trackball", _config("trackball"))
    assert gt.ball == "gt" and gt.ball_track is None
    assert track.ball == "track" and track.ball_track is not None
    assert gt.pose != track.pose and gt.output != track.output
    # Only the ball, the pose table, the pass bounds and the outputs differ.
    same = ("contact", "proximity", "features", "classifier", "touch_radii", "camera_motion")
    for field in same:
        assert repr(getattr(gt, field)) == repr(getattr(track, field)), field
    c = gt.classifier
    assert (c.label_radius, c.nms_radius, c.fold_by, c.inner_folds) == (2, 2, "match", 4)
    assert c.feature_groups == ("trajectory", "proximity") and c.threshold_radius == 5
    assert c.threshold_grid == tuple(round(0.05 * i, 2) for i in range(1, 20))
    assert c.model == HistGbConfig(200, 0.05, 8, 20, 1.0, "balanced", 0)
    assert [(d.feature_groups, d.fold_by) for d in c.diagnostics] == [
        (("trajectory",), "match"),
        (("trajectory", "proximity"), "clip"),
    ]
    assert gt.features.half_windows == (5, 3) and gt.contact.half_window == 5
    assert (gt.contact.min_samples, gt.contact.nms_radius, gt.contact.max_bridge) == (3, 2, 10)
    assert (gt.proximity.min_height_ratio, gt.proximity.max_height_ratio) == (0.6, 1.6)
    assert gt.pass_rule == ClassifierPassRule(5, 0.661, 0.611, 0.611)
    assert track.pass_rule == ClassifierPassRule(5, 0.490, 0.326, 0.519)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("ball", "source", "tiles", "ball.source must be gt or track"),
        ("classifier", "fold_by", "split", "fold_by must be one of"),
        ("classifier", "feature_groups", ["depth"], "feature_groups must be taken from"),
        ("classifier", "inner_folds", 1, "inner_folds must be at least 2"),
        ("classifier", "threshold_radius", 3, "threshold_radius must be one of"),
        ("classifier", "threshold_grid", [], "threshold_grid must name"),
        ("paths", "ball_track", "x.parquet", "paths.ball_track is set if and only if"),
    ],
)
def test_config_errors(section: str, key: str, value: object, message: str) -> None:
    raw = _config("gtball")
    raw[section][key] = value
    with pytest.raises(ValueError, match=message):
        ClassifierRunConfig.from_dict("x", raw)


def test_config_checks_the_radius_of_the_pass_rule() -> None:
    raw = _config("gtball")
    raw["score"]["pass_rule"]["radius"] = 3
    with pytest.raises(ValueError, match="pass_rule.radius"):
        ClassifierRunConfig.from_dict("x", raw)
    del raw["score"]["pass_rule"]
    assert ClassifierRunConfig.from_dict("x", raw).pass_rule is None


TOUCH_FRAMES = {"SNGS-1": [20, 40], "SNGS-2": [25, 45], "SNGS-3": [18, 38], "SNGS-4": [30, 50]}
MATCH = {"SNGS-1": "1", "SNGS-2": "1", "SNGS-3": "2", "SNGS-4": "3"}


def _labels(clip_id: str) -> dict:
    """Frames 1..60: a 10 px ball flying right, turned by a right angle on each touch frame,
    with player 7 standing at the ball on those frames."""
    touches = TOUCH_FRAMES[clip_id]
    annotations = []
    xy, step = np.array([100.0, 300.0]), np.array([6.0, 0.0])
    for f in range(1, 61):
        if f - 1 in touches:
            step = np.array([-step[1], step[0]]) if step[1] == 0 else np.array([step[1], 0.0])
        xy = xy + step
        annotations.append(
            {
                "image_id": f"img{f}",
                "category_id": 4,
                "bbox_image": {"x": xy[0] - 5, "y": xy[1] - 5, "w": 10, "h": 10},
            }
        )
        if f in touches:
            annotations.append(
                {
                    "image_id": f"img{f}",
                    "category_id": 1,
                    "track_id": 7,
                    "attributes": {"role": "player"},
                    "bbox_image": {"x": xy[0] - 15, "y": xy[1] - 85, "w": 30, "h": 90},
                }
            )
    return {
        "info": {"game_id": MATCH[clip_id]},
        "images": [{"file_name": f"{f:06d}.jpg", "image_id": f"img{f}"} for f in range(1, 61)],
        "annotations": annotations,
    }


@pytest.fixture
def classifier_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with four labelled clips from three matches and a small classifier config."""
    config = _config("gtball")
    config["touch_labels"] = {
        "windows": "labels/touch_windows.csv",
        "touches": "labels/touches.csv",
    }
    config["paths"] = {"pose": "out/pose.parquet"}
    config["classifier"]["inner_folds"] = 2
    # Four clips from three matches: one clip is held out at a time here.
    config["classifier"]["fold_by"] = "clip"
    config["classifier"]["diagnostics"] = [
        {"name": "trajectory only", "feature_groups": ["trajectory"], "fold_by": "clip"},
        {
            "name": "match held out",
            "feature_groups": ["trajectory", "proximity"],
            "fold_by": "match",
        },
    ]
    config["classifier"]["threshold_grid"] = [0.3, 0.5, 0.7]
    config["classifier"]["model"] = {
        "max_iter": 30,
        "learning_rate": 0.1,
        "max_leaf_nodes": 4,
        "min_samples_leaf": 2,
        "l2_regularization": 0.0,
        "class_weight": "balanced",
        "random_state": 0,
    }
    config["score"]["results_dir"] = "out/eval"
    config["score"]["pass_rule"] = {
        "radius": 5,
        "min_f1": 0.9,
        "min_precision": 0.9,
        "min_recall": 0.9,
    }
    config["outputs"] = {
        "touches": "out/b5/touches.parquet",
        "frame_scores": "out/b5/frame_scores.parquet",
    }
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "b5.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "labels").mkdir()
    pd.DataFrame(
        [{"split": "train", "clip_id": c, "start_frame": 8, "end_frame": 55} for c in TOUCH_FRAMES]
    ).to_csv(tmp_path / "labels" / "touch_windows.csv", index=False)
    pd.DataFrame(
        [
            {
                "split": "train",
                "clip_id": clip_id,
                "frame_idx": frame,
                "track_id": 7,
                "x_px": 1.0,
                "y_px": 1.0,
                "body_part": "foot",
            }
            for clip_id, frames in TOUCH_FRAMES.items()
            for frame in frames
        ]
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)
    clips = []
    for clip_id in TOUCH_FRAMES:
        (tmp_path / clip_id).mkdir()
        (tmp_path / clip_id / "Labels-GameState.json").write_text(json.dumps(_labels(clip_id)))
        clips.append(ClipInfo("train", clip_id, tmp_path / clip_id, "Corner", 375))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    return tmp_path


def test_run_and_eval_a_classifier_config(
    classifier_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", "b5"]) == 1
    assert "missing input: out/b5/touches.parquet" in capsys.readouterr().err
    assert main(["run", "b5"]) == 1
    assert "no pose table: out/pose.parquet" in capsys.readouterr().err

    (classifier_repo / "out").mkdir()
    pd.DataFrame(columns=POSE_COLUMNS).to_parquet(classifier_repo / "out" / "pose.parquet")
    assert main(["run", "b5"]) == 0
    out = capsys.readouterr().out
    assert "config b5  clips 4  ball gt  features" in out and "held out by clip" in out
    # 4 windows of 48 frames; each of the 8 labels marks the 5 frames within 2 of it.
    assert (
        "192 window frames, 40 positives (within 2 frames of a label), 8 labels, 3 matches" in out
    )
    assert "train/SNGS-1: 48 frames, 2 labels, threshold" in out
    assert "== diagnostics, not stored and not part of the pass rule" in out
    assert "trajectory only (trajectory, held out by clip): +-2:" in out
    assert "match held out (trajectory+proximity, held out by match): +-2:" in out

    touches = pd.read_parquet(classifier_repo / "out" / "b5" / "touches.parquet")
    assert list(touches.columns) == TOUCH_COLUMNS
    # A right-angle turn on every touch frame is found in each held-out clip, and given to
    # the player whose box is at the ball there.
    for clip_id, frames in TOUCH_FRAMES.items():
        found = touches.loc[touches["clip_id"] == clip_id, "frame_idx"].tolist()
        assert len(found) == 2 and all(abs(a - b) <= 2 for a, b in zip(found, frames, strict=True))
    assert (touches["change_diam_per_frame"] > 0.3).all()
    on_label = touches[touches["frame_idx"].isin([f for v in TOUCH_FRAMES.values() for f in v])]
    assert len(on_label) and (on_label["track_id"] == 7).all()
    scores = pd.read_parquet(classifier_repo / "out" / "b5" / "frame_scores.parquet")
    assert list(scores.columns) == SCORE_COLUMNS and len(scores) == 192
    assert (scores["fold"] == scores["clip_id"]).all() and scores["target"].sum() == 40
    assert scores["score"].between(0, 1).all()
    assert set(scores["threshold"]) <= {0.3, 0.5, 0.7}

    assert main(["eval", "b5"]) == 0
    out = capsys.readouterr().out
    assert f"config b5  commit {SHA[:12]}  ball gt  classifier, held out by clip" in out
    assert "All: +-2: 8 detections, precision 100.0%, recall 100.0%, F1 100.0" in out
    assert (
        "pass rule All +-5: F1 100.0% (>= 90.0%: yes), precision 100.0% (>= 90.0%: yes), "
        "recall 100.0% (>= 90.0%: yes) -> met"
    ) in out
    assert "self-check, labels scored against themselves: ok" in out
    results = pd.read_parquet(classifier_repo / "out" / "eval" / f"b5__{SHA[:12]}.parquet")
    f1 = results[(results["variant"] == "All") & (results["metric"] == "f1_5")]
    assert f1["value"].tolist() == [1.0]


def test_a_config_without_pose_groups_needs_no_pose_table(
    classifier_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(classifier_repo / "configs" / "b5.yaml") as f:
        config = yaml.safe_load(f)
    config["classifier"]["feature_groups"] = ["trajectory", "box"]
    config["classifier"]["diagnostics"] = [
        {"name": "trajectory only", "feature_groups": ["trajectory"], "fold_by": "clip"}
    ]
    (classifier_repo / "configs" / "with_pose.yaml").write_text(yaml.safe_dump(config))
    del config["paths"]["pose"]
    config["outputs"] = {
        "touches": "out/nopose/touches.parquet",
        "frame_scores": "out/nopose/frame_scores.parquet",
    }
    (classifier_repo / "configs" / "nopose.yaml").write_text(yaml.safe_dump(config))
    assert not (classifier_repo / "out" / "pose.parquet").exists()
    assert main(["run", "nopose"]) == 0
    assert "trajectory+box, held out by clip: +-2:" in capsys.readouterr().out
    (classifier_repo / "out").mkdir(exist_ok=True)
    pd.DataFrame(columns=POSE_COLUMNS).to_parquet(classifier_repo / "out" / "pose.parquet")
    assert main(["run", "with_pose"]) == 0
    a = pd.read_parquet(classifier_repo / "out" / "nopose" / "frame_scores.parquet")
    b = pd.read_parquet(classifier_repo / "out" / "b5" / "frame_scores.parquet")
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize(
    ("groups", "diagnostic"),
    [(["trajectory", "proximity"], ["trajectory"]), (["trajectory", "box"], ["pose"])],
)
def test_a_config_reading_poses_needs_the_pose_table(
    groups: list[str], diagnostic: list[str]
) -> None:
    raw = _config("gtball")
    del raw["paths"]["pose"]
    raw["classifier"]["feature_groups"] = groups
    raw["classifier"]["diagnostics"] = [
        {"name": "d", "feature_groups": diagnostic, "fold_by": "match"}
    ]
    with pytest.raises(ValueError, match="need paths.pose"):
        ClassifierRunConfig.from_dict("x", raw)


def test_run_refuses_a_classifier_output_under_data(
    classifier_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(classifier_repo / "configs" / "b5.yaml") as f:
        config = yaml.safe_load(f)
    config["outputs"]["frame_scores"] = "data/labels/frame_scores.parquet"
    (classifier_repo / "configs" / "bad.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "bad"]) == 1
    assert "must not be under data/" in capsys.readouterr().err


def test_run_holds_out_whole_matches_when_the_config_says_so(
    classifier_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(classifier_repo / "configs" / "b5.yaml") as f:
        config = yaml.safe_load(f)
    config["classifier"]["fold_by"] = "match"
    config["classifier"]["diagnostics"] = []
    (classifier_repo / "configs" / "by_match.yaml").write_text(yaml.safe_dump(config))
    (classifier_repo / "out").mkdir()
    pd.DataFrame(columns=POSE_COLUMNS).to_parquet(classifier_repo / "out" / "pose.parquet")
    assert main(["run", "by_match"]) == 0
    assert "held out by match" in capsys.readouterr().out
    scores = pd.read_parquet(classifier_repo / "out" / "b5" / "frame_scores.parquet")
    fold_of = scores.groupby("clip_id")["fold"].first().to_dict()
    assert fold_of == {c: f"train/{m}" for c, m in MATCH.items()}

    # Without a match id in the labels a run by match stops.
    labels = _labels("SNGS-4")
    del labels["info"]
    (classifier_repo / "SNGS-4" / "Labels-GameState.json").write_text(json.dumps(labels))
    assert main(["run", "by_match"]) == 1
    assert "no game_id in the labels of SNGS-4" in capsys.readouterr().err
    assert replace(ClassifierRunConfig.from_dict("x", config), name="y").name == "y"


@pytest.mark.parametrize("ball", ["gt", "track"])
def test_the_peak_radius_configs_differ_in_the_radius_outputs_and_pass_rule_only(ball: str) -> None:
    base, wide = _config(f"{ball}ball"), _config(f"{ball}ball_nms5")
    assert wide["classifier"].pop("nms_radius") == 5 and base["classifier"].pop("nms_radius") == 2
    assert wide.pop("outputs") == {
        "touches": f"outputs/touch_classifier_{ball}ball_nms5/touches.parquet",
        "frame_scores": f"outputs/touch_classifier_{ball}ball_nms5/frame_scores.parquet",
    }
    base.pop("outputs")
    assert wide["score"].pop("pass_rule") != base["score"].pop("pass_rule")
    assert wide == base
    ClassifierRunConfig.from_dict(f"touch_classifier_{ball}ball_nms5", _config(f"{ball}ball_nms5"))


def test_run_a_temporal_config_with_the_trees_as_a_control(
    classifier_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(classifier_repo / "configs" / "b5.yaml") as f:
        config = yaml.safe_load(f)
    trees = config["classifier"]["model"]
    config["classifier"]["window_radius"] = 3
    config["classifier"]["model"] = {
        "kind": "conv1d",
        "channels": 8,
        "kernel": 3,
        "dropout": 0.0,
        "epochs": 20,
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "batch_size": 32,
        "seed": 0,
    }
    config["classifier"]["diagnostics"] = [
        {
            "name": "trees on the stacked features",
            "feature_groups": ["trajectory", "proximity"],
            "fold_by": "clip",
            "model": {"kind": "hist_gb", **trees},
        }
    ]
    (classifier_repo / "configs" / "temporal.yaml").write_text(yaml.safe_dump(config))
    (classifier_repo / "out").mkdir()
    pd.DataFrame(columns=POSE_COLUMNS).to_parquet(classifier_repo / "out" / "pose.parquet")
    assert main(["run", "temporal"]) == 0
    out = capsys.readouterr().out
    assert "held out by clip  model conv1d over 7 frames" in out
    assert "trees on the stacked features (trajectory+proximity, held out by clip): +-2:" in out
    scores = pd.read_parquet(classifier_repo / "out" / "b5" / "frame_scores.parquet")
    assert len(scores) == 192 and scores["score"].between(0, 1).all()
    first = scores["score"].to_numpy()
    assert main(["run", "temporal"]) == 0
    again = pd.read_parquet(classifier_repo / "out" / "b5" / "frame_scores.parquet")
    assert np.array_equal(first, again["score"].to_numpy())
