"""E1 task 3: trained touch models fitted on all labelled clips, saved and applied."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_touch_attribution import CLIPS, attribution_repo  # noqa: F401  (a fixture)
from test_touch_attribution import _labels as _attribution_labels
from test_touch_classifier import (
    CFG,
    MODEL,
    SHA,
    TOUCH_FRAMES,
    Recorder,
    _clip,
    _config,
    _labels,
    classifier_repo,  # noqa: F401  (a fixture)
    recorder,  # noqa: F401  (a fixture)
)

from bfcv.research_cli import main
from bfcv.touch.attribution import (
    ATTRIBUTION_FEATURES,
    ClipAttribution,
    TouchCandidates,
    attribute,
    fit_ranker,
    held_out_attribution,
)
from bfcv.touch.ball_track import TRACK_COLUMNS
from bfcv.touch.classifier import (
    APPLIED_FOLD,
    HistGbFrameClassifier,
    fit_final,
    inner_folds,
    pick_threshold,
    score_clip,
    score_peaks,
)
from bfcv.touch.config import ClassifierRunConfig, TrainedModel
from bfcv.touch.player_boxes import PLAYER_BOX_COLUMNS
from bfcv.touch.saved_model import CARD_FILE, MODEL_FILE, load_model, save_model


def test_a_saved_model_loads_back_only_unchanged_and_of_its_kind(tmp_path: Path) -> None:
    model = HistGbFrameClassifier(MODEL)
    x = np.array([[0.0], [1.0], [0.1], [0.9]] * 5)
    model.fit(x, np.array([False, True, False, True] * 5))
    save_model(tmp_path / "m", model, {"kind": "touch_classifier", "threshold": 0.5})
    loaded, card = load_model(tmp_path / "m", "touch_classifier")
    assert np.array_equal(loaded.score(x), model.score(x))
    assert card["threshold"] == 0.5 and len(card["sha256"]) == 64
    with pytest.raises(ValueError, match="not 'attribution_ranker'"):
        load_model(tmp_path / "m", "attribution_ranker")
    (tmp_path / "m" / MODEL_FILE).write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match the sha256"):
        load_model(tmp_path / "m", "touch_classifier")
    (tmp_path / "m" / CARD_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="no trained model"):
        load_model(tmp_path / "m", "touch_classifier")
    with pytest.raises(ValueError, match="written by save_model"):
        save_model(tmp_path / "n", model, {"kind": "x", "sha256": "0"})


def test_fit_final_picks_the_threshold_on_folds_of_all_clips(
    recorder: type[Recorder],  # noqa: F811
) -> None:
    clips = [_clip(i, f"g{i}", [10 + i, 30], peak=0.5 + 0.1 * i) for i in range(1, 5)]
    model, threshold = fit_final(clips, recorder, CFG)
    # Each inner fold is scored by a model fitted on the other folds only.
    folds = inner_folds([c.group for c in clips], CFG.inner_folds)
    assert len(recorder.log) == len(clips)
    assert all(not fitted & scored for fitted, scored in recorder.log)
    # The threshold is the one picked on those scores, which are feature 1 here.
    assert threshold == pick_threshold(clips, [c.x[:, 1] for c in clips], CFG)
    assert len(folds) == CFG.inner_folds
    # The model is fitted on every clip.
    assert model.fitted_on == frozenset({1.0, 2.0, 3.0, 4.0})
    applied = score_clip(model, threshold, clips[0], CFG.nms_radius)
    assert applied.fold == APPLIED_FOLD and applied.threshold == threshold
    expected = score_peaks(clips[0].frame_idx, applied.score, threshold, CFG.nms_radius)
    assert np.array_equal(applied.peaks, expected)
    with pytest.raises(ValueError, match="two groups"):
        fit_final(clips[:1], recorder, CFG)


def _ranker_clip(clip_id: str, group: str, seed: int) -> ClipAttribution:
    rng = np.random.default_rng(seed)
    n_feat = len(ATTRIBUTION_FEATURES)
    x = rng.normal(size=(40, n_feat))
    y = x[:, 0] < -0.5
    touch = TouchCandidates(0, 10, [7, 8, 9], rng.normal(size=(3, n_feat)))
    return ClipAttribution(clip_id, group, x, y, [touch])


def test_fit_ranker_is_the_held_out_ranker_trained_on_every_clip() -> None:
    clips = [_ranker_clip(f"c{i}", f"g{i}", i) for i in range(4)]
    cols = [0, 1, 2]

    def make_model() -> HistGbFrameClassifier:
        return HistGbFrameClassifier(MODEL)

    model = fit_ranker(clips, make_model, cols)
    reference = make_model()
    reference.fit(
        np.concatenate([c.train_x[:, cols] for c in clips]),
        np.concatenate([c.train_y for c in clips]),
    )
    for clip in clips:
        got, want = attribute(model, clip.touches, cols), attribute(reference, clip.touches, cols)
        assert [(a.index, a.track_id) for a in got] == [(a.index, a.track_id) for a in want]
        assert np.array_equal(got[0].scores, want[0].scores)
    # attribute is what the held-out ranker does inside a group.
    held = held_out_attribution(clips, make_model, cols)
    assert all(len(held[c.clip_id]) == 1 for c in clips)
    with pytest.raises(ValueError, match="no training rows"):
        fit_ranker([ClipAttribution("e", "g", np.zeros((0, 3)), np.zeros(0, bool), [])], make_model)


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ({}, "save or apply"),
        ({"save": "a", "apply": "b"}, "save or apply"),
        ({"save": "a", "load": "b"}, "unknown keys"),
    ],
)
def test_the_trained_model_section_takes_one_of_save_and_apply(section: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TrainedModel.from_optional({"trained_model": section})
    assert TrainedModel.from_optional({}) is None
    assert TrainedModel.from_optional({"trained_model": {"save": "w/m"}}) == TrainedModel(
        Path("w/m"), None
    )


def test_a_model_is_applied_only_on_inputs_without_labels() -> None:
    raw = _config("trackball")
    raw["classifier"]["diagnostics"] = []
    raw["trained_model"] = {"apply": "weights/touch/m"}
    with pytest.raises(ValueError, match="ball.source track and pipeline_boxes"):
        ClassifierRunConfig.from_dict("x", raw)
    raw["pipeline_boxes"] = {"table": "boxes.parquet", "label_min_iou": 0.5}
    assert ClassifierRunConfig.from_dict("x", raw).trained_model.apply == Path("weights/touch/m")
    raw["classifier"]["diagnostics"] = [
        {"name": "d", "feature_groups": ["trajectory"], "fold_by": "clip"}
    ]
    with pytest.raises(ValueError, match="runs no diagnostics"):
        ClassifierRunConfig.from_dict("x", raw)


def _track_and_boxes(repo: Path, labels_of: dict | None = None) -> None:
    """The labels' ball as a ball track and their player boxes as pipeline boxes."""
    if labels_of is None:
        labels_of = {clip_id: _labels(clip_id) for clip_id in TOUCH_FRAMES}
    track, boxes = [], []
    for clip_id, labels in labels_of.items():
        images = {i["image_id"]: int(i["file_name"][:6]) for i in labels["images"]}
        for a in labels["annotations"]:
            b, f = a["bbox_image"], images[a["image_id"]]
            if a["category_id"] == 4:
                track.append(
                    {
                        "split": "train",
                        "clip_id": clip_id,
                        "action_class": "Corner",
                        "frame_idx": f,
                        "x_px": b["x"] + b["w"] / 2,
                        "y_px": b["y"] + b["h"] / 2,
                        "vx_pxps": 0.0,
                        "vy_pxps": 0.0,
                        "ax_pxps2": 0.0,
                        "ay_pxps2": 0.0,
                        "diameter_px": b["w"],
                        "observed": True,
                        "lost": False,
                    }
                )
            else:
                boxes.append(
                    {
                        "split": "train",
                        "clip_id": clip_id,
                        "action_class": "Corner",
                        "frame_idx": f,
                        "track_id": a["track_id"],
                        "x1_px": b["x"],
                        "y1_px": b["y"],
                        "x2_px": b["x"] + b["w"],
                        "y2_px": b["y"] + b["h"],
                        "conf": 0.9,
                    }
                )
    pd.DataFrame(track)[TRACK_COLUMNS].to_parquet(repo / "out" / "track.parquet")
    pd.DataFrame(boxes)[PLAYER_BOX_COLUMNS].to_parquet(repo / "out" / "boxes.parquet")


def test_a_model_saved_by_a_run_finds_the_touches_of_clips_without_labels(
    classifier_repo: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = classifier_repo
    (repo / "out").mkdir()
    pd.DataFrame(columns=["split", "clip_id"]).to_parquet(repo / "out" / "pose.parquet")
    _track_and_boxes(repo)
    raw = yaml.safe_load((repo / "configs" / "b5.yaml").read_text())
    raw["ball"]["source"] = "track"
    raw["paths"]["ball_track"] = "out/track.parquet"
    raw["pipeline_boxes"] = {"table": "out/boxes.parquet", "label_min_iou": 0.5}
    raw["classifier"]["diagnostics"] = []
    train = raw | {"trained_model": {"save": "out/model"}}
    (repo / "configs" / "train.yaml").write_text(yaml.safe_dump(train))
    assert main(["run", "train"]) == 0
    out = capsys.readouterr().out
    assert "saved: out/model, fitted on all 4 clips, threshold" in out
    card = json.loads((repo / "out" / "model" / CARD_FILE).read_text())
    assert card["kind"] == "touch_classifier" and card["config"] == "train"
    assert card["commit"] == SHA and card["training_clips"] == sorted(TOUCH_FRAMES)
    assert card["window_radius"] == raw["classifier"].get("window_radius", 0)

    # The clips lose their labels: no touch file, no label file.
    (repo / "labels" / "touches.csv").unlink()
    for clip_id in TOUCH_FRAMES:
        (repo / clip_id / "Labels-GameState.json").unlink()
    apply = raw | {"trained_model": {"apply": "out/model"}}
    apply["outputs"] = {"touches": "out/e1/touches.parquet", "frame_scores": "out/e1/s.parquet"}
    (repo / "configs" / "e1.yaml").write_text(yaml.safe_dump(apply))
    assert main(["run", "e1"]) == 0
    out = capsys.readouterr().out
    assert "applying out/model (fitted by train on 4 clips" in out
    touches = pd.read_parquet(repo / "out" / "e1" / "touches.parquet")
    for clip_id, frames in TOUCH_FRAMES.items():
        found = touches.loc[touches["clip_id"] == clip_id, "frame_idx"].tolist()
        assert len(found) == 2 and all(abs(a - b) <= 2 for a, b in zip(found, frames, strict=True))
    scores = pd.read_parquet(repo / "out" / "e1" / "s.parquet")
    assert (scores["fold"] == APPLIED_FOLD).all() and scores["threshold"].nunique() == 1
    assert scores["threshold"].iloc[0] == card["threshold"] and not scores["target"].any()

    # A model fitted with other features is refused.
    other = apply | {"features": apply["features"] | {"trend_offset": 4}}
    (repo / "configs" / "other.yaml").write_text(yaml.safe_dump(other))
    assert main(["run", "other"]) == 1
    assert "the model was fitted with features" in capsys.readouterr().err


def test_a_ranker_saved_by_a_run_names_the_players_of_clips_without_labels(
    attribution_repo: Path,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = attribution_repo
    _track_and_boxes(repo, {c: _attribution_labels(g) for c, g in CLIPS.items()})
    raw = yaml.safe_load((repo / "configs" / "attr.yaml").read_text())
    raw["ball"]["source"] = "track"
    raw["paths"]["ball_track"] = "out/track.parquet"
    raw["pipeline_boxes"] = {"table": "out/boxes.parquet", "label_min_iou": 0.5}
    (repo / "configs" / "train.yaml").write_text(
        yaml.safe_dump(raw | {"trained_model": {"save": "out/ranker"}})
    )
    assert main(["run", "train"]) == 0
    assert "saved: out/ranker, fitted on all 3 clips" in capsys.readouterr().out
    card = json.loads((repo / "out" / "ranker" / CARD_FILE).read_text())
    assert card["kind"] == "attribution_ranker" and card["training_clips"] == sorted(CLIPS)
    assert card["feature_columns"] == list(ATTRIBUTION_FEATURES) and card["n_training_rows"] > 0

    (repo / "labels" / "touches.csv").unlink()
    for clip_id in CLIPS:
        (repo / clip_id / "Labels-GameState.json").unlink()
    apply = raw | {"trained_model": {"apply": "out/ranker"}}
    apply["outputs"] = {"touches": "out/e1/t.parquet", "candidates": "out/e1/c.parquet"}
    (repo / "configs" / "e1.yaml").write_text(yaml.safe_dump(apply))
    assert main(["run", "e1"]) == 0
    assert "applying out/ranker (fitted by train on 3 clips" in capsys.readouterr().out
    # The nearest box (player 5) is always wrong; the ranker names the toucher.
    assert pd.read_parquet(repo / "out" / "e1" / "t.parquet")["track_id"].tolist() == [7] * 6

    other = apply | {"attribution": apply["attribution"] | {"n_candidates": 4}}
    (repo / "configs" / "other.yaml").write_text(yaml.safe_dump(other))
    assert main(["run", "other"]) == 1
    assert "the model was fitted with attribution" in capsys.readouterr().err


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("name", "original"), [("classifier", "classifier_trackball"), ("attr", "attr_trackball")]
)
def test_the_e1_fit_configs_are_the_chain_of_e1_with_the_model_saved(
    name: str, original: str
) -> None:
    def load(config: str) -> dict:
        return yaml.safe_load((REPO_ROOT / "configs" / f"{config}.yaml").read_text())

    fit, chain = (
        load(f"touch_fit_{name}_final"),
        load(f"touch_rfdetr_soccanaball_rfkpose_{original}"),
    )
    # The weights folders keep their names from before the config rename.
    saved = {"classifier": "e1_fit_touch", "attr": "e1_fit_attr"}[name]
    assert fit.pop("trained_model") == {"save": f"weights/touch/{saved}"}
    outputs = fit.pop("outputs")
    assert all(v.startswith(f"outputs/touch_fit_{name}_final/") for v in outputs.values())
    assert outputs.keys() == chain.pop("outputs").keys()
    assert fit == chain
