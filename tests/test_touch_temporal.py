"""B5 temporal touch model: stacked feature rows and the 1D convolutional classifier."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from bfcv.interfaces import FrameClassifier
from bfcv.touch.classifier import HistGbFrameClassifier
from bfcv.touch.config import ClassifierConfig, ClassifierRunConfig, Conv1dConfig, HistGbConfig
from bfcv.touch.features import stack_window
from bfcv.touch.temporal import Conv1dFrameClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
CONV = Conv1dConfig(
    channels=8,
    kernel=3,
    dropout=0.0,
    epochs=30,
    learning_rate=0.01,
    weight_decay=0.0,
    batch_size=64,
    seed=0,
)
TREES = HistGbConfig(50, 0.1, 4, 5, 0.0, "balanced", 0)


def test_stack_window_puts_the_neighbouring_rows_beside_each_row() -> None:
    x = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    out = stack_window(x, 1)
    assert out.shape == (4, 6)
    assert np.array_equal(out[1], [1.0, 10.0, 2.0, 20.0, 3.0, 30.0])
    # The window leaves the clip at both ends.
    assert np.isnan(out[0, :2]).all() and np.array_equal(out[0, 2:], [1.0, 10.0, 2.0, 20.0])
    assert np.isnan(out[3, 4:]).all() and np.array_equal(out[3, :4], [3.0, 30.0, 4.0, 40.0])
    assert np.array_equal(stack_window(x, 0), x)
    with pytest.raises(ValueError, match="negative"):
        stack_window(x, -1)


def _delayed_rule(seed: int, n: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    """One feature per frame; the target is the sign of the value 2 frames earlier."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 1))
    y = np.zeros(n, dtype=bool)
    y[2:] = x[:-2, 0] > 0.5
    return x, y


def test_the_model_learns_a_rule_over_time_that_one_frame_does_not_hold() -> None:
    x, y = _delayed_rule(0)
    test_x, test_y = _delayed_rule(1)
    model = Conv1dFrameClassifier(CONV, n_steps=7)
    assert isinstance(model, FrameClassifier)
    model.fit(stack_window(x, 3), y)
    score = model.score(stack_window(test_x, 3))
    assert score.shape == (len(test_y),) and ((score >= 0) & (score <= 1)).all()
    assert ((score > 0.5) == test_y).mean() > 0.95

    # The frame alone says nothing about the target.
    trees = HistGbFrameClassifier(TREES)
    trees.fit(x, y)
    assert ((trees.score(test_x) > 0.5) == test_y).mean() < 0.75


def test_the_model_takes_missing_features_and_is_deterministic() -> None:
    x, y = _delayed_rule(2, n=400)
    rows = stack_window(x, 3)  # NaN at both ends of the clip
    rows[50:60, 3] = np.nan
    first, second = Conv1dFrameClassifier(CONV, 7), Conv1dFrameClassifier(CONV, 7)
    first.fit(rows, y)
    second.fit(rows, y)
    assert np.isfinite(first.score(rows)).all()
    assert np.array_equal(first.score(rows), second.score(rows))
    with pytest.raises(RuntimeError, match="before fit"):
        Conv1dFrameClassifier(CONV, 7).score(rows)


def _classifier(name: str) -> dict:
    with open(REPO_ROOT / "configs" / f"{name}.yaml") as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("ball", ["gt", "track"])
def test_the_temporal_configs_differ_from_the_trees_in_the_model_only(ball: str) -> None:
    trees, temporal = (
        _classifier(f"touch_classifier_{ball}ball_nms5"),
        _classifier(f"touch_classifier_{ball}ball_temporal"),
    )
    cfg = ClassifierRunConfig.from_dict("t", temporal)
    assert cfg.classifier.window_radius == 7 and cfg.classifier.nms_radius == 5
    assert cfg.classifier.model == Conv1dConfig(32, 3, 0.2, 30, 0.001, 0.0001, 256, 0)
    assert cfg.pass_rule is not None and cfg.pass_rule.min_recall == 0.0
    assert cfg.pass_rule.min_f1 == {"gt": 0.867, "track": 0.687}[ball]
    (control,) = cfg.classifier.diagnostics
    tree_cfg = ClassifierRunConfig.from_dict("t", trees).classifier
    assert control.model == tree_cfg.model and tree_cfg.window_radius == 0
    for key in ("model", "diagnostics"):
        trees["classifier"].pop(key)
        temporal["classifier"].pop(key)
    assert temporal["classifier"].pop("window_radius") == 7
    assert trees["score"].pop("pass_rule") != temporal["score"].pop("pass_rule")
    trees.pop("outputs")
    assert (
        temporal.pop("outputs")["touches"]
        == f"outputs/touch_classifier_{ball}ball_temporal/touches.parquet"
    )
    assert temporal == trees


def test_a_convolutional_model_needs_a_window() -> None:
    raw = _classifier("touch_classifier_gtball_temporal")["classifier"]
    raw["window_radius"] = 0
    with pytest.raises(ValueError, match="window_radius of at least 1"):
        ClassifierConfig.from_dict(raw)
    raw["window_radius"] = 7
    raw["model"]["kind"] = "gru"
    with pytest.raises(ValueError, match="kind must be one of"):
        ClassifierConfig.from_dict(raw)


@pytest.mark.parametrize("ball", ["gt", "track"])
def test_the_stacked_tree_configs_are_the_control_of_the_temporal_run(ball: str) -> None:
    stacked = ClassifierRunConfig.from_dict(
        "s", _classifier(f"touch_classifier_{ball}ball_stacked")
    )
    temporal = ClassifierRunConfig.from_dict(
        "t", _classifier(f"touch_classifier_{ball}ball_temporal")
    )
    (control,) = temporal.classifier.diagnostics
    assert stacked.classifier.model == control.model
    assert stacked.classifier.window_radius == temporal.classifier.window_radius == 7
    assert stacked.classifier.nms_radius == temporal.classifier.nms_radius == 5
    assert stacked.classifier.fold_by == control.fold_by
    assert stacked.classifier.feature_groups == control.feature_groups
    assert stacked.classifier.diagnostics == () and stacked.pass_rule is None
    assert stacked.features == temporal.features
    assert stacked.ball == temporal.ball and stacked.pose == temporal.pose
    assert stacked.output == Path(f"outputs/touch_classifier_{ball}ball_stacked/touches.parquet")
