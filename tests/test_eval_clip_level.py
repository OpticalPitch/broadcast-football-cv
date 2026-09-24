"""Clip-level comparison: frame means per clip, paired against GT."""

import numpy as np
import pandas as pd
import pytest

from bfcv.eval.clip_level import (
    CLIP_LEVEL_COLUMNS,
    METRICS,
    clip_level_table,
    clip_means,
    paired_clip_means,
)


def _pc(clips: dict[str, list[float]], split: str = "train") -> pd.DataFrame:
    """Per-frame table where every metric of a frame takes the same value."""
    rows = []
    for clip_id, values in clips.items():
        for frame_idx, v in enumerate(values, start=1):
            rows.append(
                {"split": split, "clip_id": clip_id, "frame_idx": frame_idx}
                | dict.fromkeys(METRICS, v)
            )
    return pd.DataFrame(rows)


def test_clip_means_collapses_frames_to_clip_mean() -> None:
    out = clip_means(_pc({"a": [0.2, 0.4], "b": [0.8, 1.0]}))
    assert list(out.columns) == METRICS
    assert out.loc[("train", "a"), "pc_mean"] == pytest.approx(0.3)
    assert out.loc[("train", "b"), "pc_in_box"] == pytest.approx(0.9)


def test_pairing_keeps_common_clips_sorted() -> None:
    pipe = _pc({"c": [0.1], "a": [0.2]})
    gt = _pc({"a": [0.3], "b": [0.4], "c": [0.5]})
    pipe_c, gt_c = paired_clip_means(pipe, gt)
    assert list(pipe_c.index) == [("train", "a"), ("train", "c")]
    assert list(gt_c.index) == list(pipe_c.index)


def test_pairing_keys_on_split_and_clip() -> None:
    pipe = _pc({"a": [0.1]}, split="train")
    gt = _pc({"a": [0.1]}, split="test")
    pipe_c, _ = paired_clip_means(pipe, gt)
    assert pipe_c.empty


def test_constant_shift_gives_bias_mae_and_perfect_rank() -> None:
    gt_values = np.linspace(0.1, 0.5, 6)
    gt = _pc({f"c{i}": [v] for i, v in enumerate(gt_values)})
    pipe = _pc({f"c{i}": [v - 0.2] for i, v in enumerate(gt_values)})
    table = clip_level_table(pipe, gt)

    assert list(table.columns) == CLIP_LEVEL_COLUMNS
    assert list(table["metric"]) == METRICS
    row = table.set_index("metric").loc["pc_in_box"]
    assert row["n_clips"] == 6
    assert row["bias"] == pytest.approx(-0.2)
    assert row["mae"] == pytest.approx(0.2)
    assert row["spearman"] == pytest.approx(1.0)
    assert row["mean_gt"] == pytest.approx(gt_values.mean())


def test_mae_is_not_cancelled_by_opposite_errors() -> None:
    gt = _pc({"a": [0.5], "b": [0.5], "c": [0.2]})
    pipe = _pc({"a": [0.6], "b": [0.4], "c": [0.2]})
    row = clip_level_table(pipe, gt).set_index("metric").loc["pc_mean"]
    assert row["bias"] == pytest.approx(0.0)
    assert row["mae"] == pytest.approx(0.2 / 3)


def test_reversed_ranking_gives_negative_spearman() -> None:
    gt = _pc({"a": [0.1], "b": [0.2], "c": [0.3]})
    pipe = _pc({"a": [0.3], "b": [0.2], "c": [0.1]})
    row = clip_level_table(pipe, gt).set_index("metric").loc["pc_at_ball"]
    assert row["spearman"] == pytest.approx(-1.0)
