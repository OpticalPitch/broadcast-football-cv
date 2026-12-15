"""Step 8's learned team feature (bfcv.team_feature): config, crops, loss, picks, gate."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from bfcv import team_feature as tf
from bfcv.team import KMeansParams

ROOT = Path(__file__).resolve().parents[1]
KMEANS = KMeansParams(2, 10, 42, "k-means++", 300, 1e-4, "lloyd")


def _cfg() -> tf.TeamFeatureConfig:
    raw = yaml.safe_load((ROOT / "configs/soccertrack_team_feature_train.yaml").read_text())
    return tf.TeamFeatureConfig.from_dict("soccertrack_team_feature_train", raw)


def test_config_holds_the_values_the_owner_set() -> None:
    c = _cfg()
    assert c.train_matches == ("117092", "117093", "118575", "118576", "118577", "128058", "132877")
    assert c.report_matches == ("118578",)
    assert not {"128057", "132831"} & set(c.train_matches + c.report_matches)
    assert c.crop_hw == (64, 32) and c.channels == (32, 64, 128, 128) and c.dim == 64
    assert c.augment.hue and c.augment.saturation == (0.6, 1.4) and c.augment.value == (0.6, 1.4)
    assert (c.augment.flip, c.augment.shift, c.augment.scale) == (0.5, 0.1, 0.1)
    t = c.train
    assert (t.batch_frames, t.temperature, t.epochs, t.lr, t.weight_decay, t.seed) == (
        8, 0.1, 40, 1e-3, 1e-4, 42,
    )  # fmt: skip
    assert c.stage_a.window_frames == 5 and c.stage_a.thirds_m == (35.0, 70.0)
    assert c.stage_a.taus[0] == 0.01 and c.stage_a.taus[-1] == 1.0 and len(c.stage_a.taus) == 100


def test_config_refuses_a_report_match_among_the_train_matches() -> None:
    raw = yaml.safe_load((ROOT / "configs/soccertrack_team_feature_train.yaml").read_text())
    raw["team_feature"]["report_matches"] = ["117093"]
    with pytest.raises(ValueError, match="report match"):
        tf.TeamFeatureConfig.from_dict("x", raw)


def test_network_is_small_and_gives_unit_vectors() -> None:
    net = tf.TeamFeatureNet((32, 64, 128, 128), 64)
    assert 200_000 < sum(p.numel() for p in net.parameters()) < 300_000
    z = net.eval()(torch.zeros(3, 3, 64, 32))
    assert z.shape == (3, 64)
    assert torch.allclose(z.norm(dim=1), torch.ones(3), atol=1e-5)


def _frame_with_box(colour: tuple[int, int, int]) -> tuple[np.ndarray, list[float]]:
    img = np.zeros((200, 300, 3), np.uint8)
    img[50:96, 100:120] = colour
    return img, [100.0, 50.0, 120.0, 96.0]


def test_context_crop_keeps_the_box_in_the_middle_and_the_view_is_the_box() -> None:
    img, box = _frame_with_box((0, 0, 255))
    crop = tf.context_crop(img, box, (64, 32), 1.25)
    assert crop.shape == (80, 40, 3)
    assert (crop[:4, :, 2] < 50).all()  # the border around the box is the black frame
    view = tf.centre_views(crop[None], (64, 32), 1.25)[0]
    assert view.shape == (64, 32, 3)
    assert view[2:-2, 2:-2, 2].min() > 200 and view[2:-2, 2:-2, :2].max() < 50


def test_shift_colours_rotates_every_crop_by_the_same_hue() -> None:
    crops = np.stack([np.full((4, 4, 3), c, np.uint8) for c in ((0, 0, 255), (0, 255, 0))])
    out = tf.shift_colours(crops, 30, 1.0, 1.0)
    before = cv2.cvtColor(crops.reshape(8, 4, 3), cv2.COLOR_BGR2HSV)[..., 0].reshape(2, -1)
    after = cv2.cvtColor(out.reshape(8, 4, 3), cv2.COLOR_BGR2HSV)[..., 0].reshape(2, -1)
    assert np.all(np.mod(after.astype(int) - before.astype(int), 180) == 30)


def test_augment_batch_is_seeded() -> None:
    img, box = _frame_with_box((10, 200, 30))
    crops = np.stack([tf.context_crop(img, box, (64, 32), 1.25)] * 4)
    aug = _cfg().augment
    a = tf.augment_batch(crops, (64, 32), 1.25, aug, np.random.default_rng(1))
    b = tf.augment_batch(crops, (64, 32), 1.25, aug, np.random.default_rng(1))
    assert a.shape == (4, 64, 32, 3) and np.array_equal(a, b)


def test_supcon_loss_is_lower_for_separated_groups() -> None:
    labels = torch.tensor([0, 0, 1, 1])
    apart = torch.tensor([[1.0, 0], [1, 0], [0, 1], [0, 1]])
    mixed = torch.tensor([[1.0, 0], [0, 1], [1, 0], [0, 1]])
    assert tf.supcon_loss(apart, labels, 0.1) < tf.supcon_loss(mixed, labels, 0.1)
    assert float(tf.supcon_loss(apart, torch.tensor([0, 1, 2, 3]), 0.1)) == 0.0


def test_frame_batches_never_mix_matches_and_take_every_row_once() -> None:
    table = pd.DataFrame({
        "match": ["a"] * 6 + ["b"] * 4,
        "image": ["a1", "a1", "a2", "a3", "a3", "a4", "b1", "b2", "b2", "b3"],
    })  # fmt: skip
    index = tf.frame_index(table)
    batches = tf.frame_batches(index, 2, np.random.default_rng(0))
    assert sorted(np.concatenate(batches).tolist()) == list(range(10))
    for b in batches:
        assert table.loc[b, "match"].nunique() == 1


def _tracks(xs: list[float], feats: list[list[float]], roles: list[str], windows: list[int]):
    f = np.array(feats, dtype=float)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    table = pd.DataFrame({"window": windows, "x_m": xs, "role": roles,
                          "side": ["left"] * len(xs), "mot_track": range(len(xs))})  # fmt: skip
    return table, f


def test_pick_keepers_pass_one_then_pass_two_fills_a_window_by_the_kit() -> None:
    a, b = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    keeper_far, keeper_near = [0.0, 0.0, 1.0], [0.6, 0.0, 0.8]  # the second under tau
    table, f = _tracks(
        xs=[50, 60, 10, 50, 60, 10, 20],
        feats=[a, b, keeper_far, a, b, keeper_near, a],
        roles=["player", "player", "goalkeeper", "player", "player", "goalkeeper", "player"],
        windows=[0, 0, 0, 1, 1, 1, 1],
    )
    centres = np.array([a, b])
    only_one = tf.pick_keepers(table, f, centres, tau=0.9, thirds_m=(35, 70), cosine=True)
    assert only_one.tolist() == [False, False, True, False, False, True, False]
    # without pass 1 no kit, so no pass 2
    none = tf.pick_keepers(table, f, centres, tau=1.5, thirds_m=(35, 70), cosine=True)
    assert not none.any()


def test_pass_two_needs_the_track_nearer_the_kit_than_both_teams() -> None:
    a, b = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    table, f = _tracks(
        xs=[10, 50, 10, 50],
        feats=[[0.0, 0.0, 1.0], b, [0.95, 0.0, 0.3], b],
        roles=["goalkeeper", "player", "player", "player"],
        windows=[0, 0, 1, 1],
    )
    picked = tf.pick_keepers(table, f, np.array([a, b]), 0.9, (35, 70), cosine=True)
    assert picked.tolist() == [True, False, False, False]


def test_choose_tau_takes_the_best_mean_and_the_smallest_on_a_tie() -> None:
    taus = np.array([0.1, 0.2, 0.3])
    assert tf.choose_tau([np.array([0.2, 0.5, 0.5]), np.array([0.2, 0.5, 0.5])], taus) == 0.2
    assert tf.choose_tau([np.array([0.9, 0.1, 0.1]), np.array([0.0, 0.6, 0.1])], taus) == 0.1


def test_side_purity_names_clusters_by_majority() -> None:
    sides = np.array(["left", "left", "right", "right"])
    assert tf.side_purity(np.array([1, 1, 0, 0]), sides) == 1.0
    assert tf.side_purity(np.array([0, 1, 1, 1]), sides) == 0.75


def test_gate_needs_both_means_above_the_reference() -> None:
    rows = []
    for m, lp, hp, la, ha in (("x", 0.95, 0.9, 0.9, 0.7), ("y", 0.85, 0.9, 0.8, 0.7)):
        rows += [
            {"variant": m, "metric": "learned_field_purity", "value": lp},
            {"variant": m, "metric": "hsv_field_purity", "value": hp},
            {"variant": m, "metric": "learned_goalkeeper_auc", "value": la},
            {"variant": m, "metric": "hsv_goalkeeper_auc", "value": ha},
        ]
    gate = {r["metric"]: r["value"] for r in tf.gate_rows(rows, ["x", "y"])}
    assert gate["field_purity_above"] == 0.0  # 0.90 is not above 0.90
    assert gate["goalkeeper_auc_above"] == 1.0
    assert gate["met"] == 0.0


def test_stage_a_rows_separate_a_clean_synthetic_match() -> None:
    rng = np.random.default_rng(0)
    rows, feats = [], []
    for w in range(6):
        for t in range(10):
            side = "left" if t < 5 else "right"
            rows.append({"window": w, "mot_track": t, "role": "player", "side": side,
                         "x_m": 40.0 + t})  # fmt: skip
            feats.append(([1, 0, 0] if side == "left" else [0, 1, 0]) + rng.normal(0, 0.05, 3))
        rows.append({"window": w, "mot_track": 99, "role": "goalkeeper", "side": "left",
                     "x_m": 5.0})  # fmt: skip
        feats.append(np.array([0, 0, 1.0]) + rng.normal(0, 0.05, 3))
    f = np.array(feats)
    learned = tf.Tracks(pd.DataFrame(rows), f / np.linalg.norm(f, axis=1, keepdims=True))
    hsv = tf.Tracks(pd.DataFrame(rows), rng.normal(0, 1, (len(rows), 3)))
    got = {r["metric"]: r["value"] for r in tf.stage_a_rows("m", learned, hsv, KMEANS, 0.5,
                                                             (35, 70))}  # fmt: skip
    assert got["learned_field_purity"] == 1.0 and got["learned_field_purity_refit"] == 1.0
    assert got["learned_goalkeeper_auc"] == 1.0
    assert got["learned_goalkeeper_precision"] == 1.0 and got["learned_goalkeeper_recall"] == 1.0
    assert got["hsv_field_purity"] < 1.0


def test_label_rows_groups_people_and_puts_referees_on_their_frames() -> None:
    derived = pd.DataFrame({
        "match": ["1", "1", "2"], "image": ["i1", "i1", "i2"], "frame_idx": [10, 10, 20],
        "mot_track": [1, 2, 3], "role": ["player", "goalkeeper", "player"],
        "side": ["left", "right", "right"],
        "x1_px": [0.0] * 3, "y1_px": [0.0] * 3, "x2_px": [1.0] * 3, "y2_px": [2.0] * 3,
    })  # fmt: skip
    refs = pd.DataFrame({"image": ["i1", "i9"], "x1_px": [5.0, 5.0], "y1_px": [5.0, 5.0],
                         "x2_px": [6.0, 6.0], "y2_px": [8.0, 8.0]})  # fmt: skip
    rows = tf.label_rows(derived, refs, ["1"])
    assert rows["group"].tolist() == ["goalkeeper_right", "player_left", "referee"]
    assert rows.loc[rows["group"] == "referee", "frame_idx"].tolist() == [10]
    assert set(rows["match"]) == {"1"}


def test_window_tracks_average_over_blocks_of_labelled_frames() -> None:
    rows = pd.DataFrame({
        "frame_idx": [1, 26, 51, 76, 1, 26], "mot_track": [7, 7, 7, 7, 8, 8],
        "role": ["player"] * 6, "side": ["left"] * 6, "x_m": [1.0, 3.0, 5.0, 7.0, 0.0, 0.0],
    })  # fmt: skip
    feats = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 0], [1, 0]], dtype=float)
    tr = tf.window_tracks(rows, feats, window_frames=2, unit=True)
    assert tr.table[["window", "mot_track"]].values.tolist() == [[0, 7], [0, 8], [1, 7]]
    assert tr.table["x_m"].tolist() == [2.0, 0.0, 6.0]
    assert np.allclose(tr.features[2], [0, 1])


@pytest.mark.slow
def test_train_model_runs_one_epoch_on_cpu() -> None:
    cfg = _cfg()
    cfg = replace(cfg, train=replace(cfg.train, epochs=1, device="cpu"))
    crops, table = [], []
    for frame in range(4):
        for k, colour in enumerate(((0, 0, 255), (255, 0, 0), (0, 255, 0))):
            img, box = _frame_with_box(colour)
            crops.append(tf.context_crop(img, box, cfg.crop_hw, cfg.context))
            table.append({"match": "m", "image": f"f{frame}", "group": tf.GROUPS[k]})
    net = tf.train_model(np.stack(crops), pd.DataFrame(table), cfg, log=lambda _: None)
    z = tf.embed(net, np.stack(crops), cfg)
    assert z.shape == (12, 64) and np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)


def _cfg_b() -> tf.TeamFeatureConfig:
    raw = yaml.safe_load((ROOT / "configs/soccertrack_team_feature_train_b.yaml").read_text())
    return tf.TeamFeatureConfig.from_dict("soccertrack_team_feature_train_b", raw)


def test_config_b_differs_from_the_first_only_in_the_augmentation_and_paths() -> None:
    a, b = _cfg(), _cfg_b()
    assert b.augment.saturation == (0.2, 1.4) and b.augment.value == (0.4, 1.4)
    assert (b.augment.low_res_p, b.augment.low_res_min) == (0.5, 0.6)
    assert replace(b, name=a.name, augment=a.augment, weights=a.weights, out_dir=a.out_dir) == a
    assert b.out_dir != a.out_dir and b.weights != a.weights


def test_first_config_keeps_its_settings_without_the_low_res_key() -> None:
    assert "low_res_p" not in _cfg().settings()["augment"]
    assert _cfg_b().settings()["augment"]["low_res_p"] == 0.5


def test_shrink_keeps_the_size_and_loses_detail() -> None:
    view = np.zeros((64, 32, 3), np.uint8)
    view[::2] = 255  # stripes one pixel high
    out = tf.shrink(view, 0.5)
    assert out.shape == view.shape and out.std() < view.std() / 2
