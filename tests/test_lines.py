"""L1 calibration round: pitch lines, camera, extraction, scoring and the line_calib run.

Synthetic only: no real model, no TVCalib, no network.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv.calibration import CACHE_COLUMNS, T_CENTRED_TO_TOPLEFT, calibrate_points
from bfcv.calibration import TVCalibRunConfig as RunCfg
from bfcv.interfaces import LineSegmenter
from bfcv.io import ClipInfo
from bfcv.lines.extract import ExtractConfig, chain, class_points, extract_points
from bfcv.lines.pitch import LINE_CLASSES, N_CLASSES, PITCH_LINES, Camera
from bfcv.lines.round import (
    FrameRule,
    LineCalibConfig,
    PassRule,
    apply_rule,
    class_agreement,
    frame_errors,
    summarise,
)
from bfcv.lines.runs import run_line_calib

# TVCalib's SNProjectiveCamera (tvcalib/cam_modules.py) on these parameters, computed in
# its own environment on 2026-11-24: pixel of the centre spot at 1920 by 1080.
TVCALIB_CENTRE_SPOT = [
    ((0.3, 1.2, 0.05, 0.6, (3.0, 60.0, -15.0)), (-157.4, 249.6)),
    ((-0.6, 0.9, -0.1, 1.3, (-10.0, 45.0, -30.0)), (1925.0, 751.8)),
    ((0.0, 1.5, 0.0, 0.2, (0.0, 100.0, -8.0)), (960.0, 626.4)),
]


def test_line_classes_are_tvcalibs_28_and_every_known_one_has_geometry():
    assert len(LINE_CLASSES) == 28 and N_CLASSES == 29
    assert "Goal left post left " in LINE_CLASSES  # trailing space as in SoccerNet
    unknown = {"Goal unknown", "Line unknown"}
    assert set(PITCH_LINES) == set(LINE_CLASSES) - unknown


def test_pitch_geometry():
    side = PITCH_LINES["Side line bottom"]
    assert np.allclose(side, [[-52.5, 34, 0], [52.5, 34, 0]])
    arc = PITCH_LINES["Circle left"]
    assert np.allclose(arc[[0, -1], 0], -36.0)  # meets the penalty area line
    assert (arc[:, 0] >= -36.0 - 1e-9).all()
    assert np.allclose(np.hypot(arc[:, 0] + 41.5, arc[:, 1]), 9.15)
    post = PITCH_LINES["Goal right post left"]
    assert np.allclose(post, [[52.5, -3.66, -2.44], [52.5, -3.66, 0.0]])


@pytest.mark.parametrize("params,pixel", TVCALIB_CENTRE_SPOT)
def test_camera_matches_tvcalib(params, pixel):
    cam = Camera(*params[:4], params[4], 1920, 1080)
    assert np.allclose(cam.project(np.zeros((1, 3)))[0], pixel, atol=0.1)


def test_ground_homography_agrees_with_projection():
    cam = Camera(0.2, 1.1, 0.0, 0.7, (0.0, 60.0, -20.0), 1920, 1080)
    pts = np.array([[10.0, -5.0, 0.0], [-30.0, 20.0, 0.0]])
    H = cam.ground_homography()
    uvw = np.column_stack([pts[:, :2], np.ones(2)]) @ H.T
    assert np.allclose(uvw[:, :2] / uvw[:, 2:], cam.project(pts))


def test_points_behind_the_camera_are_nan():
    cam = Camera(0.0, 1.5, 0.0, 0.7, (0.0, 60.0, -10.0), 1920, 1080)
    assert np.isnan(cam.project(np.array([[0.0, 100.0, 0.0]]))).all()


def _line_mask(cls: int, p0, p1, shape=(256, 455), width=5) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.line(mask, p0, p1, cls, width)
    return mask


def test_extraction_finds_the_ends_of_a_line():
    k = LINE_CLASSES.index("Middle line") + 1
    pts = extract_points(_line_mask(k, (100, 50), (300, 200)))
    assert list(pts) == ["Middle line"]
    got = np.array([[p["x"] * 455, p["y"] * 256] for p in pts["Middle line"]])
    assert len(got) == 4
    ends = sorted([tuple(got[0]), tuple(got[-1])])
    assert np.allclose(ends, [(100, 50), (300, 200)], atol=8)
    # interior points lie on the line
    rel = got - np.array([100, 50])
    d = np.abs(200 * rel[:, 1] - 150 * rel[:, 0]) / np.hypot(200, 150)
    assert (d < 3).all()


def test_extraction_gives_eight_points_for_a_circle_and_is_deterministic():
    k = LINE_CLASSES.index("Circle central") + 1
    mask = np.zeros((256, 455), np.uint8)
    cv2.circle(mask, (220, 130), 60, k, 5)
    a = extract_points(mask, ExtractConfig(seed=3))
    b = extract_points(mask, ExtractConfig(seed=3))
    assert len(a["Circle central"]) == 8 and a == b


def test_extraction_drops_thin_blobs_and_keeps_the_longest_piece():
    k = LINE_CLASSES.index("Side line top") + 1
    thin = _line_mask(k, (10, 10), (200, 10), width=2)  # eroded away
    assert extract_points(thin) == {}
    two = _line_mask(k, (10, 100), (60, 100))
    cv2.line(two, (200, 100), (440, 100), k, 5)  # longer and 140 px away
    got = extract_points(two)["Side line top"]
    xs = sorted(p["x"] * 455 for p in got)
    assert xs[0] > 150


def test_chain_and_points():
    centres = [np.array([0, i * 5]) for i in (3, 0, 1, 2)] + [np.array([0, 200])]
    chains = chain(centres, max_dist=30)
    assert sorted(len(c) for c in chains) == [1, 4]
    longest = max(chains, key=len)
    pts = class_points(longest, 4, 100, 10)
    assert [p["x"] for p in pts] == [0.0, 0.05, 0.1, 0.15]


def _cache_row(clip_id: str, frame: int, H_img_to_pitch: np.ndarray | None) -> dict:
    if H_img_to_pitch is None:
        H = np.full((3, 3), np.nan)
    else:
        H = np.linalg.inv(np.linalg.inv(T_CENTRED_TO_TOPLEFT) @ H_img_to_pitch)
    cols = ["h00", "h01", "h02", "h10", "h11", "h12", "h20", "h21", "h22"]
    return {
        "split": "valid",
        "clip_id": clip_id,
        "frame_idx": frame,
        **dict(zip(cols, H.ravel(), strict=True)),
        "loss_ndc_total": 0.1,
    }


def _gt(clip_id: str, frame: int, n: int, offset_m: float = 0.0) -> pd.DataFrame:
    # pixel = pitch metres * 10, so H image->pitch is a scale of 0.1
    x = np.linspace(10, 90, n)
    return pd.DataFrame(
        {
            "split": "valid",
            "clip_id": clip_id,
            "action_class": "Corner",
            "frame_idx": frame,
            "x_m": x + offset_m,
            "y_m": 30.0,
            "team": None,
            "role": "player",
            "track_id": -1,
            "foot_x_px": x * 10,
            "foot_y_px": 300.0,
        }
    )


def test_frame_errors_median_per_frame_and_missing_homography_is_failed():
    scale = np.diag([0.1, 0.1, 1.0])
    gt = pd.concat(
        [_gt("A", 1, 5, 0.0), _gt("A", 2, 5, 3.0), _gt("A", 3, 3), _gt("A", 4, 4)],
        ignore_index=True,
    )
    homs = pd.DataFrame(
        [_cache_row("A", 1, scale), _cache_row("A", 2, scale), _cache_row("A", 3, scale)],
        columns=CACHE_COLUMNS,
    )
    clips = pd.DataFrame({"split": ["valid"], "clip_id": ["A"], "action_class": ["Corner"]})
    frames = frame_errors(gt, homs, clips, FrameRule())
    assert list(frames["frame_idx"]) == [1, 2, 4]  # frame 3 has 3 boxes only
    err = dict(zip(frames["frame_idx"], frames["err_m"], strict=True))
    assert err[1] == pytest.approx(0.0) and err[2] == pytest.approx(3.0)
    assert np.isinf(err[4])
    s = summarise(frames, FrameRule())
    assert s["wrong_share"] == pytest.approx(2 / 3) and s["failed_share"] == pytest.approx(1 / 3)


def test_pass_rule_needs_both():
    rule = PassRule("cand", "ref", 0.2, 0.02)
    ref = {"median_m": 0.6, "failed_share": 0.01}
    assert apply_rule({"median_m": 0.79, "failed_share": 0.029}, ref, rule).passed
    assert not apply_rule({"median_m": 0.81, "failed_share": 0.01}, ref, rule).passed
    assert not apply_rule({"median_m": 0.6, "failed_share": 0.031}, ref, rule).passed


def test_class_agreement():
    a = np.zeros((4, 4), np.uint8)
    b = np.zeros((4, 4), np.uint8)
    a[0, :2] = 1
    b[0, 1:3] = 1
    iou = class_agreement([(a, b)])
    assert iou[LINE_CLASSES[0]] == pytest.approx(1 / 3)
    assert np.isnan(iou[LINE_CLASSES[5]])


CONFIG = {
    "seed": 1,
    "line_calib": {
        "splits": ["valid"],
        "actions": ["Corner"],
        "standard_actions": ["Corner"],
        "calibration": {
            "max_frame": 2,
            "optim_steps": 10,
            "batch_size_seg": 2,
            "batch_size_calib": 2,
            "device": "cpu",
        },
        "arms": {
            "reference": {"segmenter": "tvcalib"},
            "own": {"segmenter": {"checkpoint": "w.pth", "sha256": "ab"}},
            "masks": {"segmenter": {"checkpoint": "v.pth", "sha256": "cd"}, "calibrate": False},
        },
        "out_dir": "out",
        "gt_margin_m": 2.0,
        "pass_rule": {
            "arm": "own",
            "reference": "reference",
            "median_max_gap_m": 0.2,
            "failed_max_gap": 0.02,
        },
        "agreement": ["own", "masks"],
    },
}


def test_config_loads_and_refuses():
    cfg = LineCalibConfig.from_dict("t", CONFIG)
    assert [a.name for a in cfg.arms] == ["reference", "own", "masks"]
    assert cfg.arms[0].segmenter is None and not cfg.arms[2].calibrate
    bad = yaml.safe_load(yaml.safe_dump(CONFIG))
    bad["line_calib"]["pass_rule"]["arm"] = "nope"
    with pytest.raises(ValueError):
        LineCalibConfig.from_dict("t", bad)
    bad = yaml.safe_load(yaml.safe_dump(CONFIG))
    bad["line_calib"]["agreement"] = ["reference", "own"]
    with pytest.raises(ValueError):
        LineCalibConfig.from_dict("t", bad)


class FakeSegmenter:
    def segment(self, images):
        k = LINE_CLASSES.index("Middle line") + 1
        return np.stack([_line_mask(k, (100, 50), (300, 200)) for _ in images])


def test_run_line_calib_writes_parts_masks_and_tables(tmp_path: Path):
    assert isinstance(FakeSegmenter(), LineSegmenter)
    clip_dir = tmp_path / "gsr" / "valid" / "SNGS-1"
    (clip_dir / "img1").mkdir(parents=True)
    for f in (1, 2):
        cv2.imwrite(str(clip_dir / "img1" / f"{f:06d}.jpg"), np.zeros((108, 192, 3), np.uint8))
    clip = ClipInfo("valid", "SNGS-1", clip_dir, "Corner", 0)
    cfg = LineCalibConfig.from_dict("t", CONFIG)
    seen = {}

    def live(clip, size, root, work, run_cfg):
        seen["live"] = size
        return pd.DataFrame([_cache_row("SNGS-1", 1, np.eye(3))], columns=CACHE_COLUMNS)

    def optim(points, size, root, work, run_cfg):
        seen.setdefault("optim", []).append(sorted(points))
        assert all(list(p) == ["Middle line"] for p in points.values())
        return pd.DataFrame(
            [_cache_row("SNGS-1", f, np.eye(3)) for f in (1, 2)], columns=CACHE_COLUMNS
        )

    status = run_line_calib(
        cfg, [clip], lambda arm: FakeSegmenter(), tmp_path, tmp_path, live, optim
    )
    assert status == 0
    assert seen["live"] == (192, 108)
    assert seen["optim"] == [["valid__SNGS-1__000001.jpg", "valid__SNGS-1__000002.jpg"]]
    assert len(pd.read_parquet(tmp_path / "out/reference/homographies.parquet")) == 1
    assert len(pd.read_parquet(tmp_path / "out/own/homographies.parquet")) == 2
    assert (tmp_path / "out/masks/masks/SNGS-1.npz").is_file()
    assert not (tmp_path / "out/masks/homographies.parquet").exists()
    # resumable: a second run calls nothing
    seen.clear()
    assert run_line_calib(cfg, [clip], None, tmp_path, tmp_path, live, optim) == 0
    assert seen == {}


def test_calibrate_points_calls_the_optimiser_script(tmp_path: Path):
    calls = {}

    def run(cmd, cwd, check, env):
        calls["cmd"], calls["env"] = cmd, env
        out = Path(cmd[cmd.index("--output_dir") + 1])
        H = np.eye(3).tolist()
        (out / "calib.json").write_text(
            f'{{"valid__SNGS-1__000003.jpg": {{"H_world_to_image": {H}, "loss_ndc_total": 0.5}}}}'
        )

    rows = calibrate_points(
        {"valid__SNGS-1__000003.jpg": {"Middle line": [{"x": 0.1, "y": 0.2}]}},
        (1920, 1080),
        tmp_path / "tv",
        tmp_path / "work",
        RunCfg(31, 10, 8, 4, "cpu"),
        run=run,
    )
    assert calls["cmd"][1].endswith("tools/tvcalib_optim.py")
    assert calls["env"]["PYTHONPATH"] == str(tmp_path / "tv")
    assert (tmp_path / "work" / "keypoints.json").is_file()
    assert list(rows["frame_idx"]) == [3] and rows["loss_ndc_total"].iloc[0] == 0.5


# Renderer and training (no model is trained here).
from bfcv.lines import render as render_mod  # noqa: E402
from bfcv.lines import train as train_mod  # noqa: E402

SMALL = render_mod.RenderConfig(render_size_px=(320, 180), mask_size_px=(152, 86), min_class_px=5)


def test_render_is_deterministic_and_has_enough_classes():
    a, b = render_mod.render(7, SMALL), render_mod.render(7, SMALL)
    assert np.array_equal(a.image, b.image) and np.array_equal(a.mask, b.mask)
    assert a.image.shape == (180, 320, 3) and a.mask.shape == (86, 152)
    assert render_mod.visible_classes(a.mask, SMALL.min_class_px) >= SMALL.min_classes
    assert a.mask.max() <= len(LINE_CLASSES)
    assert not np.array_equal(a.image, render_mod.render(8, SMALL).image)


def test_render_never_draws_the_unknown_classes():
    unknown = {LINE_CLASSES.index("Goal unknown") + 1, LINE_CLASSES.index("Line unknown") + 1}
    for seed in range(5):
        assert not unknown & set(np.unique(render_mod.render(seed, SMALL).mask))


def test_mask_follows_the_camera():
    cam = Camera(0.0, np.deg2rad(60), 0.0, np.deg2rad(60), (0.0, 60.0, -25.0), 455, 256)
    mask = render_mod.draw_mask(cam, render_mod.RenderConfig())
    k = LINE_CLASSES.index("Middle line") + 1
    rows, cols = np.nonzero(mask == k)
    assert len(rows) > 0
    centre = cam.project(np.zeros((1, 3)))[0]
    assert abs(np.median(cols) - centre[0]) < 5  # the halfway line passes the centre spot


def test_occluders_leave_the_mask():
    mask = np.full((10, 10), 3, np.uint8)
    occ = np.zeros((20, 20), np.uint8)
    occ[:10, :10] = 1
    out = render_mod._remove_occluded(mask, occ)
    assert (out[:5, :5] == 0).all() and (out[6:, 6:] == 3).all()


def test_render_config_from_dict_and_checksum():
    cfg = render_mod.RenderConfig.from_dict(
        {"render_size_px": [320, 180], "camera": {"pan_deg": [-10, 10]}, "appearance": {}}
    )
    assert cfg.render_size_px == (320, 180) and cfg.camera.pan_deg == (-10.0, 10.0)
    assert cfg.checksum() != render_mod.RenderConfig().checksum()
    with pytest.raises(ValueError):
        render_mod.RenderConfig.from_dict({"camera": {"zoom": [1, 2]}})


def test_rendered_frames_match_the_segmenter_input():
    ds = train_mod.RenderedFrames((0, 2), render_mod.RenderConfig())
    x, y = ds[0]
    assert tuple(x.shape) == (3, 256, 455) and tuple(y.shape) == (256, 455)


def test_mean_iou_over_present_classes():
    import torch

    target = torch.tensor([[0, 1, 1, 2]])
    pred = torch.tensor([[0, 1, 2, 2]])
    miou, per = train_mod.mean_iou(train_mod.confusion(pred, target))
    assert per[LINE_CLASSES[0]] == pytest.approx(0.5)
    assert per[LINE_CLASSES[1]] == pytest.approx(0.5)
    assert np.isnan(per[LINE_CLASSES[2]]) and miou == pytest.approx(0.5)


TRAIN = {
    "seed": 1,
    "line_train": {
        "train_seeds": [0, 10],
        "val_seeds": [100, 104],
        "epochs": 1,
        "batch_size": 2,
        "lr": 0.01,
        "momentum": 0.9,
        "weight_decay": 0.0,
        "aux_weight": 0.5,
        "device": "cpu",
        "num_workers": 0,
        "out_dir": "w",
        "render_checksum": "0" * 64,
    },
}


def test_train_config_refuses_overlapping_seeds_and_a_wrong_render_checksum(tmp_path):
    bad = yaml.safe_load(yaml.safe_dump(TRAIN))
    bad["line_train"]["val_seeds"] = [5, 20]
    with pytest.raises(ValueError):
        train_mod.TrainConfig.from_dict("t", bad)
    cfg = train_mod.TrainConfig.from_dict("t", TRAIN)
    with pytest.raises(ValueError, match="checksum"):
        train_mod.train(cfg, tmp_path)
    assert not (tmp_path / "w").exists()


def test_committed_train_configs_pin_the_current_renderer():
    for path in Path("configs").glob("l1_lines_train*.yaml"):
        cfg = train_mod.TrainConfig.from_dict(path.stem, yaml.safe_load(path.read_text()))
        assert train_mod.render_checksum(cfg.render) == cfg.render_checksum, path
