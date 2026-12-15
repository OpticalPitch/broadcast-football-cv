"""The calibration stage (step 1.7): key frames, guards, propagation, jumps, the
``calibration`` table, the fit cache and the stage in a run (TVCalib replaced)."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_engine_detect import RFDETR_ARM, dets
from test_engine_ingest_shots import GREEN_PARAMS, write_segments
from test_engine_motion import MOTION
from test_engine_run import VIDEO, write_registry

from bfcv import calibration as tvcalib
from bfcv import registry
from bfcv.engine import calibrate, detect, schema
from bfcv.engine.run import EngineConfig, EngineError, available_stages, plan_stages, run_engine
from bfcv.eval.results import Revision

REVISION = Revision(commit="0" * 40, dirty=False)
W, H = 1920, 1080
PTS = calibrate.grid_points(W, H)
FPS = 25.0

# A broadcast-like image-to-pitch homography (corner origin), roughly: the image centre
# near the centre spot, about 40 m of pitch across the frame.
H0 = np.array([[0.03, 0.004, 25.0], [0.0, 0.05, 10.0], [0.0, 0.0004, 1.0]])


def rule(**change: Any) -> calibrate.RuleParams:
    base = {
        "key_every_s": 1.0,
        "propagation": "forward",
        "max_loss": None,
        "max_disagree_m": None,
        "max_carry_s": 5.0,
    }
    return calibrate.RuleParams.from_dict({**base, **change})


def pan_zoom(n: int, dx: float = 6.0, zoom: float = 1.002) -> tuple[np.ndarray, np.ndarray]:
    """Motion into each frame (a pan with a zoom about the image centre) and the true
    image-to-pitch homography of each frame."""
    c = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1.0]])
    step = (
        c
        @ np.diag([zoom, zoom, 1.0])
        @ np.linalg.inv(c)
        @ np.array([[1, 0, dx], [0, 1, 0.5], [0, 0, 1.0]])
    )
    steps = np.repeat(step[None], n, axis=0)
    steps[0] = np.nan
    truth = np.empty((n, 3, 3))
    acc = np.eye(3)
    for t in range(n):
        if t:
            acc = step @ acc
        truth[t] = H0 @ np.linalg.inv(acc)
        truth[t] /= truth[t][2, 2]
    return steps, truth


def motion_of(n: int, valid: Sequence[bool] | None = None, **kw: Any):
    steps, truth = pan_zoom(n, **kw)
    v = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    return calibrate.shot_motion(np.arange(n) / FPS, steps, v), truth


def shifted(h: np.ndarray, dx_m: float) -> np.ndarray:
    return np.array([[1, 0, dx_m], [0, 1, 0], [0, 0, 1.0]]) @ h


# Parameters -------------------------------------------------------------------------------

STAGE = {
    "key_every_s": 1.0,
    "propagation": "blend",
    "max_loss": 0.024,
    "max_disagree_m": 2.0,
    "max_carry_s": 2.0,
    "motion_check": False,
    "shot_types": ["main_wide"],
    "tvcalib": {"optim_steps": 10, "batch_size_seg": 2, "batch_size_calib": 4, "device": "cpu"},
    "segmenter": {"path": "/nowhere/train_59.pt", "sha256": "cd" * 32},
    "jpeg_quality": 95,
}


def test_parameters_parse_and_name_the_segmenter_weights() -> None:
    p = calibrate.CalibParams.from_dict(STAGE)
    assert p.rule.propagation == "blend" and p.rule.key_step(25.0) == 25
    assert calibrate.weights(STAGE) == ("cd" * 32,)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"propagation": "backward"}, "propagation"),
        ({"key_every_s": 0}, "key_every_s"),
        ({"max_loss": -1}, "max_loss"),
        ({"shot_types": ["wide"]}, "shot_types"),
        ({"tvcalib": {"optim_steps": 1}}, "tvcalib"),
        ({"surprise": 1}, "unknown keys"),
        ({"jpeg_quality": 10}, "jpeg_quality"),
        ({"motion_check": "yes"}, "motion_check"),
        ({"motion_check": True, "max_disagree_m": None}, "motion_check needs"),
    ],
)
def test_bad_parameters_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        calibrate.CalibParams.from_dict({**STAGE, **change})


# Geometry ---------------------------------------------------------------------------------


def test_grid_points_are_h1d_nine_points() -> None:
    assert PTS.shape == (9, 2)
    assert PTS[0].tolist() == [480.0, 648.0] and PTS[-1].tolist() == [1440.0, 972.0]


def test_fit_homographies_recovers_a_homography() -> None:
    dst = calibrate.project(np.stack([H0, shifted(H0, 3.0)]), PTS)
    fitted = calibrate.fit_homographies(PTS, dst)
    np.testing.assert_allclose(fitted[0], H0 / H0[2, 2], rtol=1e-6, atol=1e-9)
    assert calibrate.point_distance(fitted[1], shifted(H0, 3.0), PTS) < 1e-6


@pytest.mark.parametrize("mode", ["forward", "nearest", "blend"])
def test_every_propagation_recovers_the_truth_on_a_pan_and_zoom(mode: str) -> None:
    sm, truth = motion_of(60)
    keys = calibrate.key_frames(60, 25)
    out = calibrate.calibrate_shot(sm, keys, truth[keys], [0.01] * 3, rule(propagation=mode), PTS)
    assert out.valid.all()
    err = calibrate.point_distance(out.h, truth, PTS)
    assert err.max() < 1e-6
    np.testing.assert_allclose(np.nan_to_num(out.jump_m[1:]), 0.0, atol=1e-6)
    assert out.source[0] == "keyframe" and out.source[25] == "keyframe"
    assert out.source[1] == "propagated"


def test_backward_carry_reaches_frames_before_the_first_accepted_key() -> None:
    sm, truth = motion_of(30)
    keys = np.array([0, 25])
    fits = np.stack([np.full((3, 3), np.nan), truth[25]])
    fwd = calibrate.calibrate_shot(sm, keys, fits, [np.nan] * 2, rule(), PTS)
    near = calibrate.calibrate_shot(sm, keys, fits, [np.nan] * 2, rule(propagation="nearest"), PTS)
    assert not fwd.valid[:25].any() and fwd.key_status[0] == "failed"
    assert set(fwd.reason[:25]) == {"carry_limit"}
    assert near.valid.all() and near.key_frame[3] == 25 and near.carry_s[3] == pytest.approx(0.88)
    assert calibrate.point_distance(near.h[:25], truth[:25], PTS).max() < 1e-6


def test_blend_has_no_step_at_a_key_frame_where_forward_has_one() -> None:
    sm, truth = motion_of(76)
    keys = calibrate.key_frames(76, 25)
    fits = truth[keys].copy()
    fits[1] = shifted(fits[1], 1.0)  # key frame 25 is 1 m off its neighbours
    fwd = calibrate.calibrate_shot(sm, keys, fits, [0.0] * 4, rule(), PTS)
    blend = calibrate.calibrate_shot(sm, keys, fits, [0.0] * 4, rule(propagation="blend"), PTS)
    assert np.nanmax(fwd.jump_m) == pytest.approx(1.0, abs=1e-6)
    assert np.nanmax(blend.jump_m) <= 1.0 / 25 + 1e-6
    for k in keys:
        assert calibrate.point_distance(blend.h[k], fits[list(keys).index(k)], PTS) < 1e-6
    assert blend.key_frame[13] == 25 and blend.key_frame[12] == 0  # the nearer one


def test_guards_reject_a_failed_fit_a_high_loss_and_an_outlier() -> None:
    sm, truth = motion_of(101)
    keys = calibrate.key_frames(101, 25)
    fits = truth[keys].copy()
    fits[2] = shifted(fits[2], 10.0)
    fits[4] = np.nan
    losses = [0.01, 0.5, 0.01, 0.01, 0.01]
    status, dis = calibrate.guard_key_frames(keys, fits, losses, sm, PTS, 0.024, 2.0)
    assert status == ["accepted", "loss_guard", "consistency_guard", "accepted", "failed"]
    # Keys 0 and 3 are each compared with key 2 (off) and with each other (agree).
    assert dis[2] == pytest.approx(10.0, abs=1e-6) and dis[0] < 1e-6


def test_a_key_frame_is_kept_when_one_neighbour_agrees() -> None:
    sm, truth = motion_of(76)
    keys = calibrate.key_frames(76, 25)
    fits = truth[keys].copy()
    fits[2] = shifted(fits[2], 10.0)  # the last key is off; key 1 agrees with key 0
    status, _ = calibrate.guard_key_frames(keys, fits, [0.0] * 4, sm, PTS, None, 2.0)
    assert status == ["accepted", "accepted", "consistency_guard", "accepted"]


def test_two_key_frames_that_disagree_are_both_kept() -> None:
    sm, truth = motion_of(30)
    keys = np.array([0, 25])
    fits = np.stack([truth[0], shifted(truth[25], 30.0)])
    status, dis = calibrate.guard_key_frames(keys, fits, [0.0, 0.0], sm, PTS, None, 1.0)
    assert status == ["accepted", "accepted"] and dis[0] == pytest.approx(30.0, abs=1e-6)


def test_without_a_comparable_neighbour_a_key_frame_is_accepted() -> None:
    sm, truth = motion_of(30, valid=[False] * 30)  # no motion: every frame its own segment
    keys = np.array([0, 25])
    fits = np.stack([truth[0], shifted(truth[25], 30.0)])
    status, dis = calibrate.guard_key_frames(keys, fits, [0.0, 0.0], sm, PTS, None, 1.0)
    assert status == ["accepted", "accepted"] and np.isnan(dis).all()


def test_a_rejected_key_frame_takes_a_carried_homography() -> None:
    sm, truth = motion_of(76)
    keys = calibrate.key_frames(76, 25)
    fits = truth[keys].copy()
    fits[1] = shifted(fits[1], 10.0)
    out = calibrate.calibrate_shot(sm, keys, fits, [0.0] * 4, rule(max_disagree_m=2.0), PTS)
    assert out.key_status[25] == "consistency_guard" and out.source[25] == "propagated"
    assert out.key_frame[25] == 0 and out.carry_s[25] == pytest.approx(1.0)
    assert calibrate.point_distance(out.h[25], truth[25], PTS) < 1e-6


def wrong_motion_from(n: int, start: int):
    """A pan whose motion reads still (identity) from frame ``start`` on, flagged valid,
    and the true homographies: correct key frames disagree through that motion."""
    sm, truth = motion_of(n)
    step = sm.step.copy()
    step[start:] = np.eye(3)
    return calibrate.shot_motion(sm.t_s, step, np.ones(n, bool)), truth


def test_the_motion_check_keeps_correct_key_frames_across_wrong_motion() -> None:
    # Venezuela's case (section 5.8): the motion goes wrong after key 25 to the shot's
    # end; keys 50 and 75 are correct fits.
    sm, truth = wrong_motion_from(80, 30)
    keys = calibrate.key_frames(80, 25)
    m0 = calibrate.calibrate_shot(sm, keys, truth[keys], [0.0] * 4, rule(max_disagree_m=2.0), PTS)
    assert [m0.key_status[k] for k in keys] == ["accepted", "accepted", "consistency_guard",
                                               "consistency_guard"]  # fmt: skip
    assert m0.valid[26:].all()  # carried from key 25 through the wrong motion: wrong
    assert calibrate.point_distance(m0.h[75], truth[75], PTS) > 2.0
    rule_m1 = rule(max_disagree_m=2.0, motion_check=True)
    m1 = calibrate.calibrate_shot(sm, keys, truth[keys], [0.0] * 4, rule_m1, PTS)
    assert [m1.key_status[k] for k in keys] == ["accepted"] * 4
    assert set(m1.reason[26:50]) == {"motion_suspect"} and not m1.valid[26:50].any()
    assert set(m1.reason[51:75]) == {"motion_suspect"} and np.isnan(m1.h[51:75]).all()
    for k in (50, 75):
        assert m1.valid[k] and calibrate.point_distance(m1.h[k], truth[k], PTS) < 1e-6
    assert m1.valid[:26].all() and m1.valid[75:].all()
    np.testing.assert_allclose(m1.h[:26], m0.h[:26])


def test_the_motion_check_still_rejects_a_bad_fit_between_agreeing_neighbours() -> None:
    sm, truth = motion_of(101)
    keys = calibrate.key_frames(101, 25)
    fits = truth[keys].copy()
    fits[2] = shifted(fits[2], 10.0)
    status, _ = calibrate.guard_key_frames(keys, fits, [0.0] * 5, sm, PTS, None, 2.0, True)
    assert status == ["accepted", "accepted", "consistency_guard", "accepted", "accepted"]
    out = calibrate.calibrate_shot(
        sm, keys, fits, [0.0] * 5, rule(max_disagree_m=2.0, motion_check=True), PTS
    )
    assert "motion_suspect" not in out.reason and out.valid.all()


def test_the_motion_check_at_a_shot_end_needs_two_agreeing_neighbours() -> None:
    sm, truth = motion_of(76)
    keys = calibrate.key_frames(76, 25)
    fits = truth[keys].copy()
    fits[3] = shifted(fits[3], 10.0)  # the last key is off; keys 1 and 2 agree
    status, _ = calibrate.guard_key_frames(keys, fits, [0.0] * 4, sm, PTS, None, 2.0, True)
    assert status == ["accepted", "accepted", "accepted", "consistency_guard"]


def test_motion_break_and_carry_limit() -> None:
    valid = np.ones(60, bool)
    valid[10] = False
    sm, truth = motion_of(60, valid=valid)
    keys = np.array([0, 50])
    out = calibrate.calibrate_shot(sm, keys, truth[keys], [0.0, 0.0], rule(max_carry_s=1.0), PTS)
    assert out.valid[:10].all()
    assert set(out.reason[10:26]) == {"motion_break"}  # key 0 within 1 s, motion broken
    assert set(out.reason[26:50]) == {"carry_limit"}
    assert out.valid[50:].all()
    assert np.isnan(out.jump_m[10]) and np.isnan(out.jump_m[0])


def test_a_shot_without_an_accepted_key_frame() -> None:
    sm, _ = motion_of(30)
    keys = np.array([0, 25])
    out = calibrate.calibrate_shot(sm, keys, np.full((2, 3, 3), np.nan), [1.0, 1.0], rule(), PTS)
    assert not out.valid.any() and set(out.reason) == {"no_key_frame"}
    assert out.key_status[0] == "failed" and out.source == ["none"] * 30


def test_the_table_is_a_valid_contract_table() -> None:
    sm, truth = motion_of(30)
    keys = calibrate.key_frames(30, 25)
    shot = calibrate.calibrate_shot(sm, keys, truth[keys], [0.01, 0.02], rule(), PTS)
    frames = pd.DataFrame(
        {"frame": np.arange(1, 41), "source_frame": np.arange(40), "t_s": np.arange(40) / FPS}
    )
    shot_ids = np.array([0] * 10 + [1] * 30)
    table = calibrate.calibration_table("r", frames, shot_ids, {0: None, 1: shot})
    schema.validate("calibration", table)
    assert set(table.loc[:9, "reason"]) == {"not_main_camera"}
    assert table.loc[10, "key_frame"] == 11 and table.loc[10, "source"] == "keyframe"
    assert table.loc[35, "key_status"] == "accepted" and table.loc[35, "loss"] == 0.02


# TVCalib fits ------------------------------------------------------------------------------


def tvcalib_rows(frames: Sequence[int], h_world_to_image: np.ndarray) -> pd.DataFrame:
    flat = h_world_to_image.ravel().tolist()
    return pd.DataFrame(
        [["key", "frames", int(f), *flat, 0.01] for f in frames], columns=tvcalib.CACHE_COLUMNS
    )


def test_fits_are_cached_per_frame(tmp_path: Path) -> None:
    calls: list[list[int]] = []
    world_to_image = np.linalg.inv(np.linalg.inv(tvcalib.T_CENTRED_TO_TOPLEFT))

    def runner(todo: Sequence[int]) -> pd.DataFrame:
        calls.append(list(todo))
        return tvcalib_rows([f for f in todo if f != 7], world_to_image)

    path = tmp_path / "fits.parquet"
    first = calibrate.cached_fits(path, [5, 7, 9], runner)
    again = calibrate.cached_fits(path, [9, 5, 11], runner)
    assert calls == [[5, 7, 9], [11]]
    assert first["source_frame"].tolist() == [5, 7, 9]
    assert np.isnan(first.loc[1, "h00"]) and first["fitted"].all()  # 7 tried, no fit
    np.testing.assert_allclose(
        first.loc[0, list(schema.H_COLUMNS)].to_numpy(float), np.eye(3).ravel(), atol=1e-12
    )
    assert again["source_frame"].tolist() == [9, 5, 11]


def test_calibrate_images_stages_runs_and_cleans_up(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def fake_run(command: list[str], cwd: Path, check: bool) -> None:
        images = Path(command[command.index("--images_path") + 1])
        out = Path(command[command.index("--output_dir") + 1])
        seen["files"] = sorted(p.name for p in images.iterdir())
        seen["checkpoint"] = command[command.index("--checkpoint") + 1]
        result = {
            n: {"H_world_to_image": np.eye(3).tolist(), "loss_ndc_total": 0.02}
            for n in seen["files"]
        }
        (out / "calib.json").write_text(json.dumps(result))

    cfg = tvcalib.TVCalibRunConfig(1, 10, 2, 4, "cpu")
    image = np.zeros((20, 30, 3), np.uint8)
    work = tmp_path / "work"
    rows = tvcalib.calibrate_images(
        [("key", 3, image), ("key", 12, image)],
        (30, 20),
        tmp_path,
        work,
        cfg,
        fake_run,
        checkpoint=tmp_path / "seg.pt",
    )
    assert seen["files"] == ["key__frames__000003.jpg", "key__frames__000012.jpg"]
    assert seen["checkpoint"] == str(tmp_path / "seg.pt")
    assert rows["frame_idx"].tolist() == [3, 12] and not work.exists()
    with pytest.raises(ValueError, match="__"):
        tvcalib.calibrate_images([("a__b", 1, image)], (30, 20), tmp_path, work, cfg, fake_run)
    assert not work.exists()


def test_the_thesis_command_is_unchanged_without_a_checkpoint(tmp_path: Path) -> None:
    cfg = tvcalib.TVCalibRunConfig(31, 2000, 8, 256, "cpu")
    command = tvcalib.tvcalib_command(tmp_path, tmp_path, tmp_path, (1920, 1080), cfg)
    assert "--checkpoint" not in command and command[-2:] == ["--device", "cpu"]


# The stage in a run -------------------------------------------------------------------------


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    workspace, videos = tmp_path / "ws", tmp_path / "videos"
    write_segments(videos / VIDEO)
    reg = workspace / registry.REGISTRY_DIR
    write_registry(reg)
    segmenter = tmp_path / "train_59.pt"
    segmenter.write_bytes(b"segmenter")
    sha = hashlib.sha256(b"segmenter").hexdigest()
    row = {c: "" for c in registry.weights_columns()}
    row.update(weights_id="seg", sha256=sha, status="research-only", permission_evidence="t")
    with (reg / registry.WEIGHTS_FILE).open("a", newline="") as f:
        csv.DictWriter(f, fieldnames=registry.weights_columns()).writerow(row)
    monkeypatch.setattr(
        detect,
        "build_detector",
        lambda arm, device: lambda image: dets([[1, 2, 20, 40]], [0.9], [0]),
    )
    calls: list[int] = []
    world_to_image = np.linalg.inv(np.linalg.inv(tvcalib.T_CENTRED_TO_TOPLEFT) @ H0)

    def fake_calibrate_images(images, size_px, root, work_dir, cfg, run=None, **kw):
        frames = [f for _, f, _ in images]
        calls.append(len(frames))
        assert Path(kw["checkpoint"]) == segmenter
        return tvcalib_rows(frames, world_to_image).rename(columns={})

    monkeypatch.setattr(tvcalib, "calibrate_images", fake_calibrate_images)
    monkeypatch.setattr(tvcalib, "tvcalib_root", lambda env_file=None: tmp_path)
    params = {**STAGE, "segmenter": {"path": str(segmenter), "sha256": sha}}
    return {"workspace": workspace, "videos": videos, "calls": calls, "params": params}


def engine_run(ws: dict[str, Any], params: dict[str, Any]) -> Any:
    stages = {
        "ingest": {},
        "shots": GREEN_PARAMS,
        "detect": {"arm": RFDETR_ARM},
        "motion": MOTION,
        "calibrate": params,
    }
    cfg = EngineConfig.from_dict("synthetic", {"video": VIDEO, "stages": stages})
    return run_engine(cfg, ws["workspace"], ws["videos"], available_stages(), REVISION)


def test_the_stage_is_registered_and_needs_motion() -> None:
    assert available_stages()["calibrate"] is calibrate.CALIBRATE
    cfg = EngineConfig.from_dict("x", {"video": VIDEO, "stages": {"calibrate": STAGE}})
    with pytest.raises(EngineError, match="needs"):
        plan_stages(cfg, available_stages())


def test_the_stage_calibrates_main_camera_shots_and_caches_fits(ws: dict[str, Any]) -> None:
    params = {**ws["params"], "key_every_s": 0.04, "shot_types": list(schema.SHOT_TYPES)}
    result = engine_run(ws, params)
    table = schema.read_table("calibration", result.run_dir / "calibrate")
    frames = schema.read_table("frames", result.run_dir / "ingest")
    assert table["frame"].tolist() == frames["frame"].tolist()
    # Flat colours: no motion, so only key frames hold a homography; every frame is one.
    assert table["valid"].all() and (table["source"] == "keyframe").all()
    h = table[list(schema.H_COLUMNS)].to_numpy(float).reshape(-1, 3, 3)
    np.testing.assert_allclose(h[0], H0 / H0[2, 2], rtol=1e-9)
    assert ws["calls"] == [len(frames)]
    rerun = engine_run(ws, {**params, "max_carry_s": 1.0})
    assert [r.cache_hit for r in rerun.stages] == [True] * 4 + [False]
    assert ws["calls"] == [len(frames)]  # every fit came from the cache


def test_other_shot_types_get_no_homography(ws: dict[str, Any]) -> None:
    result = engine_run(ws, {**ws["params"], "shot_types": ["close"]})
    table = schema.read_table("calibration", result.run_dir / "calibrate")
    shots = schema.read_table("shots", result.run_dir / "shots")
    close = set(shots.loc[shots["shot_type"] == "close", "shot_id"])
    rows = table[~table["shot_id"].isin(close)]
    assert len(rows) and set(rows["reason"]) == {"not_main_camera"}


def test_an_unregistered_segmenter_is_refused(ws: dict[str, Any]) -> None:
    params = {**ws["params"], "segmenter": {"path": "/x", "sha256": "ef" * 32}}
    with pytest.raises(registry.RegistryError):
        engine_run(ws, params)
