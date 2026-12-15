"""H1, the held-out test: config, per-clip parts, GT from the labels, the metrics."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from test_pipeline import HEIGHT, WIDTH, _make_clip, _stages

from bfcv import research_cli as cli
from bfcv.calibration import CACHE_COLUMNS, TVCalibCache
from bfcv.eval.heldout import (
    GT_COLUMNS,
    REFERENCE_COLUMNS,
    calibration_error,
    calibration_frames,
    check_reference,
    expectation,
    group_of,
    gt_players,
    guard_frames,
    guard_rows,
    result_rows,
    score,
    summarise,
    team_purity,
    team_rows,
)
from bfcv.eval.matching import match_players, match_stats
from bfcv.eval.results import Revision
from bfcv.heldout import HELDOUT, STANDARD, HeldoutConfig, combine, read_part, write_part
from bfcv.io import ClipInfo
from bfcv.pipeline import PipelineConfig, load_config, run_clip, run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
THESIS = REPO_ROOT / "configs" / "thesis_baseline.yaml"


def _raw(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())


def test_the_heldout_config_is_pipeline_attack_fallback_on_every_labelled_clip() -> None:
    base, held_raw = _raw("pipeline_attack_fallback"), _raw("heldout_gsr")
    changed = {k for k in base.keys() | held_raw.keys() if base.get(k) != held_raw.get(k)}
    assert changed == {"paths", "outputs", "eval", "heldout", "calibration"}
    assert "eval" not in held_raw
    cfg = PipelineConfig.from_dict("heldout_gsr", held_raw)
    held = HeldoutConfig.from_dict(held_raw, cfg.actions)
    assert cfg.actions == ("Corner", "Direct free-kick")
    assert len(held.actions) == 10 and not set(held.actions) & set(cfg.actions)
    assert held.calibration.max_frame == 2 * cfg.frame_window + 1
    assert held.match_gate_m == base["eval"]["match_gate_m"]
    assert held.gt_margin_m == 2.0
    for path in [*held.written(), cfg.homographies]:
        assert path.parts[:2] == ("outputs", "heldout_gsr")


def test_the_guard_config_is_heldout_gsr_plus_the_loss_guard() -> None:
    base, guard_raw = _raw("heldout_gsr"), _raw("heldout_gsr_loss_guard")
    changed = {k for k in base.keys() | guard_raw.keys() if base.get(k) != guard_raw.get(k)}
    assert changed == {"outputs", "heldout", "calibration_guard"}
    assert PipelineConfig.from_dict("heldout_gsr", base).max_loss_ndc is None
    assert load_config(THESIS).max_loss_ndc is None
    cfg = PipelineConfig.from_dict("heldout_gsr_loss_guard", guard_raw)
    held = HeldoutConfig.from_dict(guard_raw, cfg.actions)
    assert cfg.max_loss_ndc == 0.0236
    assert cfg.homographies == Path("outputs/heldout_gsr/homographies.parquet")
    assert (
        held.guard is not None and held.expect == HeldoutConfig.from_dict(base, cfg.actions).expect
    )
    assert held.guard.baseline_detections == Path(base["outputs"]["detections"])
    assert (held.guard.min_boxes, held.guard.wrong_m, held.guard.failed_m) == (4, 2.0, 5.0)
    assert HeldoutConfig.from_dict(base, cfg.actions).guard is None
    for path in held.written():
        assert path.parts[:2] == ("outputs", "heldout_gsr_loss_guard")


def test_the_team_config_is_heldout_gsr_plus_the_colour_feature() -> None:
    base, team_raw = _raw("heldout_gsr"), _raw("heldout_gsr_team_colour")
    changed = {k for k in base.keys() | team_raw.keys() if base.get(k) != team_raw.get(k)}
    assert changed == {"windows", "team", "outputs", "heldout"}
    assert team_raw["windows"] == {**base["windows"], "fitting_window": 31}
    assert {k: v for k, v in team_raw["team"].items() if k != "colour"} == base["team"]
    cfg = PipelineConfig.from_dict("heldout_gsr_team_colour", team_raw)
    held = HeldoutConfig.from_dict(team_raw, cfg.actions)
    assert cfg.team.colour is not None and cfg.team.colour.bins == 8
    assert PipelineConfig.from_dict("heldout_gsr", base).team.colour is None
    assert cfg.homographies == Path("outputs/heldout_gsr/homographies.parquet")
    assert held.team is not None and held.guard is None
    assert (held.team.lift_low, held.team.lift_low_max_clips) == (0.1, 12)
    assert HeldoutConfig.from_dict(base, cfg.actions).team is None
    for path in held.written():
        assert path.parts[:2] == ("outputs", "heldout_gsr_team_colour")


def test_team_rows_count_the_clips_with_a_low_lift(tmp_path: Path) -> None:
    scores, _, _ = _scored(tmp_path)
    clips = pd.concat([scores.clips.iloc[[0]]] * 4, ignore_index=True)
    clips["clip_id"] = ["a", "b", "c", "d"]
    clips["action_class"] = ["Corner", "Corner", "Foul", "Foul"]
    clips["purity"] = [0.9, 0.6, 0.8, np.nan]
    clips["lift"] = [0.4, 0.05, 0.2, np.nan]
    team = HeldoutConfig.from_dict(_raw("heldout_gsr_team_colour"), ["Corner"]).team
    assert team is not None
    rows = pd.DataFrame(team_rows(replace(scores, clips=clips), ["Corner"], team))
    value = rows[rows["check"] == "team"].set_index(["variant", "metric"])["value"]
    assert (value["all", "n_clips"], value["all", "lift_n_low"]) == (3, 1)  # no purity, no lift
    assert value[STANDARD, "lift_n_low"] == 1 and value[HELDOUT, "lift_n_low"] == 0
    assert value[STANDARD, "purity_median"] == pytest.approx(0.75)
    assert value["all", "lift_median"] == pytest.approx(0.2)
    met = rows[rows["check"] == "team_pass"].set_index("metric")["value"].to_dict()
    assert met == {
        "lift_low_max_clips": 1.0,
        "purity_median_min_heldout": 0.0,
        "purity_median_min_standard": 0.0,
    }


def test_heldout_actions_must_not_repeat_the_cohort() -> None:
    raw = _raw("heldout_gsr")
    raw["heldout"]["actions"].append("Corner")
    with pytest.raises(ValueError, match="repeats cohort.actions"):
        HeldoutConfig.from_dict(raw, ["Corner", "Direct free-kick"])
    raw["heldout"]["actions"] = []
    with pytest.raises(ValueError, match="is empty"):
        HeldoutConfig.from_dict(raw, ["Corner"])


def _two_clips(tmp_path: Path) -> tuple[list[ClipInfo], Path]:
    """Two synthetic clips and one homography table for both."""
    made = [_make_clip(tmp_path, 40, seed) for seed in (1, 2)]
    tables = [pd.read_parquet(d / "homographies_tvcalib.parquet") for _, d in made]
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    pd.concat(tables, ignore_index=True).to_parquet(
        cache_dir / "homographies_tvcalib.parquet", index=False
    )
    return [clip for clip, _ in made], cache_dir


def test_parts_combine_to_what_the_pipeline_writes(tmp_path: Path) -> None:
    cfg = load_config(THESIS)
    clips, cache_dir = _two_clips(tmp_path)
    clips.append(ClipInfo("valid", "SNGS-009", clips[0].clip_path, "Corner", 375))  # no H
    whole = run_pipeline(clips, _stages(cfg, cache_dir, 1)[0], cfg)

    stages = _stages(cfg, cache_dir, 1)[0]
    runs = []
    for clip in clips:
        part = tmp_path / "parts" / clip.clip_id
        assert read_part(part) is None
        write_part(part, run_clip(clip, stages, cfg))
        run = read_part(part)
        assert run is not None
        runs.append((clip.clip_id, run))
    combined = combine(runs)

    assert not whole.detections.empty and not whole.pitch_control.empty
    pd.testing.assert_frame_equal(combined.detections, whole.detections)
    pd.testing.assert_frame_equal(combined.ball, whole.ball)
    pd.testing.assert_frame_equal(combined.pitch_control, whole.pitch_control)
    pd.testing.assert_frame_equal(combined.ball_track, whole.ball_track)
    assert combined.skipped == whole.skipped and len(whole.skipped) == 1


def test_an_unfinished_part_is_not_read(tmp_path: Path) -> None:
    part = tmp_path / "SNGS-001"
    part.mkdir()
    pd.DataFrame({"a": [1]}).to_parquet(part / "detections.parquet")
    assert read_part(part) is None


def _ann(image_id: str, track_id: int, x_c: float, y_c: float, **kw: object) -> dict:
    """A player label whose pitch position is (x_c, y_c) from the centre spot."""
    return {
        "image_id": image_id,
        "category_id": kw.get("cat", 1),
        "track_id": track_id,
        "attributes": {"role": kw.get("role", "player"), "team": kw.get("team", "left")},
        "bbox_image": {"x": 100.0, "y": 200.0, "w": 30.0, "h": 80.0, "x_center": 115.0},
        "bbox_pitch": {"x_bottom_middle": x_c, "y_bottom_middle": y_c},
    }


CLIP = ClipInfo("valid", "SNGS-001", Path("."), "Foul", 375)


def test_gt_players_keeps_players_on_the_pitch_in_the_window() -> None:
    labels = {
        "images": [{"file_name": f"{f:06d}.jpg", "image_id": f"i{f}"} for f in (1, 2, 3)],
        "annotations": [
            _ann("i1", 4, 0.0, 0.0),
            _ann("i2", 9, -52.5, 34.0, cat=2, role="goalkeeper", team="right"),
            _ann("i2", 5, -53.6, 0.0),  # more than the margin off the pitch
            _ann("i2", 7, -53.0, 0.0),  # within the margin
            _ann("i2", 11, 0.0, 0.0, cat=3, role="referee"),
            _ann("i3", 4, 1.0, 1.0),  # after the window
            _ann("gone", 4, 1.0, 1.0),
            {**_ann("i1", 6, 1.0, 1.0), "bbox_pitch": None},
        ],
    }
    gt = gt_players(labels, CLIP, max_frame=2, margin_m=1.0)
    assert list(gt.columns) == GT_COLUMNS
    assert gt[["frame_idx", "track_id", "x_m", "y_m", "team", "role"]].values.tolist() == [
        [1, 4, 52.5, 34.0, "left", "player"],
        [2, 9, 0.0, 68.0, "right", "goalkeeper"],
        [2, 7, -0.5, 34.0, "left", "player"],
    ]
    assert gt[["foot_x_px", "foot_y_px"]].values.tolist() == [[115.0, 280.0]] * 3
    assert len(gt_players(labels, CLIP, max_frame=2, margin_m=0.0)) == 2
    # A clip without GT in the window stacks without changing the dtypes.
    none = gt_players(labels, CLIP, max_frame=0, margin_m=1.0)
    numeric = ["frame_idx", "x_m", "y_m", "track_id", "foot_x_px", "foot_y_px"]
    assert none.empty and pd.concat([none, gt])[numeric].dtypes.equals(gt[numeric].dtypes)
    assert set(gt["action_class"]) == {"Foul"} and set(gt["clip_id"]) == {"SNGS-001"}


def _gt(rows: list[tuple], clip_id: str = "SNGS-001") -> pd.DataFrame:
    """GT rows from ``(frame_idx, track_id, x_m, y_m, team)``."""
    return pd.DataFrame(
        [
            ("valid", clip_id, "Foul", f, x, y, team, "player", t, np.nan, np.nan)
            for f, t, x, y, team in rows
        ],
        columns=GT_COLUMNS,
    )


def test_check_reference_compares_the_shared_clips_exactly() -> None:
    gt = pd.concat(
        [_gt([(1, 1, 10.0, 10.0, "left"), (1, 2, 20.0, 20.0, "right")]), _gt([], "SNGS-002")]
    )
    reference = gt[REFERENCE_COLUMNS].iloc[::-1]
    other = _gt([(1, 1, 1.0, 1.0, "left")], "SNGS-003")[REFERENCE_COLUMNS]
    assert check_reference(gt, pd.concat([reference, other])) == 1
    moved = reference.assign(x_m=reference["x_m"] + 1e-9)
    with pytest.raises(ValueError, match="differs from the reference"):
        check_reference(gt, moved)
    with pytest.raises(ValueError, match="differs from the reference"):
        check_reference(gt, reference.iloc[:1])


def _detections(rows: list[tuple], clip_id: str = "SNGS-001") -> pd.DataFrame:
    """Pipeline rows from ``(frame_idx, x_m, y_m, team_kmeans, is_referee)``."""
    return pd.DataFrame(
        [("valid", clip_id, f, x, y, team, ref) for f, x, y, team, ref in rows],
        columns=["split", "clip_id", "frame_idx", "x_m", "y_m", "team_kmeans", "is_referee"],
    )


def test_team_purity_counts_each_cluster_for_its_majority_side() -> None:
    # Cluster 0: three left, one right. Cluster 1: two right. Purity 5 of 6.
    spots = [(10.0, "left", 0), (20.0, "left", 0), (30.0, "left", 0), (40.0, "right", 0)]
    spots += [(50.0, "right", 1), (60.0, "right", 1)]
    gt = _gt([(1, i, x, 10.0, side) for i, (x, side, _) in enumerate(spots)])
    det = _detections([(1, x, 10.5, cluster, False) for x, _, cluster in spots])
    purity = team_purity(det, match_players(det, gt, 5.0))
    assert purity[["clip_id", "n_purity"]].values.tolist() == [["SNGS-001", 6]]
    assert purity["purity"].iloc[0] == pytest.approx(5 / 6)
    # Three of the six are left, three right: one team for all would score 3 of 6.
    assert purity["lift"].iloc[0] == pytest.approx(5 / 6 - 3 / 6)
    assert team_purity(det, match_players(det, gt.iloc[:0], 5.0)).empty


def test_calibration_error_projects_the_label_box_bottoms() -> None:
    gt = _gt([(1, 1, 10.0, 20.0, "left"), (2, 1, 10.0, 20.0, "left"), (1, 2, 5.0, 5.0, "left")])
    gt["foot_x_px"] = [100.0, 100.0, np.nan]
    gt["foot_y_px"] = [200.0, 200.0, np.nan]
    # Pixels to metres: a tenth of the pixel, then 3 m along x.
    H = np.array([[0.1, 0.0, 3.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]])
    err = calibration_error(gt, {"SNGS-001": {1: H}})
    assert err.iloc[0] == pytest.approx(3.0)
    assert np.isnan(err.iloc[1]) and np.isnan(err.iloc[2])  # no homography, no box


def _cache(tmp_path: Path, frames: dict[str, list[int]]) -> TVCalibCache:
    """Identity homographies (centre origin) for the given frames per clip."""
    rows = [
        ["valid", clip_id, f, *np.eye(3).ravel(), 0.0]
        for clip_id, clip_frames in frames.items()
        for f in clip_frames
    ]
    path = tmp_path / "homographies.parquet"
    pd.DataFrame(rows, columns=CACHE_COLUMNS).to_parquet(path, index=False)
    return TVCalibCache(path)


def _scored(tmp_path: Path):
    """Clip 1: two frames of four GT players, the pipeline finds three of them 1 m off
    plus a referee and a ghost. Clip 2: GT but no pipeline rows and no homography."""
    xs = (10.0, 20.0, 30.0, 40.0)
    gt = pd.concat(
        [
            _gt(
                [
                    (f, i, x, 30.0, "left" if i < 2 else "right")
                    for f in (1, 2)
                    for i, x in enumerate(xs)
                ]
            ),
            _gt([(1, 1, 10.0, 10.0, "left")], "SNGS-002"),
        ],
        ignore_index=True,
    )
    # Image points that the identity homography puts 0.5 m from the GT position.
    gt["foot_x_px"] = gt["x_m"] - 52.5
    gt["foot_y_px"] = gt["y_m"] - 34.0 + 0.5
    rows = [(f, x, 31.0, int(i >= 2), False) for f in (1, 2) for i, x in enumerate(xs[:3])]
    rows += [(1, 20.0, 30.0, -1, True), (1, 90.0, 60.0, 0, False)]
    det = _detections(rows)
    cohort = pd.DataFrame(
        [("valid", "SNGS-001", "Corner"), ("valid", "SNGS-002", "Foul")],
        columns=["split", "clip_id", "action_class"],
    )
    cache = _cache(tmp_path, {"SNGS-001": [1, 2, 99]})
    return score(cohort, det, gt, cache, 4, 5.0, purity_min_matched=6), det, gt


def test_score_counts_per_clip(tmp_path: Path) -> None:
    scores, det, gt = _scored(tmp_path)
    one, two = scores.clips.set_index("clip_id").loc[["SNGS-001", "SNGS-002"]].to_dict("records")
    assert (one["n_gt"], one["n_gt_seen"], one["n_pipe"], one["n_matched"]) == (8, 8, 7, 6)
    assert (one["valid_frames"], one["n_frames"], one["n_purity"]) == (2, 4, 6)
    assert one["gt_matched_all"] == pytest.approx(6 / 8)
    assert one["pipe_matched"] == pytest.approx(6 / 7)
    assert one["pos_err_median_m"] == pytest.approx(1.0)
    assert one["calib_err_median_m"] == pytest.approx(0.5)
    assert one["purity"] == pytest.approx(1.0)
    assert (two["n_gt"], two["n_pipe"], two["n_matched"], two["valid_frames"]) == (1, 0, 0, 0)
    assert all(np.isnan(two[k]) for k in ("pipe_matched", "pos_err_median_m", "purity"))
    assert two["gt_matched_all"] == 0.0

    # The pooled rates of a group are those of `match_stats` on the same rows.
    first = summarise(scores, ["SNGS-001"], 0.7)
    stats = match_stats(match_players(det, gt, 5.0), det, gt[gt["clip_id"] == "SNGS-001"])
    assert first["gt_matched"] == pytest.approx(stats["match_rate_gt"])
    assert first["pipe_matched"] == pytest.approx(stats["match_rate_pipe"])
    assert first["pos_err_median_m"] == pytest.approx(stats["median_match_m"])


def test_summarise_pools_rows_and_counts_clips(tmp_path: Path) -> None:
    scores, _, _ = _scored(tmp_path)
    both = summarise(scores, ["SNGS-001", "SNGS-002"], 0.7)
    assert (both["n_clips"], both["n_clips_with_gt"], both["n_clips_without_rows"]) == (2, 2, 1)
    assert both["gt_matched"] == pytest.approx(6 / 8)  # clip 2 has no frame with players
    assert both["gt_matched_all"] == pytest.approx(6 / 9)
    assert both["valid_rate"] == pytest.approx(2 / 8) and both["n_clips_no_valid_frame"] == 1
    assert both["calib_err_median_m"] == pytest.approx(0.5)
    assert (both["purity_n_clips"], both["purity_n_excluded"], both["purity_n_low"]) == (1, 1, 0)
    assert both["gt_matched_all_clip_median"] == pytest.approx(0.375)
    assert both["valid_rate_clip_worst10"] == pytest.approx(0.05)


def test_a_clip_below_the_purity_minimum_is_excluded(tmp_path: Path) -> None:
    scores, det, gt = _scored(tmp_path)
    cohort = scores.clips[["split", "clip_id", "action_class"]]
    cache = _cache(tmp_path, {"SNGS-001": [1, 2]})
    strict = score(cohort, det, gt, cache, 4, 5.0, purity_min_matched=7)
    summary = summarise(strict, cohort["clip_id"], 0.7)
    assert strict.clips["purity"].isna().all()
    assert (summary["purity_n_clips"], summary["purity_n_excluded"]) == (0, 2)
    assert np.isnan(summary["purity_median"])


def test_result_rows_carry_groups_classes_splits_and_the_expectation(tmp_path: Path) -> None:
    scores, _, _ = _scored(tmp_path)
    expect = HeldoutConfig.from_dict(_raw("heldout_gsr"), ["Corner", "Direct free-kick"]).expect
    rows = pd.DataFrame(result_rows(scores, ["Corner", "Direct free-kick"], 0.7, expect))
    assert set(rows["variant"]) == {
        STANDARD,
        HELDOUT,
        "action:Corner",
        "action:Foul",
        "split:valid",
    }
    n_clips = rows[rows["metric"] == "n_clips"].set_index("variant")["value"]
    assert n_clips[STANDARD] == 1 and n_clips[HELDOUT] == 1 and n_clips["split:valid"] == 2
    met = rows[rows["check"] == "heldout_expectation"]
    assert len(met) == 7 and not met["value"].any()  # the held-out clip has no rows at all
    assert group_of("Foul", ["Corner"]) == HELDOUT and group_of("Corner", ["Corner"]) == STANDARD


def test_expectation_has_absolute_and_relative_lines() -> None:
    expect = HeldoutConfig.from_dict(_raw("heldout_gsr"), ["Corner", "Direct free-kick"]).expect
    standard = {"gt_matched": 0.975, "pos_err_median_m": 0.77}
    good = {
        "gt_matched": 0.955,
        "pos_err_median_m": 0.95,
        "valid_rate": 0.97,
        "calib_err_median_m": 0.6,
        "purity_median": 0.82,
    }
    assert all(expectation(good, standard, expect).values())
    # Within every absolute bound, but 4 points and 0.22 m behind the standard group.
    behind = {**good, "gt_matched": 0.951, "pos_err_median_m": 0.99}
    far = {"gt_matched": 0.995, "pos_err_median_m": 0.77}
    assert [k for k, ok in expectation(behind, far, expect).items() if not ok] == [
        "gt_matched_max_gap",
        "pos_err_median_max_gap_m",
    ]
    low = {**good, "purity_median": 0.79, "valid_rate": 0.9}
    assert [k for k, ok in expectation(low, standard, expect).items() if not ok] == [
        "valid_rate_min",
        "purity_median_min",
    ]


def test_guard_frames_and_rows_count_what_the_guard_dropped(tmp_path: Path) -> None:
    """Clip 1 (standard), frames 1 to 3 with four GT boxes: frame 2 is fine and dropped,
    frame 3 is 10 m off and dropped. Clip 2 (held-out): frame 1 has one box and is
    dropped, frame 2 is 10 m off and stays."""
    xs = (10.0, 20.0, 30.0, 40.0)
    gt = pd.concat(
        [
            _gt([(f, i, x, 30.0, "left") for f in (1, 2, 3) for i, x in enumerate(xs)]),
            _gt(
                [(1, 0, 10.0, 30.0, "left"), *((2, i, x, 30.0, "left") for i, x in enumerate(xs))],
                "SNGS-002",
            ),
        ],
        ignore_index=True,
    )
    far = ((gt["clip_id"] == "SNGS-001") & (gt["frame_idx"] == 3)) | (
        (gt["clip_id"] == "SNGS-002") & (gt["frame_idx"] == 2)
    )
    gt["foot_x_px"] = gt["x_m"] - 52.5
    gt["foot_y_px"] = gt["y_m"] - 34.0 + np.where(far, 10.0, 0.5)
    losses = {("SNGS-001", 1): 0.0, ("SNGS-001", 2): 0.5, ("SNGS-001", 3): 0.5}
    losses |= {("SNGS-002", 1): 0.5, ("SNGS-002", 2): 0.0}
    path = tmp_path / "homographies.parquet"
    pd.DataFrame(
        [["valid", c, f, *np.eye(3).ravel(), loss] for (c, f), loss in losses.items()],
        columns=CACHE_COLUMNS,
    ).to_parquet(path, index=False)
    plain, guarded = TVCalibCache(path), TVCalibCache(path, max_loss_ndc=0.1)
    before = pd.concat(
        [
            _detections([(f, x, 31.0, 0, False) for f in (1, 2, 3) for x in xs[:3]]),
            _detections([(1, 10.0, 31.0, 0, False), (1, 10.0, 31.0, -1, True)], "SNGS-002"),
            _detections([(2, x, 31.0, 0, False) for x in xs[:2]], "SNGS-002"),
        ],
        ignore_index=True,
    )
    kept = (before["clip_id"] == "SNGS-001") & (before["frame_idx"] == 1)
    kept |= (before["clip_id"] == "SNGS-002") & (before["frame_idx"] == 2)
    after = before[kept].reset_index(drop=True)
    cohort = pd.DataFrame(
        [("valid", "SNGS-001", "Corner"), ("valid", "SNGS-002", "Foul")],
        columns=["split", "clip_id", "action_class"],
    )
    guard = HeldoutConfig.from_dict(
        _raw("heldout_gsr_loss_guard"), ["Corner", "Direct free-kick"]
    ).guard
    assert guard is not None

    frames = guard_frames(
        cohort,
        gt,
        calibration_frames(cohort["clip_id"], plain, 3),
        calibration_frames(cohort["clip_id"], guarded, 3),
        before,
        after,
        guard,
    )
    columns = ["clip_id", "frame_idx", "kind", "dropped", "rows_before", "rows_after"]
    assert frames[columns].values.tolist() == [
        ["SNGS-001", 1, "ok", False, 3, 3],
        ["SNGS-001", 2, "ok", True, 3, 0],
        ["SNGS-001", 3, "failed", True, 3, 0],
        ["SNGS-002", 1, "unjudged", True, 1, 0],
        ["SNGS-002", 2, "failed", False, 2, 2],
    ]
    assert frames["err_m"].round(6).tolist()[:3] == [0.5, 0.5, 10.0]
    assert np.isnan(frames["err_m"].iloc[3]) and frames["n_boxes"].tolist() == [4, 4, 4, 1, 4]

    scores = [score(cohort, d, gt, c, 3, 5.0, 1) for d, c in ((before, plain), (after, guarded))]
    rows = pd.DataFrame(guard_rows(frames, *scores, ["Corner"], 0.7, guard))
    value = rows[rows["check"] == "guard"].set_index(["variant", "metric"])["value"]
    assert value["all"][["frames", "frames_dropped", "failed_frames", "failed_kept"]].tolist() == [
        5,
        3,
        2,
        1,
    ]
    assert value["all"][
        [f"dropped_{k}" for k in ("failed", "wrong", "ok", "unjudged")]
    ].tolist() == [
        1,
        0,
        1,
        1,
    ]
    assert (value["all", "bad_rows_before"], value["all", "bad_rows_after"]) == (5, 2)
    assert value["all", "bad_rows_removed"] == pytest.approx(0.6)
    assert value[STANDARD, "bad_rows_removed"] == 1.0 and value[HELDOUT, "bad_rows_removed"] == 0.0
    assert value[STANDARD, "gt_matched_all_before"] == pytest.approx(9 / 12)
    assert value[STANDARD, "gt_matched_all_drop"] == pytest.approx(6 / 12)
    assert value[HELDOUT, "gt_matched_all_drop"] == pytest.approx(1 / 5)
    assert ("all", "gt_matched_all_drop") not in value.index
    met = rows[rows["check"] == "guard_pass"].set_index("metric")["value"]
    assert met.to_dict() == {
        "bad_rows_removed_min": 0.0,
        "gt_matched_all_max_drop_heldout": 0.0,
        "gt_matched_all_max_drop_standard": 0.0,
    }
    loose = replace(
        guard,
        bad_rows_removed_min=0.6,
        gt_matched_all_max_drop_heldout=0.2,
        gt_matched_all_max_drop_standard=0.5,
    )
    loose_rows = pd.DataFrame(guard_rows(frames, *scores, ["Corner"], 0.7, loose))
    assert loose_rows.loc[loose_rows["check"] == "guard_pass", "value"].all()


def _heldout_raw(tmp_path: Path) -> dict:
    """The thesis config with the held-out sections, everything written under outputs/."""
    raw = yaml.safe_load(THESIS.read_text())
    sections = _raw("heldout_gsr")
    raw["paths"]["homographies"] = "outputs/h/homographies.parquet"
    raw["cohort"] = {"splits": ["valid"], "actions": ["Corner"]}
    raw["outputs"] = {
        "detections": "outputs/h/detections.parquet",
        "ball_positions": "outputs/h/ball_positions.parquet",
        "pitch_control": "outputs/h/pitch_control.parquet",
    }
    raw["heldout"] = {
        k: v.replace("outputs/heldout_gsr", "outputs/h") if isinstance(v, str) else v
        for k, v in sections["heldout"].items()
    }
    raw["heldout"]["actions"] = ["Foul"]
    raw["heldout"]["reference_run"] = None
    raw["heldout"]["results_dir"] = "outputs/eval"
    raw["calibration"] = sections["calibration"]
    return raw


def test_heldout_run_and_eval_refuse_to_write_under_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = _heldout_raw(tmp_path)
    raw["heldout"]["parts_dir"] = "data/parts"
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    assert cli._run_heldout("x", raw) == 1
    assert cli._eval_heldout("x", raw) == 1
    assert capsys.readouterr().err.count("writes nothing under data/") == 2


def test_heldout_run_resumes_and_eval_scores_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "gsr"
    clips, cache_dir = _two_clips(root)
    homographies = pd.read_parquet(cache_dir / "homographies_tvcalib.parquet")
    # The second clip becomes a held-out one; both get one GT player on frame 1.
    for clip, action in zip(clips, ["Corner", "Foul"], strict=True):
        path = clip.clip_path / "Labels-GameState.json"
        labels = json.loads(path.read_text())
        labels["info"]["action_class"] = action
        labels["annotations"] = [_ann(labels["images"][0]["image_id"], 1, 0.0, 0.0)]
        path.write_text(json.dumps(labels))

    calls = {"calibrate": [], "run_clip": []}

    def fake_calibrate(clip, size_px, tvcalib, work_dir, cfg):
        calls["calibrate"].append((clip.clip_id, size_px))
        rows = homographies[homographies["clip_id"] == clip.clip_id]
        return rows.assign(loss_ndc_total=0.0)[CACHE_COLUMNS]

    def counted_run_clip(clip, stages, cfg):
        calls["run_clip"].append(clip.clip_id)
        if clip.clip_id == fail_on:
            raise RuntimeError("boom")
        return run_clip(clip, stages, cfg)

    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env=None: root)
    monkeypatch.setattr(cli, "tvcalib_root", lambda env=None: tmp_path)
    monkeypatch.setattr(cli, "calibrate", fake_calibrate)
    monkeypatch.setattr(cli, "run_clip", counted_run_clip)
    monkeypatch.setattr(cli, "build_stages", lambda cfg, repo: _stages(cfg, cache_dir, 1)[0])
    monkeypatch.setattr(cli, "git_revision", lambda repo: Revision("c" * 40, False))
    raw = _heldout_raw(tmp_path)
    out = tmp_path / "outputs" / "h"

    # The second clip fails: no tables, but the first clip's part is kept.
    fail_on = "SNGS-002"
    assert cli._run_heldout("h", raw) == 1
    assert "1 clips failed" in capsys.readouterr().err
    assert not (out / "detections.parquet").exists()
    assert calls["run_clip"] == ["SNGS-001", "SNGS-002"]
    assert [c for c, _ in calls["calibrate"]] == ["SNGS-001", "SNGS-002"]
    assert calls["calibrate"][0][1] == (WIDTH, HEIGHT)

    # The second start runs only the missing clip and calibrates nothing again.
    fail_on = None
    assert cli._run_heldout("h", raw) == 0
    assert calls["run_clip"] == ["SNGS-001", "SNGS-002", "SNGS-002"]
    assert len(calls["calibrate"]) == 2
    detections = pd.read_parquet(out / "detections.parquet")
    assert list(dict.fromkeys(detections["clip_id"])) == ["SNGS-001", "SNGS-002"]
    assert set(detections["action_class"]) == {"Corner", "Foul"}
    assert pd.read_parquet(out / "cohort.parquet")["action_class"].tolist() == ["Corner", "Foul"]
    assert "(standard 1, heldout 1)" in capsys.readouterr().out

    # A third start runs nothing and writes the same tables.
    assert cli._run_heldout("h", raw) == 0
    assert len(calls["run_clip"]) == 3
    pd.testing.assert_frame_equal(pd.read_parquet(out / "detections.parquet"), detections)

    pd.DataFrame(columns=REFERENCE_COLUMNS).to_parquet(tmp_path / "ref.parquet")
    raw["heldout"]["reference_gt"] = "ref.parquet"
    assert cli._eval_heldout("h", raw) == 0
    results = pd.read_parquet(tmp_path / "outputs" / "eval" / f"h__{'c' * 12}.parquet")
    n_gt = results[results["metric"] == "n_clips_with_gt"].set_index("variant")["value"]
    assert n_gt[STANDARD] == 1 and n_gt[HELDOUT] == 1
    assert len(pd.read_parquet(out / "gt_detections.parquet")) == 2
    assert len(pd.read_parquet(out / "clips.parquet")) == 2

    # H1c: the same clips with a loss guard that drops nothing, against the run above.
    guarded = copy.deepcopy(raw)
    for section in ("outputs", "heldout"):
        guarded[section] = {
            k: v.replace("outputs/h/", "outputs/g/") if isinstance(v, str) else v
            for k, v in guarded[section].items()
        }
    guarded["heldout"]["guard"] = {
        **_raw("heldout_gsr_loss_guard")["heldout"]["guard"],
        "baseline_detections": "outputs/h/detections.parquet",
        "frames": "outputs/g/guard_frames.parquet",
    }
    assert cli._run_heldout("g", guarded) == 1  # a guard section without a threshold
    assert "needs calibration_guard" in capsys.readouterr().err
    guarded["calibration_guard"] = {"max_loss_ndc": 1.0}
    assert cli._run_heldout("g", guarded) == 0
    assert len(calls["calibrate"]) == 2  # the homography table of the first run
    assert cli._eval_heldout("g", guarded) == 0
    guard = pd.read_parquet(tmp_path / "outputs" / "eval" / f"g__{'c' * 12}.parquet")
    guard = guard[guard["check"] == "guard"].set_index(["variant", "metric"])["value"]
    assert guard["all", "frames"] > 0 and guard["all", "frames_dropped"] == 0
    assert guard[HELDOUT, "gt_matched_all_drop"] == 0.0
    assert not pd.read_parquet(tmp_path / "outputs" / "g" / "guard_frames.parquet")["dropped"].any()
    assert "guard pass rule bad_rows_removed_min: not met" in capsys.readouterr().out
