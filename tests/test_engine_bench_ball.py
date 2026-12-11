"""The camera motion and ball benchmark (bfcv.engine.bench_ball): config, the ball scorer
on hand-made rows, leave-one-game-out choices, the motion errors against an oracle, and a
run on a tiny GSR split with a panning camera."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from test_engine_detect import RFDETR_ARM
from test_engine_motion import frame_motion, shift
from test_engine_run import write_registry

from bfcv import registry
from bfcv.engine import bench_ball as bench
from bfcv.engine import bench_detection
from bfcv.engine.run import EngineError
from bfcv.eval.results import Revision

REVISION = Revision(commit="0" * 40, dirty=False)
ROOT = Path(__file__).resolve().parents[1]


def raw_config() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "configs" / "bench_ball.yaml").read_text())[bench.KIND]


def cfg(**change: Any) -> bench.BenchConfig:
    return bench.BenchConfig.from_dict("bench_test", {**raw_config(), **change})


# Config --------------------------------------------------------------------------------


def test_the_committed_config_parses_with_project_2_first() -> None:
    c = cfg()
    assert list(c.detectors) == ["S2", "S0"] and c.mask_input == "S2"
    assert list(c.motion_arms) == ["C0", "C1"] and c.motion_arms["C0"]["mask"] is None
    assert c.ball_arms == {"B1": "none", "B2": "static", "B3": "full"}
    assert len(c.ball_points) == 8
    first = c.ball_points[0]
    assert (first["min_score"], first["start_score"], first["max_bridge_s"]) == (0.05, 0.25, 0.4)
    # The same detector parameters as the tracking benchmark, so the same cache keys.
    tracking = yaml.safe_load((ROOT / "configs" / "bench_tracking.yaml").read_text())
    assert c.detectors == tracking["engine_bench_tracking"]["detectors"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"extra": 1}, "unknown keys"),
        ({"motion": {"mask_input": "S9", "arms": {"C0": {}}}}, "mask_input"),
        ({"max_off": 0}, "max_off"),
        ({"carry_frames": [1]}, "carry_frames"),
        ({"size_bins_px": [12, 8]}, "increasing"),
    ],
)
def test_bad_configs_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        cfg(**change)


def test_compensation_is_per_arm_only() -> None:
    raw = raw_config()
    raw["ball"]["base"]["compensation"] = "none"
    with pytest.raises(EngineError, match="per arm"):
        bench.BenchConfig.from_dict("x", raw)


# Ball scoring ----------------------------------------------------------------------------


def rows(states: list[tuple[int, float | None, str]]) -> pd.DataFrame:
    """(frame, x or None, state); y 100, diameter 10."""
    return pd.DataFrame(
        {
            "frame": [s[0] for s in states],
            "x_px": [np.nan if s[1] is None else s[1] for s in states],
            "y_px": [np.nan if s[1] is None else 100.0 for s in states],
            "diameter_px": [np.nan if s[1] is None else 10.0 for s in states],
            "ball_state": [s[2] for s in states],
        }
    )


def balls(entries: list[tuple[int, float, float]]) -> pd.DataFrame:
    """(frame, cx, d) at y 100."""
    return pd.DataFrame(
        {
            "frame": [e[0] for e in entries],
            "cx": [e[1] for e in entries],
            "cy": [100.0] * len(entries),
            "d": [e[2] for e in entries],
        }
    )


def test_hits_offs_and_misses_are_counted_over_labelled_frames() -> None:
    r = rows(
        [
            (1, 100.0, "observed"),  # hit
            (2, 130.0, "observed"),  # off: 30 px from a 10 px ball
            (3, 108.0, "bridged"),  # hit, bridged
            (4, None, "missing"),  # none
            (5, 300.0, "observed"),  # hit on the second of two labelled balls
            (6, 50.0, "bridged"),  # a position on an unlabelled frame
        ]
    )
    b = balls([(1, 100, 10), (2, 100, 10), (3, 100, 10), (4, 100, 6), (5, 100, 10), (5, 305, 10)])
    c = bench.score_ball(r, b, range(1, 7), {1: 0.0, 2: 15.0}, cfg(), 160.0)
    assert (c.n_gt, c.hit, c.off, c.none) == (5, 3, 1, 1)
    assert (c.n_observed, c.hit_observed, c.n_bridged, c.hit_bridged) == (3, 2, 1, 1)
    assert (c.n_unlabelled, c.positions_unlabelled) == (1, 1)
    assert sorted(c.errors) == [0.0, 5.0, 8.0, 30.0]
    m = bench.ball_metrics(c)
    assert m["hit"] == 0.6 and m["hit_size_lt8px"] == 0.0 and m["n_size_8to12px"] == 4
    assert m["hit_cam_lt2pxpf"] == 1.0 and m["hit_cam_ge10pxpf"] == 0.0
    assert m["n_cam_unknown"] == 3
    # Steps between consecutive positions: 1-2 (30 px) and 2-3 (22 px) are under 6.4
    # diameters (64 px); 5-6 (250 px) is not.
    assert (c.n_steps, c.fast_steps) == (3, 1)


def test_lost_runs_count_frames_in_runs_over_the_limit() -> None:
    # 0.5 s at 25 fps: runs of 13 frames and more count.
    states = [(f, 100.0, "observed") for f in range(1, 4)]
    states += [(f, None, "missing") for f in range(4, 17)]  # 13 frames
    states += [(f, 100.0, "observed") for f in range(17, 20)]
    states += [(f, None, "missing") for f in range(20, 32)]  # 12 frames
    states += [(32, 100.0, "observed")]
    c = bench.score_ball(rows(states), balls([]), range(1, 33), {}, cfg(), 160.0)
    assert c.lost_run_frames == 13 and c.n_gt == 0


def test_f1_counts_positions_on_unlabelled_frames_as_false() -> None:
    c = bench.BallCounts(n_gt=10, hit=6, off=2, positions_unlabelled=2)
    assert bench.f1_counts(c) == pytest.approx(12 / (12 + 4 + 4))


def test_top_box_takes_the_best_box_of_each_frame_from_the_threshold() -> None:
    boxes = pd.DataFrame(
        {
            "clip": ["a", "a", "a"],
            "frame": [1, 1, 2],
            "x1_px": [0.0, 100.0, 0.0],
            "y1_px": [0.0, 0.0, 0.0],
            "x2_px": [10.0, 110.0, 10.0],
            "y2_px": [10.0, 10.0, 10.0],
            "score_raw": [0.3, 0.6, 0.2],
        }
    )
    top = bench.top_box_rows(boxes, 0.25)
    assert top["frame"].tolist() == [1] and top["x_px"].tolist() == [105.0]


# Choices -----------------------------------------------------------------------------------


def counts(hit: int, off: int, n: int = 100) -> bench.BallCounts:
    return bench.BallCounts(n_gt=n, hit=hit, off=off, none=n - hit - off)


def test_the_chain_choice_is_the_best_hit_under_the_off_bound_on_other_games() -> None:
    games = {"1": ["a"], "2": ["b"], "3": ["c"]}
    # Point 1 hits most but is too often off the ball; point 2 meets the bound.
    per_point = [
        {"a": counts(60, 10), "b": counts(60, 10), "c": counts(60, 10)},
        {"a": counts(80, 19), "b": counts(80, 30), "c": counts(80, 30)},
        {"a": counts(70, 15), "b": counts(70, 15), "c": counts(99, 0)},
    ]
    choice = bench.logo_chain(per_point, games, 0.20)
    # Game 1 is judged on b and c: point 1 off 30%; point 2 hits most.
    assert choice == {"1": 2, "2": 2, "3": 2}
    # No point meets a bound of 5%: the lowest off-ball share.
    assert bench.logo_chain(per_point, games, 0.05)["1"] == 2
    assert bench.logo_chain(per_point[:2], games, 0.05)["1"] == 0


def test_held_out_pools_each_game_at_its_own_choice() -> None:
    games = {"1": ["a"], "2": ["b"]}
    per_point = [{"a": counts(50, 0), "b": counts(10, 0)}, {"a": counts(70, 0), "b": counts(90, 0)}]
    result = bench.held_out(per_point, {"1": 0, "2": 1}, games)
    assert result["1"]["hit"] == 0.5 and result["2"]["hit"] == 0.9
    assert result[bench.POOLED]["hit"] == 0.7


# Motion errors -----------------------------------------------------------------------------


def panning_people(n_frames: int, pan: float, scale: float = 1.0) -> pd.DataFrame:
    """Eight people fixed on the pitch; the camera pans ``pan`` px per frame, and an image
    pixel is a tenth of a metre over ``scale``."""
    rows = []
    for f in range(1, n_frames + 1):
        for k in range(8):
            u = (100.0 + 90 * k) * scale - pan * (f - 1)
            v = (300.0 + 37 * ((5 * k) % 8)) * scale  # not on one line
            px, py = (u + pan * (f - 1)) / (10 * scale), v / (10 * scale)
            h = 40 * scale
            rows.append(["c", f, k, "player", "left", u - h / 4, v - h, u + h / 4, v, px, py])
    return pd.DataFrame(
        rows,
        columns=["clip", "frame", "gt_id", "cls", "team", "x1_px", "y1_px", "x2_px", "y2_px"]
        + ["pitch_x", "pitch_y"],
    )


def test_true_motion_carries_the_oracle_and_no_motion_does_not() -> None:
    people = panning_people(30, 4.0)
    oracles = bench.oracle(people, 8)
    assert len(oracles) == 30
    m = frame_motion([None, *[shift(-4.0)] * 29])
    errs = bench.motion_errors(people, m, oracles, [1, 25], 5)
    assert max(errs["oracle"]) < 1e-4
    assert max(errs["arm_1"]) < 1e-4 and max(errs["arm_25"]) < 1e-4
    # No motion: 25 frames of a 4 px pan are 100 px, 10 m.
    assert np.median(errs["identity_25"]) == pytest.approx(10.0)
    # A wrong motion is caught; a gap in the motion leaves the pair out.
    wrong = frame_motion([None, *[shift(-3.0)] * 29])
    assert np.median(bench.motion_errors(people, wrong, oracles, [25], 5)["arm_25"]) > 2
    gap = frame_motion([None, *[shift(-4.0)] * 9, None, *[shift(-4.0)] * 19])
    assert len(bench.motion_errors(people, gap, oracles, [25], 5)["arm_25"]) == 0


def test_camera_speed_is_the_centre_shift() -> None:
    m = frame_motion([None, shift(3.0, 4.0)])
    speed = bench.camera_speed(m, (100, 80))
    assert np.isnan(speed[1]) and speed[2] == pytest.approx(5.0)


# A run on a tiny split ------------------------------------------------------------------


def texture(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grey = cv2.GaussianBlur(rng.integers(0, 256, (h, w), dtype=np.uint8), (0, 0), 2)
    grey = cv2.normalize(grey, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


N_FRAMES, PAN = 30, 4.0


def write_clip(root: Path, clip: str, game: str, seed: int) -> pd.DataFrame:
    """A 320 by 240 view panning 4 px per frame over a textured scene; eight people and a
    ball rolling 2 px per frame in the scene. Returns the ball's image boxes."""
    clip_dir = root / clip
    (clip_dir / "img1").mkdir(parents=True)
    scene = texture(320 + int(PAN * N_FRAMES) + 10, 240, seed)
    people = panning_people(N_FRAMES, PAN, 0.25)
    images, annotations, ball_rows = [], [], []
    for f in range(1, N_FRAMES + 1):
        off = int(PAN * (f - 1))
        cv2.imwrite(str(clip_dir / "img1" / f"{f:06d}.jpg"), scene[:, off : off + 320])
        image_id = f"{game}{clip[-3:]}{f:06d}"
        images.append({"image_id": image_id, "file_name": f"{f:06d}.jpg", "is_labeled": True})
        for p in people[people["frame"] == f].itertuples():
            annotations.append(
                {
                    "image_id": image_id,
                    "track_id": int(p.gt_id) + 1,
                    "category_id": 1,
                    "attributes": {"team": "left"},
                    "bbox_image": {
                        "x": p.x1_px,
                        "y": p.y1_px,
                        "w": p.x2_px - p.x1_px,
                        "h": p.y2_px - p.y1_px,
                    },
                    "bbox_pitch": {"x_bottom_middle": p.pitch_x, "y_bottom_middle": p.pitch_y},
                }
            )
        bx = 150.0 + 2 * (f - 1) - PAN * (f - 1)
        annotations.append(
            {
                "image_id": image_id,
                "track_id": 50,
                "category_id": 4,
                "bbox_image": {"x": bx - 4, "y": 116, "w": 8, "h": 8},
            }
        )
        ball_rows.append([f"{clip}/{f:06d}", "ball", 0.8, bx - 4, 116.0, bx + 4, 124.0])
        ball_rows.append([f"{clip}/{f:06d}", "ball", 0.4, 300.0, 20.0, 308.0, 28.0])
    labels = {"info": {"game_id": game}, "images": images, "annotations": annotations}
    (clip_dir / "Labels-GameState.json").write_text(json.dumps(labels))
    return pd.DataFrame(ball_rows, columns=bench_detection.PRED_COLUMNS)


@pytest.fixture
def gsr(tmp_path: Path) -> dict[str, Any]:
    workspace, gsr_dir = tmp_path / "ws", tmp_path / "gsr"
    split = gsr_dir / "gamestate-2024" / "valid"
    preds = [write_clip(split, f"SNGS-00{i}", game, i) for i, game in enumerate(("1", "2", "3"))]
    write_registry(workspace / registry.REGISTRY_DIR)
    with (workspace / registry.REGISTRY_DIR / registry.FOOTAGE_FILE).open("a", newline="") as f:
        row = {c: "" for c in registry.footage_columns()}
        row.update(
            source_id="gsr_valid",
            root="SOCCERNET_LOCAL_DIR",
            local_path="gamestate-2024/valid",
            camera_type="broadcast",
            analysis="owner-research-decision",
            training="no",
            redistribution="no",
            permission_evidence="test fixture",
        )
        csv.DictWriter(f, fieldnames=registry.footage_columns()).writerow(row)
    c = small_cfg()
    _, frames_sha = bench.load_gsr(split)
    key = bench_detection.arm_key(c.detectors["S2"], frames_sha)
    pred_path, card_path = bench_detection.cache_paths(workspace / c.detections_dir, "S2", key)
    pred_path.parent.mkdir(parents=True)
    pd.concat(preds, ignore_index=True).to_parquet(pred_path, index=False)
    card_path.write_text("{}")
    return {"workspace": workspace, "gsr": gsr_dir}


def small_cfg() -> bench.BenchConfig:
    raw = raw_config()
    raw["motion"]["arms"]["C0"]["min_inliers"] = 10
    raw["motion"]["arms"]["C1"]["min_inliers"] = 10
    return bench.BenchConfig.from_dict(
        "bench_test",
        {
            **raw,
            "detectors": {"S2": RFDETR_ARM},
            "workers": 1,
            "oracle_min_people": 8,
            "carry_frames": [1, 5],
        },
    )


def test_the_bench_scores_motion_and_ball_arms(gsr: dict[str, Any]) -> None:
    c = small_cfg()
    result = bench.run_bench(c, gsr["workspace"], gsr["gsr"], REVISION, log=lambda _: None)
    table = pd.read_parquet(result.results)
    value = table.set_index(["variant", "metric"])["value"]
    # The camera pans 4 px a frame; the motion carries the oracle where no motion cannot.
    assert value[("motion/C0/pooled", "carry_5_median_m")] < 0.2
    # No motion: 5 frames of 4 px at 0.4 m per pixel.
    assert value[("motion/identity/pooled", "carry_5_median_m")] == pytest.approx(8.0, abs=0.2)
    assert value[("motion/C0/pooled", "valid_share")] == 1.0
    # The rolling ball outscores a resting distractor: every chain arm stays on it.
    for arm in ("B1", "B2", "B3"):
        assert value[(f"S2/{arm}/pooled", "hit")] == 1.0
        assert value[(f"S2/{arm}/pooled", "off")] == 0.0
    assert value[("S2/B0/pooled", "hit")] == 1.0
    games = {v.split("/")[2] for v in table["variant"] if v.startswith("S2/B3/")}
    assert {"1", "2", "3", "pooled"} <= games
    card = json.loads((gsr["workspace"] / c.out_dir / "bench.json").read_text())
    assert card["motion_chosen"] in ("C0", "C1") and set(card["ball"]["S2"]) == {
        "B0",
        "B1",
        "B2",
        "B3",
    }
    summary = bench.summary_table(result.rows)
    assert "S2/B1" in summary.index and "motion/C1" in summary.index
    # A second run reads the caches and scores the same.
    again = bench.run_bench(c, gsr["workspace"], gsr["gsr"], REVISION, log=lambda _: None)

    def scored(rows: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
        return [r for r in rows if r["variant"] != "run" and "s_per_frame" not in r["metric"]]

    assert scored(again.rows) == scored(result.rows)


def test_missing_cached_predictions_are_an_error(gsr: dict[str, Any]) -> None:
    c = small_cfg()
    for p in (gsr["workspace"] / c.detections_dir).glob("*.parquet"):
        p.unlink()
    with pytest.raises(EngineError, match="no cached predictions"):
        bench.run_bench(c, gsr["workspace"], gsr["gsr"], REVISION, log=lambda _: None)
