"""Possession condition G on SoccerTrack v2 (``docs/plans/ACTIVE.md``, section 5.12): the
config, the event reference, the status diagnostic, the selection rule, and a whole run
on two constructed matches (no dataset file)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import registry
from bfcv.engine import bench_possession_g as g
from bfcv.engine import possession_eval as pe
from bfcv.engine.run import EngineError
from bfcv.eval.results import Revision

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FPS = 25.0


def raw() -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / "bench_possession_soccertrack.yaml").read_text())[g.KIND]


def test_the_config_reads_eight_matches_without_the_test_ones_and_a_90_point_grid() -> None:
    cfg = g.BenchConfig.from_dict("bench_possession_soccertrack", raw())
    assert len(cfg.matches) == 8 and not {"128057", "132831"} & set(cfg.matches)
    points = cfg.grid_points()
    assert len(points) == 90
    assert cfg.params(points[0]) == cfg.params()
    assert all(p["r_contest"] == p["r_enter"] and p["r_exit"] > p["r_enter"] for p in points)


def test_the_config_refuses_unknown_keys_and_a_grid_not_starting_at_the_start() -> None:
    bad = raw()
    bad["extra"] = 1
    with pytest.raises(EngineError, match="unknown"):
        g.BenchConfig.from_dict("x", bad)
    bad = raw()
    bad["grid"]["t_enter"] = [0.12, 0.2]
    with pytest.raises(EngineError, match="first point"):
        g.BenchConfig.from_dict("x", bad)


def ev(frame: int, label: str, team: str = "left") -> dict[str, Any]:
    return {"gameTime": "1 - 0:00", "label": label, "frame": frame, "team": team,
            "position": str((frame - 1) * 40)}  # fmt: skip


def test_half_events_drop_duplicates_blocks_and_the_other_half() -> None:
    actions = [ev(5, "PASS"), ev(5, "PASS"), ev(3, "BALL PLAYER BLOCK"), ev(9, "OUT")]
    actions.append({**ev(2, "PASS"), "gameTime": "2 - 0:00"})
    out = g.half_events(actions, "1st")
    assert [(e.frame, e.kind) for e in out] == [(5, "touch"), (9, "stop")]


def test_event_reference_follows_section_7_1() -> None:
    events = g.half_events(
        [
            ev(3, "PASS", "left"),
            ev(6, "DRIVE", "left"),  # same side: left throughout
            ev(10, "PASS", "left"),
            ev(20, "PASS", "right"),  # change: left for 4 frames, then unattributed
            ev(22, "BALL PLAYER BLOCK", "left"),  # skipped
            ev(25, "OUT", "right"),  # a stoppage after a touch counts as a change
            ev(32, "THROW IN", "left"),  # the restart ends the stoppage
            ev(34, "PASS", "left"),
        ],
        "1st",
    )
    ref = g.event_reference(events, 40, loose_frames=4)
    runs = [("unreferenced", 2), ("A", 11), ("unattributed", 6), ("B", 4), ("unattributed", 1),
            ("stopped", 7), ("A", 3), ("unreferenced", 6)]  # fmt: skip
    expect = [state for state, k in runs for _ in range(k)]
    assert ref.tolist() == expect


def test_event_reference_refuses_events_outside_the_half() -> None:
    with pytest.raises(EngineError, match="outside"):
        g.event_reference(g.half_events([ev(50, "PASS")], "1st"), 40, 4)


def test_status_reference_maps_clubs_by_majority_side_at_touches() -> None:
    events = g.half_events([ev(1, "PASS", "right"), ev(3, "PASS", "left"), ev(5, "PASS", "right")],
                           "1st")  # fmt: skip
    status = np.array([2, 2, 1, 1, 2, 0, 3, 4])
    ref, info = g.status_reference(status, events)
    assert info["status_2"] == "right" and info["status_1"] == "left" and info["consistent"]
    assert ref is not None
    assert ref.tolist() == ["B", "B", "A", "A", "B", "stopped", "unattributed", "unreferenced"]
    none, info = g.status_reference(np.full(8, 4), events)
    assert none is None and not info["available"]


def score(acc: float, wrong: float) -> pe.Score:
    return pe.Score(ref_ab=1.0, both=acc + wrong, match=acc)


def test_pick_breaks_ties_on_wrong_attribution_then_grid_order() -> None:
    assert g.pick({0: score(0.70, 0.1), 1: score(0.80, 0.2)}, 0.0005) == 1
    assert g.pick({0: score(0.80, 0.2), 1: score(0.8004, 0.1)}, 0.0005) == 1
    assert g.pick({0: score(0.80, 0.1), 1: score(0.80, 0.1)}, 0.0005) == 0


def test_lomo_picks_each_fold_on_the_other_matches() -> None:
    scores = {
        "m1_1st": {0: score(0.8, 0.0), 1: score(0.1, 0.0)},
        "m2_1st": {0: score(0.1, 0.0), 1: score(0.5, 0.0)},
        "m3_1st": {0: score(0.1, 0.0), 1: score(0.5, 0.0)},
    }
    folds, final = g.lomo(scores, {k: k[:2] for k in scores}, 0.0005)
    assert folds == {"m1": 1, "m2": 0, "m3": 0}
    assert final == 1


# ---------------------------------------------------------------------------------------
# A whole run on two constructed matches


N = 300


def write_match(root: Path, match: str, info_id: str) -> None:
    d = root / match
    (d / "ball").mkdir(parents=True)
    (d / "raw").mkdir()
    k = np.array([[1000.0, 0, 2000], [0, 1000.0, 500], [0, 0, 1]])
    np.savez(d / "raw" / f"{match}_camera_intrinsics.npz", K=k, D=np.zeros(4), Knew=k)
    np.save(d / "raw" / f"{match}_homography.npy", np.diag([20.0, 10.0, 1.0]))
    actions = []
    for hn, half in (("1", "1st"), ("2", "2nd")):
        # Left dribbles to frame 100, passes to right at frame 150, right keeps it to 250.
        images, annotations = [], []
        bx = np.empty(N)
        bx[:100] = np.linspace(30, 50, 100)
        bx[100:150] = np.linspace(50, 60, 50)
        bx[150:] = np.linspace(60, 70, N - 150)
        lx = np.where(np.arange(N) < 100, bx, 50.0)
        rx = np.where(np.arange(N) < 150, 60.0, bx)
        for f in range(1, N + 1):
            image_id = f"3{info_id}{hn}{f:06d}"
            images.append({"image_id": image_id, "file_name": f"{f:06d}.jpg",
                           "height": 1080, "width": 4096})  # fmt: skip
            for tid, side, x in ((1, "left", lx[f - 1]), (2, "right", rx[f - 1])):
                annotations.append(
                    {
                        "id": f"{image_id}0{tid}",
                        "image_id": image_id,
                        "track_id": tid,
                        "supercategory": "object",
                        "category_id": 1,
                        "attributes": {"role": "player", "jersey": "1", "team": side},
                        "bbox_pitch": {"x_bottom_middle": float(x) - 52.5, "y_bottom_middle": 0.0},
                    }  # fmt: skip
                )
            annotations.append({"id": f"{image_id}P", "image_id": image_id,
                                "supercategory": "pitch", "lines": {}})  # fmt: skip
        info = {"id": f"{info_id}{hn}", "seq_length": N}
        doc = {"info": info, "images": images, "annotations": annotations, "categories": []}
        (d / f"{match}_{half}.json").write_text(json.dumps(doc, indent=4))
        status = np.where(np.arange(N) < 125, 1, 2)
        np.savez(d / "ball" / f"{match}_{half}_ball.npz", frame=np.arange(1, N + 1),
                 x=(bx - 52.5).astype(np.float32), y=np.full(N, 0.0, np.float32),
                 status=status.astype(np.int8), y_flipped=np.array(False))  # fmt: skip
        for f, label, team in ((1, "DRIVE", "left"), (50, "DRIVE", "left"),
                               (100, "PASS", "left"), (150, "DRIVE", "right"),
                               (250, "PASS", "right")):  # fmt: skip
            actions.append({**ev(f, label, team), "gameTime": f"{hn} - 0:00"})
    (d / f"{match}_12_class_events.json").write_text(json.dumps({"actions": actions}))


def test_extract_reads_objects_frames_and_the_frame_height(tmp_path: Path) -> None:
    write_match(tmp_path, "m1", "91")
    df, meta = g.extract_gsr(tmp_path / "m1" / "m1_1st.json")
    assert len(df) == 2 * N and meta["frame_height_px"] == 1080 and meta["seq_length"] == N
    assert df["frame"].min() == 1 and df["frame"].max() == N
    assert df.loc[df["track_id"] == 1, "x_m"].iloc[0] == pytest.approx(30.0)


def write_registry(workspace: Path, splits: dict[str, str]) -> None:
    directory = workspace / registry.REGISTRY_DIR
    directory.mkdir(parents=True)
    for name, columns, rows in (
        (registry.FOOTAGE_FILE, registry.footage_columns(), splits.items()),
        (registry.WEIGHTS_FILE, registry.weights_columns(), []),
    ):
        with (directory / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            for match, split in rows:
                row = {c: "" for c in columns}
                row.update(source_id=f"st_{match}", root="VIDEO_LOCAL_DIR",
                           local_path=f"soccertrack_v2/{match}", camera_type="panoramic",
                           analysis="yes-written", training="yes-written",
                           redistribution="yes-written", permission_evidence="fixture",
                           split=split)  # fmt: skip
                w.writerow(row)


def small_cfg(matches: list[str]) -> g.BenchConfig:
    r = raw()
    r.update(matches=matches, workers=1, extract_workers=1)
    r["grid"] = {"r_enter": [1.2, 3.0], "r_exit_margin": [0.8], "v_rel": [3.0], "t_enter": [0.2]}
    return g.BenchConfig.from_dict("bench_test", r)


def test_a_whole_run_scores_every_arm_and_writes_results(tmp_path: Path) -> None:
    video = tmp_path / "video"
    for m, i in (("m1", "91"), ("m2", "92")):
        write_match(video / "soccertrack_v2", m, i)
    ws = tmp_path / "ws"
    write_registry(ws, {"m1": "train", "m2": "train"})
    cfg = small_cfg(["m1", "m2"])
    rev = Revision("abc123", False)
    res = g.run_bench(cfg, ws, video, rev, log=lambda _: None)
    table = pd.read_parquet(res.results)
    pooled = table[table["variant"] == "P2-start/pooled"].set_index("metric")["value"]
    # The constructed dribble, pass and dribble: the stage follows the reference exactly;
    # P1 needs 40 frames to start and to change.
    assert pooled["all_interval_accuracy"] == pytest.approx(1.0)
    p1 = table[table["variant"] == "P1/pooled"].set_index("metric")["value"]
    assert p1["all_interval_accuracy"] < 0.9
    for arm in ("P0", "P1", "P2-lomo", "P2-all", "P2-start~nb", "P1@status", "events@status"):
        assert (table["variant"] == f"{arm}/pooled").any(), arm
    assert set(res.decisions["folds"]) == {"m1", "m2"}
    preds = pd.read_parquet(ws / cfg.out_dir / "predictions" / "m1_1st.parquet")
    assert len(preds) == N and {"ref", "P0", "P1", "P2-lomo", "P2-lomo_reason"} <= set(preds)
    card = json.loads((ws / cfg.out_dir / "run.json").read_text())
    assert card["commercial_status"] == "unverified"
    # A second run reads the extraction cache.
    before = sorted((ws / cfg.out_dir / "inputs").iterdir())
    g.run_bench(cfg, ws, video, rev, log=lambda _: None)
    assert sorted((ws / cfg.out_dir / "inputs").iterdir()) == before


def test_a_held_out_match_is_refused(tmp_path: Path) -> None:
    video = tmp_path / "video"
    for m, i in (("m1", "91"), ("m2", "92")):
        write_match(video / "soccertrack_v2", m, i)
    ws = tmp_path / "ws"
    write_registry(ws, {"m1": "train", "m2": "test"})
    with pytest.raises(EngineError, match="held out"):
        g.run_bench(small_cfg(["m1", "m2"]), ws, video, Revision("abc", False), log=print)
