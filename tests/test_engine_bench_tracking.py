"""The tracking benchmark (bfcv.engine.bench_tracking): config, GSR labels, metrics on
hand-made fixtures (perfect tracks, one swap, a re-entry, a cross-team transfer), ignore
regions, linking arms, leave-one-game-out choice and a run on a tiny GSR split."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from test_engine_run import write_registry

from bfcv import registry
from bfcv.engine import bench_tracking as bench
from bfcv.engine.run import EngineError
from bfcv.eval.results import Revision
from bfcv.tracklets import Association

REVISION = Revision(commit="0" * 40, dirty=False)
ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("trackers")


def raw_config() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "configs" / "bench_tracking.yaml").read_text())[bench.KIND]


def cfg(**change: Any) -> bench.BenchConfig:
    return bench.BenchConfig.from_dict("bench_test", {**raw_config(), **change})


# Config --------------------------------------------------------------------------------


def test_the_committed_config_parses_with_its_grids_first_point_the_start() -> None:
    c = cfg()
    assert c.inputs == ["S2", "S0", "GSR"]
    assert len(c.tracker_points["bytetrack"]) == 6 and len(c.tracker_points["ocsort"]) == 6
    first = c.tracker_points["bytetrack"][0]
    assert (first.buffer_s, first.track_activation_threshold) == (1.0, 0.25)
    assert len(c.link_points) == 6 and c.link_points[0].max_gap_s == 2.0
    assert {a.name for a in c.arms.values() if a.oracle} == {"K2", "K3"}
    assert [a.name for a in c.arms.values() if a.stabilised] == ["K0c"]
    assert c.arms["K0c"].variant == "bytetrack+stabilised"
    assert c.camera_motion == {"config": "bench_ball", "arm": "C1"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"extra": 1}, "unknown keys"),
        ({"arms": {"K": {"tracker": "sort", "linking": "none"}}}, "unknown tracker"),
        ({"arms": {"K": {"tracker": "bytetrack", "linking": "kits"}}}, "linking must be"),
        ({"detectors": {"GSR": {}}}, "GSR's own boxes"),
        ({"detectors": {}, "gsr_boxes": False}, "no input"),
        ({"linking": {"base": {"max_gap_s": 2.0}, "grid": {"max_gap_s": [1.0]}}}, "both base"),
        (
            {"arms": {"K": {"tracker": "bytetrack", "linking": "image", "motion": "stabilised"}}},
            "no linking",
        ),
        ({"arms": {"K": {"tracker": "bytetrack", "linking": "none", "motion": "x"}}}, "motion"),
        (
            {
                "camera_motion": None,
                "arms": {"K": {"tracker": "bytetrack", "linking": "none", "motion": "stabilised"}},
            },
            "camera_motion",
        ),
    ],
)
def test_bad_configs_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(EngineError, match=message):
        cfg(**change)


# Labels --------------------------------------------------------------------------------


def annotation(
    image_id: str,
    track_id: int,
    category: int,
    box: tuple[float, ...],
    team: str | None = None,
    pitch: tuple[float, float] | None = None,
) -> dict:
    x, y, w, h = box
    a: dict[str, Any] = {
        "image_id": image_id,
        "track_id": track_id,
        "category_id": category,
        "attributes": {"team": team},
        "bbox_image": {"x": x, "y": y, "w": w, "h": h},
    }
    if pitch is not None:
        a["bbox_pitch"] = {"x_bottom_middle": pitch[0], "y_bottom_middle": pitch[1]}
    return a


def write_clip(
    root: Path, clip: str, game: str, people: list[tuple[int, int, float, str]], n_frames: int
) -> None:
    """``people``: (track id, category, x, team), each standing still on every frame; an
    ``other`` box (category 7) on every frame at x 1000."""
    clip_dir = root / clip
    (clip_dir / "img1").mkdir(parents=True)
    images, annotations = [], []
    for f in range(1, n_frames + 1):
        image_id = f"{game}{clip[-3:]}{f:06d}"
        (clip_dir / "img1" / f"{f:06d}.jpg").write_bytes(b"jpg")
        images.append({"image_id": image_id, "file_name": f"{f:06d}.jpg", "is_labeled": True})
        for tid, category, x, team in people:
            annotations.append(
                annotation(image_id, tid, category, (x, 100, 40, 100), team, (x / 10, 5.0))
            )
        annotations.append(annotation(image_id, 99, 7, (1000, 100, 40, 100)))
        annotations.append(annotation(image_id, 98, 4, (500, 500, 8, 8)))
    labels = {"info": {"game_id": game}, "images": images, "annotations": annotations}
    (clip_dir / "Labels-GameState.json").write_text(json.dumps(labels))


def test_labels_keep_ids_teams_pitch_and_regions(tmp_path: Path) -> None:
    write_clip(tmp_path, "SNGS-001", "4", [(1, 1, 100.0, "left"), (2, 3, 300.0, "x")], 3)
    labels = bench.load_labels(tmp_path)
    assert labels.frames["frame"].tolist() == [1, 2, 3]
    assert set(labels.frames["game"]) == {"4"}
    people = labels.people[labels.people["frame"] == 1].sort_values("gt_id")
    assert people["team"].tolist() == ["left", "referee"]
    assert people["pitch_x"].tolist() == [10.0, 30.0]
    assert len(labels.regions) == 3  # the ball is not a person nor a region


# Metrics on hand-made clips ---------------------------------------------------------------


def clip_data(
    gt: list[list[int]],
    pr: list[list[int]],
    teams: dict[int, str] | None = None,
    frames: list[int] | None = None,
) -> bench.ClipData:
    """Each frame's GSR ids and own ids; own box ``k`` of a frame sits on GSR box ``k``."""
    frames = frames or list(range(1, len(gt) + 1))
    sims = [np.eye(len(g), len(p)) for g, p in zip(gt, pr, strict=True)]
    gt_frames: dict[int, list[int]] = {}
    for f, g in zip(frames, gt, strict=True):
        for x in g:
            gt_frames.setdefault(x, []).append(f)
    return bench.ClipData(
        frames=frames,
        gt_ids=[np.array(g, dtype=np.int64) for g in gt],
        pr_ids=[np.array(p, dtype=np.int64) for p in pr],
        sims=sims,
        gt_team=teams or {x: "left" for x in gt_frames},
        gt_frames={k: np.array(v) for k, v in gt_frames.items()},
    )


def metrics(data: bench.ClipData) -> dict[str, float]:
    return bench.aggregate([bench.score_clip(data, 0.5)], fps=1.0)


def test_perfect_tracks_score_one() -> None:
    m = metrics(clip_data([[1, 2]] * 4, [[10, 20]] * 4))
    assert m["IDF1"] == 1.0 and m["HOTA"] == pytest.approx(1.0)
    assert m["coverage"] == 1.0 and m["ids_per_person"] == 1.0
    assert m["switches_in_view"] == 0 and m["IDSW"] == 0


def test_one_swap_in_view_halves_idf1_and_counts_cross_team_transfers() -> None:
    data = clip_data([[1, 2]] * 4, [[10, 20]] * 2 + [[20, 10]] * 2, {1: "left", 2: "right"})
    m = metrics(data)
    assert m["IDF1"] == 0.5
    assert m["switches_in_view"] == 2 and m["switches_reentry"] == 0 and m["IDSW"] == 2
    assert m["transfers_cross_team"] == 2
    # 8 person boxes at 1 fps: 8 / 60 person-minutes.
    assert m["switches_in_view_per_min"] == pytest.approx(2 / (8 / 60))
    same_team = metrics(clip_data([[1, 2]] * 4, [[10, 20]] * 2 + [[20, 10]] * 2))
    assert same_team["transfers_cross_team"] == 0


def test_a_reentry_is_a_reentry_switch_unless_the_id_is_recovered() -> None:
    frames = [1, 2, 5, 6]  # person 1 out of the picture on frames 3 and 4
    lost = metrics(clip_data([[1]] * 4, [[10], [10], [11], [11]], frames=frames))
    assert lost["switches_reentry"] == 1 and lost["switches_in_view"] == 0
    assert lost["reentries_measurable"] == 1 and lost["reentry_recovery"] == 0.0
    # Split at the gap, the person is two persons, each followed by one id.
    assert lost["idf1_segments"] == 1.0 and lost["IDF1"] == 0.5
    kept = metrics(clip_data([[1]] * 4, [[10]] * 4, frames=frames))
    assert kept["reentry_recovery"] == 1.0 and kept["switches_reentry"] == 0


def test_a_missed_frame_in_view_is_no_reentry() -> None:
    m = metrics(clip_data([[1]] * 4, [[10], [], [11], [11]]))
    assert m["switches_in_view"] == 1 and m["reentries_measurable"] == 0


def test_unmatched_boxes_in_other_regions_are_dropped() -> None:
    people = pd.DataFrame(
        {
            "frame": [1],
            "gt_id": [1],
            "x1_px": [0.0],
            "y1_px": [0.0],
            "x2_px": [10.0],
            "y2_px": [10.0],
        }
    )
    regions = pd.DataFrame(
        {"frame": [1], "x1_px": [100.0], "y1_px": [0.0], "x2_px": [200.0], "y2_px": [100.0]}
    )
    pred = pd.DataFrame(
        {
            "frame": [1, 1, 1],
            "track_id": [1, 2, 3],
            "x1_px": [0.0, 110.0, 300.0],
            "y1_px": [0.0] * 3,
            "x2_px": [10.0, 130.0, 320.0],
            "y2_px": [10.0, 20.0, 20.0],
        }
    )
    kept = bench.kept_predictions(people, regions, pred, 0.5, 0.5)
    assert kept["track_id"].tolist() == [1, 3]


# Linking -----------------------------------------------------------------------------------


def tracklet_rows(spans: list[tuple[int, int, int, float]]) -> pd.DataFrame:
    """(track id, first frame, last frame, x px): boxes 40 by 100 px standing still."""
    rows = [(t, f, x) for t, a, b, x in spans for f in range(a, b + 1)]
    df = pd.DataFrame(rows, columns=["track_id", "frame", "x1_px"])
    return df.assign(y1_px=100.0, x2_px=df["x1_px"] + 40, y2_px=200.0, clip="c")


ASSOC = Association(max_gap_s=2.0, max_speed_mps=7.0, radius_m=1.5, min_frames=3)


def test_image_linking_joins_a_tracklet_that_comes_back_nearby() -> None:
    rows = tracklet_rows([(1, 1, 10, 100.0), (2, 20, 30, 110.0), (3, 1, 30, 900.0)])
    ids, links = bench.link_rows(rows, "image", ASSOC, 25.0, 1.8)
    assert ids == {1: 1, 2: 1, 3: 3} and links == [(1, 2)]
    # 10 px at 100 px box height: 0.18 nominal metres, well within reach.
    far = tracklet_rows([(1, 1, 10, 100.0), (2, 20, 30, 1500.0)])
    assert bench.link_rows(far, "image", ASSOC, 25.0, 1.8)[1] == []


def test_pitch_linking_projects_feet_and_keeps_teams_apart() -> None:
    rows = tracklet_rows([(1, 1, 10, 100.0), (2, 20, 30, 110.0)])
    scale = {f: np.diag([0.1, 0.1, 1.0]) for f in range(1, 31)}  # 10 px to the metre
    ids, links = bench.link_rows(rows, "pitch", ASSOC, 25.0, 1.8, scale)
    assert links == [(1, 2)]
    _, apart = bench.link_rows(rows, "pitch_teams", ASSOC, 25.0, 1.8, scale, {1: 0, 2: 1})
    assert apart == []


def test_links_are_judged_by_majority_person_and_team() -> None:
    judged = bench.judge_links(
        [(1, 2), (3, 4), (5, 6)], {1: 7, 2: 7, 3: 7, 4: 8, 5: 7}, {7: "left", 8: "right"}
    )
    assert judged == {
        "links": 3.0,
        "links_judged": 2.0,
        "links_correct": 1.0,
        "links_cross_team": 1.0,
    }


def test_the_choice_for_a_game_is_made_on_the_other_games() -> None:
    def ident(f1: float) -> dict[str, Any]:
        return {
            "identity": {
                "IDTP": int(f1 * 100),
                "IDFN": 100 - int(f1 * 100),
                "IDFP": 100 - int(f1 * 100),
            }
        }

    games = {"a": ["a1"], "b": ["b1"], "c": ["c1"]}
    # Point 1 is best on game a, point 0 on the others: a gets point 0 all the same.
    points = [
        {"a1": ident(0.6), "b1": ident(0.9), "c1": ident(0.9)},
        {"a1": ident(1.0), "b1": ident(0.3), "c1": ident(0.3)},
    ]
    assert bench.logo_choice(points, games) == {"a": 0, "b": 0, "c": 0}
    with pytest.raises(EngineError, match="two games"):
        bench.logo_choice(points, {"a": ["a1"]})


# A run on a tiny split ------------------------------------------------------------------


@pytest.fixture
def gsr(tmp_path: Path) -> dict[str, Any]:
    workspace, gsr_dir = tmp_path / "ws", tmp_path / "gsr"
    split = gsr_dir / "gamestate-2024" / "valid"
    for i, game in enumerate(("1", "2", "3")):
        write_clip(
            split,
            f"SNGS-00{i}",
            game,
            [(1, 1, 100.0, "left"), (2, 2, 400.0, "right"), (3, 3, 700.0, None)],
            30,
        )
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
    return {"workspace": workspace, "gsr": gsr_dir}


def image_arms() -> dict[str, Any]:
    return {k: v for k, v in raw_config()["arms"].items() if "motion" not in v}


def test_stabilised_boxes_undo_the_pan() -> None:
    motion_rows = pd.DataFrame(
        {
            "clip": ["a"] * 3,
            "frame": [1, 2, 3],
            **{
                f"m{r}{c}": [np.nan, float(r == c), float(r == c)]
                for r in range(3)
                for c in range(3)
            },
            "valid": [False, True, True],
        }
    )
    motion_rows.loc[1:, "m02"] = -5.0  # the camera pans 5 px right each frame
    boxes = pd.DataFrame(
        {"clip": ["a", "a"], "frame": [1, 3], "x1_px": [100.0, 90.0], "y1_px": [0.0, 0.0]}
    ).assign(x2_px=lambda d: d["x1_px"] + 10, y2_px=20.0)
    out = bench.stabilised_boxes(boxes, motion_rows)
    assert out["x1_px"].tolist() == [100.0, 100.0] and out["x2_px"].tolist() == [110.0, 110.0]
    with pytest.raises(EngineError, match="without camera motion"):
        bench.stabilised_boxes(boxes.assign(frame=[1, 4]), motion_rows)


def test_the_bench_tracks_gsr_boxes_and_scores_every_arm(gsr: dict[str, Any]) -> None:
    c = cfg(detectors={}, workers=1, arms=image_arms())
    result = bench.run_bench(c, gsr["workspace"], gsr["gsr"], REVISION, log=lambda _: None)
    assert result.results is not None and result.missing == ()
    table = pd.read_parquet(result.results)
    pooled = table[table["variant"] == "GSR/K0/pooled"].set_index("metric")["value"]
    assert pooled["IDF1"] == 1.0 and pooled["coverage"] == 1.0
    assert pooled["oracle"] == 0.0
    assert table[table["variant"] == "GSR/K3/pooled"].set_index("metric")["value"]["oracle"] == 1
    games = {v.split("/")[2] for v in table["variant"] if v.startswith("GSR/K1/")}
    assert games == {"1", "2", "3", "pooled"}
    summary = bench.summary_table(result.rows)
    assert list(summary.index) == ["GSR/K0", "GSR/K0b", "GSR/K1", "GSR/K2", "GSR/K3"]
    card = json.loads((gsr["workspace"] / c.out_dir / "bench.json").read_text())
    assert set(card["inputs"]["GSR"]["arms"]) == {"K0", "K0b", "K1", "K2", "K3"}
    # Tracklets are cached: a second run tracks nothing again.
    cached = list((gsr["workspace"] / c.out_dir / "tracklets").glob("*.parquet"))
    assert len(cached) == 12
    again = bench.run_bench(c, gsr["workspace"], gsr["gsr"], REVISION, log=lambda _: None)

    def scored(rows: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
        return [
            r
            for r in rows
            if r["variant"] != "run"
            and "seconds" not in r["metric"]
            and "s_per_frame" not in r["metric"]
        ]

    assert scored(again.rows) == scored(result.rows)


def test_the_gate_refuses_a_detector_without_a_weights_row(gsr: dict[str, Any]) -> None:
    c = cfg(detectors={"S0": raw_config()["detectors"]["S0"]}, workers=1, arms=image_arms())
    with pytest.raises(registry.RegistryError, match="no row in the weights registry"):
        bench.run_bench(c, gsr["workspace"], gsr["gsr"], REVISION, [], log=lambda _: None)
