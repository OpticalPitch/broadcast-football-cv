"""Pass reception application: touch pairs, spot and Pitch Control, matching, run and eval."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.eval.results import Revision
from bfcv.io import ClipInfo
from bfcv.pitch_control import PitchControlConfig, PitchGrid
from bfcv.research_cli import main
from bfcv.touch.config import PassReceptionRunConfig, PassRule
from bfcv.touch.contact import touch_table
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.pass_reception import (
    PASS_COLUMNS,
    compare,
    describe,
    match_passes,
    pass_rows,
    pass_rule_line,
    pass_table,
    touch_pairs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "f" * 40
# Image pixels to pitch metres: 20 px per metre, origins equal.
SCALE = np.diag([0.05, 0.05, 1.0])
PC = PitchControlConfig("t", grid_nx=60, grid_ny=40, max_speed=5.0, reaction_time=0.7, sigma=0.45)
GRID = PitchGrid.build(PC.grid_nx, PC.grid_ny)
# track_id -> (team, bottom centre in pixels): three of the left team, two of the right.
PLAYERS = {
    1: ("left", (200.0, 400.0)),
    2: ("left", (400.0, 400.0)),
    3: ("left", (600.0, 600.0)),
    4: ("right", (420.0, 420.0)),
    5: ("right", (800.0, 300.0)),
}
CLIP = ClipInfo("train", "SNGS-1", Path("."), "Corner", 375)
BOXES = [
    GtBox(t, "player", x - 10, y - 80, x + 10, y, team) for t, (team, (x, y)) in PLAYERS.items()
]


def test_touch_pairs_name_what_happens_between_two_touches() -> None:
    boxes = {f: BOXES for f in (10, 20, 30, 40, 50, 60)}
    touches = [(30, 2), (10, 1), (20, 2), (40, 4), (50, None), (60, 5), (70, 5)]
    pairs = touch_pairs(touches, boxes)
    assert [p.kind for p in pairs] == [
        "pass",  # 1 to 2
        "same_player",  # 2 again
        "turnover",  # 2 to 4
        "unknown",  # no player id
        "unknown",
        "unknown",  # no box of player 5 on frame 70
    ]
    assert (pairs[0].first_frame, pairs[0].second_frame, pairs[0].team) == (10, 20, "left")
    assert touch_pairs([(10, 1)], boxes) == []


def test_pass_rows_give_the_spot_and_the_control_of_the_passing_team() -> None:
    boxes = {10: BOXES, 20: BOXES, 40: BOXES}
    pairs = touch_pairs([(10, 1), (20, 2), (40, 4)], boxes)
    rows = pass_rows(CLIP, pairs, boxes, lambda f: SCALE, GRID, PC)
    table = pass_table(rows)
    assert list(table.columns) == PASS_COLUMNS and len(table) == 1
    row = table.iloc[0]
    assert (row["pass_frame"], row["reception_frame"]) == (10, 20)
    assert (row["passer_id"], row["receiver_id"], row["team"]) == (1, 2, "left")
    assert (row["x_m"], row["y_m"]) == pytest.approx((20.0, 20.0))
    # The receiver stands on the spot, an opponent 1.4 m away.
    assert row["pc_reception"] > 0.5 and row["pc_pass"] == pytest.approx(row["pc_reception"])

    late = pass_rows(CLIP, pairs, boxes, lambda f: SCALE if f == 20 else None, GRID, PC)
    assert late[0]["status"] == "ok" and np.isnan(late[0]["pc_pass"])
    none = pass_rows(CLIP, pairs, boxes, lambda f: None, GRID, PC)
    assert none[0]["status"] == "no homography" and np.isnan(none[0]["x_m"])
    assert len(pass_table([])) == 0


def _pass(clip_id: str, a: int, b: int, passer: int, receiver: int, x: float = 0.0) -> dict:
    return {
        "split": "train",
        "clip_id": clip_id,
        "action_class": "Corner",
        "status": "ok",
        "pass_frame": a,
        "reception_frame": b,
        "passer_id": passer,
        "receiver_id": receiver,
        "team": "left",
        "x_m": x,
        "y_m": 0.0,
        "pc_pass": 0.5,
        "pc_reception": 0.5 + x / 100,
    }


def test_match_passes_needs_both_frames_within_the_radius() -> None:
    ref = pass_table([_pass("a", 10, 30, 1, 2), _pass("a", 30, 60, 2, 3)])
    got = pass_table([_pass("a", 12, 36, 1, 2), _pass("a", 33, 58, 2, 3), _pass("a", 28, 61, 2, 3)])
    # The first found pass ends 6 frames late; the third is nearer the second label.
    assert match_passes(ref, got, 5) == [(1, 2)]
    assert match_passes(ref, got, 6) == [(1, 2), (0, 0)]


def test_compare_counts_passes_with_both_players_right() -> None:
    clips = [CLIP, ClipInfo("train", "SNGS-2", Path("."), "Direct free-kick", 375)]
    reference = pass_table(
        [
            _pass("SNGS-1", 10, 30, 1, 2),
            _pass("SNGS-1", 30, 60, 2, 3),
            _pass("SNGS-1", 90, 120, 3, 1),
        ]
    )
    found = pass_table(
        [
            _pass("SNGS-1", 11, 32, 1, 2, x=3.0),  # right, 3 m off
            _pass("SNGS-1", 32, 58, 2, 1),  # matched, wrong receiver
            _pass("SNGS-1", 200, 220, 1, 2),  # no label
            _pass("SNGS-2", 10, 30, 1, 2),  # a clip without a labelled pass
        ]
    )
    out = compare(found, reference, clips, radius=5, far_m=2.0)
    corner = out["Corner"]
    assert (corner["n_reference"], corner["n_found"]) == (3.0, 3.0)
    assert (corner["n_matched"], corner["n_right"]) == (2.0, 1.0)
    assert corner["precision"] == pytest.approx(1 / 3) and corner["recall"] == pytest.approx(1 / 3)
    assert corner["spot_error_median_m"] == 3.0 and corner["n_spot_error_far"] == 1.0
    assert corner["pc_reception_abs_diff_median"] == pytest.approx(0.03)
    assert out["Direct free-kick"]["n_found"] == 1.0
    assert np.isnan(out["Direct free-kick"]["recall"])
    assert out["All"]["precision"] == pytest.approx(1 / 4)

    said = describe(found, clips)
    assert said["All"]["n_passes"] == 4.0 and said["All"]["n_clips_without_a_pass"] == 0.0
    assert describe(reference, clips)["Direct free-kick"]["n_clips_without_a_pass"] == 1.0

    line, met = pass_rule_line(out["All"], PassRule(0.25, 0.5), 5)
    assert not met
    assert line == (
        "pass rule +-5: precision 25.0% (>= 25.0%: yes), recall 33.3% (>= 50.0%: no) -> NOT met"
    )
    assert pass_rule_line(out["All"], PassRule(0.25, 0.3), 5)[1]


def test_the_configs_load() -> None:
    def raw(name: str) -> dict:
        with open(REPO_ROOT / "configs" / f"{name}.yaml") as f:
            return yaml.safe_load(f)

    gt = PassReceptionRunConfig.from_dict("gt", raw("touch_app_pass_reception_gtball"))
    track = PassReceptionRunConfig.from_dict("track", raw("touch_app_pass_reception_trackball"))
    assert gt.input_touches == Path("outputs/touch_attr_gtball/touches.parquet")
    assert track.input_touches == Path("outputs/touch_attr_trackball/touches.parquet")
    assert gt.pass_rule == PassRule(0.70, 0.55) and track.pass_rule == PassRule(0.50, 0.30)
    assert (gt.radius, gt.far_m) == (5, 5.0)
    assert gt.output == Path("outputs/touch_app_pass_reception_gtball/passes.parquet")
    carried = raw("touch_app_pass_reception_gtball")
    carried["pass_reception"]["homography"] = "carried"
    with pytest.raises(ValueError, match="must be labels"):
        PassReceptionRunConfig.from_dict("x", carried)


@pytest.fixture
def pass_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with one clip: a static camera, five players, five labelled touches."""
    with open(REPO_ROOT / "configs" / "touch_app_pass_reception_gtball.yaml") as f:
        config = yaml.safe_load(f)
    config["touch_labels"] = {"touches": "labels/touches.csv", "windows": "labels/windows.csv"}
    config["paths"]["input_touches"] = "out/touches.parquet"
    config["score"]["results_dir"] = "out/eval"
    config["outputs"]["passes"] = "out/app/passes.parquet"
    for folder in ("configs", "labels", "out", "SNGS-1"):
        (tmp_path / folder).mkdir()
    (tmp_path / "configs" / "app.yaml").write_text(yaml.safe_dump(config))

    frames = list(range(1, 81))
    annotations = []
    for f in frames:
        for t, (team, (x, y)) in PLAYERS.items():
            raw = {}
            for side, px in (("left", x - 10), ("right", x + 10), ("middle", x)):
                raw[f"x_bottom_{side}"] = px * 0.05 - 52.5
                raw[f"y_bottom_{side}"] = y * 0.05 - 34.0
            annotations.append(
                {
                    "image_id": f"img{f}",
                    "category_id": 1,
                    "track_id": t,
                    "attributes": {"role": "player", "team": team},
                    "bbox_image": {"x": x - 10, "y": y - 80, "w": 20, "h": 80, "x_center": x},
                    "bbox_pitch_raw": raw,
                }
            )
    labels = {
        "images": [{"file_name": f"{f:06d}.jpg", "image_id": f"img{f}"} for f in frames],
        "annotations": annotations,
    }
    (tmp_path / "SNGS-1" / "Labels-GameState.json").write_text(json.dumps(labels))
    clip = ClipInfo("train", "SNGS-1", tmp_path / "SNGS-1", "Corner", 375)
    pd.DataFrame(
        [{"split": "train", "clip_id": "SNGS-1", "start_frame": 5, "end_frame": 80}]
    ).to_csv(tmp_path / "labels" / "windows.csv", index=False)
    # Labels: 1 to 2 (pass), 2 to 3 (pass), 3 to 4 (turnover), 4 to 5 (pass).
    pd.DataFrame(
        [
            {"split": "train", "clip_id": "SNGS-1", "frame_idx": f, "track_id": t, "x_px": 0.0,
             "y_px": 0.0, "body_part": "foot"}
            for f, t in ((10, 1), (25, 2), (40, 3), (55, 4), (70, 5))
        ]
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)  # fmt: skip
    # Found: the first pass, the second with the wrong receiver, then a false touch of
    # player 1 that splits the last pass.
    touch_table(
        [
            {"split": "train", "clip_id": "SNGS-1", "action_class": "Corner", "frame_idx": f,
             "track_id": t, "body_point": pd.NA, "dist_norm": np.nan,
             "change_diam_per_frame": np.nan}
            for f, t in ((11, 1), (24, 2), (42, 1), (56, 4), (62, 1), (71, 5))
        ]
    ).to_parquet(tmp_path / "out" / "touches.parquet", index=False)  # fmt: skip
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: [clip])
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    return tmp_path


def test_run_and_eval_the_pass_reception(
    pass_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", "app"]) == 1
    assert "missing input: out/app/passes.parquet" in capsys.readouterr().err

    assert main(["run", "app"]) == 0
    out = capsys.readouterr().out
    assert "config app  clips 1  homography labels" in out
    assert "train/SNGS-1: 6 touches, pass 2, turnover 3, same_player 0, unknown 0" in out
    assert (
        "All: pairs pass 2, turnover 3, same_player 0, unknown 0; passes without a homography 0"
    ) in out
    table = pd.read_parquet(pass_repo / "out" / "app" / "passes.parquet")
    assert list(table.columns) == PASS_COLUMNS
    assert table[["pass_frame", "reception_frame"]].to_numpy().tolist() == [[11, 24], [24, 42]]
    assert table["receiver_id"].tolist() == [2, 1]
    assert np.allclose(table[["x_m", "y_m"]].to_numpy(), [[20.0, 20.0], [10.0, 20.0]], atol=1e-6)

    assert main(["eval", "app"]) == 0
    out = capsys.readouterr().out
    assert f"config app  commit {SHA[:12]}  pass reception against the hand labels" in out
    assert "labels All: 3 passes in 1 clips (0 without one)" in out
    assert (
        "All: labelled 3, found 2, both frames within +-5 2, both players right 1; "
        "precision 1/2 (50.0%), recall 1/3 (33.3%); of the right ones spot error median 0.00 m"
    ) in out
    assert (
        "pass rule +-5: precision 50.0% (>= 70.0%: no), recall 33.3% (>= 55.0%: no) -> NOT met"
    ) in out
    assert "self-check, labels scored against themselves: ok" in out
    results = pd.read_parquet(pass_repo / "out" / "eval" / f"app__{SHA[:12]}.parquet")
    value = results[results["variant"] == "All"].set_index("metric")["value"]
    assert value["n_right"] == 1.0 and value["n_passes"] == 2.0


def test_run_needs_its_table_and_refuses_an_output_under_data(
    pass_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (pass_repo / "out" / "touches.parquet").unlink()
    assert main(["run", "app"]) == 1
    assert "no input touch table: out/touches.parquet" in capsys.readouterr().err
    with open(pass_repo / "configs" / "app.yaml") as f:
        config = yaml.safe_load(f)
    config["outputs"]["passes"] = "data/x/passes.parquet"
    (pass_repo / "configs" / "app.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "app"]) == 1
    assert "output must not be under data/" in capsys.readouterr().err
