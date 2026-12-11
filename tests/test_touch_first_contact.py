"""First contact application: pick, side, spot, Pitch Control, and the run and eval."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.calibration import _H_COLUMNS, T_CENTRED_TO_TOPLEFT
from bfcv.eval.results import Revision
from bfcv.interfaces import FrameMotion, Homographies
from bfcv.io import ClipInfo
from bfcv.pitch_control import PitchControlConfig, PitchGrid
from bfcv.research_cli import main
from bfcv.touch.camera_motion import carry_homography, motion_rows
from bfcv.touch.config import FirstContactRunConfig
from bfcv.touch.contact import touch_table
from bfcv.touch.first_contact import (
    FIRST_CONTACT_COLUMNS,
    carried_homography,
    compare,
    control_at,
    describe,
    first_contact,
    first_contact_row,
    first_contact_table,
    label_homography,
)
from bfcv.touch.gt_boxes import GtBox, gt_boxes_by_frame

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "e" * 40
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


def _boxes(shift_px: float = 0.0) -> list[GtBox]:
    return [
        GtBox(t, "player", x - 10 + shift_px, y - 80, x + 10 + shift_px, y, team)
        for t, (team, (x, y)) in PLAYERS.items()
    ]


def _pan(frames: list[int], shift_px: float) -> FrameMotion:
    """The image moves ``shift_px`` to the right from each frame to the next."""
    step = np.array([[1.0, 0.0, shift_px], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    H = np.stack([np.full((3, 3), np.nan)] + [step] * (len(frames) - 1))
    valid = np.array([False] + [True] * (len(frames) - 1))
    return FrameMotion("SNGS-1", np.array(frames, dtype=np.int64), H, valid)


def test_carry_homography_follows_a_pan() -> None:
    motion = _pan([1, 2, 3, 4, 5], 10.0)
    H = carry_homography(SCALE, 1, 5, motion)
    # A scene point at pixel 100 on frame 1 is at pixel 140 on frame 5.
    assert np.allclose(H @ np.array([140.0, 60.0, 1.0]), [5.0, 3.0, 1.0])
    assert np.allclose(carry_homography(SCALE, 3, 3, motion), SCALE)


def test_carry_homography_needs_motion_on_every_pair() -> None:
    motion = _pan([1, 2, 3, 4, 5], 10.0)
    broken = FrameMotion(
        motion.clip_id, motion.frame_idx, motion.H, np.array([False, True, False, True, True])
    )
    assert carry_homography(SCALE, 1, 5, broken) is None
    assert carry_homography(SCALE, 3, 5, broken) is not None
    assert carry_homography(SCALE, 4, 2, motion) is None
    assert carry_homography(SCALE, 1, 9, motion) is None


def test_carried_homography_starts_from_the_last_valid_cached_frame() -> None:
    cached = Homographies(
        "SNGS-1",
        np.array([1, 2, 3, 4], dtype=np.int64),
        np.stack([SCALE * 2, SCALE, np.full((3, 3), np.nan), SCALE * 3]),
        np.array([True, True, False, True]),
    )
    of = carried_homography(cached, _pan([1, 2, 3, 4, 5], 10.0), max_seed_frame=3)
    # Frame 2 is the seed: frame 3 is invalid and frame 4 is past the bound.
    assert np.allclose(of(2), SCALE)
    assert np.allclose(of(4) @ np.array([120.0, 0.0, 1.0]), [5.0, 0.0, 1.0])
    assert of(1) is None
    none = carried_homography(cached, _pan([1, 2, 3, 4, 5], 10.0), max_seed_frame=0)
    assert none(2) is None


def test_gt_boxes_carry_the_team() -> None:
    labels = {
        "images": [{"file_name": "000001.jpg", "image_id": "a"}],
        "annotations": [
            {
                "image_id": "a",
                "category_id": 1,
                "track_id": 3,
                "attributes": {"role": "player", "team": "right"},
                "bbox_image": {"x": 1, "y": 2, "w": 3, "h": 4},
            },
            {
                "image_id": "a",
                "category_id": 2,
                "track_id": 4,
                "attributes": {"role": "goalkeeper"},
                "bbox_image": {"x": 1, "y": 2, "w": 3, "h": 4},
            },
        ],
    }
    assert [b.team for b in gt_boxes_by_frame(labels)[1]] == ["right", None]


def test_control_at_reads_the_attacking_side_at_the_spot() -> None:
    xy = np.array([[10.0, 20.0], [40.0, 20.0], [70.0, 50.0]])
    teams = ["left", "right", None]
    at_left = control_at(xy, teams, "left", np.array([10.0, 20.0]), GRID, PC)
    assert at_left > 0.99
    assert control_at(xy, teams, "right", np.array([10.0, 20.0]), GRID, PC) == pytest.approx(
        1 - at_left
    )
    # A player without a team is left out: only one side, so 0.5 everywhere.
    assert control_at(xy[[0, 2]], ["left", None], "left", np.array([70.0, 50.0]), GRID, PC) == 0.5


def test_first_contact_is_the_second_touch() -> None:
    boxes = {20: _boxes(), 40: _boxes()}
    fc = first_contact([(50, 2), (40, 4), (20, 1)], boxes, lambda f: SCALE, GRID, PC)
    assert (fc.status, fc.kick_frame, fc.contact_frame, fc.track_id) == ("ok", 20, 40, 4)
    assert fc.side == "defending"
    assert np.allclose(fc.xy_m, [21.0, 21.0])
    # The defender stands on the spot, the nearest attacker 1.4 m away.
    assert fc.pc_contact < 0.5 and fc.pc_kick == pytest.approx(fc.pc_contact)

    won = first_contact([(20, 1), (40, 2)], boxes, lambda f: SCALE, GRID, PC)
    assert won.side == "attacking" and np.allclose(won.xy_m, [20.0, 20.0])
    # No homography on the kick frame: the contact frame still gives its value.
    late = first_contact([(20, 1), (40, 2)], boxes, lambda f: SCALE if f == 40 else None, GRID, PC)
    assert late.status == "ok" and np.isnan(late.pc_kick) and not np.isnan(late.pc_contact)


def test_first_contact_says_why_there_is_none() -> None:
    boxes = {20: _boxes(), 40: _boxes()}

    def status(touches: list, homography=lambda f: SCALE) -> str:
        return first_contact(touches, boxes, homography, GRID, PC).status

    assert status([(20, 1)]) == "fewer than 2 touches"
    assert status([(20, None), (40, 4)]) == "taker without a team"
    assert status([(19, 1), (40, 4)]) == "taker without a team"
    assert status([(20, 1), (40, None)]) == "toucher without a box"
    assert status([(20, 1), (41, 4)]) == "toucher without a box"
    assert status([(20, 1), (40, 4)], lambda f: None) == "no homography"
    row = first_contact_row(CLIP, first_contact([(20, 1)], boxes, lambda f: SCALE, GRID, PC), "x")
    table = first_contact_table([row])
    assert list(table.columns) == FIRST_CONTACT_COLUMNS
    assert table["kick_frame"].isna().all() and table["x_m"].isna().all()


def _row(clip_id: str, action: str, frame: int, track_id: int, side: str, x: float, pc: float):
    return {
        "split": "train",
        "clip_id": clip_id,
        "action_class": action,
        "status": "ok",
        "homography": "labels",
        "kick_frame": 20,
        "contact_frame": frame,
        "track_id": track_id,
        "side": side,
        "x_m": x,
        "y_m": 10.0,
        "pc_kick": pc,
        "pc_contact": pc,
    }


def test_compare_counts_against_the_reference() -> None:
    none = {**_row("d", "Corner", 40, 1, "attacking", 0.0, 0.0), "status": "fewer than 2 touches"}
    reference = first_contact_table(
        [
            _row("a", "Corner", 40, 4, "defending", 10.0, 0.2),
            _row("b", "Corner", 45, 2, "attacking", 20.0, 0.8),
            _row("c", "Direct free-kick", 50, 3, "attacking", 30.0, 0.6),
            none,
        ]
    )
    found = first_contact_table(
        [
            _row("a", "Corner", 42, 5, "defending", 13.0, 0.3),  # found, wrong player
            _row("b", "Corner", 60, 4, "defending", 20.0, 0.1),  # another touch
            _row("c", "Direct free-kick", 50, 3, "attacking", 37.0, 0.6),  # found, 7 m off
            _row("d", "Corner", 40, 1, "attacking", 0.0, 0.5),  # no reference
        ]
    )
    out = compare(found, reference, radius=5, far_m=5.0)
    assert out["Corner"] == {
        "n_clips": 3.0,
        "n_reference": 2.0,
        "n_picked": 2.0,
        "n_kick_found": 2.0,
        "n_found": 1.0,
        "n_player_right": 0.0,
        "n_side_right": 1.0,
        "n_side_right_any_frame": 1.0,
        "spot_error_median_m": 3.0,
        "n_spot_error_far": 0.0,
        "pc_kick_abs_diff_median": pytest.approx(0.1),
        "pc_contact_abs_diff_median": pytest.approx(0.1),
    }
    assert out["All"]["n_found"] == 2.0 and out["All"]["n_player_right"] == 1.0
    assert out["All"]["n_spot_error_far"] == 1.0
    said = describe(reference)
    assert said["Corner"]["n_ok"] == 2.0 and said["Corner"]["n_attacking"] == 1.0
    assert said["All"]["pc_kick_attacking"] == pytest.approx(0.7)
    assert said["All"]["pc_kick_defending"] == pytest.approx(0.2)


def test_the_configs_load() -> None:
    def load(name: str) -> FirstContactRunConfig:
        with open(REPO_ROOT / "configs" / f"{name}.yaml") as f:
            return FirstContactRunConfig.from_dict(name, yaml.safe_load(f))

    gt, track = load("touch_app_first_contact_gtball"), load("touch_app_first_contact_trackball")
    assert gt.homography == "labels" and gt.homographies is None and gt.max_seed_frame is None
    assert gt.input_touches == Path("outputs/touch_attr_gtball/touches.parquet")
    assert track.homography == "carried" and track.max_seed_frame == 31
    assert track.input_touches == Path("outputs/touch_attr_trackball/touches.parquet")
    assert track.lead_in_motion == Path("outputs/touch_camera_motion_leadin/camera_motion.parquet")
    assert gt.pitch_control == PitchControlConfig(
        "touch_app_first_contact_gtball", 60, 40, max_speed=5.0, reaction_time=0.7, sigma=0.45
    )
    with open(REPO_ROOT / "configs" / "touch_app_first_contact_gtball.yaml") as f:
        raw = yaml.safe_load(f)
    raw["first_contact"]["homography"] = "carried"
    with pytest.raises(ValueError, match="if and only if the homography is carried"):
        FirstContactRunConfig.from_dict("x", raw)


@pytest.fixture
def contact_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with one clip: a static camera, five players, three labelled touches."""
    for name in ("gt", "track"):
        with open(REPO_ROOT / "configs" / f"touch_app_first_contact_{name}ball.yaml") as f:
            config = yaml.safe_load(f)
        config["touch_labels"] = {
            "touches": "labels/touches.csv",
            "windows": "labels/touch_windows.csv",
        }
        config["paths"]["input_touches"] = "out/touches.parquet"
        if name == "track":
            config["paths"] |= {
                "homographies": "cache/homographies.parquet",
                "lead_in_motion": "out/lead_motion.parquet",
                "camera_motion": "out/window_motion.parquet",
            }
            config["first_contact"]["max_seed_frame"] = 3
        config["score"]["results_dir"] = "out/eval"
        config["outputs"]["first_contacts"] = f"out/{name}/first_contacts.parquet"
        (tmp_path / "configs").mkdir(exist_ok=True)
        (tmp_path / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(config))
    for folder in ("labels", "out", "cache", "SNGS-1"):
        (tmp_path / folder).mkdir()

    frames = list(range(1, 61))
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
        [{"split": "train", "clip_id": "SNGS-1", "start_frame": 15, "end_frame": 60}]
    ).to_csv(tmp_path / "labels" / "touch_windows.csv", index=False)
    pd.DataFrame(
        [
            {"split": "train", "clip_id": "SNGS-1", "frame_idx": f, "track_id": t, "x_px": 0.0,
             "y_px": 0.0, "body_part": "foot"}
            for f, t in ((20, 1), (40, 4), (50, 2))
        ]
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)  # fmt: skip
    touch_table(
        [
            {"split": "train", "clip_id": "SNGS-1", "action_class": "Corner", "frame_idx": f,
             "track_id": t, "body_point": pd.NA, "dist_norm": np.nan,
             "change_diam_per_frame": np.nan}
            for f, t in ((21, 1), (42, 4), (50, 2))
        ]
    ).to_parquet(tmp_path / "out" / "touches.parquet", index=False)  # fmt: skip

    for name, span in (("lead_motion", list(range(1, 11))), ("window_motion", frames[9:])):
        motion = _pan(span, 0.0)
        motion_rows(clip, motion, np.full(len(span), 99)).to_parquet(
            tmp_path / "out" / f"{name}.parquet", index=False
        )
    world_to_image = np.linalg.inv(SCALE) @ T_CENTRED_TO_TOPLEFT
    cache = pd.DataFrame([world_to_image.ravel()] * 3, columns=_H_COLUMNS)
    cache.insert(0, "frame_idx", [1, 2, 3])
    cache.insert(0, "clip_id", "SNGS-1")
    cache.insert(0, "split", "train")
    cache.to_parquet(tmp_path / "cache" / "homographies.parquet", index=False)

    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: [clip])
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    return tmp_path


def test_label_homography_reproduces_the_label_positions(contact_repo: Path) -> None:
    labels = json.loads((contact_repo / "SNGS-1" / "Labels-GameState.json").read_text())
    of = label_homography(labels)
    assert np.allclose(of(40), SCALE, atol=1e-6)
    assert of(99) is None


@pytest.mark.parametrize("name", ["gt", "track"])
def test_run_and_eval_the_first_contact(
    name: str, contact_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", name]) == 1
    assert f"missing input: out/{name}/first_contacts.parquet" in capsys.readouterr().err

    assert main(["run", name]) == 0
    out = capsys.readouterr().out
    source = "labels" if name == "gt" else "carried"
    assert f"config {name}  clips 1  homography {source}" in out
    assert "train/SNGS-1: ok, kick 21, contact 42, player 4, defending" in out
    assert "Corner: 1 clips, ok 1" in out
    table = pd.read_parquet(contact_repo / "out" / name / "first_contacts.parquet")
    assert list(table.columns) == FIRST_CONTACT_COLUMNS
    assert table["homography"].tolist() == [source]
    assert np.allclose(table[["x_m", "y_m"]].to_numpy(), [[21.0, 21.0]], atol=1e-6)

    assert main(["eval", name]) == 0
    out = capsys.readouterr().out
    assert f"config {name}  commit {SHA[:12]}  homography {source}" in out
    assert "labels All: 1 of 1 clips with a first contact, attacking side wins 0" in out
    assert (
        "All: reference 1 of 1 clips, picked 1, kick within +-5 1, first contact within +-5 1; "
        "of those player right 1, side right 1 (any frame 1 of 1), spot error median 0.00 m"
    ) in out
    assert "self-check, labels scored against themselves: ok" in out
    results = pd.read_parquet(contact_repo / "out" / "eval" / f"{name}__{SHA[:12]}.parquet")
    value = results[results["variant"] == "All"].set_index("metric")["value"]
    assert value["n_found"] == 1.0 and value["n_attacking"] == 0.0
    assert value["pc_contact_abs_diff_median"] == pytest.approx(0.0, abs=1e-6)


def test_run_needs_its_tables_and_refuses_an_output_under_data(
    contact_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (contact_repo / "out" / "lead_motion.parquet").unlink()
    assert main(["run", "track"]) == 1
    assert "no lead-in camera motion table: out/lead_motion.parquet" in capsys.readouterr().err
    with open(contact_repo / "configs" / "gt.yaml") as f:
        config = yaml.safe_load(f)
    config["outputs"]["first_contacts"] = "data/x/first_contacts.parquet"
    (contact_repo / "configs" / "gt.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "gt"]) == 1
    assert "output must not be under data/" in capsys.readouterr().err
