"""Touch scoring against the hand labels, and the contact run and eval commands."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from bfcv import research_cli as cli
from bfcv.eval.results import RESULT_COLUMNS, Revision
from bfcv.io import ClipInfo
from bfcv.research_cli import main
from bfcv.touch.config import ContactPassRule, ContactRunConfig
from bfcv.touch.contact import TOUCH_COLUMNS
from bfcv.touch.contact_eval import (
    Detection,
    count_clip,
    event_lines,
    match,
    pass_rule_line,
    pool,
    result_rows,
    summary_lines,
)
from bfcv.touch.labels import TouchLabel, TouchWindow
from bfcv.touch.pose import L_BIG_TOE, L_HEEL, N_KEYPOINTS
from bfcv.touch.run import POSE_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
SHA = "0123456789abcdef0123456789abcdef01234567"
WINDOW = TouchWindow("train", "SNGS-1", 100, 200)
CLIP = ClipInfo("train", "SNGS-1", Path("x"), "Corner", 375)


def _label(frame: int, track_id: int | None = 7, part: str = "foot") -> TouchLabel:
    return TouchLabel("train", "SNGS-1", frame, track_id, 0.0, 0.0, part)


LABELS = [_label(100), _label(120, 8, "head"), _label(150, None, "other"), _label(180)]


def test_match_is_one_to_one_by_ascending_frame_distance() -> None:
    # Two detections near the label on 10: the nearer one takes it, the other stays free.
    assert match([10, 30], [8, 11, 33], radius=5) == [(0, 1), (1, 2)]
    assert match([10, 30], [8, 11, 33], radius=2) == [(0, 1)]
    # One detection between two labels goes to the nearer label only.
    assert match([10, 14], [13], radius=5) == [(1, 0)]
    assert match([10, 10], [10, 10], radius=0) == [(0, 0), (1, 1)]
    assert match([], [5], radius=5) == []


def test_count_clip_scores_timing_per_radius_and_body_part() -> None:
    detections = [
        Detection(101, 7),  # label 100, within 2
        Detection(124, 3),  # label 120, within 5 only, wrong player
        Detection(150, 5),  # label 150, which has no player id
        Detection(160, 7),  # no label: a false positive
    ]
    c = count_clip(WINDOW, LABELS, detections, (2, 5))
    assert c.n_labels == 4 and c.n_labels_by_part == {"foot": 2, "head": 1, "other": 1}
    assert c.n_detections == {2: 4, 5: 4}
    assert c.n_matched == {2: 2, 5: 3}
    assert c.n_matched_by_part == {
        2: {"foot": 1, "other": 1},
        5: {"foot": 1, "head": 1, "other": 1},
    }
    assert c.n_attr_scored == {2: 1, 5: 2} and c.n_attr_right == {2: 1, 5: 1}


def test_count_clip_scores_by_event_type_from_the_label_order() -> None:
    detections = [Detection(101, 7), Detection(124, 3), Detection(150, 5), Detection(160, 7)]
    c = count_clip(WINDOW, LABELS, detections, (2, 5))
    # Labels on 100, 120, 150, 180: the kick, the first contact, two later ones.
    assert c.n_labels_by_event == {"kick": 1, "first_contact": 1, "later": 2}
    assert c.n_matched_by_event[2] == {"kick": 1, "later": 1}
    assert c.n_matched_by_event[5] == {"kick": 1, "first_contact": 1, "later": 1}
    assert c.n_attr_scored_by_event[5] == {"kick": 1, "first_contact": 1}  # 150 has no id
    assert c.n_attr_right_by_event[5] == {"kick": 1, "first_contact": 0}
    one = count_clip(WINDOW, LABELS[:1], [], (2, 5))
    assert one.n_labels_by_event == {"kick": 1} and one.n_matched_by_event == {2: {}, 5: {}}

    total = pool([c, c])
    assert total.n_labels_by_event == {"kick": 2, "first_contact": 2, "later": 4}
    assert total.n_matched_by_event[5] == {"kick": 2, "first_contact": 2, "later": 2}
    value = {(r["variant"], r["metric"]): r["value"] for r in result_rows([(CLIP, c)], (2, 5))}
    assert value[("All", "n_labels_first_contact")] == 1.0
    assert value[("All", "recall_first_contact_2")] == 0.0
    assert value[("All", "recall_first_contact_5")] == 1.0
    assert value[("All", "attribution_first_contact_5")] == 0.0
    assert value[("Corner", "recall_later_5")] == 0.5
    assert np.isnan(value[("All", "attribution_later_5")])

    lines = event_lines([(CLIP, c)], (2, 5))
    assert lines[0].split() == [
        "scope",
        "kick", "rec2", "attr2", "rec5", "attr5",
        "first_contact", "rec2", "attr2", "rec5", "attr5",
        "later", "rec2", "attr2", "rec5", "attr5",
    ]  # fmt: skip
    assert [line.split()[:2] for line in lines[1:]] == [["ALL", "Corner"], ["ALL", "1"]]
    assert lines[2].split()[1:] == [
        "1", "100.0%", "100.0%", "100.0%", "100.0%",
        "1", "0.0%", "n/a", "100.0%", "0.0%",
        "2", "50.0%", "n/a", "50.0%", "n/a",
    ]  # fmt: skip


def test_count_clip_counts_a_detection_outside_the_window_only_if_it_matches() -> None:
    detections = [Detection(98, 7), Detection(90, 7), Detection(205, 7)]
    c = count_clip(WINDOW, LABELS, detections, (2, 5))
    # 98 matches the label on the window's first frame; 90 and 205 are ignored.
    assert c.n_detections == {2: 1, 5: 1} and c.n_matched == {2: 1, 5: 1}
    assert count_clip(WINDOW, LABELS, [], (2, 5)).n_detections == {2: 0, 5: 0}


def test_pool_and_result_rows() -> None:
    a = count_clip(WINDOW, LABELS, [Detection(100, 7), Detection(160, 1)], (2, 5))
    b = count_clip(WINDOW, [_label(110, 4, "head")], [Detection(113, 4)], (2, 5))
    total = pool([a, b])
    assert total.n_labels == 5 and total.n_labels_by_part == {"foot": 2, "head": 2, "other": 1}
    assert total.n_matched == {2: 1, 5: 2} and total.n_detections == {2: 3, 5: 3}
    assert total.n_matched_by_part[5] == {"foot": 1, "head": 1}

    free_kick = ClipInfo("train", "SNGS-2", Path("y"), "Direct free-kick", 375)
    rows = result_rows([(CLIP, a), (free_kick, b)], (2, 5))
    value = {(r["variant"], r["metric"]): r["value"] for r in rows}
    assert {r["check"] for r in rows} == {"touch"}
    assert value[("All", "n_labels")] == 5.0 and value[("All", "n_detections_5")] == 3.0
    assert value[("All", "precision_5")] == pytest.approx(2 / 3)
    assert value[("All", "recall_5")] == pytest.approx(2 / 5)
    assert value[("All", "recall_head_5")] == pytest.approx(1 / 2)
    assert value[("All", "attribution_5")] == 1.0
    assert value[("Corner", "recall_2")] == pytest.approx(1 / 4)
    assert value[("Direct free-kick", "recall_2")] == 0.0
    assert np.isnan(value[("Direct free-kick", "attribution_2")])  # nothing matched


def test_summary_lines_have_a_row_per_clip_action_and_all() -> None:
    c = count_clip(WINDOW, LABELS, [Detection(101, 7), Detection(160, 7)], (2, 5))
    lines = summary_lines([(CLIP, c)], (2, 5))
    assert lines[0].split() == [
        "scope", "labels", "dets", "prec2", "rec2", "attr2", "prec5", "rec5", "attr5",
        "foot", "head", "other",
    ]  # fmt: skip
    assert [line.split()[0] for line in lines[1:]] == ["SNGS-1", "ALL", "ALL"]
    assert lines[1].split()[2:] == [
        "4", "2", "50.0%", "25.0%", "100.0%", "50.0%", "25.0%", "100.0%",
        "50.0%", "0.0%", "0.0%",
    ]  # fmt: skip


def test_configs_load_and_check_the_ball_source() -> None:
    with open(REPO_ROOT / "configs" / "touch_kink_baseline_gtball.yaml") as f:
        raw = yaml.safe_load(f)
    gt = ContactRunConfig.from_dict("touch_kink_baseline_gtball", raw)
    with open(REPO_ROOT / "configs" / "touch_kink_baseline_trackball.yaml") as f:
        track = ContactRunConfig.from_dict("touch_kink_baseline_trackball", yaml.safe_load(f))
    assert gt.ball == "gt" and gt.ball_track is None and gt.touch_radii == (2, 5)
    assert track.ball == "track"
    assert track.ball_track == Path("outputs/touch_ball_track_stab/ball_track.parquet")
    # Only the ball differs between the two baselines.
    assert gt.contact == track.contact and gt.camera_motion == track.camera_motion
    assert gt.output != track.output
    assert gt.pose is None and gt.proximity is None and gt.candidates is None
    assert gt.pass_rule == {} and gt.pass_radius is None and gt.sweep_max_dist == ()
    for key, value, message in [
        ("ball", "track", "paths.ball_track"),
        ("ball", "tvcalib", "contact.ball"),
        ("rule", "magic", "contact.rule"),
        ("rule", "contact", "paths.pose and proximity"),
    ]:
        bad = {**raw, "contact": {**raw["contact"], key: value}}
        with pytest.raises(ValueError, match=message):
            ContactRunConfig.from_dict("x", bad)


def test_contact_configs_share_the_baseline_settings_and_carry_the_pass_rule() -> None:
    cfgs = {}
    for name in (
        "kink_baseline_gtball",
        "kink_baseline_trackball",
        "contact_rule_gtball",
        "contact_rule_trackball",
    ):
        with open(REPO_ROOT / "configs" / f"touch_{name}.yaml") as f:
            cfgs[name] = ContactRunConfig.from_dict(f"touch_{name}", yaml.safe_load(f))
    gt, track = cfgs["contact_rule_gtball"], cfgs["contact_rule_trackball"]
    # The rule runs on the candidates of its baseline: same trajectory change settings.
    assert (
        gt.contact
        == cfgs["kink_baseline_gtball"].contact
        == track.contact
        == cfgs["kink_baseline_trackball"].contact
    )
    assert gt.proximity == track.proximity and gt.proximity.max_dist == 0.20
    assert gt.pose == Path("outputs/touch_pose_gtball/pose.parquet")
    assert track.pose == Path("outputs/touch_pose_trackball/pose.parquet")
    assert track.ball_track == cfgs["kink_baseline_trackball"].ball_track
    assert gt.pass_radius == track.pass_radius == 5
    assert gt.pass_rule["Corner"] == ContactPassRule(0.773, 0.589, 0.90)
    assert gt.pass_rule["Direct free-kick"] == ContactPassRule(0.742, 0.520, 0.90)
    assert track.pass_rule["Corner"] == ContactPassRule(0.499, 0.469, 0.80)
    assert track.pass_rule["Direct free-kick"] == ContactPassRule(0.447, 0.469, 0.80)
    assert gt.sweep_min_change == (0.5, 0.7, 1.0) and gt.sweep_max_dist == (0.15, 0.20, 0.30)
    with open(REPO_ROOT / "configs" / "touch_contact_rule_gtball.yaml") as f:
        raw = yaml.safe_load(f)
    raw["score"]["pass_rule"]["radius"] = 3
    with pytest.raises(ValueError, match="pass_rule.radius"):
        ContactRunConfig.from_dict("x", raw)
    del raw["outputs"]["candidates"]
    with pytest.raises(ValueError, match="outputs.candidates"):
        ContactRunConfig.from_dict("x", raw)


def test_pass_rule_line_reports_each_condition() -> None:
    c = count_clip(WINDOW, LABELS, [Detection(101, 7), Detection(160, 7)], (2, 5))
    line = pass_rule_line("Corner", c, 5, ContactPassRule(0.5, 0.3, 0.9))
    assert line == (
        "pass rule Corner +-5: precision 50.0% (>= 50.0%: yes), recall 25.0% (>= 30.0%: no), "
        "attribution 100.0% (>= 90.0%: yes) -> NOT met"
    )
    assert pass_rule_line("Corner", c, 5, ContactPassRule(0.5, 0.25, 0.9)).endswith("-> met")
    # No matched label with a player id: attribution is undefined and does not pass.
    empty = count_clip(WINDOW, LABELS, [], (2, 5))
    assert pass_rule_line("Corner", empty, 5, ContactPassRule(0.0, 0.0, 0.0)).endswith("NOT met")


def _labels() -> dict:
    """Frames 1..40: a 10 px ball flying right, deflected downwards on frame 21."""
    annotations = []
    for f in range(1, 41):
        x, y = 100 + 5.0 * f, 200 + (20.0 * (f - 21) if f > 21 else 0.0)
        annotations.append(
            {
                "image_id": f"img{f}",
                "category_id": 4,
                "bbox_image": {"x": x - 5, "y": y - 5, "w": 10, "h": 10},
            }
        )
    annotations.append(
        {
            "image_id": "img21",
            "category_id": 1,
            "track_id": 7,
            "attributes": {"role": "player"},
            "bbox_image": {"x": 190, "y": 120, "w": 30, "h": 90},
        }
    )
    return {
        "images": [{"file_name": f"{f:06d}.jpg", "image_id": f"img{f}"} for f in range(1, 41)],
        "annotations": annotations,
    }


@pytest.fixture
def contact_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with one labelled clip, a second clip without a window, and both configs."""
    (tmp_path / "configs").mkdir()
    for name in ("gt", "track"):
        with open(REPO_ROOT / "configs" / f"touch_kink_baseline_{name}ball.yaml") as f:
            config = yaml.safe_load(f)
        config["touch_labels"] = {
            "windows": "labels/touch_windows.csv",
            "touches": "labels/touches.csv",
        }
        del config["paths"]["camera_motion"]
        if name == "track":
            config["paths"]["ball_track"] = "out/ball_track.parquet"
        config["score"]["results_dir"] = "out/eval"
        config["outputs"]["touches"] = f"out/{name}/touches.parquet"
        (tmp_path / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "labels").mkdir()
    pd.DataFrame(
        [{"split": "train", "clip_id": "SNGS-1", "start_frame": 10, "end_frame": 35}]
    ).to_csv(tmp_path / "labels" / "touch_windows.csv", index=False)
    touch = {"split": "train", "clip_id": "SNGS-1", "x_px": 1.0, "y_px": 1.0}
    pd.DataFrame(
        [
            {**touch, "frame_idx": 20, "track_id": 7, "body_part": "foot"},
            {**touch, "frame_idx": 30, "track_id": 7, "body_part": "head"},
        ]
    ).to_csv(tmp_path / "labels" / "touches.csv", index=False)
    clips = []
    for clip_id in ("SNGS-1", "SNGS-2"):
        (tmp_path / clip_id).mkdir()
        (tmp_path / clip_id / "Labels-GameState.json").write_text(json.dumps(_labels()))
        clips.append(ClipInfo("train", clip_id, tmp_path / clip_id, "Corner", 375))
    monkeypatch.setattr(cli, "WORKSPACE", tmp_path)
    monkeypatch.setattr(cli, "gsr_root", lambda env_file: tmp_path)
    monkeypatch.setattr(cli, "discover_setpiece_clips", lambda root, splits, actions: clips)
    monkeypatch.setattr(cli, "git_revision", lambda _: Revision(SHA, dirty=False))
    return tmp_path


def test_run_and_eval_a_contact_config_on_the_ground_truth_ball(
    contact_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", "gt"]) == 1
    assert "missing input: out/gt/touches.parquet" in capsys.readouterr().err

    assert main(["run", "gt"]) == 0
    out = capsys.readouterr().out
    assert "config gt  clips 1  ball gt  rule kink" in out
    # Window 10..35 padded by 5: frames 5..40, all with a ball box.
    assert "train/SNGS-1: 36 frames, 36 with a measured ball" in out and "1 touches" in out
    assert "Corner: 1 clips, 1 touches" in out
    table = pd.read_parquet(contact_repo / "out" / "gt" / "touches.parquet")
    assert list(table.columns) == TOUCH_COLUMNS
    assert table["frame_idx"].tolist() == [21] and table["track_id"].tolist() == [7]

    assert main(["eval", "gt"]) == 0
    out = capsys.readouterr().out
    assert f"config gt  commit {SHA[:12]}  ball gt  rule kink" in out
    row = next(line for line in out.splitlines() if line.startswith("SNGS-1 Corner"))
    # 2 labels, 1 detection one frame after the first: precision 100%, recall 50%.
    assert row.split()[2:10] == [
        "2", "1", "100.0%", "50.0%", "100.0%", "100.0%", "50.0%", "100.0%",
    ]  # fmt: skip
    assert "self-check, labels scored against themselves: ok" in out
    # The label on 20 is the kick (found), the one on 30 the first contact (missed).
    events = out.split("== by event type")[1].splitlines()
    assert events[2].split()[2:12] == [
        "1", "100.0%", "100.0%", "100.0%", "100.0%", "1", "0.0%", "n/a", "0.0%", "n/a",
    ]  # fmt: skip
    results = pd.read_parquet(contact_repo / "out" / "eval" / f"gt__{SHA[:12]}.parquet")
    assert list(results.columns) == RESULT_COLUMNS
    recall = results[(results["variant"] == "All") & (results["metric"] == "recall_2")]
    assert recall["value"].tolist() == [0.5]


def test_run_a_contact_config_on_a_ball_track(
    contact_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["run", "track"]) == 1
    assert "no ball track table: out/ball_track.parquet" in capsys.readouterr().err

    frames = np.arange(5, 41)
    track = pd.DataFrame(
        {
            "clip_id": "SNGS-1",
            "frame_idx": frames,
            "x_px": 100 + 5.0 * frames,
            "y_px": 200 + np.where(frames > 21, 20.0 * (frames - 21), 0.0),
            "diameter_px": 10.0,
            "observed": True,
        }
    )
    (contact_repo / "out").mkdir()
    track.to_parquet(contact_repo / "out" / "ball_track.parquet", index=False)
    assert main(["run", "track"]) == 0
    assert "config track  clips 1  ball track  rule kink" in capsys.readouterr().out
    table = pd.read_parquet(contact_repo / "out" / "track" / "touches.parquet")
    assert table["frame_idx"].tolist() == [21] and table["track_id"].tolist() == [7]

    track.assign(clip_id="SNGS-9").to_parquet(
        contact_repo / "out" / "ball_track.parquet", index=False
    )
    assert main(["run", "track"]) == 1
    assert "no ball track for SNGS-1" in capsys.readouterr().err


def test_run_refuses_a_touch_output_under_data(
    contact_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(contact_repo / "configs" / "gt.yaml") as f:
        config = yaml.safe_load(f)
    config["outputs"]["touches"] = "data/labels/touches.parquet"
    (contact_repo / "configs" / "bad.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "bad"]) == 1
    assert "must not be under data/" in capsys.readouterr().err


def test_run_and_eval_the_contact_rule(
    contact_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with open(REPO_ROOT / "configs" / "touch_contact_rule_gtball.yaml") as f:
        config = yaml.safe_load(f)
    config["touch_labels"] = {
        "windows": "labels/touch_windows.csv",
        "touches": "labels/touches.csv",
    }
    config["paths"] = {"pose": "out/pose.parquet"}
    config["score"]["results_dir"] = "out/eval"
    config["score"]["pass_rule"] = {
        "radius": 5,
        "Corner": {"min_precision": 0.9, "min_recall": 0.6, "min_attribution": 0.9},
    }
    config["outputs"] = {
        "touches": "out/rule/touches.parquet",
        "candidates": "out/rule/candidates.parquet",
    }
    (contact_repo / "configs" / "rule.yaml").write_text(yaml.safe_dump(config))
    assert main(["run", "rule"]) == 1
    assert "no pose table: out/pose.parquet" in capsys.readouterr().err

    # Player 7 (box 190..220 x 120..210) with the left foot 3 px beside the ball on frame 21.
    kp = np.full((N_KEYPOINTS, 2), -1000.0)
    kp[L_HEEL], kp[L_BIG_TOE] = (198.0, 203.0), (208.0, 203.0)
    flat = np.concatenate([kp, np.full((N_KEYPOINTS, 1), 0.9)], axis=1).ravel()
    row = ["train", "SNGS-1", "Corner", 21, 7, 1, 0.0, 90.0, 90.0, *flat]
    (contact_repo / "out").mkdir()
    pd.DataFrame([row], columns=POSE_COLUMNS).to_parquet(
        contact_repo / "out" / "pose.parquet", index=False
    )
    assert main(["run", "rule"]) == 0
    out = capsys.readouterr().out
    assert "config rule  clips 1  ball gt  rule contact" in out
    assert "1 touches of 1 candidates (0 without a usable pose)" in out
    assert "wrote: out/rule/candidates.parquet" in out
    touches = pd.read_parquet(contact_repo / "out" / "rule" / "touches.parquet")
    assert touches["frame_idx"].tolist() == [21] and touches["track_id"].tolist() == [7]
    assert touches["body_point"].tolist() == ["left_foot"]
    assert touches["dist_norm"][0] == pytest.approx(3.0 / 90.0)

    assert main(["eval", "rule"]) == 0
    out = capsys.readouterr().out
    assert (
        "pass rule Corner +-5: precision 100.0% (>= 90.0%: yes), recall 50.0% (>= 60.0%: no), "
        "attribution 100.0% (>= 90.0%: yes) -> NOT met"
    ) in out
    assert "== sweep, diagnostic only" in out
    sweep = [line for line in out.splitlines() if line.startswith("min_change")]
    assert [line.split()[1] for line in sweep] == ["0.50", "0.70", "1.00"]
    assert "max_dist 0.20: 100.0% /  50.0% / 100.0%" in sweep[1]

    # A pose table without the clip: the candidate has no pose and is no touch.
    pd.DataFrame([row], columns=POSE_COLUMNS).assign(clip_id="SNGS-9").to_parquet(
        contact_repo / "out" / "pose.parquet", index=False
    )
    assert main(["run", "rule"]) == 0
    assert "0 touches of 1 candidates (1 without a usable pose)" in capsys.readouterr().out
