"""The pilot pipeline's library functions (``bfcv.pilot``), on data alone: no video, no
detector, no weights."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from test_pilot_report import _labelled

from bfcv import pilot_runs
from bfcv.interfaces import Detections, Tracks
from bfcv.pilot import PilotError
from bfcv.pilot.after_kick import cache_paths, pitch_tracks, plan_frames
from bfcv.pilot.camera import calibration_key, check_placed_by, drift_flags
from bfcv.pilot.evaluation import review_scores
from bfcv.pilot.prelabels import label_half, set_piece_entries, track_windows
from bfcv.pilot.report import (
    CheckedReview,
    attack_directions,
    kick_rows,
    load_checked_review,
    make_report,
    with_after_kick,
)
from bfcv.pilot_report import PilotReportConfig
from bfcv.soccertrack_calibration import DriftCheck
from bfcv.soccertrack_demo import SetPiece
from bfcv.team_review import TeamReviewConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _config(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())


REVIEW = TeamReviewConfig.from_dict(
    "setpiece_team_check_118578", _config("setpiece_team_check_118578")
)
REPORT = PilotReportConfig.from_dict(
    "setpiece_report_118578_club", _config("setpiece_report_118578_club")
)


def _tracks(boxes: np.ndarray, class_id: list[int], frame: int, ids: list[int]) -> Tracks:
    n = len(boxes)
    return Tracks(
        Detections(np.full(n, frame, np.int64), np.asarray(boxes, float), np.full(n, 0.9),
                   np.asarray(class_id, np.int64)),
        np.asarray(ids, np.int64),
    )  # fmt: skip


# Pre-labels --------------------------------------------------------------------------------


class _OneBoxTracker:
    """A tracker that finds one player box, the same track, in every frame."""

    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def update(self, image: np.ndarray, frame: int) -> Tracks:
        return _tracks(np.array([[40.0, 20.0, 60.0, 90.0]]), [0], frame, [7])


def test_each_kick_window_is_tracked_afresh_and_its_kick_frame_handed_on() -> None:
    rng = np.random.default_rng(0)
    windows = {10: [8, 9, 10, 11, 12], 12: [10, 11, 12, 13, 14]}  # overlapping
    needed = sorted({f for w in windows.values() for f in w})
    frames = ((f, rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)) for f in needed)
    tracker, kicked = _OneBoxTracker(), []
    samples, event_rows = track_windows(
        frames, windows, tracker, REVIEW.team.crop, 0, lambda f, image: kicked.append(f)
    )
    assert kicked == [10, 12] and tracker.resets == 2
    assert sorted(event_rows) == [10, 12]
    # one track per window, renumbered so the two windows' tracks stay apart
    assert len(samples) == 2
    assert {int(event_rows[10][1][0]), int(event_rows[12][1][0])} == set(samples)


def test_a_half_is_labelled_by_colour_team_keeper_and_the_side_each_defends() -> None:
    """Team 1 stands deep at the left goal, team 0 upfield; a goalkeeper whose kit is
    neither team's stands in the left goal; a referee."""
    feet_m = [
        (20, 30),
        (25, 40),
        (30, 20),
        (40, 34),  # team 0 (cluster 0)
        (8, 30),
        (10, 38),
        (12, 25),
        (15, 34),  # team 1 (cluster 1), deep
        (2, 34),  # the goalkeeper
        (50, 10),
    ]  # fmt: skip  the referee
    boxes = np.array([[10 * x - 10, 10 * y - 60, 10 * x + 10, 10 * y] for x, y in feet_m], float)
    classes = [0] * 9 + [2]
    uids = np.arange(10)
    rows = _tracks(boxes, classes, 10, list(uids))
    label_map = {**{i: 0 for i in range(4)}, **{i: 1 for i in range(4, 8)}, 8: 0}
    kits = np.array([[1.0, 0, 0]] * 4 + [[0, 1.0, 0]] * 4 + [[0, 0, 1.0]])
    kits += np.random.default_rng(1).normal(0, 0.02, kits.shape)
    sp = SetPiece("01_free_kick", "free_kick", 10, "left", "typed")
    crops = iter(range(9))
    out = label_half(
        REVIEW, "1st", [sp], {10: (rows, uids)}, label_map,
        image_of=lambda f: np.zeros((1, 1, 3), np.uint8),
        arm=lambda px: np.asarray(px, float) / 10.0,
        crop=lambda image, box: np.array([next(crops)]),
        embed=lambda c: kits[c[:, 0]],
    )  # fmt: skip
    assert REVIEW.label_set == "role"  # the keeper is labelled by role, its side by the analyst
    assert out.table["label"].tolist() == ["A"] * 4 + ["B"] * 4 + ["GK", "referee"]
    assert out.left == "B" and out.side_source["by"] == "goal-line vote"
    np.testing.assert_allclose(out.table[["x_m", "y_m"]], np.array(feet_m, float))


def test_the_run_card_entries_carry_the_typed_kick_and_the_drift() -> None:
    pieces = [SetPiece("01_corner", "corner", 100, "left", "typed"),
              SetPiece("02_corner", "corner", 300, "right", "typed")]  # fmt: skip
    typed = {"01_corner": SimpleNamespace(time="01:02", frame=98),
             "02_corner": SimpleNamespace(time="02:03", frame=301)}  # fmt: skip
    attacks = {"01_corner": "right", "02_corner": "left"}
    entries = set_piece_entries("1st", pieces, True, attacks, typed, {("1st", 100): (0.1, 17)})
    assert entries[0] == {"half": "1st", "set_piece": "01_corner", "kind": "corner",
                          "frame": 100, "team": "left", "source": "typed", "attacks": "right",
                          "typed_time": "01:02", "typed_frame": 98, "drift_m": 0.1,
                          "drift_marks": 17}  # fmt: skip
    assert "drift_m" not in entries[1]
    plain = set_piece_entries("1st", pieces, False, {}, {}, {})
    assert "attacks" not in plain[0] and "typed_time" not in plain[0]


def test_set_pieces_whose_camera_moved_or_whose_drift_is_unknown_are_flagged() -> None:
    pieces = [SetPiece(f"0{i}_corner", "corner", f, "left", "typed")
              for i, f in enumerate([100, 200, 300, 400], 1)]  # fmt: skip
    drift = {("1st", 100): (0.1, 18), ("1st", 200): (0.9, 15), ("1st", 300): (np.nan, 2)}
    check = DriftCheck("ref.mp4", max_m=0.5)
    assert drift_flags("1st", pieces, drift, check) == ["02_corner 0.90 m", "03_corner nan m"]
    assert drift_flags("1st", pieces, drift, None) == []


# Calibration fingerprint -------------------------------------------------------------------


def test_a_report_refuses_pre_labels_placed_by_another_calibration(tmp_path: Path) -> None:
    lines: list[str] = []
    check_placed_by({}, REVIEW, tmp_path, lines.append)
    assert lines and "does not say which calibration" in lines[0]
    check_placed_by({"calibration": calibration_key(REVIEW, tmp_path)}, REVIEW, tmp_path)
    other = dataclasses.replace(REVIEW, smoothing=REVIEW.smoothing + 1)
    with pytest.raises(PilotError, match="changed since"):
        check_placed_by({"calibration": calibration_key(other, tmp_path)}, REVIEW, tmp_path)


# After the kick ----------------------------------------------------------------------------


def test_the_frames_after_each_kick_and_their_cache_names(tmp_path: Path) -> None:
    near = [{"half": "1st", "set_piece": "01_corner", "frame": 100},
            {"half": "2nd", "set_piece": "05_corner", "frame": 50}]  # fmt: skip
    planned = plan_frames(near, 25.0, 1.0, 5)
    assert planned[("1st", "01_corner")] == [100, 105, 110, 115, 120, 125]
    videos = {"1st": tmp_path / "a.mp4", "2nd": tmp_path / "b.mp4"}
    videos["1st"].write_bytes(b"first half")
    videos["2nd"].write_bytes(b"second half")
    paths = cache_paths(planned, videos, REVIEW, False, Path("c"))
    assert paths[("1st", "01_corner")].name.startswith("1st_01_corner_")
    assert paths == cache_paths(planned, videos, REVIEW, False, Path("c"))
    with_kits = cache_paths(planned, videos, REVIEW, True, Path("c"))
    other = dataclasses.replace(REVIEW, player_class=REVIEW.player_class + 1)
    for changed in (with_kits, cache_paths(planned, videos, other, False, Path("c"))):
        assert all(changed[k] != paths[k] for k in paths)
    batched = dataclasses.replace(REVIEW, runtime=dataclasses.replace(REVIEW.runtime, tile_batch=5))
    assert all(cache_paths(planned, videos, batched, False, Path("c"))[k] != paths[k]
               for k in paths)  # fmt: skip
    reader = dataclasses.replace(
        REVIEW, runtime=dataclasses.replace(REVIEW.runtime, video_reader="sequential")
    )
    assert cache_paths(planned, videos, reader, False, Path("c")) == paths  # same frames
    # the same file name with other content (a re-export) is another video
    videos["1st"].write_bytes(b"first half, exported again")
    again = cache_paths(planned, videos, REVIEW, False, Path("c"))
    assert again[("1st", "01_corner")] != paths[("1st", "01_corner")]
    assert again[("2nd", "05_corner")] == paths[("2nd", "05_corner")]


def test_cached_boxes_are_tracked_and_their_feet_put_on_the_pitch() -> None:
    pytest.importorskip("trackers")  # the real ByteTrack: optional group `rfdetr`
    frames = list(range(1, 11))
    det = pd.DataFrame([
        {"frame": f, "score": 0.9, "class_id": 0, "x1_px": x + 2 * f, "y1_px": 100.0,
         "x2_px": x + 2 * f + 30, "y2_px": 180.0}
        for f in frames for x in (100.0, 600.0)
    ])  # fmt: skip
    assert REPORT.after_kick is not None
    bytetrack = REPORT.after_kick.bytetrack
    tracks = pitch_tracks(det, frames, lambda px: np.asarray(px) / 10.0, bytetrack)
    last = tracks[tracks["frame"] == 10].sort_values("x1_px")
    assert last["track_id"].nunique() == 2
    np.testing.assert_allclose(last["x_m"], [(120 + 15) / 10, (620 + 15) / 10])
    np.testing.assert_allclose(last["y_m"], 18.0)
    assert pitch_tracks(det.iloc[:0], frames, lambda px: px, bytetrack).empty


# The report --------------------------------------------------------------------------------


def _checked_review() -> CheckedReview:
    one = _labelled().assign(half="1st", set_piece="01_corner", frame=100)
    other = _labelled().assign(half="1st", set_piece="02_corner", frame=200)
    alone = _labelled().query("team != 1").assign(half="1st", set_piece="03_corner", frame=300)
    pieces = [
        {"half": "1st", "set_piece": "01_corner", "kind": "corner", "frame": 100,
         "attacks": "right", "drift_m": 0.12},
        {"half": "1st", "set_piece": "02_corner", "kind": "corner", "frame": 200,
         "attacks": "right"},  # not confirmed
        {"half": "1st", "set_piece": "03_corner", "kind": "corner", "frame": 300,
         "attacks": "right"},  # the defending side has no checked player
    ]  # fmt: skip
    labelled = pd.concat([one, other, alone], ignore_index=True)
    return CheckedReview(REVIEW, pieces, labelled, {"1st": "A"}, {"1st/100", "1st/300"})


def _team_label_review(tmp_path: Path, left_keeper: str) -> PilotReportConfig:
    """A step 9 review (labels GK_A, GK_B; no sides.json) checked at one corner frame,
    with ``left_keeper``'s goalkeeper in the left goal, and a report reading it."""
    raw = _config("setpiece_team_check_132831")
    raw["team_review"] |= {"out_dir": "outputs/review", "clicks": "data/clicks/review.json"}
    (tmp_path / "review.yaml").write_text(yaml.safe_dump(raw))
    (tmp_path / "outputs/review").mkdir(parents=True)
    (tmp_path / "data/clicks").mkdir(parents=True)
    right_keeper = "GK_B" if left_keeper == "GK_A" else "GK_A"
    pd.DataFrame(
        {"half": "1st", "frame": 100, "box": [0, 1, 2, 3],
         "label": ["A", "B", "GK_A", "GK_B"], "x_m": [90.0, 95.0, 3.0, 101.0]}
    ).to_parquet(tmp_path / "outputs/review/prelabels.parquet")  # fmt: skip
    pieces = [{"half": "1st", "set_piece": "01_corner", "kind": "corner", "frame": 100,
               "team": "left"}]  # fmt: skip
    (tmp_path / "outputs/review/run.json").write_text(json.dumps({"set_pieces": pieces}))
    labels = {"0": "A", "1": "B", "2": left_keeper, "3": right_keeper}
    frames = {"1st/100": {"labels": labels, "seconds": 5.0, "changes": {}, "confirmed": True}}
    (tmp_path / "data/clicks/review.json").write_text(
        json.dumps({"home": {"1st": "A"}, "frames": frames})
    )
    return dataclasses.replace(REPORT, review_config=Path("review.yaml"), attacks="events")


@pytest.mark.parametrize(("left_keeper", "left"), [("GK_A", "A"), ("GK_B", "B")])
def test_a_team_label_review_without_sides_takes_them_from_its_checked_keepers(
    tmp_path: Path, left_keeper: str, left: str
) -> None:
    state = load_checked_review(_team_label_review(tmp_path, left_keeper), tmp_path, print)
    assert state.left == {"1st": left}


def test_a_review_whose_half_has_no_left_defender_is_refused(tmp_path: Path) -> None:
    cfg = _team_label_review(tmp_path, "GK_A")
    clicks = json.loads((tmp_path / "data/clicks/review.json").read_text())
    clicks["frames"]["1st/100"]["labels"] |= {"2": "other", "3": "other"}
    (tmp_path / "data/clicks/review.json").write_text(json.dumps(clicks))
    with pytest.raises(PilotError, match="defends the left goal"):
        load_checked_review(cfg, tmp_path, print)


def test_the_direction_of_attack_comes_from_events_the_review_or_a_file(tmp_path: Path) -> None:
    pieces = _checked_review().pieces
    review = dataclasses.replace(REPORT, attacks="review")
    assert attack_directions(review, pieces, tmp_path)[("1st", "01_corner")] == "right"
    events = dataclasses.replace(REPORT, attacks="events")
    taken = [{**p, "team": "right"} for p in pieces]
    assert set(attack_directions(events, taken, tmp_path).values()) == {"left"}
    (tmp_path / "attacks.csv").write_text("half,set_piece,attacks\n1st,01_corner,left\n")
    from_file = dataclasses.replace(REPORT, attacks="attacks.csv")
    assert attack_directions(from_file, pieces, tmp_path) == {("1st", "01_corner"): "left"}


def test_every_confirmed_kick_with_both_sides_gets_a_row() -> None:
    state = _checked_review()
    attacks = {(p["half"], p["set_piece"]): p["attacks"] for p in state.pieces}
    kicks = kick_rows(REPORT, state, attacks, 25.0)
    assert [r["set_piece"] for r in kicks.rows] == ["01_corner"]
    assert kicks.skipped == ["1st 02_corner", "1st 03_corner (a side without a checked player)"]
    row = kicks.rows[0]
    assert (row["taking"], row["attacks"], row["calibration_drift_m"]) == ("A", "right", 0.12)
    assert np.isnan(row["calibration_line_m"])  # no line check
    checked = dataclasses.replace(state, line_m={"1st": 8.7})
    assert kick_rows(REPORT, checked, attacks, 25.0).rows[0]["calibration_line_m"] == 8.7
    assert row["near_box"] and row["players"] + row["keepers"] >= 9
    assert set(kicks.analyses) == {("1st", "01_corner")}
    assert set(kicks.checked) == {("1st", "01_corner"), ("1st", "03_corner")}


def test_the_after_kick_columns_are_the_curve_peak_or_nan() -> None:
    rows = [{"half": "1st", "set_piece": s} for s in ("a", "b", "c")]
    curve = pd.DataFrame({"t_s": [0.0, 0.5, 1.0], "box_control": [0.4, 0.7, np.nan]})
    nan_curve = curve.assign(box_control=np.nan)
    after = {("1st", "a"): SimpleNamespace(curve=curve, tracked_share=0.8),
             ("1st", "b"): SimpleNamespace(curve=nan_curve, tracked_share=0.1)}  # fmt: skip
    out = with_after_kick(rows, after)
    assert (out[0]["control_peak"], out[0]["control_peak_s"], out[0]["tracked_share"]) == (
        0.7, 0.5, 0.8)  # fmt: skip
    assert all(np.isnan(out[i]["control_peak"]) for i in (1, 2))
    assert "control_peak" not in rows[0]  # the input rows are left as they were


# Refusals reach the analyst as exit code 1 -------------------------------------------------


def test_a_report_never_writes_under_data(tmp_path: Path) -> None:
    with pytest.raises(PilotError, match="under data/"):
        make_report(dataclasses.replace(REPORT, out_dir=Path("data/report")), tmp_path)


def test_eval_needs_the_pre_labels_and_clicks(tmp_path: Path) -> None:
    with pytest.raises(PilotError, match="missing input"):
        review_scores(REVIEW, tmp_path, tmp_path)


def test_the_commands_print_a_pilot_error_and_exit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise PilotError("calibration refused: click the marks again")

    monkeypatch.setattr(pilot_runs, "make_prelabels", refuse)
    monkeypatch.setattr(pilot_runs, "make_report", refuse)
    assert pilot_runs.run_team_review(REVIEW, tmp_path) == 1
    assert pilot_runs.run_pilot_report(REPORT, tmp_path) == 1
    err = capsys.readouterr().err.splitlines()
    assert err == ["bfcv run: calibration refused: click the marks again"] * 2
