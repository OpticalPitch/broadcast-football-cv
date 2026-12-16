"""The loader and validator of the owner's possession labels (``bfcv.engine.annotations``;
``docs/plans/ACTIVE.md`` section 5.15, ``docs/possession-annotation.md``): a valid folder
passes and loads, every rule broken on its own fails with its own message, and the final
segment's labels never leak their content."""

from __future__ import annotations

import csv
import hashlib
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from clip_fixture import write_registry, write_video

from bfcv.engine import annotations as ann
from bfcv.workspace import workspace_root

REPO = Path(__file__).resolve().parents[1]
INSTRUCTIONS = REPO / "docs" / "possession-annotation.md"

# The columns of docs/possession-annotation.md section 4, written out here so a change to
# the module's constants cannot pass unnoticed.
WINDOWS_COLUMNS = [
    "window_id",
    "video",
    "team_a",
    "team_b",
    "keeper_a",
    "keeper_b",
    "left_to_right",
    "pass1_done",
    "pass2_done",
    "minutes_spent",
    "notes",
]
VIEWS_COLUMNS = ["window_id", "start_s", "end_s", "view", "cut_at_start", "notes"]
POSSESSION_COLUMNS = ["window_id", "start_s", "end_s", "state", "flags", "notes"]

W1 = "venezuela_01542"  # complete, every view, cut kind, state and flag
W2 = "npl_vic_03469"  # complete, one live view
END_S = 3.0  # the fixture video: 180 frames at 60 fps

Rows = list[dict[str, str]]


@pytest.fixture(scope="module")
def media(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A video root holding a 3 s video at every development path, and its registry."""
    base = tmp_path_factory.mktemp("media")
    videos = base / "videos"
    for path in ann.DEV_WINDOWS.values():
        write_video(videos / path)
    reg = base / "registry"
    write_registry(reg)
    return videos, reg


def window_row(window_id: str, **values: str) -> dict[str, str]:
    row = dict.fromkeys(WINDOWS_COLUMNS, "")
    row.update(window_id=window_id, video=ann.DEV_WINDOWS.get(window_id, ""))
    row.update(values)
    return row


def view(window_id: str, start: str, end: str, kind: str, cut: str) -> dict[str, str]:
    return {
        "window_id": window_id,
        "start_s": start,
        "end_s": end,
        "view": kind,
        "cut_at_start": cut,
        "notes": "",
    }


def poss(window_id: str, start: str, end: str, state: str, flags: str = "") -> dict[str, str]:
    return {
        "window_id": window_id,
        "start_s": start,
        "end_s": end,
        "state": state,
        "flags": flags,
        "notes": "",
    }


def complete() -> tuple[Rows, Rows, Rows]:
    """Two windows labelled to the end; the other 15 as ``--init`` leaves them."""
    done = {"team_a": "white shirts", "team_b": "red shirts"}
    done |= {"pass1_done": "2026-12-16", "pass2_done": "2026-12-17", "minutes_spent": "9.5"}
    windows = [
        window_row(w, **(done if w in (W1, W2) else {}), left_to_right="A" if w == W1 else "")
        for w in ann.DEV_WINDOWS
    ]
    views = [
        view(W1, "0.0", "1.0", "live", "none"),
        view(W1, "1.0", "1.5", "live", "hard"),  # main camera to main camera
        view(W1, "1.5", "2.0", "replay", "wipe"),
        view(W1, "2.0", "2.3", "other_view", "hard"),
        view(W1, "2.3", "2.4", "unknown", "dissolve"),
        view(W1, "2.4", "3.0", "live", "hard"),
        view(W2, "0", "3", "live", "none"),
    ]
    possession = [
        poss(W1, "0.0", "0.4", "A", "keeper"),
        poss(W1, "0.4", "0.6", "contested"),
        poss(W1, "0.6", "1.0", "loose"),
        poss(W1, "1.0", "1.2", "B", "set_piece;in_flight"),
        poss(W1, "1.2", "1.5", "stopped"),
        poss(W1, "2.4", "2.7", "unknown", "unsure"),
        poss(W1, "2.7", "3.0", "A"),
        poss(W2, "0", "1.5", "B"),
        poss(W2, "1.5", "3", "A", "unsure"),
    ]
    return windows, views, possession


def write_csv(path: Path, columns: list[str], rows: Rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_folder(folder: Path, windows: Rows, views: Rows, possession: Rows) -> Path:
    write_csv(folder / "windows.csv", list(windows[0]) if windows else WINDOWS_COLUMNS, windows)
    write_csv(folder / "views.csv", list(views[0]) if views else VIEWS_COLUMNS, views)
    write_csv(
        folder / "possession.csv",
        list(possession[0]) if possession else POSSESSION_COLUMNS,
        possession,
    )
    return folder


def check(folder: Path, media: tuple[Path, Path]) -> ann.Report:
    videos, reg = media
    return ann.check(folder, video_root=videos, registry_dir=reg)


def messages(report: ann.Report, severity: str = "error") -> list[str]:
    return [i.message for i in report.issues if i.severity == severity]


def summary(report: ann.Report, window_id: str) -> ann.WindowSummary:
    return next(s for s in report.windows if s.window_id == window_id)


# ---------------------------------------------------------------------------------------
# Valid folders


def test_a_complete_folder_passes_with_no_issue(tmp_path: Path, media) -> None:
    report = check(write_folder(tmp_path / "dev", *complete()), media)
    assert report.issues == ()
    assert report.ok and report.video_checked
    s = summary(report, W1)
    assert s.status == "done"
    assert s.playable_end_s == pytest.approx(END_S)
    assert s.labelled_s == pytest.approx(3.0)
    assert s.view_s == pytest.approx(
        {"live": 2.1, "replay": 0.5, "other_view": 0.3, "unknown": 0.1}
    )
    assert s.cuts == {"hard": 3, "wipe": 1, "dissolve": 1}
    assert s.live_labelled_s == pytest.approx(2.1)
    assert s.state_s == pytest.approx(
        {"A": 0.7, "B": 0.2, "contested": 0.2, "loose": 0.4, "stopped": 0.3, "unknown": 0.3}
    )
    assert s.unsure_s == pytest.approx(0.3)
    assert summary(report, "belarus_01348").status == "not started"


def test_load_gives_typed_tables_sorted_by_window_and_time(tmp_path: Path, media) -> None:
    windows, views, possession = complete()
    folder = write_folder(tmp_path / "dev", windows, views[::-1], possession[::-1])
    videos, reg = media
    labels = ann.load(folder, video_root=videos, registry_dir=reg)
    v = labels.views
    assert list(v["window_id"]) == [W2] + [W1] * 6
    assert v.loc[v["window_id"] == W1, "start_s"].tolist() == [0.0, 1.0, 1.5, 2.0, 2.3, 2.4]
    assert v["start_s"].dtype == float and v["end_s"].dtype == float
    p = labels.possession
    assert len(p) == 9
    first = p.iloc[2]  # W1 sorts after W2's two rows
    assert (first["window_id"], first["state"], first["keeper"]) == (W1, "A", True)
    b = p[(p["window_id"] == W1) & (p["state"] == "B")].iloc[0]
    assert b["set_piece"] and b["in_flight"] and not b["keeper"] and not b["unsure"]
    assert b["flags"] == "set_piece;in_flight"
    w = labels.windows.set_index("window_id")
    assert w.loc[W1, "minutes_spent"] == 9.5
    assert w.loc[W1, "pass2_done"] == "2026-12-17"
    assert w.loc["belarus_01348", "pass1_done"] == ""


def test_a_folder_in_progress_passes_and_reports_how_far_it_is(tmp_path: Path, media) -> None:
    windows, views, possession = complete()
    for row in windows:
        if row["window_id"] == W1:
            row.update(pass1_done="", pass2_done="", team_a="", team_b="")
        if row["window_id"] == W2:
            row.update(pass2_done="")
    views = [r for r in views if r["window_id"] != W1 or float(r["end_s"]) <= 1.5]
    possession = [r for r in possession if r["window_id"] == W2 and r["state"] == "B"]
    report = check(write_folder(tmp_path / "dev", windows, views, possession), media)
    assert messages(report) == [] and messages(report, "warning") == []
    s1, s2 = summary(report, W1), summary(report, W2)
    assert s1.status == "pass 1 in progress" and s1.labelled_s == pytest.approx(1.5)
    assert s2.status == "pass 2 in progress"
    assert s2.live_labelled_s == pytest.approx(1.5) and s2.view_s["live"] == pytest.approx(3.0)
    text = ann.format_report(report)
    assert "pass 1 in progress" in text and "1.5 of 3.0 s" in text


def test_the_playable_end_is_the_last_decoded_frame_plus_one(tmp_path: Path) -> None:
    write_video(tmp_path / "v.mp4")
    assert ann.playable_end_s(tmp_path / "v.mp4") == pytest.approx(END_S)


# ---------------------------------------------------------------------------------------
# Rules broken one at a time


def _set(rows: Rows, window_id: str, start: str, **values: str) -> None:
    row = next(r for r in rows if r["window_id"] == window_id and r.get("start_s") == start)
    row.update(values)


def _drop(rows: Rows, window_id: str, start: str) -> None:
    rows.remove(next(r for r in rows if r["window_id"] == window_id and r["start_s"] == start))


def _window(rows: Rows, window_id: str, **values: str) -> None:
    next(r for r in rows if r["window_id"] == window_id).update(values)


def gap(w: Rows, v: Rows, p: Rows) -> None:
    _set(v, W1, "1.0", start_s="1.1")


def overlap(w: Rows, v: Rows, p: Rows) -> None:
    _set(v, W1, "1.0", start_s="0.9")


def misspelt_state(w: Rows, v: Rows, p: Rows) -> None:
    _set(p, W1, "0.4", state="Contested")


def across_a_view_boundary(w: Rows, v: Rows, p: Rows) -> None:
    _drop(p, W1, "1.0")
    _set(p, W1, "0.6", end_s="1.2")


def on_replay_time(w: Rows, v: Rows, p: Rows) -> None:
    p.append(poss(W1, "1.5", "2.0", "A"))


def live_left_uncovered(w: Rows, v: Rows, p: Rows) -> None:
    _drop(p, W1, "2.7")


def past_the_playable_end(w: Rows, v: Rows, p: Rows) -> None:
    _set(v, W1, "2.4", end_s="3.5")


def stops_short(w: Rows, v: Rows, p: Rows) -> None:
    _set(v, W2, "0", end_s="2")
    _set(p, W2, "1.5", end_s="2")


def unknown_column(w: Rows, v: Rows, p: Rows) -> None:
    for row in v:
        row["camera"] = "main"


def missing_column(w: Rows, v: Rows, p: Rows) -> None:
    for row in p:
        del row["flags"]


def duplicate_window(w: Rows, v: Rows, p: Rows) -> None:
    w.append(dict(w[0]))


def keeper_on_contested(w: Rows, v: Rows, p: Rows) -> None:
    _set(p, W1, "0.4", flags="keeper")


def outside_the_17(w: Rows, v: Rows, p: Rows) -> None:
    w.append(window_row("spain_00001", video=ann.DEV_WINDOWS[W1]))


def other_video(w: Rows, v: Rows, p: Rows) -> None:
    _window(w, W1, video=ann.DEV_WINDOWS[W2])


def unknown_flag(w: Rows, v: Rows, p: Rows) -> None:
    _set(p, W1, "0.6", flags="header")


def repeated_flag(w: Rows, v: Rows, p: Rows) -> None:
    _set(p, W1, "0.0", flags="keeper;keeper")


def unknown_view(w: Rows, v: Rows, p: Rows) -> None:
    _set(v, W1, "2.0", view="closeup")


def unknown_cut(w: Rows, v: Rows, p: Rows) -> None:
    _set(v, W1, "2.0", cut_at_start="fade")


def first_row_not_at_zero(w: Rows, v: Rows, p: Rows) -> None:
    _set(v, W2, "0", start_s="0.2")
    _set(p, W2, "0", start_s="0.2")


def first_row_with_a_cut(w: Rows, v: Rows, p: Rows) -> None:
    _set(v, W2, "0", cut_at_start="hard")


def empty_interval(w: Rows, v: Rows, p: Rows) -> None:
    _set(p, W1, "0.4", end_s="0.4")


def not_a_number(w: Rows, v: Rows, p: Rows) -> None:
    _set(p, W1, "0.4", end_s="0,6")


def possession_before_pass1(w: Rows, v: Rows, p: Rows) -> None:
    _window(w, W2, pass1_done="", pass2_done="")


def pass2_without_pass1(w: Rows, v: Rows, p: Rows) -> None:
    _window(w, W1, pass1_done="")


def bad_date(w: Rows, v: Rows, p: Rows) -> None:
    _window(w, W1, pass1_done="16.12.2026")


def bad_minutes(w: Rows, v: Rows, p: Rows) -> None:
    _window(w, W1, minutes_spent="-1")


def bad_direction(w: Rows, v: Rows, p: Rows) -> None:
    _window(w, W1, left_to_right="home")


def no_kits_after_pass2(w: Rows, v: Rows, p: Rows) -> None:
    _window(w, W1, team_b="")


def negative_start(w: Rows, v: Rows, p: Rows) -> None:
    _set(v, W2, "0", start_s="-0.5")


def possession_overlap(w: Rows, v: Rows, p: Rows) -> None:
    _set(p, W1, "0.4", start_s="0.3")


def views_of_an_unlisted_window(w: Rows, v: Rows, p: Rows) -> None:
    w.remove(next(r for r in w if r["window_id"] == W2))


BROKEN: list[tuple[Callable[[Rows, Rows, Rows], None], str, str]] = [
    (gap, "views.csv", "gap"),
    (overlap, "views.csv", "overlap"),
    (misspelt_state, "possession.csv", "state 'Contested'"),
    (across_a_view_boundary, "possession.csv", "view boundary"),
    (on_replay_time, "possession.csv", "replay"),
    (live_left_uncovered, "possession.csv", "not covered"),
    (past_the_playable_end, "views.csv", "past the playable end"),
    (stops_short, "views.csv", "short of the playable end"),
    (unknown_column, "views.csv", "unknown column"),
    (missing_column, "possession.csv", "missing column"),
    (duplicate_window, "windows.csv", "duplicate window_id"),
    (keeper_on_contested, "possession.csv", "keeper"),
    (outside_the_17, "windows.csv", "not one of the 17"),
    (other_video, "windows.csv", "differs from"),
    (unknown_flag, "possession.csv", "flag 'header'"),
    (repeated_flag, "possession.csv", "repeated"),
    (unknown_view, "views.csv", "view 'closeup'"),
    (unknown_cut, "views.csv", "cut_at_start 'fade'"),
    (first_row_not_at_zero, "views.csv", "not at 0"),
    (first_row_with_a_cut, "views.csv", "first row"),
    (empty_interval, "possession.csv", "below end_s"),
    (not_a_number, "possession.csv", "not a number"),
    (possession_before_pass1, "possession.csv", "pass1_done"),
    (pass2_without_pass1, "windows.csv", "pass2_done without pass1_done"),
    (bad_date, "windows.csv", "YYYY-MM-DD"),
    (bad_minutes, "windows.csv", "minutes_spent"),
    (bad_direction, "windows.csv", "left_to_right"),
    (no_kits_after_pass2, "windows.csv", "team_b"),
    (views_of_an_unlisted_window, "views.csv", "not in windows.csv"),
    (negative_start, "views.csv", "negative"),
    (possession_overlap, "possession.csv", "overlap"),
]


@pytest.mark.parametrize(("breaks", "file", "text"), BROKEN, ids=[b.__name__ for b, _, _ in BROKEN])
def test_each_broken_rule_fails_with_its_own_message(
    tmp_path: Path, media, breaks, file: str, text: str
) -> None:
    rows = complete()
    breaks(*rows)
    report = check(write_folder(tmp_path / "dev", *rows), media)
    assert not report.ok
    hits = [i for i in report.issues if i.severity == "error" and text in i.message]
    assert hits, messages(report)
    assert hits[0].file == file
    others = [m for m in messages(report) if text not in m]
    # One slip, one message; at most one true consequence beside it (possession on a
    # gap, live time past the end left uncovered, possession rows before pass1_done).
    assert len(others) <= 1, others


def test_an_error_names_its_line_counting_the_header_as_line_1(tmp_path: Path, media) -> None:
    rows = complete()
    misspelt_state(*rows)
    report = check(write_folder(tmp_path / "dev", *rows), media)
    issue = next(i for i in report.issues if "Contested" in i.message)
    assert (issue.line, issue.window_id) == (3, W1)  # header, then 0.0, then 0.4


def test_an_unregistered_video_fails(tmp_path: Path, media) -> None:
    videos, _ = media
    reg = tmp_path / "registry"
    write_registry(reg)
    footage = (reg / "footage.csv").read_text().replace(",streams,", ",elsewhere,")
    (reg / "footage.csv").write_text(footage)
    folder = write_folder(tmp_path / "dev", *complete())
    report = ann.check(folder, video_root=videos, registry_dir=reg)
    assert any("registry" in m for m in messages(report))


def test_a_missing_video_fails(tmp_path: Path, media) -> None:
    _, reg = media
    report = ann.check(
        write_folder(tmp_path / "dev", *complete()), video_root=tmp_path, registry_dir=reg
    )
    assert any("video not found" in m for m in messages(report))


def _as_semicolons(path: Path) -> None:
    """Rewrite a CSV as Numbers exports it under a decimal-comma region: semicolons, CRLF."""
    with path.open(newline="", encoding="utf8") as f:
        rows = list(csv.reader(f))
    with path.open("w", newline="", encoding="utf8") as f:
        csv.writer(f, delimiter=";", lineterminator="\r\n").writerows(rows)


def test_semicolon_files_pass_and_load_as_comma_files_do(tmp_path: Path, media) -> None:
    videos, reg = media
    windows, views, possession = complete()
    for row in views:
        row["notes"] = "wide, then close"  # a comma inside a field of a semicolon file
    commas = write_folder(tmp_path / "commas", windows, views, possession)
    semis = write_folder(tmp_path / "semis", windows, views, possession)
    for name in ("views.csv", "possession.csv"):
        _as_semicolons(semis / name)
    assert ";" in (semis / "views.csv").read_text().splitlines()[0]
    report = check(semis, media)
    assert report.issues == ()
    a = ann.load(commas, video_root=videos, registry_dir=reg)
    b = ann.load(semis, video_root=videos, registry_dir=reg)
    for name in ("windows", "views", "possession"):
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name))
    assert set(b.views["notes"]) == {"wide, then close"}


def test_a_semicolon_file_with_a_decimal_comma_fails(tmp_path: Path, media) -> None:
    windows, views, possession = complete()
    folder = write_folder(tmp_path / "dev", windows, views, possession)
    _as_semicolons(folder / "views.csv")
    text = (folder / "views.csv").read_text().replace(";1.5;", ";1,5;")
    (folder / "views.csv").write_text(text)
    assert any("'1,5' is not a number" in m for m in messages(check(folder, media)))


def test_a_header_of_one_field_names_the_separators(tmp_path: Path, media) -> None:
    folder = write_folder(tmp_path / "dev", *complete())
    text = (folder / "views.csv").read_text().replace(",", "\t")
    (folder / "views.csv").write_text(text)
    errors = messages(check(folder, media))
    assert any("one field" in m and "commas or semicolons" in m for m in errors), errors


def test_a_missing_file_fails(tmp_path: Path, media) -> None:
    folder = write_folder(tmp_path / "dev", *complete())
    (folder / "possession.csv").unlink()
    assert any("possession.csv" in m and "not found" in m for m in messages(check(folder, media)))


def test_warnings_do_not_fail_the_check(tmp_path: Path, media) -> None:
    windows, views, possession = complete()
    _set(views, W1, "1.0", cut_at_start="none")  # a needless split of one live view
    _set(views, W1, "1.5", cut_at_start="none")  # a replay without a cut
    _window(windows, W1, team_b="white shirts")  # team_a equals team_b
    windows.remove(next(r for r in windows if r["window_id"] == "belarus_01954"))
    _set(possession, W2, "1.5", flags="")
    _set(possession, W2, "1.5", state="B")  # same state and flags as the row before
    report = check(write_folder(tmp_path / "dev", windows, views, possession), media)
    assert report.ok, messages(report)
    warned = " | ".join(messages(report, "warning"))
    for text in ("same view", "replay without a cut", "team_a equals team_b", "same state"):
        assert text in warned
    assert "belarus_01954" in warned and "not started" in warned


def test_load_raises_listing_every_error(tmp_path: Path, media) -> None:
    rows = complete()
    gap(*rows)
    misspelt_state(*rows)
    videos, reg = media
    with pytest.raises(ann.AnnotationError) as err:
        ann.load(write_folder(tmp_path / "dev", *rows), video_root=videos, registry_dir=reg)
    assert "gap" in str(err.value) and "Contested" in str(err.value)


def test_without_videos_the_playable_end_is_not_checked(tmp_path: Path) -> None:
    rows = complete()
    past_the_playable_end(*rows)
    _set(rows[2], W1, "2.7", end_s="3.5")
    report = ann.check(write_folder(tmp_path / "dev", *rows))
    assert report.ok and not report.video_checked
    assert summary(report, W1).playable_end_s is None
    assert "not checked" in ann.format_report(report)


# ---------------------------------------------------------------------------------------
# The window list and the final segment


def test_the_window_list_equals_the_annotation_instructions() -> None:
    table = re.findall(
        r"^\| \d+ \| `([a-z0-9_]+)` \| `([^`]+)` \|", INSTRUCTIONS.read_text(), re.MULTILINE
    )
    assert len(table) == 17
    assert ann.DEV_WINDOWS == dict(table)


def test_the_development_check_refuses_a_final_folder(tmp_path: Path) -> None:
    folder = write_folder(tmp_path / "possession" / "final", *complete())
    for call in (ann.check, ann.load):
        with pytest.raises(ann.AnnotationError, match="final"):
            call(folder)


def _final_rows() -> tuple[Rows, Rows, Rows]:
    windows, views, possession = complete()
    windows = [
        r | {"window_id": "final_" + r["window_id"]} for r in windows if r["window_id"] == W1
    ]
    views = [r | {"window_id": "final_" + W1} for r in views if r["window_id"] == W1]
    possession = [r | {"window_id": "final_" + W1} for r in possession if r["window_id"] == W1]
    return windows, views, possession


def test_the_final_check_applies_the_rules_without_the_window_list(tmp_path: Path, media) -> None:
    videos, reg = media
    folder = write_folder(tmp_path / "final", *_final_rows())
    report = ann.check(folder, video_root=videos, registry_dir=reg, final=True)
    assert report.ok, messages(report)
    assert report.windows == ()  # no content of the final labels leaves the check
    assert report.rows == {"windows.csv": 1, "views.csv": 6, "possession.csv": 7}
    for name, digest in report.sha256.items():
        assert digest == hashlib.sha256((folder / name).read_bytes()).hexdigest()
    rows = _final_rows()
    _set(rows[1], "final_" + W1, "1.0", start_s="1.1")
    broken = ann.check(write_folder(tmp_path / "final2" / "final", *rows), final=True)
    assert any("gap" in m for m in messages(broken))
    labels = ann.load(folder, video_root=videos, registry_dir=reg, final=True)
    assert len(labels.possession) == 7


# ---------------------------------------------------------------------------------------
# Entry point


def _env(monkeypatch: pytest.MonkeyPatch, workspace: Path, media) -> None:
    videos, reg = media
    workspace.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("BFCV_WORKSPACE", str(workspace))
    monkeypatch.setenv("VIDEO_LOCAL_DIR", str(videos))
    write_registry(workspace / "data" / "registry")
    assert workspace_root() == workspace.resolve()


def test_main_checks_the_default_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, media
) -> None:
    from bfcv.engine import __main__ as engine_main

    ws = tmp_path / "ws"
    _env(monkeypatch, ws, media)
    write_folder(ws / ann.DEV_FOLDER, *complete())
    assert engine_main.main(["annotations"]) == 0
    out = capsys.readouterr().out
    assert W1 in out and "done" in out and "0 errors, 0 warnings" in out


def test_main_exits_1_on_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, media
) -> None:
    from bfcv.engine import __main__ as engine_main

    ws = tmp_path / "ws"
    _env(monkeypatch, ws, media)
    rows = complete()
    gap(*rows)
    write_folder(ws / "labels", *rows)
    assert engine_main.main(["annotations", "labels"]) == 1
    out = capsys.readouterr().out
    assert re.search(r"\b[1-9]\d* errors?\b", out)
    assert "views.csv line 3" in out and "gap" in out


def test_main_init_writes_templates_that_pass_as_not_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, media
) -> None:
    from bfcv.engine import __main__ as engine_main

    ws = tmp_path / "ws"
    _env(monkeypatch, ws, media)
    assert engine_main.main(["annotations", "--init"]) == 0
    folder = ws / ann.DEV_FOLDER
    with (folder / "windows.csv").open(newline="") as f:
        written = list(csv.DictReader(f))
    assert [r["window_id"] for r in written] == list(ann.DEV_WINDOWS)
    assert [r["video"] for r in written] == list(ann.DEV_WINDOWS.values())
    for name, columns in (("views.csv", VIEWS_COLUMNS), ("possession.csv", POSSESSION_COLUMNS)):
        assert (folder / name).read_text().strip() == ",".join(columns)
    report = check(folder, media)
    assert report.issues == ()
    assert {s.status for s in report.windows} == {"not started"}
    capsys.readouterr()
    assert engine_main.main(["annotations", "--init"]) == 2
    assert "exists" in capsys.readouterr().err


def test_main_refuses_a_final_folder_without_the_final_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, media
) -> None:
    from bfcv.engine import __main__ as engine_main

    ws = tmp_path / "ws"
    _env(monkeypatch, ws, media)
    write_folder(ws / ann.FINAL_FOLDER, *_final_rows())
    assert engine_main.main(["annotations", ann.FINAL_FOLDER]) == 2
    assert "--final" in capsys.readouterr().err


def test_main_final_prints_issues_counts_and_hashes_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, media
) -> None:
    from bfcv.engine import __main__ as engine_main

    ws = tmp_path / "ws"
    _env(monkeypatch, ws, media)
    folder = write_folder(ws / ann.FINAL_FOLDER, *_final_rows())
    assert engine_main.main(["annotations", "--final"]) == 0
    out = capsys.readouterr().out
    for name in ("windows.csv", "views.csv", "possession.csv"):
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() in out
    assert "7 rows" in out
    for word in ("live", "replay", "other_view", "contested", "loose", "stopped", "unsure"):
        assert word not in out
    assert not re.search(r"\d+\.\d+ s\b", out)  # no seconds of anything


def test_main_no_video_needs_no_video_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, media
) -> None:
    from bfcv.engine import __main__ as engine_main

    ws = tmp_path / "ws"
    _env(monkeypatch, ws, media)
    monkeypatch.delenv("VIDEO_LOCAL_DIR")
    write_folder(ws / ann.DEV_FOLDER, *complete())
    assert engine_main.main(["annotations", "--no-video"]) == 0
    assert "not checked" in capsys.readouterr().out
