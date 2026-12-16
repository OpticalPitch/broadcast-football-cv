"""Loader and validator of the owner's possession labels (``docs/plans/ACTIVE.md``,
step 2.3a, section 5.15; ``docs/possession-annotation.md``).

The owner labels each window with a video player and a spreadsheet: three CSV files,
``windows.csv``, ``views.csv`` and ``possession.csv`` (section 4 of the annotation
instructions), comma-separated or, as a spreadsheet exports them under a decimal-comma
region, semicolon-separated (decided per file from its header line). ``check`` reads
them, the videos' frame timestamps and the footage registry, and returns every issue
with its file, line and window, plus a summary per window. ``load`` returns the three
tables, typed and sorted, or raises ``AnnotationError`` listing every error; condition E
(step 2.3 part 2) calls it. Nothing here reads an engine output, renders a frame or
computes a score.

Errors make the check fail; warnings do not. Completeness (no gap to the end of the
video, every ``live`` second covered by possession rows) is required only once the
pass's date is set in ``windows.csv``; before that the summary gives how far the window
is labelled. The playable end of a video is its last decoded frame's presentation time
plus one frame (``bfcv.engine.ingest.decoded_timestamps_ms``), not the container header,
which the stream windows overstate (61 to 64 s for 60 s that play).

The final segment: development entry points refuse any folder with a path part named
``final``. ``final=True`` (step 2.6 only) applies the same rules without the 17-window
list, and its report holds no summary, only issues, row counts and SHA-256 per file, so
nothing about the final labels' content reaches development.

Core dependencies only.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from bfcv import registry
from bfcv.engine.ingest import decoded_timestamps_ms
from bfcv.engine.run import EngineError

DEV_FOLDER = "data/annotations/possession/dev"
FINAL_FOLDER = "data/annotations/possession/final"
FINAL_PART = "final"

WINDOWS_FILE = "windows.csv"
VIEWS_FILE = "views.csv"
POSSESSION_FILE = "possession.csv"
FILES = (WINDOWS_FILE, VIEWS_FILE, POSSESSION_FILE)
COLUMNS: Mapping[str, tuple[str, ...]] = {
    WINDOWS_FILE: (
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
    ),
    VIEWS_FILE: ("window_id", "start_s", "end_s", "view", "cut_at_start", "notes"),
    POSSESSION_FILE: ("window_id", "start_s", "end_s", "state", "flags", "notes"),
}
VIEWS = ("live", "replay", "other_view", "unknown")
CUTS = ("hard", "wipe", "dissolve", "none")
STATES = ("A", "B", "contested", "loose", "stopped", "unknown")
FLAGS = ("keeper", "set_piece", "in_flight", "unsure")
TEAMS = ("A", "B")
LIVE = "live"
NO_CUT = "none"

# Two boundaries closer than this are equal (times are typed by hand to 0.1 s or 0.04 s).
EPS_S = 1e-6
# How far the labels' end may differ from the playable end (the labelling precision).
END_TOLERANCE_S = 0.1

ERROR = "error"
WARNING = "warning"
REGISTRY = "registry"

# docs/possession-annotation.md section 2: window_id -> video relative to VIDEO_LOCAL_DIR.
DEV_WINDOWS: Mapping[str, str] = {
    f"{match}_{start}": f"streams/{match}__{key}/{match}__{key}__{start}.mp4"
    for match, key, start in (
        ("azerbaijan", "4Bovze2KgYI", "01527"),
        ("azerbaijan", "4Bovze2KgYI", "02214"),
        ("belarus", "z7fLsLa-coM", "01348"),
        ("belarus", "z7fLsLa-coM", "01954"),
        ("estonia", "qb_Ji_ala7Y", "01728"),
        ("estonia", "qb_Ji_ala7Y", "02505"),
        ("kazakhstan", "5pNlFTLv2aA", "01565"),
        ("kazakhstan", "5pNlFTLv2aA", "02269"),
        ("lithuania", "p1iFq0OPXHI", "01563"),
        ("lithuania", "p1iFq0OPXHI", "02267"),
        ("npl_vic", "HbeU2pQQuas", "01825"),
        ("npl_vic", "HbeU2pQQuas", "02647"),
        ("npl_vic", "HbeU2pQQuas", "03469"),
        ("serbia2", "CYXJ0G86eXU", "01609"),
        ("serbia2", "CYXJ0G86eXU", "02333"),
        ("venezuela", "SKFKw65sr-k", "01542"),
        ("venezuela", "SKFKw65sr-k", "02236"),
    )
}

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class AnnotationError(EngineError):
    """Labels that cannot be read, or a folder this entry point may not read."""


@dataclass(frozen=True)
class Issue:
    """One problem of the labels.

    Attributes:
        severity: ``ERROR`` (the check fails) or ``WARNING``.
        file: the file it is in (``windows.csv``, ...), or ``registry``.
        line: its line, the header being line 1; None for a window-wide issue.
        window_id: the window, if the issue belongs to one.
        message: what is wrong.
    """

    severity: str
    file: str
    line: int | None
    window_id: str | None
    message: str

    def __str__(self) -> str:
        where = self.file + (f" line {self.line}" if self.line is not None else "")
        window = f" [{self.window_id}]" if self.window_id else ""
        return f"{self.severity} {where}{window}: {self.message}"


@dataclass(frozen=True)
class WindowSummary:
    """How far one window is labelled and what its labels hold (development only).

    Attributes:
        window_id: the window.
        pass1_done, pass2_done: the dates in ``windows.csv`` (empty if not set).
        playable_end_s: the video's playable end; None when videos were not checked.
        labelled_s: seconds covered by valid ``views.csv`` rows.
        view_s: seconds per view value.
        cuts: number of rows per ``cut_at_start`` kind other than ``none``.
        live_labelled_s: seconds covered by valid ``possession.csv`` rows.
        state_s: seconds per possession state.
        unsure_s: seconds of possession rows flagged ``unsure``.
        status: ``not started``, ``pass 1 in progress``, ``pass 1 done``,
            ``pass 2 in progress`` or ``done``.
    """

    window_id: str
    pass1_done: str
    pass2_done: str
    playable_end_s: float | None
    labelled_s: float
    view_s: Mapping[str, float]
    cuts: Mapping[str, int]
    live_labelled_s: float
    state_s: Mapping[str, float]
    unsure_s: float
    status: str


@dataclass(frozen=True)
class Report:
    """The result of ``check``.

    Attributes:
        folder: the folder checked.
        final: whether it was checked as the final segment.
        video_checked: whether the videos, their registry rows and playable ends were
            checked.
        issues: errors first, then warnings; each by file and line.
        windows: one summary per window; empty for the final segment.
        rows: data rows per file.
        sha256: SHA-256 per file (empty for a missing file).
    """

    folder: Path
    final: bool
    video_checked: bool
    issues: tuple[Issue, ...]
    windows: tuple[WindowSummary, ...]
    rows: Mapping[str, int]
    sha256: Mapping[str, str]

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == ERROR)

    @property
    def warnings(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == WARNING)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class Annotations:
    """The three tables, typed and sorted by window and time.

    ``windows``: the columns of ``windows.csv`` as text, ``minutes_spent`` a float (NaN
    when empty). ``views``: ``start_s`` and ``end_s`` floats. ``possession``: the same,
    ``flags`` as written (semicolon-separated) and one boolean column per flag.
    """

    windows: pd.DataFrame
    views: pd.DataFrame
    possession: pd.DataFrame


# ---------------------------------------------------------------------------------------
# Reading


@dataclass
class _Table:
    name: str
    rows: list[tuple[int, dict[str, str]]] = field(default_factory=list)
    usable: bool = False
    sha256: str = ""


@dataclass(frozen=True)
class _Window:
    line: int
    values: Mapping[str, str]

    @property
    def pass1(self) -> str:
        return self.values["pass1_done"]

    @property
    def pass2(self) -> str:
        return self.values["pass2_done"]


@dataclass(frozen=True)
class _Interval:
    line: int
    start: float
    end: float
    label: str  # view or state
    values: Mapping[str, str]
    flags: tuple[str, ...] = ()
    label_ok: bool = True


class _Issues:
    def __init__(self) -> None:
        self.items: list[Issue] = []

    def error(self, file: str, line: int | None, window: str | None, message: str) -> None:
        self.items.append(Issue(ERROR, file, line, window, message))

    def warn(self, file: str, line: int | None, window: str | None, message: str) -> None:
        self.items.append(Issue(WARNING, file, line, window, message))

    def sorted(self) -> tuple[Issue, ...]:
        rank = {name: k for k, name in enumerate(FILES)}

        def key(i: Issue) -> tuple[int, int, float]:
            line = math.inf if i.line is None else float(i.line)
            return (i.severity != ERROR, rank.get(i.file, len(FILES)), line)

        return tuple(sorted(self.items, key=key))


def _read(folder: Path, name: str, issues: _Issues) -> _Table:
    table = _Table(name)
    path = folder / name
    if not path.is_file():
        issues.error(name, None, None, f"file not found: {path}")
        return table
    data = path.read_bytes()
    table.sha256 = hashlib.sha256(data).hexdigest()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as err:
        issues.error(name, None, None, f"not UTF-8: {err}")
        return table
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=_delimiter(text))
    header = [h.strip() for h in next(reader, [])]
    if not header:
        issues.error(name, 1, None, "no header row")
        return table
    if len(header) == 1:
        issues.error(
            name, 1, None, "the header is one field: separate the fields with commas or semicolons"
        )
        return table
    columns = COLUMNS[name]
    missing = [c for c in columns if c not in header]
    unknown = [c for c in header if c not in columns]
    repeated = sorted({c for c in header if header.count(c) > 1})
    if missing:
        issues.error(name, 1, None, f"missing column(s) {missing}; the rows are not read")
    if unknown:
        issues.error(name, 1, None, f"unknown column(s) {unknown}; columns are {list(columns)}")
    if repeated:
        issues.error(name, 1, None, f"repeated column(s) {repeated}; the rows are not read")
    table.usable = not missing and not repeated
    for record in reader:
        line = reader.line_num
        if not any(cell.strip() for cell in record):
            continue
        if len(record) != len(header):
            issues.error(name, line, None, f"{len(record)} fields, the header has {len(header)}")
            continue
        if table.usable:
            values = dict(zip(header, (cell.strip() for cell in record), strict=True))
            table.rows.append((line, {c: values[c] for c in columns}))
        else:
            table.rows.append((line, {}))
    return table


def _delimiter(text: str) -> str:
    """``;`` if the header line has a semicolon and no comma (a spreadsheet exporting
    under a decimal-comma region), else ``,``."""
    first = text.split("\n", 1)[0]
    return ";" if ";" in first and "," not in first else ","


def _seconds(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _s(x: float) -> str:
    return f"{x:g}"


# ---------------------------------------------------------------------------------------
# windows.csv


def _check_windows(
    table: _Table,
    final: bool,
    video_root: Path | None,
    reg: registry.Registry | None,
    issues: _Issues,
) -> dict[str, _Window]:
    name = WINDOWS_FILE
    windows: dict[str, _Window] = {}
    for line, v in table.rows if table.usable else ():
        wid = v["window_id"]
        if not wid:
            issues.error(name, line, None, "window_id is empty")
            continue
        if wid in windows:
            issues.error(
                name, line, wid, f"duplicate window_id {wid!r} (first on line {windows[wid].line})"
            )
            continue
        windows[wid] = _Window(line, v)
        if not final:
            if wid not in DEV_WINDOWS:
                issues.error(
                    name,
                    line,
                    wid,
                    f"window_id {wid!r} is not one of the 17 development windows of "
                    "docs/possession-annotation.md section 2",
                )
            elif v["video"] != DEV_WINDOWS[wid]:
                issues.error(
                    name,
                    line,
                    wid,
                    f"video {v['video']!r} differs from the annotation instructions: "
                    f"{DEV_WINDOWS[wid]!r}",
                )
        if v["left_to_right"] not in (*TEAMS, ""):
            issues.error(
                name, line, wid, f"left_to_right {v['left_to_right']!r} must be A, B or empty"
            )
        for col in ("pass1_done", "pass2_done"):
            if v[col] and not _is_date(v[col]):
                issues.error(name, line, wid, f"{col} {v[col]!r} is not a date YYYY-MM-DD")
        if v["pass2_done"] and not v["pass1_done"]:
            issues.error(name, line, wid, "pass2_done without pass1_done")
        minutes = v["minutes_spent"]
        if minutes and ((m := _seconds(minutes)) is None or m < 0):
            issues.error(
                name,
                line,
                wid,
                f"minutes_spent {minutes!r} must be empty or a number of at least 0",
            )
        if v["pass2_done"]:
            for col in ("team_a", "team_b"):
                if not v[col]:
                    issues.error(
                        name,
                        line,
                        wid,
                        f"{col} is empty although pass2_done is set; A and B are undefined "
                        "without the kits",
                    )
        if v["team_a"] and v["team_a"] == v["team_b"]:
            issues.warn(name, line, wid, "team_a equals team_b")
        _check_video(line, wid, v["video"], video_root, reg, issues)
    if not final and table.usable:
        for wid in DEV_WINDOWS:
            if wid not in windows:
                issues.warn(name, None, wid, f"window {wid} is not in windows.csv: not started")
    return windows


def _relative(video: str) -> bool:
    rel = PurePosixPath(video)
    return bool(video) and not rel.is_absolute() and ".." not in rel.parts


def _is_date(text: str) -> bool:
    if not _DATE.match(text):
        return False
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _check_video(
    line: int,
    wid: str,
    video: str,
    video_root: Path | None,
    reg: registry.Registry | None,
    issues: _Issues,
) -> None:
    name = WINDOWS_FILE
    if not video:
        issues.error(name, line, wid, "video is empty")
        return
    if not _relative(video):
        issues.error(name, line, wid, f"video {video!r} must be relative without '..'")
        return
    rel = PurePosixPath(video)
    if video_root is None:
        return
    path = video_root / rel
    if not path.is_file():
        issues.error(name, line, wid, f"video not found: {path}")
        return
    if reg is None:
        return
    try:
        registry.require_analysis(registry.footage_for(path, video_root, reg))
    except registry.RegistryError as err:
        issues.error(name, line, wid, str(err))


def playable_end_s(path: Path) -> float:
    """The last decoded frame's presentation time plus one frame, in seconds.

    Raises:
        EngineError: if the file cannot be decoded or holds fewer than two frames.
    """
    stamps = decoded_timestamps_ms(path)
    if len(stamps) < 2:
        raise EngineError(f"{path}: fewer than two frames decoded")
    step = float(np.median(np.diff(stamps)))
    return (float(stamps[-1]) + step) / 1000.0


# ---------------------------------------------------------------------------------------
# views.csv and possession.csv


def _intervals(
    table: _Table, label_col: str, choices: Sequence[str], issues: _Issues
) -> tuple[dict[str, list[_Interval]], set[str]]:
    """Rows with valid times per window, sorted by start, and the windows that lost a row
    to invalid times (their sequence checks would only repeat that error); value errors
    reported."""
    name = table.name
    out: dict[str, list[_Interval]] = {}
    broken: set[str] = set()
    for line, v in table.rows if table.usable else ():
        wid = v["window_id"] or None
        if wid is None:
            issues.error(name, line, None, "window_id is empty")
            continue
        label = v[label_col]
        label_ok = label in choices
        if not label_ok:
            issues.error(name, line, wid, f"{label_col} {label!r} is not one of {list(choices)}")
        flags: tuple[str, ...] = ()
        if name == VIEWS_FILE:
            cut = v["cut_at_start"]
            if cut not in CUTS:
                issues.error(name, line, wid, f"cut_at_start {cut!r} is not one of {list(CUTS)}")
        else:
            flags = _flags(line, wid, v["flags"], issues)
            if "keeper" in flags and label_ok and label not in TEAMS:
                issues.error(name, line, wid, f"flag keeper on state {label!r}; only on A or B")
        start, end = _seconds(v["start_s"]), _seconds(v["end_s"])
        bad = False
        for col, value in (("start_s", start), ("end_s", end)):
            if value is None:
                issues.error(name, line, wid, f"{col} {v[col]!r} is not a number")
                bad = True
        if bad:
            broken.add(wid)
            continue
        assert start is not None and end is not None
        if start < 0:
            issues.error(name, line, wid, f"start_s {_s(start)} is negative")
            broken.add(wid)
            continue
        if not start < end - EPS_S:
            issues.error(name, line, wid, f"start_s {_s(start)} is not below end_s {_s(end)}")
            broken.add(wid)
            continue
        out.setdefault(wid, []).append(_Interval(line, start, end, label, v, flags, label_ok))
    for rows in out.values():
        rows.sort(key=lambda r: (r.start, r.line))
    return out, broken


def _flags(line: int, wid: str, text: str, issues: _Issues) -> tuple[str, ...]:
    if not text:
        return ()
    out: list[str] = []
    for piece in (p.strip() for p in text.split(";")):
        if piece not in FLAGS:
            issues.error(POSSESSION_FILE, line, wid, f"flag {piece!r} is not one of {list(FLAGS)}")
        elif piece in out:
            issues.error(POSSESSION_FILE, line, wid, f"flag {piece!r} repeated")
        else:
            out.append(piece)
    return tuple(out)


def _check_order(
    name: str, wid: str, rows: Sequence[_Interval], issues: _Issues, gaps: bool = False
) -> None:
    for prev, nxt in zip(rows, rows[1:], strict=False):
        if gaps and nxt.start > prev.end + EPS_S:
            issues.error(
                name,
                nxt.line,
                wid,
                f"gap from {_s(prev.end)} to {_s(nxt.start)} s after line {prev.line}",
            )
        elif nxt.start < prev.end - EPS_S:
            issues.error(
                name,
                nxt.line,
                wid,
                f"overlap: starts at {_s(nxt.start)} s, before line {prev.line} ends at "
                f"{_s(prev.end)} s",
            )


def _check_views(
    wid: str,
    rows: Sequence[_Interval],
    window: _Window | None,
    end_s: float | None,
    whole: bool,
    issues: _Issues,
) -> None:
    """``whole``: no row of the window was dropped for invalid times, so its start, gaps
    and end can be judged."""
    name = VIEWS_FILE
    first = rows[0]
    if whole and abs(first.start) > EPS_S:
        issues.error(
            name, first.line, wid, f"the first row starts at {_s(first.start)} s, not at 0"
        )
    if first.values["cut_at_start"] not in ("", NO_CUT) and first.values["cut_at_start"] in CUTS:
        issues.error(
            name,
            first.line,
            wid,
            f"the first row of a window has cut_at_start {first.values['cut_at_start']!r}; "
            "it must be 'none'",
        )
    _check_order(name, wid, rows, issues, gaps=whole)
    for prev, nxt in zip(rows, rows[1:], strict=False):
        no_cut = nxt.values["cut_at_start"] == NO_CUT
        if no_cut and abs(nxt.start - prev.end) <= EPS_S and nxt.label == prev.label:
            issues.warn(
                name,
                nxt.line,
                wid,
                f"same view {nxt.label!r} as line {prev.line} and no cut: a needless split",
            )
        if no_cut and nxt.label == "replay":
            issues.warn(name, nxt.line, wid, "a replay without a cut (cut_at_start none)")
    if end_s is None:
        return
    for row in rows:
        if row.end > end_s + END_TOLERANCE_S + EPS_S:
            issues.error(
                name,
                row.line,
                wid,
                f"ends at {_s(row.end)} s, past the playable end {end_s:.3f} s",
            )
    last = max(r.end for r in rows)
    if whole and window is not None and window.pass1 and last < end_s - END_TOLERANCE_S - EPS_S:
        issues.error(
            name,
            None,
            wid,
            f"pass1_done is set, but the rows stop at {_s(last)} s, short of the playable end "
            f"{end_s:.3f} s",
        )


def _check_possession(
    wid: str,
    rows: Sequence[_Interval],
    views: Sequence[_Interval] | None,
    window: _Window | None,
    whole: bool,
    issues: _Issues,
) -> None:
    """``views``: the window's view rows, None if they cannot be trusted (then only the
    order is checked); ``whole``: no possession row was dropped for invalid times."""
    name = POSSESSION_FILE
    _check_order(name, wid, rows, issues)
    if views is None:
        return
    inside: list[int | None] = []
    for row in rows:
        k = next(
            (k for k, v in enumerate(views) if v.start - EPS_S <= row.start < v.end - EPS_S),
            None,
        )
        inside.append(None)
        if k is None:
            issues.error(
                name, row.line, wid, f"starts at {_s(row.start)} s, outside every row of views.csv"
            )
            continue
        v = views[k]
        if not v.label_ok:
            continue  # its view is already an error
        if v.label != LIVE:
            issues.error(
                name,
                row.line,
                wid,
                f"lies on {v.label} time ({_s(v.start)} to {_s(v.end)} s, views.csv line "
                f"{v.line}); possession is labelled on live time only",
            )
        elif row.end > v.end + EPS_S:
            issues.error(
                name,
                row.line,
                wid,
                f"crosses a view boundary at {_s(v.end)} s (views.csv line {v.line}); a "
                "possession row lies inside one live row",
            )
        else:
            inside[-1] = k
    for (prev, kp), (nxt, kn) in zip(
        zip(rows, inside, strict=True), list(zip(rows, inside, strict=True))[1:], strict=False
    ):
        if (
            kp is not None
            and kp == kn
            and abs(nxt.start - prev.end) <= EPS_S
            and (nxt.label, nxt.flags) == (prev.label, prev.flags)
        ):
            issues.warn(name, nxt.line, wid, f"same state and flags as line {prev.line}")
    if window is None or not window.pass2 or not whole:
        return
    for v in views:
        if v.label != LIVE:
            continue
        for a, b in _uncovered(v.start, v.end, rows):
            issues.error(
                name,
                None,
                wid,
                f"pass2_done is set, but live time {_s(a)} to {_s(b)} s is not covered "
                f"(views.csv line {v.line})",
            )


def _uncovered(start: float, end: float, rows: Sequence[_Interval]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    at = start
    for r in sorted(rows, key=lambda r: r.start):
        if r.end <= at + EPS_S or r.start >= end - EPS_S:
            continue
        if r.start > at + EPS_S:
            out.append((at, r.start))
        at = max(at, r.end)
    if at < end - EPS_S:
        out.append((at, end))
    return out


# ---------------------------------------------------------------------------------------
# Check and load


@dataclass(frozen=True)
class _Parsed:
    report: Report
    windows: dict[str, _Window]
    views: dict[str, list[_Interval]]
    possession: dict[str, list[_Interval]]


def _refuse_final(folder: Path) -> None:
    parts = set(folder.parts) | set(folder.resolve().parts)
    if FINAL_PART in parts:
        raise AnnotationError(
            f"{folder} has a path part named {FINAL_PART!r}: the final segment's labels; "
            "development code never reads them (use --final, step 2.6 only)"
        )


def _parse(
    folder: Path, video_root: Path | None, registry_dir: Path | None, final: bool
) -> _Parsed:
    folder = Path(folder)
    if not final:
        _refuse_final(folder)
    if (video_root is None) != (registry_dir is None):
        raise AnnotationError("video_root and registry_dir are given together or not at all")
    issues = _Issues()
    tables = {name: _read(folder, name, issues) for name in FILES}
    reg = None
    if registry_dir is not None:
        try:
            reg = registry.load_registry(registry_dir)
        except registry.RegistryError as err:
            issues.error(REGISTRY, None, None, str(err))
    windows = _check_windows(tables[WINDOWS_FILE], final, video_root, reg, issues)
    views, views_broken = _intervals(tables[VIEWS_FILE], "view", VIEWS, issues)
    possession, possession_broken = _intervals(tables[POSSESSION_FILE], "state", STATES, issues)
    views_ok = tables[VIEWS_FILE].usable
    known = tables[WINDOWS_FILE].usable

    ends: dict[str, float] = {}
    if video_root is not None:
        for wid, w in windows.items():
            if not _relative(w.values["video"]):
                continue
            path = video_root / w.values["video"]
            if not (w.pass1 or wid in views or wid in views_broken) or not path.is_file():
                continue
            try:
                ends[wid] = playable_end_s(path)
            except EngineError as err:
                issues.error(WINDOWS_FILE, w.line, wid, f"playable end: {err}")

    for name, groups in ((VIEWS_FILE, views), (POSSESSION_FILE, possession)):
        for wid, rows in groups.items():
            if known and wid not in windows:
                issues.error(
                    name, rows[0].line, wid, f"{len(rows)} rows of a window not in windows.csv"
                )
    for wid, rows in views.items():
        whole = wid not in views_broken
        _check_views(wid, rows, windows.get(wid), ends.get(wid), whole, issues)
    for wid, rows in possession.items():
        window = windows.get(wid)
        if window is not None and not window.pass1:
            issues.error(
                POSSESSION_FILE,
                rows[0].line,
                wid,
                f"{len(rows)} rows, but pass1_done is empty: finish the views first",
            )
        trusted = views_ok and wid not in views_broken
        usable_views = views.get(wid, []) if trusted else None
        whole = wid not in possession_broken
        _check_possession(wid, rows, usable_views, window, whole, issues)
    if known and views_ok and tables[POSSESSION_FILE].usable:
        for wid, w in windows.items():
            if w.pass1 and wid not in views and wid not in views_broken:
                issues.error(VIEWS_FILE, None, wid, "pass1_done is set, but the window has no row")
            if w.pass2 and wid not in views_broken and wid not in possession_broken:
                for v in views.get(wid, []):
                    if v.label == LIVE and wid not in possession:
                        issues.error(
                            POSSESSION_FILE,
                            None,
                            wid,
                            f"pass2_done is set, but live time {_s(v.start)} to {_s(v.end)} s "
                            f"is not covered (views.csv line {v.line})",
                        )

    summaries: tuple[WindowSummary, ...] = ()
    if not final:
        order = [w for w in DEV_WINDOWS] + [w for w in windows if w not in DEV_WINDOWS]
        summaries = tuple(
            _summary(
                wid, windows.get(wid), views.get(wid, []), possession.get(wid, []), ends.get(wid)
            )
            for wid in order
        )
    report = Report(
        folder=folder,
        final=final,
        video_checked=video_root is not None,
        issues=issues.sorted(),
        windows=summaries,
        rows={name: len(t.rows) for name, t in tables.items()},
        sha256={name: t.sha256 for name, t in tables.items()},
    )
    return _Parsed(report, windows, views, possession)


def _summary(
    wid: str,
    window: _Window | None,
    views: Sequence[_Interval],
    possession: Sequence[_Interval],
    end_s: float | None,
) -> WindowSummary:
    view_s = dict.fromkeys(VIEWS, 0.0)
    cuts: dict[str, int] = {}
    for v in views:
        if v.label_ok:
            view_s[v.label] += v.end - v.start
        cut = v.values["cut_at_start"]
        if cut in CUTS and cut != NO_CUT:
            cuts[cut] = cuts.get(cut, 0) + 1
    state_s = dict.fromkeys(STATES, 0.0)
    for p in possession:
        if p.label_ok:
            state_s[p.label] += p.end - p.start
    pass1 = window.pass1 if window else ""
    pass2 = window.pass2 if window else ""
    if pass2:
        status = "done"
    elif pass1:
        status = "pass 2 in progress" if possession else "pass 1 done"
    elif views:
        status = "pass 1 in progress"
    else:
        status = "not started"
    return WindowSummary(
        window_id=wid,
        pass1_done=pass1,
        pass2_done=pass2,
        playable_end_s=end_s,
        labelled_s=sum(v.end - v.start for v in views),
        view_s=view_s,
        cuts=cuts,
        live_labelled_s=sum(p.end - p.start for p in possession),
        state_s=state_s,
        unsure_s=sum(p.end - p.start for p in possession if "unsure" in p.flags),
        status=status,
    )


def check(
    folder: Path,
    video_root: Path | None = None,
    registry_dir: Path | None = None,
    *,
    final: bool = False,
) -> Report:
    """Check the three files in ``folder``.

    Args:
        folder: the folder of ``windows.csv``, ``views.csv`` and ``possession.csv``.
        video_root: the directory ``VIDEO_LOCAL_DIR`` names; with ``registry_dir`` it
            turns on the video checks (file, registry row, playable end). None skips them.
        registry_dir: the footage registry's folder.
        final: check the final segment (step 2.6 only): no 17-window list, no summary.

    Raises:
        AnnotationError: if ``folder`` has a path part named ``final`` and ``final`` is
            False, or only one of ``video_root`` and ``registry_dir`` is given.
    """
    return _parse(Path(folder), video_root, registry_dir, final).report


def load(
    folder: Path,
    video_root: Path | None = None,
    registry_dir: Path | None = None,
    *,
    final: bool = False,
) -> Annotations:
    """The three tables of ``folder``, checked as by ``check``.

    Raises:
        AnnotationError: if the check finds an error (all of them are listed), or as
            ``check``.
    """
    parsed = _parse(Path(folder), video_root, registry_dir, final)
    errors = parsed.report.errors
    if errors:
        lines = "\n".join(f"  {i}" for i in errors)
        raise AnnotationError(f"{len(errors)} error(s) in {folder}:\n{lines}")
    windows = pd.DataFrame(
        [dict(w.values) for w in parsed.windows.values()], columns=list(COLUMNS[WINDOWS_FILE])
    )
    windows["minutes_spent"] = [_seconds(m) if m else math.nan for m in windows["minutes_spent"]]
    windows["minutes_spent"] = windows["minutes_spent"].astype(float)
    views = _frame(parsed.views, VIEWS_FILE)
    possession = _frame(parsed.possession, POSSESSION_FILE)
    for flag in FLAGS:
        possession[flag] = [flag in f.split(";") for f in possession["flags"]]
    return Annotations(
        windows=windows.sort_values("window_id", kind="stable").reset_index(drop=True),
        views=views,
        possession=possession,
    )


def _frame(groups: Mapping[str, list[_Interval]], name: str) -> pd.DataFrame:
    columns = list(COLUMNS[name])
    rows = []
    for rows_of in groups.values():
        for r in rows_of:
            row = dict(r.values)
            row["start_s"], row["end_s"] = r.start, r.end
            if name == POSSESSION_FILE:
                row["flags"] = ";".join(r.flags)
            rows.append(row)
    out = pd.DataFrame(rows, columns=columns)
    out[["start_s", "end_s"]] = out[["start_s", "end_s"]].astype(float)
    return out.sort_values(["window_id", "start_s"], kind="stable").reset_index(drop=True)


def init_folder(folder: Path, *, final: bool = False) -> list[Path]:
    """Write the three files with their header rows; for development, ``windows.csv``
    with the 17 ``window_id``s and videos filled in.

    Raises:
        AnnotationError: if any of the three files exists, or (development) the folder
            is a final one.
    """
    folder = Path(folder)
    if not final:
        _refuse_final(folder)
    existing = [folder / n for n in FILES if (folder / n).exists()]
    if existing:
        raise AnnotationError(
            f"{existing[0]} exists; --init writes only into a folder without the three files"
        )
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name in FILES:
        path = folder / name
        with path.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS[name], lineterminator="\n")
            writer.writeheader()
            if name == WINDOWS_FILE and not final:
                for wid, video in DEV_WINDOWS.items():
                    writer.writerow({"window_id": wid, "video": video})
        written.append(path)
    return written


# ---------------------------------------------------------------------------------------
# Report text


def format_report(report: Report) -> str:
    """The report as printed by ``python -m bfcv.engine annotations``. For the final
    segment: issues, row counts and hashes only."""
    lines = [f"annotations{' (final segment)' if report.final else ''}: {report.folder}"]
    lines.append(
        "videos: files, registry rows and playable ends checked"
        if report.video_checked
        else "videos: not checked (--no-video): video files, registry rows and playable ends"
    )
    if report.final:
        for name in FILES:
            digest = report.sha256.get(name) or "-"
            lines.append(f"{name}: {report.rows.get(name, 0)} rows, sha256 {digest}")
    for s in report.windows:
        lines.append(
            f"{s.window_id:<18} {s.status:<18} pass 1 {s.pass1_done or '-'}, "
            f"pass 2 {s.pass2_done or '-'}"
        )
        if s.status == "not started":
            continue
        end = "?" if s.playable_end_s is None else f"{s.playable_end_s:.1f}"
        views = ", ".join(f"{k} {v:.1f}" for k, v in s.view_s.items())
        cuts = ", ".join(f"{k} {n}" for k, n in s.cuts.items()) or "none"
        lines.append(f"    views {s.labelled_s:.1f} of {end} s: {views}; cuts: {cuts}")
        if s.pass1_done:
            states = ", ".join(f"{k} {v:.1f}" for k, v in s.state_s.items())
            lines.append(
                f"    possession {s.live_labelled_s:.1f} of {s.view_s[LIVE]:.1f} s live: "
                f"{states}; unsure {s.unsure_s:.1f}"
            )
    n_err, n_warn = len(report.errors), len(report.warnings)
    lines.append(
        f"issues: {n_err} error{'s' * (n_err != 1)}, {n_warn} warning{'s' * (n_warn != 1)}"
    )
    lines.extend(f"  {i}" for i in report.issues)
    return "\n".join(lines)
