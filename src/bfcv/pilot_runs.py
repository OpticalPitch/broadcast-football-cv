"""The product commands: ``bfcv run``, ``teams``, ``lines``, ``eval`` and ``render`` on a
parsed config.

``bfcv run`` of a ``team_review`` config (pre-labels per set piece), ``bfcv teams`` (the
analyst's check), ``bfcv lines`` (its calibration against the painted lines), ``bfcv eval``
of a ``team_review`` config (SoccerTrack v2 only: needs GSR), ``bfcv run`` of a
``pilot_report`` config, ``bfcv run`` of a ``corner_briefing`` config, and ``bfcv render``.
Every path in a config is relative to the ``workspace`` passed in (``bfcv.workspace``),
never to the source tree.

This is the command layer: the work is done by ``bfcv.pilot`` (library functions that
return data and raise ``PilotError``); here it is printed, errors become exit code 1, and
the analyst's windows run (audit 2026-12-02, Phase 1 part B). ``bfcv.cli`` parses the
arguments and the config.

This module is product code: it imports no research module (``bfcv.detection``,
``bfcv.touch``, ``bfcv.lines``, ``bfcv.pipeline``, ``bfcv.calibration``), which
``tests/test_import_firewall.py`` checks.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import pandas as pd

from bfcv.eval.results import results_table, write_results
from bfcv.pilot import PilotError
from bfcv.pilot.briefing import CornerBriefingConfig, make_briefing
from bfcv.pilot.camera import LINE_CHECK_FILE, check_saved_lines, review_arm
from bfcv.pilot.evaluation import review_scores
from bfcv.pilot.prelabels import make_prelabels
from bfcv.pilot.report import make_report, print_report_pdf, write_demo_page, write_report_html
from bfcv.pilot_report import PilotReportConfig
from bfcv.team_review import TeamReviewConfig
from bfcv.video import probe, video_root
from bfcv.workspace import code_revision


def _failed(command: str, e: Exception) -> int:
    print(f"bfcv {command}: {e}", file=sys.stderr)
    return 1


def run_team_review(cfg: TeamReviewConfig, workspace: Path) -> int:
    """Step 9, ``bfcv run``: pre-labels and frames for every set piece of the match."""
    try:
        run = make_prelabels(cfg, workspace)
    except PilotError as e:
        return _failed("run", e)
    print(f"wrote: {cfg.prelabels} and frames/ ({len(run.set_pieces)} set pieces); "
          f"check them with `bfcv teams {cfg.name}`")  # fmt: skip
    return 0


def lock_kicks(cfg: TeamReviewConfig, workspace: Path) -> int:
    """W1: the analyst steps from each typed kick time to the kick's own frame and locks
    it (``bfcv teams`` before ``bfcv run``, when the config has ``kick_frames``)."""
    from bfcv import team_review as tr

    assert cfg.kicks is not None and cfg.kick_frames is not None
    try:
        match = video_root(workspace / ".env") / cfg.match_dir
    except RuntimeError as e:
        print(f"bfcv teams: {e}", file=sys.stderr)
        return 1
    videos = {h.name: match / h.video for h in cfg.halves}
    infos = {name: probe(v) for name, v in videos.items()}
    rates = {i.fps for i in infos.values()}
    if len(rates) != 1:
        print(f"bfcv teams: the halves differ in frame rate {sorted(rates)}", file=sys.stderr)
        return 1
    fps = rates.pop()
    kicks = [k for name in videos
             for k in tr.typed_kicks(workspace / cfg.kicks, name, fps, cfg.kinds)]  # fmt: skip
    path = workspace / cfg.kick_frames
    try:
        session = tr.KickSession.start(
            kicks, fps, {n: i.n_frames for n, i in infos.items()}, tr.load_session_file(path)
        )
    except ValueError as e:
        print(f"bfcv teams: {e}", file=sys.stderr)
        return 1
    print(f"{cfg.match}: {len(session.locked)} of {len(kicks)} kick frames locked so far")
    reader = tr.KickFrames(videos)
    try:
        finished = tr.run_kick_window(
            session, reader.image, cfg.display, lambda s: tr.save_session_file(path, s), cfg.match
        )
    finally:
        reader.close()
    print(f"{cfg.match}: {len(session.locked)} of {len(kicks)} locked -> {cfg.kick_frames}"
          + ("" if finished else " (quit; run again to go on)"))  # fmt: skip
    if session.done:
        print(f"next: `bfcv run {cfg.name}` writes the pre-labels at the locked frames")
    return 0


def check_teams(cfg: TeamReviewConfig, workspace: Path, recheck: str | None = None) -> int:
    """Step 9: the owner checks the teams at every set piece, timed (``bfcv teams``).
    With ``kick_frames`` and no pre-labels yet, the kick frames are locked first (W1).

    The review's calibration is built before the window opens: a player the analyst adds
    (Shift+click) is placed on the pitch with it, so without it the check does not start.
    ``recheck`` (a set-piece kind or ``all``) first reopens the confirmed frames of that
    kind, so players can be added to a finished check; the time goes apart."""
    from bfcv import team_review as tr

    if cfg.kick_frames is not None and not (workspace / cfg.prelabels).is_file():
        return lock_kicks(cfg, workspace)
    if not (workspace / cfg.prelabels).is_file():
        print(f"bfcv teams: run `bfcv run {cfg.name}` first", file=sys.stderr)
        return 1
    try:
        arm = review_arm(cfg, video_root(workspace / ".env"), workspace)
    except (PilotError, RuntimeError, ValueError) as e:  # CalibrationRefused is a ValueError
        return _failed("teams", e)
    clicks = workspace / cfg.clicks
    left = None
    if cfg.label_set == "role":
        left = json.loads((workspace / cfg.sides).read_text())
    prelabels = pd.read_parquet(workspace / cfg.prelabels)
    session = tr.ReviewSession.start(prelabels, tr.load_session_file(clicks), cfg.labels, left)
    if recheck is not None:
        try:
            n = session.reopen(recheck)
        except ValueError as e:
            return _failed("teams", e)
        tr.save_session_file(clicks, session)
        print(f"{cfg.match}: re-check of {recheck}: {n} confirmed frames reopened")
    at = cfg.display.corner_focus
    focus = {} if at is None else tr.corner_focus(prelabels, *at)
    done = sum(s.confirmed for s in session.states.values())
    print(f"{cfg.match}: {done} of {len(session.frames)} set-piece frames confirmed so far")
    finished = tr.run_review_window(
        session,
        lambda half, frame: cv2.imread(str(workspace / cfg.frame_image(half, frame))),
        cfg.display,
        lambda s: tr.save_session_file(clicks, s),
        cfg.match,
        focus,
        arm,
        cfg.pitch_margin_m,
    )
    done = sum(s.confirmed for s in session.states.values())
    print(f"{cfg.match}: {done} of {len(session.frames)} confirmed -> {cfg.clicks}"
          + ("" if finished else " (quit; run again to go on)"))  # fmt: skip
    return 0


def check_lines(cfg: TeamReviewConfig, workspace: Path) -> int:
    """``bfcv lines``: the review's calibration against the painted lines of the kick
    frames its run saved. Exit code 1 also when a half is flagged."""
    try:
        card = check_saved_lines(cfg, video_root(workspace / ".env"), workspace)
    except (PilotError, RuntimeError) as e:
        return _failed("lines", e)
    print(f"wrote: {cfg.out_dir}/{LINE_CHECK_FILE}")
    return 1 if any(h["flagged"] for h in card["halves"].values()) else 0


def eval_team_review(cfg: TeamReviewConfig, workspace: Path) -> int:
    """Step 9, ``bfcv eval``: the pre-labels and the checked labels against GSR, the
    time, the rule; the table printed and written under ``cfg.results_dir``."""
    try:
        match = video_root(workspace / ".env") / cfg.match_dir
        rows = review_scores(cfg, workspace, match)
    except (PilotError, RuntimeError) as e:
        return _failed("eval", e)
    revision = code_revision()
    df = results_table(rows, cfg.name, revision)
    written = write_results(df, workspace / cfg.results_dir, cfg.name, revision)
    dirty = " (dirty)" if revision.dirty else ""
    print(f"config {cfg.name}  commit {revision.commit[:12]}{dirty}")
    wide = df.pivot(index=["check", "metric"], columns="variant", values="value")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(wide.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"results: {written}")
    return 0


def run_pilot_report(cfg: PilotReportConfig, workspace: Path) -> int:
    """Roadmap B5, ``bfcv run``: the pilot report of one match from the analyst's checked
    teams."""
    try:
        run = make_report(cfg, workspace)
    except PilotError as e:
        return _failed("run", e)
    print(f"config {cfg.name}  {run.set_pieces} set pieces, {run.clips} clips, {run.pages} pages")
    if run.skipped:
        print(f"  left out: {', '.join(run.skipped)}")
    print(f"wrote: {cfg.out_dir}/report.html, report_print.html, set_pieces.csv; {run.pdf}")
    print(f"print check: {run.print_check}")
    return 0


def run_corner_briefing(cfg: CornerBriefingConfig, workspace: Path) -> int:
    """``bfcv run`` of a ``corner_briefing`` config: an opponent's corners over up to three
    matches, from their completed pilot reports (no video read, no model run)."""
    from bfcv.render.pdf import chrome_binary

    try:
        run = make_briefing(cfg, workspace, chrome=chrome_binary())
    except PilotError as e:
        return _failed("run", e)
    matches = f"{run.matches} match{'es' if run.matches != 1 else ''}"
    print(f"config {cfg.name}  {matches}, {run.opponent_corners} opponent corners "
          f"({run.usable} usable), {run.clips} clips selected")  # fmt: skip
    if run.missing_clips:
        print(f"  clip missing: {', '.join(run.missing_clips)}")
    print(f"wrote: {cfg.out_dir}/briefing.html, corners.csv")
    print(f"print check: {run.print_check}")
    return 0


def render_report_files(out: Path, chrome: Path | None) -> int:
    """B8, ``bfcv render``: the report redrawn from ``report_doc.json`` without the
    pipeline."""
    from bfcv.render.report import doc_from_json

    path = out / "report_doc.json"
    if not path.is_file():
        print(f"bfcv render: no {path}; `bfcv run` the config first", file=sys.stderr)
        return 1
    pages = write_report_html(doc_from_json(json.loads(path.read_text())), out)
    try:
        pdf, check = print_report_pdf(out, chrome)
    except PilotError as e:
        return _failed("render", e)
    print(f"wrote: report.html, report_print.html ({pages} pages), {pdf}")
    print(f"print check: {check}")
    return 0


def render_demo_files(out: Path) -> int:
    """B8, ``bfcv render``: the demo page redrawn from ``demo_doc.json``."""
    from bfcv.render.demo import doc_from_json

    path = out / "demo_doc.json"
    if not path.is_file():
        print(f"bfcv render: no {path}; `bfcv run` the config first", file=sys.stderr)
        return 1
    write_demo_page(doc_from_json(json.loads(path.read_text())), out)
    print(f"wrote: {out / 'index.html'}")
    return 0
