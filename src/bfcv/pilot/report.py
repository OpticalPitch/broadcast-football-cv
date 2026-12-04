"""Roadmap B5 and B8, ``bfcv run`` of a ``pilot_report`` config: the report of one match
from the analyst's checked teams.

Per set piece the box shape, box control and a top view at the kick
(``pilot_report.analyse_kick``), near the box the seconds after it (``after_kick``), a
clip, and the document (HTML, print HTML, PDF). ``bfcv.pilot_report`` holds the analysis
of one kick; this module runs it over a match: ``load_checked_review`` and
``kick_rows`` read no video, ``write_clips`` and ``make_report`` do.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

from bfcv import soccertrack_calibration, soccertrack_demo
from bfcv.frame_reader import frame_reader
from bfcv.pilot import Log, PilotError, progress
from bfcv.pilot.after_kick import Checked, Key, after_kick_all
from bfcv.pilot.camera import check_placed_by, saved_line_worst
from bfcv.pilot_report import PilotReportConfig
from bfcv.pitch_control import EmptyTeamError
from bfcv.team_review import TeamReviewConfig
from bfcv.video import probe, video_root
from bfcv.workspace import code_revision


@dataclass(frozen=True)
class CheckedReview:
    """A review the analyst has checked: its config, the run card's set pieces, every box
    with its checked label (``team_review.with_labels``), the team defending the left goal
    per half, the confirmed frames (``"<half>/<frame>"``), and per half the worst painted
    line of its line check (``line_check.json``; empty without one)."""

    review: TeamReviewConfig
    pieces: list[dict[str, Any]]
    labelled: pd.DataFrame
    left: dict[str, str]
    confirmed: set[str]
    line_m: dict[str, float] = field(default_factory=dict)


@dataclass
class KickRows:
    """Each confirmed set piece with a direction of attack at its kick: its table row
    (``pilot_report.SET_PIECE_COLUMNS`` up to ``team_over_11``, ``calibration_drift_m``
    and ``calibration_line_m``), its analysis, its checked players, taking team and goal;
    and the set pieces left out, with why."""

    rows: list[dict[str, Any]]
    analyses: dict[Key, Any]
    checked: dict[Key, Checked]
    skipped: list[str]


@dataclass(frozen=True)
class ReportRun:
    """What ``make_report`` wrote."""

    set_pieces: int
    clips: int
    pages: int
    skipped: list[str]
    pdf: str
    print_check: str


def load_checked_review(
    cfg: PilotReportConfig, workspace: Path, log: Log = progress
) -> CheckedReview:
    """The review ``cfg.review_config`` names, with the analyst's checks.

    Raises:
        PilotError: if the review has no pre-labels or checks yet, or its calibration
            changed since the pre-labels were placed (W4).
    """
    from bfcv import team_review as tr

    review = TeamReviewConfig.from_dict(
        cfg.review_config.stem, yaml.safe_load((workspace / cfg.review_config).read_text())
    )
    run_card = workspace / review.out_dir / "run.json"
    if not (workspace / review.prelabels).is_file() or not run_card.is_file():
        raise PilotError(f"no pre-labels in {review.out_dir}; run {review.name} first")
    saved = tr.load_session_file(workspace / review.clicks)
    if saved is None:
        raise PilotError(f"no checked labels in {review.clicks}; `bfcv teams {review.name}`")
    left = dict(saved.get("left", {}))
    if (workspace / review.sides).is_file():
        left = dict(json.loads((workspace / review.sides).read_text())) | left
    elif review.label_set == "role":
        raise PilotError(f"no {review.sides}; run {review.name} again")
    prelabels = pd.read_parquet(workspace / review.prelabels)
    added = tr.checked_added(saved, prelabels, review.player_class)
    labelled = tr.with_labels(prelabels, tr.checked_labels(saved), left, added)
    card = json.loads(run_card.read_text())
    check_placed_by(card, review, workspace, log)
    confirmed = {k for k, v in saved["frames"].items() if v.get("confirmed")}
    if review.label_set == "team":  # step 9 (GK_A, GK_B) wrote no sides: its keepers say
        keys = labelled["half"].astype(str) + "/" + labelled["frame"].astype(int).astype(str)
        left = tr.keeper_sides(labelled[keys.isin(confirmed)]) | left
    missing = sorted({str(p["half"]) for p in card["set_pieces"]} - set(left))
    if missing:
        raise PilotError(f"{review.name}: no checked goalkeeper says which team defends the "
                         f"left goal in half {missing}; add left: {{<half>: A or B}} to "
                         f"{review.clicks}")  # fmt: skip
    line_m = saved_line_worst(review, workspace, log)
    return CheckedReview(review, card["set_pieces"], labelled, left, confirmed, line_m)


def attack_directions(
    cfg: PilotReportConfig, pieces: Sequence[Mapping[str, Any]], workspace: Path
) -> dict[Key, str]:
    """The goal (``left`` or ``right``) each set piece attacks: from the dataset's events,
    the analyst's typed kicks (``review``), or a CSV of ``half, set_piece, attacks``."""
    from bfcv import pilot_report as pr

    if cfg.attacks == "events":
        return {(p["half"], p["set_piece"]): pr.attacks_from_event(p["team"]) for p in pieces}
    if cfg.attacks == "review":
        return {(p["half"], p["set_piece"]): p["attacks"] for p in pieces if "attacks" in p}
    csv = pd.read_csv(workspace / cfg.attacks)
    return {(str(r.half), str(r.set_piece)): str(r.attacks) for r in csv.itertuples()}


def added_players(players: pd.DataFrame) -> int:
    """How many of a kick's players the analyst added in the team check (internal)."""
    return int(players["added"].sum()) if "added" in players else 0


def kick_rows(
    cfg: PilotReportConfig, state: CheckedReview, attacks: Mapping[Key, str], fps: float
) -> KickRows:
    """Every set piece of ``state`` analysed at its kick. Left out (``skipped``): one not
    confirmed, without a direction of attack, or with a side without a checked player."""
    from bfcv import pilot_report as pr

    out = KickRows([], {}, {}, [])
    labelled = state.labelled
    for p in state.pieces:
        key = (p["half"], p["set_piece"])
        if f"{p['half']}/{p['frame']}" not in state.confirmed or key not in attacks:
            out.skipped.append(f"{p['half']} {p['set_piece']}")
            continue
        here = labelled[(labelled["half"] == p["half"]) & (labelled["set_piece"] == p["set_piece"])]
        taking = pr.taking_team(attacks[key], state.left[p["half"]])
        players = pr.drop_duplicates(here, cfg.duplicate_overlap, cfg.duplicate_max_field)
        out.checked[key] = (players, taking, attacks[key])
        objects = pr.kick_objects(players, taking)
        try:
            a = pr.analyse_kick(objects, attacks[key], cfg.pitch_control, cfg.display_grid_m,
                                cfg.levels, cfg.marked_within_m,
                                pr.kick_spot(objects, attacks[key], p["kind"]))  # fmt: skip
        except EmptyTeamError:
            out.skipped.append(f"{p['half']} {p['set_piece']} (a side without a checked player)")
            continue
        out.analyses[key] = a
        out.rows.append(
            {
                "half": p["half"], "set_piece": p["set_piece"], "kind": p["kind"],
                "frame": p["frame"], "game_time": soccertrack_demo.game_time(p["frame"], fps),
                "attacks": attacks[key], "taking": taking, **asdict(a.shape),
                "box_control": a.box_control, "players": int((objects["role"] == "player").sum()),
                "keepers": int((objects["role"] == "goalkeeper").sum()),
                "dropped_duplicates": int((here["team"] >= 0).sum() - len(players)),
                "near_box": bool(a.shape.attackers_box + a.shape.defenders_box > 0),
                "team_over_11": bool(players["team"].value_counts().max() > 11),
                "calibration_drift_m": float(p.get("drift_m", np.nan)),
                "calibration_line_m": float(state.line_m.get(p["half"], np.nan)),
                "added_players": added_players(players),
            }
        )  # fmt: skip
    return out


def with_after_kick(rows: Sequence[Mapping[str, Any]], after: Mapping[Key, Any]) -> list[dict]:
    """The rows with the after-kick columns: the peak of the box control curve, when it
    came, and the share of checked players tracked; NaN without a curve or where no frame
    had both sides."""
    out = []
    for r in rows:
        ak = after.get((r["half"], r["set_piece"]))
        if ak is None or ak.curve["box_control"].isna().all():
            out.append({**r, "control_peak": np.nan, "control_peak_s": np.nan,
                        "tracked_share": np.nan})  # fmt: skip
            continue
        peak = ak.curve.loc[ak.curve["box_control"].idxmax()]
        out.append({**r, "control_peak": float(peak["box_control"]),
                    "control_peak_s": float(peak["t_s"]),
                    "tracked_share": ak.tracked_share})  # fmt: skip
    return out


def write_clips(
    c: Any,
    videos: Mapping[str, Path],
    table: pd.DataFrame,
    labelled: pd.DataFrame,
    fps: float,
    out: Path,
    video_reader: str = "sequential",
    log: Log = progress,
) -> int:
    """A clip per set piece of ``table`` (``clips/<half>_<set_piece>.mp4``), from
    ``c.before_s`` before its kick to ``c.after_s`` after, cut to its checked players'
    boxes (``pilot_report.clip_box``) and scaled to ``c.width_px``; returns how many.
    ``video_reader``: ``bfcv.frame_reader.frame_reader``'s kind."""
    from bfcv import pilot_report as pr

    clips = 0
    for half, video in videos.items():
        todo = table[table["half"] == half]
        if todo.empty:
            continue
        spans, boxes = {}, {}
        for r in todo.itertuples():
            lo = max(1, r.frame - int(round(c.before_s * fps)))
            spans[r.set_piece] = range(lo, r.frame + int(round(c.after_s * fps)) + 1)
            here = labelled[(labelled["half"] == half) & (labelled["set_piece"] == r.set_piece)]
            boxes[r.set_piece] = here[here["team"] >= 0][
                ["x1_px", "y1_px", "x2_px", "y2_px"]
            ].to_numpy(float)
        writers: dict[str, Any] = {}
        crops: dict[str, tuple[int, int, int, int]] = {}
        wanted = sorted({f for span in spans.values() for f in span})
        for frame, image in frame_reader(video_reader)(video, wanted, log):
            for sp, span in spans.items():
                if frame not in span:
                    continue
                if sp not in crops:
                    h, w = image.shape[:2]
                    crops[sp] = pr.clip_box(boxes[sp], (w, h), c.margin_px)
                x1, y1, x2, y2 = crops[sp]
                height = int(round(c.width_px * (y2 - y1) / (x2 - x1) / 2)) * 2
                view = cv2.resize(image[y1:y2, x1:x2], (c.width_px, height))
                if sp not in writers:
                    path = out / "clips" / f"{half}_{sp}.mp4"
                    writers[sp] = soccertrack_demo.open_writer(path, fps, (c.width_px, height))
                writers[sp].write(view)
                if frame == span[-1]:
                    writers.pop(sp).release()
                    clips += 1
        for writer in writers.values():
            writer.release()
            clips += 1
    return clips


def pilot_report_doc(
    title: str,
    subtitle: str,
    note: str,
    table: pd.DataFrame,
    analyses: Mapping[Key, Any],
    after: Mapping[Key, Any],
    frames: Mapping[Key, np.ndarray],
    boxes: Mapping[Key, np.ndarray],
    out: Path,
    margin_px: int,
) -> Any:
    """B8: the report document; each kick frame (RGB) is cut to its checked boxes
    (``pilot_report.clip_box``) and saved as ``stills/<half>_<set_piece>.jpg`` under
    ``out``."""
    from bfcv import pilot_report as pr
    from bfcv.render.report import build_report_doc

    stills = {}
    for key, image in frames.items():
        if key not in boxes or not len(boxes[key]):
            continue
        h, w = image.shape[:2]
        x1, y1, x2, y2 = pr.clip_box(boxes[key], (w, h), margin_px)
        # the video's own pixels, never scaled up: the page scales it, sharp on any screen
        crop = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_RGB2BGR)
        rel = f"stills/{key[0]}_{key[1]}.jpg"
        (out / "stills").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 94])
        stills[key] = rel
    return build_report_doc(title, subtitle, note, table, analyses, after, stills)


def attacked_end_boxes(players: pd.DataFrame, goal: str, depth_m: float = 30.0) -> np.ndarray:
    """B8: the image boxes (pixels) of the checked players whose feet lie within
    ``depth_m`` of the attacked goal line, for the still; all of them when fewer than two
    do."""
    team = players[players["team"] >= 0]
    x = team["x_m"].to_numpy(float)
    near = x <= depth_m if goal == "left" else x >= soccertrack_demo.PITCH_M[0] - depth_m
    chosen = team[near] if near.sum() >= 2 else team
    return chosen[["x1_px", "y1_px", "x2_px", "y2_px"]].to_numpy(float)


def write_report_html(doc: Any, out: Path) -> int:
    """B8: ``report_doc.json``, ``report.html`` (dark) and ``report_print.html`` (light);
    returns the number of pages."""
    from bfcv.render.report import doc_to_json, report_html
    from bfcv.render.theme import DARK, LIGHT

    soccertrack_demo.write_json(out / "report_doc.json", doc_to_json(doc))
    dark = report_html(doc, DARK, base=out)
    (out / "report.html").write_text(dark, encoding="utf-8")
    (out / "report_print.html").write_text(report_html(doc, LIGHT, base=out), encoding="utf-8")
    return dark.count('<section class="page')


def print_report_pdf(out: Path, chrome: Path | None) -> tuple[str, str]:
    """B8: ``report_print.html`` checked for content cut from print, then printed to
    ``report.pdf``; the line that says so and what the print check said.

    Raises:
        PilotError: if a page would cut content off; no ``report.pdf`` is left then, and
            the HTML stays for inspection.
    """
    from bfcv.render import pdf

    html = out / "report_print.html"
    found = pdf.find_overflow(html, chrome)
    if found:
        (out / "report.pdf").unlink(missing_ok=True)
        raise PilotError(pdf.overflow_message(html.name, found))
    check = pdf.print_check_text(found, chrome)
    if pdf.print_pdf(html, out / "report.pdf", chrome):
        return "report.pdf", check
    return "no report.pdf (PDF skipped: no Chrome found or it failed; set CHROME_BIN)", check


def write_demo_page(doc: Any, out: Path) -> None:
    """B8: ``demo_doc.json`` and ``index.html`` (dark)."""
    from bfcv.render.demo import demo_html, doc_to_json
    from bfcv.render.theme import DARK

    soccertrack_demo.write_json(out / "demo_doc.json", doc_to_json(doc))
    (out / "index.html").write_text(demo_html(doc, DARK), encoding="utf-8")


def make_report(cfg: PilotReportConfig, workspace: Path, log: Log = progress) -> ReportRun:
    """Write the pilot report under ``cfg.out_dir``: ``set_pieces.csv``, the clips, the
    after-kick caches and curves, ``report.html``, ``report_print.html``, ``report.pdf``
    (when Chrome is found) and ``run.json``.

    Raises:
        PilotError: if the output would land under ``data/``, an input is missing,
            stale or refused, or no set piece is left to report.
    """
    from bfcv.render.pdf import chrome_binary

    out = workspace / cfg.out_dir
    if out.resolve().is_relative_to((workspace / "data").resolve()):
        raise PilotError(f"output must not be under data/: {cfg.out_dir}")
    state = load_checked_review(cfg, workspace, log)
    review = state.review
    attacks = attack_directions(cfg, state.pieces, workspace)
    try:
        match = video_root(workspace / ".env") / review.match_dir
    except RuntimeError as e:
        raise PilotError(str(e)) from e
    videos = {h.name: match / h.video for h in review.halves}
    fps = probe(next(iter(videos.values()))).fps
    kicks = kick_rows(cfg, state, attacks, fps)
    if not kicks.rows:
        raise PilotError("no confirmed set piece with a direction of attack")
    out.mkdir(parents=True, exist_ok=True)
    after: dict[Key, Any] = {}
    if cfg.after_kick is not None:
        near_rows = [r for r in kicks.rows if r["near_box"] and r["kind"] in cfg.after_kick.kinds]
        try:
            after = after_kick_all(cfg, review, videos, fps, near_rows, kicks.checked,
                                   out / "after_kick", workspace, log)  # fmt: skip
        except (RuntimeError, soccertrack_calibration.CalibrationRefused) as e:
            raise PilotError(str(e)) from e
    from bfcv import pilot_report as pr

    full = pd.DataFrame(with_after_kick(kicks.rows, after))[
        [*pr.SET_PIECE_COLUMNS, *pr.CSV_EXTRA_COLUMNS]
    ]
    table = full[pr.SET_PIECE_COLUMNS]
    full.to_csv(out / "set_pieces.csv", index=False)
    clips = 0 if cfg.clips is None else write_clips(cfg.clips, videos, table, state.labelled,
                                                    fps, out, review.runtime.video_reader,
                                                    log)  # fmt: skip
    subtitle = (
        f"Match {review.match} ({', '.join(videos)}): {len(table)} set pieces with checked teams"
    )
    if kicks.skipped:
        subtitle += f"; {len(kicks.skipped)} left out (not checked or no direction)"
    near_keys = {(r.half, r.set_piece) for r in table.itertuples() if r.near_box}
    kick_boxes = {
        k: attacked_end_boxes(players, goal)
        for k, (players, _, goal) in kicks.checked.items()
        if k in near_keys
    }
    stills = {}
    for r in table.itertuples() if cfg.show_frames else ():
        if (r.half, r.set_piece) in near_keys:
            image = cv2.imread(str(workspace / review.frame_image(r.half, r.frame)))
            if image is not None:
                stills[r.half, r.set_piece] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    doc = pilot_report_doc(
        cfg.title, subtitle, cfg.source_note, table, kicks.analyses, after, stills,
        kick_boxes, out, cfg.clips.margin_px if cfg.clips is not None else 40,
    )  # fmt: skip
    pages = write_report_html(doc, out)
    pdf, print_check = print_report_pdf(out, chrome_binary())
    revision = code_revision()
    soccertrack_demo.write_json(
        out / "run.json",
        {"config": cfg.name, "commit": revision.commit, "dirty": revision.dirty,
         "review_config": str(cfg.review_config), "set_pieces": len(table),
         "skipped": kicks.skipped, "left": state.left, "clips": clips, "pages": pages,
         "print_check": print_check,
         "added_players": int(full["added_players"].sum())},
    )  # fmt: skip
    return ReportRun(len(table), clips, pages, kicks.skipped, pdf, print_check)
