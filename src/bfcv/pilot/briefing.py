"""``bfcv run`` of a ``corner_briefing`` config: one opponent's attacking corners over up
to three matches, from completed pilot reports, as one printable page set.

Nothing here reads video or runs a model: each match is a ``pilot_report`` config whose
report already ran (``bfcv run``). Per match the briefing reads:

- the corner inventory: the review run card (``<review out_dir>/run.json``), every corner
  the review was given (the analyst's kick list, or the dataset's events);
- what the report made of each: ``set_pieces.csv`` (reported, with the shape at the
  kick), ``run.json`` (left out, with why), ``report_doc.json`` (the positions at the
  kick), ``clips/`` and ``stills/``;
- the team that defends the left goal per half (the review's ``sides.json`` and the
  analyst's check), for corners the report left out.

The analyst supplies what the exports lack: which match-local label (``A``/``B``) is the
opponent in each half, and optionally per corner a confirmed side, setup tags, a clip
selection or a reason to leave its setup out.

Corner side is seen from the attacking team: ``left`` is the flag on the attackers' left
as they face the goal they attack. It comes from the analyst, else from the positions at
the kick (an attacking outfield player within ``TAKER_WITHIN_M`` of a flag of the
attacked goal line, as ``pilot_report.kick_spot``), else it is ``unknown``.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from bfcv.pilot import Log, PilotError, progress
from bfcv.pilot_report import HALF_NAMES, PilotReportConfig, taking_team
from bfcv.render.topview import BoxScene
from bfcv.soccertrack_positions import PITCH_M
from bfcv.team_review import TeamReviewConfig
from bfcv.workspace import config_path

SIDES = ("left", "right")
UNKNOWN = "unknown"
LABELS = ("A", "B")
MAX_MATCHES = 3
MAX_CLIPS = 5
TAKER_WITHIN_M = 3.0  # as pilot_report.kick_spot's default
PATTERN_MIN = 2  # a pattern: 2 corners from the side in each of 2 matches (archived plan)
CSV_COLUMNS = [
    "key", "match", "match_label", "half", "set_piece", "frame", "time", "taking",
    "by_opponent", "side", "side_source", "derived_side", "status", "status_note", "usable",
    "usable_note", "attackers_box", "defenders_box", "attackers_six", "defenders_six",
    "box_control_model", "tags", "selected_clip", "shows", "clip", "clip_exists",
]  # fmt: skip


# ---- the config ------------------------------------------------------------------------


def _keys(where: str, d: Any, required: Sequence[str], optional: Sequence[str] = ()) -> None:
    """Raise ValueError unless ``d`` is a mapping with every required key and no other."""
    if not isinstance(d, Mapping):
        raise ValueError(f"{where}: expected a mapping, got {type(d).__name__}")
    missing = [k for k in required if k not in d]
    unknown = sorted(set(d) - set(required) - set(optional))
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}")


def _text(where: str, v: Any) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{where}: a non-empty string")
    return v.strip()


@dataclass(frozen=True)
class CornerNote:
    """The analyst's annotation of one corner (all optional).

    Attributes:
        side: ``left`` or ``right`` as seen from the attacking team, confirmed by the
            analyst; it wins over the side from the positions.
        tags: setup tags the analyst confirmed on the clip (free text, e.g. "near-post
            screen"); only these become tactical findings.
        clip: show this corner's clip in the briefing (at most ``MAX_CLIPS`` in all).
        shows: what the clip illustrates; without it, the tags or the starting shape.
        exclude: why the setup is not usable (e.g. "camera cut at the kick").
    """

    side: str | None = None
    tags: tuple[str, ...] = ()
    clip: bool = False
    shows: str | None = None
    exclude: str | None = None

    @classmethod
    def from_dict(cls, where: str, d: Any) -> CornerNote:
        _keys(where, d, (), ("side", "tags", "clip", "shows", "exclude"))
        side = d.get("side")
        if side is not None and side not in SIDES:
            raise ValueError(f"{where}.side: one of {SIDES}, got {side!r}")
        tags = d.get("tags", [])
        if not isinstance(tags, list):
            raise ValueError(f"{where}.tags: a list of strings")
        clip = d.get("clip", False)
        if not isinstance(clip, bool):
            raise ValueError(f"{where}.clip: true or false")
        return cls(
            side=side,
            tags=tuple(_text(f"{where}.tags", t) for t in tags),
            clip=clip,
            shows=None if d.get("shows") is None else _text(f"{where}.shows", d["shows"]),
            exclude=None if d.get("exclude") is None else _text(f"{where}.exclude", d["exclude"]),
        )


@dataclass(frozen=True)
class BriefingMatch:
    """One match of the briefing.

    Attributes:
        report: the ``pilot_report`` config of the match (a name under the config
            directory or a path), whose report has run.
        opponent: per half, the opponent's match-local label (``A`` or ``B``) in the
            analyst's check of this match. Labels are not stable between matches, and
            can swap between halves of one match.
        label: how the match reads in the briefing (e.g. "v Rovers, 12 Oct"); default
            "Match <id>".
        corners_complete: the analyst confirms the review's corner list holds every
            corner of the match; until every match does, counts read "recorded corners".
        note: one line on coverage printed with the match (e.g. corners outside the
            footage).
        corners: annotations by ``<half>/<set_piece>`` as the report names them.
    """

    report: str
    opponent: Mapping[str, str]
    label: str | None = None
    corners_complete: bool = False
    note: str | None = None
    corners: Mapping[str, CornerNote] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, where: str, d: Any) -> BriefingMatch:
        _keys(where, d, ("report", "opponent"), ("label", "corners_complete", "note", "corners"))
        opp = d["opponent"]
        if not isinstance(opp, Mapping) or not opp:
            raise ValueError(f"{where}.opponent: per half the opponent's label, e.g. "
                             "{1st: A, 2nd: B}")  # fmt: skip
        for half, lab in opp.items():
            if lab not in LABELS:
                raise ValueError(f"{where}.opponent.{half}: one of {LABELS}, got {lab!r}")
        complete = d.get("corners_complete", False)
        if not isinstance(complete, bool):
            raise ValueError(f"{where}.corners_complete: true or false")
        corners = d.get("corners") or {}
        if not isinstance(corners, Mapping):
            raise ValueError(f"{where}.corners: a mapping of <half>/<set_piece> to notes")
        return cls(
            report=_text(f"{where}.report", d["report"]),
            opponent={str(h): str(v) for h, v in opp.items()},
            label=None if d.get("label") is None else _text(f"{where}.label", d["label"]),
            corners_complete=complete,
            note=None if d.get("note") is None else _text(f"{where}.note", d["note"]),
            corners={
                str(k): CornerNote.from_dict(f"{where}.corners.{k}", v) for k, v in corners.items()
            },
        )


@dataclass(frozen=True)
class CornerBriefingConfig:
    """A ``corner_briefing:`` run: one opponent's attacking corners over 1 to
    ``MAX_MATCHES`` matches. ``out_dir`` is relative to the workspace."""

    name: str
    title: str
    opponent: str
    matches: tuple[BriefingMatch, ...]
    out_dir: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> CornerBriefingConfig:
        s = d["corner_briefing"]
        _keys("corner_briefing", s, ("opponent", "matches", "out_dir"), ("title",))
        matches = s["matches"]
        if not isinstance(matches, list) or not 1 <= len(matches) <= MAX_MATCHES:
            raise ValueError(f"corner_briefing.matches: a list of 1 to {MAX_MATCHES} matches")
        opponent = _text("corner_briefing.opponent", s["opponent"])
        title = s.get("title") or f"{opponent}: attacking corners"
        cfg = cls(
            name=name,
            title=_text("corner_briefing.title", title),
            opponent=opponent,
            matches=tuple(
                BriefingMatch.from_dict(f"corner_briefing.matches[{i}]", m)
                for i, m in enumerate(matches)
            ),
            out_dir=Path(_text("corner_briefing.out_dir", s["out_dir"])),
        )
        clips = sum(n.clip for m in cfg.matches for n in m.corners.values())
        if clips > MAX_CLIPS:
            raise ValueError(f"corner_briefing: {clips} clips selected, at most {MAX_CLIPS}")
        return cfg


# ---- one corner -------------------------------------------------------------------------


@dataclass(frozen=True)
class Corner:
    """One recorded corner of a match, whoever took it.

    ``key`` is ``<match>/<half>/<set_piece>``: unique over matches. ``taking`` is the
    match-local label or ``unknown``; ``by_opponent`` None when the taker is unknown.
    ``status``: ``reported`` (in the report's table), ``skipped`` (the report left it out)
    or ``missing`` (in the inventory, not in the report: the report is older). The shape
    numbers are None unless reported; ``box_control`` is the control model's estimate.
    ``clip`` is the clip's path (whether or not it exists), None for a corner without one.
    """

    key: str
    match: str
    match_label: str
    half: str
    set_piece: str
    frame: int
    time: str
    taking: str
    by_opponent: bool | None
    side: str
    side_source: str
    derived_side: str
    status: str
    status_note: str
    usable: bool
    usable_note: str
    attackers_box: int | None
    defenders_box: int | None
    attackers_six: int | None
    defenders_six: int | None
    box_control: float | None
    tags: tuple[str, ...]
    selected: bool
    shows: str | None
    clip: Path | None
    clip_exists: bool
    still: Path | None
    scene: BoxScene | None
    source: str

    @property
    def when(self) -> str:
        return f"{HALF_NAMES.get(self.half, self.half)} {self.time}"

    @property
    def shape(self) -> str:
        """The opponent's starting shape in words, or empty when not reported."""
        if self.attackers_box is None:
            return ""
        return (
            f"{self.attackers_box} attackers in the box, {self.attackers_six} in the "
            f"six-yard box (v {self.defenders_box} and {self.defenders_six} defenders)"
        )

    @property
    def observation(self) -> str:
        """What the corner's clip illustrates: the analyst's words, else the tags, else the
        starting shape from the report."""
        if self.shows:
            return self.shows
        if self.tags:
            return "Analyst tags: " + ", ".join(self.tags)
        return f"Starting shape: {self.shape}" if self.shape else "No starting shape reported"


def corner_side(scene: BoxScene | None, within_m: float = TAKER_WITHIN_M) -> str:
    """``left`` or ``right`` (as the attackers see it) from a kick's top view: the flag of
    the attacked goal line nearest an attacking outfield player, if within ``within_m``;
    else ``unknown``. The top view (``soccertrack_demo.to_still``) is a rotation of the
    pitch with the attacked goal at the top, so ``u = 0`` is the attackers' left."""
    if scene is None:
        return UNKNOWN
    takers = [(m.u, m.v) for m in scene.markers if m.attacking and not m.keeper]
    if not takers:
        return UNKNOWN
    p = np.asarray(takers, float)
    flags = np.array([[0.0, 0.0], [PITCH_M[1], 0.0]])
    d = np.linalg.norm(p[:, None] - flags[None], axis=2)
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    return SIDES[j] if d[i, j] <= within_m else UNKNOWN


def opponent_scene(scene: BoxScene) -> BoxScene:
    """The positions only, the attacking side as ``A`` and the other as ``B`` (the
    opponent keeps one colour in every match): no control bands, no marking lines."""
    from bfcv.render.topview import Marker

    markers = tuple(
        Marker(m.u, m.v, "A" if m.attacking else "B", m.attacking, m.keeper) for m in scene.markers
    )
    return BoxScene(markers, (), (), None)


# ---- one match --------------------------------------------------------------------------


@dataclass(frozen=True)
class MatchCorners:
    """One match's corners and where they came from."""

    match: str
    label: str
    report: str
    opponent: Mapping[str, str]
    complete: bool
    note: str | None
    report_dir: Path
    review_dir: Path
    corners: tuple[Corner, ...]


def _report_config(report: str, workspace: Path) -> PilotReportConfig:
    path = config_path(report, workspace)
    if not path.is_file():
        raise PilotError(f"pilot_report config not found: {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, Mapping) or "pilot_report" not in raw:
        raise PilotError(f"{path} is not a pilot_report config")
    return PilotReportConfig.from_dict(path.stem, raw)


def _skipped(entries: Sequence[str]) -> dict[tuple[str, str], str]:
    """``run.json``'s left-out set pieces (``"<half> <set_piece>[ (why)]"``) by key."""
    out = {}
    for s in entries:
        head, _, why = s.partition(" (")
        half, _, sp = head.partition(" ")
        out[half, sp] = why.rstrip(")") or "not confirmed in the check, or no direction of attack"
    return out


def _left_defenders(review: TeamReviewConfig, workspace: Path) -> dict[str, str]:
    """The team defending the left goal per half, for a report whose ``run.json`` does not
    record it (before 2026-12-03): the review's sides, overridden by the analyst's check;
    empty if neither exists."""
    left: dict[str, str] = {}
    if (workspace / review.sides).is_file():
        left |= dict(json.loads((workspace / review.sides).read_text()))
    if (workspace / review.clicks).is_file():
        left |= dict(json.loads((workspace / review.clicks).read_text()).get("left", {}))
    return left


def _int(v: Any) -> int | None:
    return None if v is None or pd.isna(v) else int(v)


def _scenes(out: Path) -> dict[tuple[str, str], BoxScene]:
    """The kick's top view per reported set piece near the box, from ``report_doc.json``
    (none for a report without one)."""
    path = out / "report_doc.json"
    if not path.is_file():
        return {}
    from bfcv.render.report import doc_from_json

    out_ = {}
    for p in doc_from_json(json.loads(path.read_text())).pages:
        half, _, sp = p.key.partition("_")
        out_[half, sp] = p.scene
    return out_


def load_match(m: BriefingMatch, workspace: Path) -> MatchCorners:
    """Every corner of one match's review inventory, with what its report made of it and
    the analyst's notes.

    Raises:
        PilotError: if the report has not run, comes from another review, the review
            reads no corners, a half lacks the opponent's label, or a note names a corner
            the inventory does not hold, or one the opponent did not take.
    """
    cfg = _report_config(m.report, workspace)
    review_path = workspace / cfg.review_config
    if not review_path.is_file():
        raise PilotError(f"{cfg.name}: review config not found: {cfg.review_config}")
    review = TeamReviewConfig.from_dict(
        cfg.review_config.stem, yaml.safe_load(review_path.read_text())
    )
    out = workspace / cfg.out_dir
    card_path = workspace / review.out_dir / "run.json"
    if not (out / "run.json").is_file() or not (out / "set_pieces.csv").is_file():
        raise PilotError(f"no completed report in {cfg.out_dir}; `bfcv run {cfg.name}` first")
    if not card_path.is_file():
        raise PilotError(f"no review run card {card_path}; `bfcv run {review.name}` first")
    run = json.loads((out / "run.json").read_text())
    if run.get("review_config") != str(cfg.review_config):
        raise PilotError(
            f"{cfg.out_dir} was made from {run.get('review_config')}, not "
            f"{cfg.review_config}; re-run `bfcv run {cfg.name}`"
        )
    if "corner" not in review.kinds:
        raise PilotError(f"{review.name} reads no corners (kinds {list(review.kinds)})")
    pieces = [p for p in json.loads(card_path.read_text())["set_pieces"] if p["kind"] == "corner"]
    halves = {p["half"] for p in pieces}
    missing = sorted(halves - set(m.opponent))
    if missing:
        raise PilotError(f"{cfg.name}: no opponent label for half {missing} (opponent: "
                         "{<half>: A or B})")  # fmt: skip
    keys = {f"{p['half']}/{p['set_piece']}" for p in pieces}
    unknown = sorted(set(m.corners) - keys)
    if unknown:
        raise PilotError(f"{cfg.name}: notes for corners not in the inventory: {unknown}")
    table = pd.read_csv(out / "set_pieces.csv", dtype={"half": str, "set_piece": str})
    rows = {(r["half"], r["set_piece"]): r for r in table.to_dict("records")}
    skipped = _skipped(run.get("skipped", []))
    scenes = _scenes(out)
    left = dict(run["left"]) if "left" in run else _left_defenders(review, workspace)
    from bfcv.pilot.report import attack_directions

    label = m.label or f"Match {review.match}"
    corners = []
    for p in pieces:
        k = (p["half"], p["set_piece"])
        note = m.corners.get(f"{k[0]}/{k[1]}", CornerNote())
        row = rows.get(k)
        if row is not None:
            status, status_note, taking = "reported", "", str(row["taking"])
        else:
            status = "skipped" if k in skipped else "missing"
            status_note = skipped.get(k, "not in the report; re-run the report")
            try:
                goal = attack_directions(cfg, [p], workspace).get(k)
            except (ValueError, KeyError, OSError):
                goal = None
            taking = (
                taking_team(goal, left[k[0]])
                if goal is not None and left.get(k[0]) in LABELS
                else UNKNOWN
            )
        by_opp = None if taking == UNKNOWN else taking == m.opponent[k[0]]
        if by_opp is False and (note.side or note.tags or note.clip or note.exclude):
            raise PilotError(f"{cfg.name}: {k[0]}/{k[1]} was taken by {taking}, not the "
                             f"opponent ({m.opponent[k[0]]} in the {k[0]} half)")  # fmt: skip
        scene = scenes.get(k)
        derived = corner_side(scene)
        if note.side:
            side, side_source = note.side, "analyst"
        elif derived != UNKNOWN:
            side, side_source = derived, "positions"
        else:
            side, side_source = UNKNOWN, "none"
        if status != "reported":
            usable, why = False, f"{status}: {status_note}"
        elif bool(row["team_over_11"]):
            usable, why = False, "a team counts more than 11 players at the kick"
        elif note.exclude:
            usable, why = False, f"analyst: {note.exclude}"
        else:
            usable, why = True, ""
        clip = out / "clips" / f"{k[0]}_{k[1]}.mp4" if status == "reported" else None
        still = out / "stills" / f"{k[0]}_{k[1]}.jpg"
        time = (
            str(row["game_time"])
            if row is not None
            else str(p.get("typed_time") or f"frame {p['frame']}")
        )
        corners.append(
            Corner(
                key=f"{review.match}/{k[0]}/{k[1]}", match=review.match, match_label=label,
                half=k[0], set_piece=k[1], frame=int(p["frame"]), time=time, taking=taking,
                by_opponent=by_opp, side=side, side_source=side_source, derived_side=derived,
                status=status, status_note=status_note, usable=usable, usable_note=why,
                attackers_box=None if row is None else _int(row["attackers_box"]),
                defenders_box=None if row is None else _int(row["defenders_box"]),
                attackers_six=None if row is None else _int(row["attackers_six"]),
                defenders_six=None if row is None else _int(row["defenders_six"]),
                box_control=None if row is None else float(row["box_control"]),
                tags=note.tags, selected=note.clip, shows=note.shows, clip=clip,
                clip_exists=clip is not None and clip.is_file(),
                still=still if still.is_file() else None,
                scene=None if scene is None else opponent_scene(scene),
                source=str(p.get("source", "")),
            )
        )  # fmt: skip
    return MatchCorners(
        review.match, label, cfg.name, dict(m.opponent), m.corners_complete, m.note, out,
        workspace / review.out_dir, tuple(corners),
    )  # fmt: skip


# ---- over the matches -------------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    """A number of the opponent's starting shape over one side's usable corners: the
    values per match label, ``n`` corners with a value out of ``denominator``."""

    label: str
    values: tuple[tuple[str, tuple[float, ...]], ...]
    n: int
    denominator: int
    model: bool = False


@dataclass(frozen=True)
class TagFinding:
    """An analyst tag on ``count`` of a side's ``denominator`` usable corners, seen in
    ``matches`` (labels). ``span``: ``across matches`` (at least ``PATTERN_MIN`` corners
    in each of at least ``PATTERN_MIN`` matches), ``seen in <n> matches`` (in several
    matches, short of that), ``repeated in one match`` or ``one corner``."""

    tag: str
    count: int
    denominator: int
    matches: tuple[str, ...]
    span: str


@dataclass(frozen=True)
class SideSummary:
    side: str
    recorded: int
    usable: int
    matches_usable: int
    findings: tuple[Finding, ...]
    tags: tuple[TagFinding, ...]


@dataclass(frozen=True)
class MatchSummary:
    match: str
    label: str
    report: str
    opponent: str
    recorded: int
    reported: int
    usable: int
    other_team: int
    unknown_taker: int
    complete: bool
    note: str | None

    @property
    def empty(self) -> bool:
        """No corner by either team in the list: likely a kick list without corners."""
        return self.recorded + self.other_team + self.unknown_taker == 0


@dataclass(frozen=True)
class Briefing:
    """Everything the briefing shows. ``corners`` holds every recorded corner of every
    match (``by_opponent`` says whose); ``count_label`` is ``corners`` only when the
    analyst confirmed every match's list complete, else ``recorded corners``."""

    title: str
    opponent: str
    count_label: str
    matches: tuple[MatchSummary, ...]
    sides: tuple[SideSummary, ...]
    corners: tuple[Corner, ...]
    clips: tuple[Corner, ...]

    @property
    def opponent_corners(self) -> tuple[Corner, ...]:
        return tuple(c for c in self.corners if c.by_opponent)

    @property
    def unknown_taker(self) -> tuple[Corner, ...]:
        return tuple(c for c in self.corners if c.by_opponent is None)


def _finding(label: str, corners: Sequence[Corner], attr: str, order: Sequence[str],
             model: bool = False) -> Finding:  # fmt: skip
    values = []
    for lab in order:
        v = tuple(float(getattr(c, attr)) for c in corners
                  if c.match_label == lab and getattr(c, attr) is not None)  # fmt: skip
        if v:
            values.append((lab, v))
    n = sum(len(v) for _, v in values)
    return Finding(label, tuple(values), n, len(corners), model)


def side_summary(side: str, corners: Sequence[Corner], order: Sequence[str]) -> SideSummary:
    """The findings on one side over the opponent's corners from it; every denominator is
    the side's usable corners."""
    here = [c for c in corners if c.side == side]
    usable = [c for c in here if c.usable]
    tags: dict[str, list[Corner]] = {}
    for c in usable:
        for t in dict.fromkeys(c.tags):
            tags.setdefault(t, []).append(c)
    tag_findings = []
    for t, cs in tags.items():
        seen = tuple(lab for lab in order if any(c.match_label == lab for c in cs))
        repeated = sum(sum(c.match_label == lab for c in cs) >= PATTERN_MIN for lab in seen)
        span = ("across matches" if repeated >= PATTERN_MIN
                else f"seen in {len(seen)} matches" if len(seen) > 1
                else "repeated in one match" if len(cs) > 1 else "one corner")  # fmt: skip
        tag_findings.append(TagFinding(t, len(cs), len(usable), seen, span))
    tag_findings.sort(key=lambda f: (-len(f.matches), -f.count, f.tag))
    return SideSummary(
        side=side,
        recorded=len(here),
        usable=len(usable),
        matches_usable=len({c.match for c in usable}),
        findings=(
            _finding("Attackers in the box", usable, "attackers_box", order),
            _finding("Attackers in the six-yard box", usable, "attackers_six", order),
            _finding("Defenders in the box", usable, "defenders_box", order),
            _finding(
                "Box control at the kick (model estimate)", usable, "box_control", order, model=True
            ),
        ),  # fmt: skip
        tags=tuple(tag_findings),
    )


def build_briefing(cfg: CornerBriefingConfig, workspace: Path) -> Briefing:
    """The briefing of ``cfg`` from its matches' completed reports.

    Raises:
        PilotError: as ``load_match``, or if two entries are the same match, report or
            review (one match's data must never read as a pattern over matches).
    """
    matches = [load_match(m, workspace) for m in cfg.matches]
    for what in ("match", "report_dir", "review_dir"):
        seen: dict[Any, str] = {}
        for mc in matches:
            v = getattr(mc, what)
            v = v.resolve() if isinstance(v, Path) else v
            if v in seen:
                raise PilotError(
                    f"{mc.report} and {seen[v]} share the {what.replace('_', ' ')} "
                    f"{getattr(mc, what)}: each match once"
                )
            seen[v] = mc.report
    labels = [mc.label for mc in matches]
    if len(set(labels)) != len(labels):
        raise PilotError(f"two matches share a label: {labels}")
    corners = tuple(c for mc in matches for c in mc.corners)
    opp = [c for c in corners if c.by_opponent]
    summaries = tuple(
        MatchSummary(
            match=mc.match,
            label=mc.label,
            report=mc.report,
            opponent=", ".join(f"{v} in the {h} half" for h, v in mc.opponent.items()),
            recorded=sum(bool(c.by_opponent) for c in mc.corners),
            reported=sum(bool(c.by_opponent) and c.status == "reported" for c in mc.corners),
            usable=sum(bool(c.by_opponent) and c.usable for c in mc.corners),
            other_team=sum(c.by_opponent is False for c in mc.corners),
            unknown_taker=sum(c.by_opponent is None for c in mc.corners),
            complete=mc.complete,
            note=mc.note,
        )  # fmt: skip
        for mc in matches
    )
    complete = all(mc.complete for mc in matches)
    return Briefing(
        title=cfg.title,
        opponent=cfg.opponent,
        count_label="corners" if complete else "recorded corners",
        matches=summaries,
        sides=tuple(side_summary(s, opp, labels) for s in (*SIDES, UNKNOWN)),
        corners=corners,
        clips=tuple(c for c in opp if c.selected),
    )


# ---- the files --------------------------------------------------------------------------


def relative_link(path: Path, out: Path) -> str:
    """``path`` as a link from a page in ``out`` (POSIX separators)."""
    return Path(os.path.relpath(path.resolve(), out.resolve())).as_posix()


def corner_rows(b: Briefing, out: Path) -> list[dict[str, Any]]:
    """``corners.csv``: one row per recorded corner of every match."""
    rows = []
    for c in b.corners:
        rows.append(
            {
                "key": c.key, "match": c.match, "match_label": c.match_label, "half": c.half,
                "set_piece": c.set_piece, "frame": c.frame, "time": c.time,
                "taking": c.taking,
                "by_opponent": "" if c.by_opponent is None else c.by_opponent,
                "side": c.side, "side_source": c.side_source, "derived_side": c.derived_side,
                "status": c.status, "status_note": c.status_note, "usable": c.usable,
                "usable_note": c.usable_note, "attackers_box": c.attackers_box,
                "defenders_box": c.defenders_box, "attackers_six": c.attackers_six,
                "defenders_six": c.defenders_six, "box_control_model": c.box_control,
                "tags": "; ".join(c.tags), "selected_clip": c.selected, "shows": c.shows or "",
                "clip": "" if c.clip is None else relative_link(c.clip, out),
                "clip_exists": c.clip_exists,
            }
        )  # fmt: skip
    return rows


@dataclass(frozen=True)
class BriefingRun:
    """What ``make_briefing`` wrote."""

    html: Path
    csv: Path
    matches: int
    opponent_corners: int
    usable: int
    clips: int
    missing_clips: list[str]
    print_check: str


def make_briefing(
    cfg: CornerBriefingConfig, workspace: Path, log: Log = progress, chrome: Path | None = None
) -> BriefingRun:
    """Write ``briefing.html`` (light, A4 landscape pages for print) and ``corners.csv``
    under ``cfg.out_dir``, then measure the printed pages in ``chrome`` (none: not
    checked, and ``print_check`` says so).

    Raises:
        PilotError: as ``build_briefing``, if the output would land under ``data/``, or
            if a page would cut content off in print (the files stay for inspection).
    """
    from bfcv.render import pdf
    from bfcv.render.briefing import briefing_html
    from bfcv.render.theme import LIGHT

    out = workspace / cfg.out_dir
    if out.resolve().is_relative_to((workspace / "data").resolve()):
        raise PilotError(f"output must not be under data/: {cfg.out_dir}")
    b = build_briefing(cfg, workspace)
    for mc in b.matches:
        log(f"{mc.match} ({mc.report}): {mc.recorded} opponent corners, {mc.usable} usable, "
            f"{mc.other_team} by the other team, {mc.unknown_taker} taker unknown")  # fmt: skip
        if mc.empty:
            log(f"  warning: {mc.match} has no corner in its review's list; check the kick list")
    out.mkdir(parents=True, exist_ok=True)
    html_path = out / "briefing.html"
    html_path.write_text(briefing_html(b, LIGHT, out), encoding="utf-8")
    csv_path = out / "corners.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(corner_rows(b, out))
    opp = b.opponent_corners
    missing = [c.key for c in opp if c.clip is not None and not c.clip_exists]
    found = pdf.find_overflow(html_path, chrome)
    if found:
        raise PilotError(pdf.overflow_message(html_path.name, found))
    return BriefingRun(html_path, csv_path, len(b.matches), len(opp),
                       sum(c.usable for c in opp), len(b.clips), missing,
                       pdf.print_check_text(found, chrome))  # fmt: skip
