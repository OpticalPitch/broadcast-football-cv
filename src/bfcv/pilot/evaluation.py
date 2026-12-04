"""Step 9, ``bfcv eval`` of a ``team_review`` config: the pre-labels and the analyst's
checked labels against SoccerTrack v2 GSR (CC BY 4.0), the analyst's time, and the pass
rule.

Data source: GSR positions and image boxes of the match's halves. Only the frames the
review labelled are read. Nothing here is fitted on GSR, so there is no leakage into the
labels; GSR's pitch positions are themselves placed by the dataset's calibration, so the
pitch rows score agreement with it, the image rows (``match_by: image``) the boxes. GSR's
pitch positions (``bbox_pitch``) lie on a grid of 1 % of the pitch, 1.05 m along it and
0.68 m across, so GSR cannot settle which side of a line a player within about 0.5 m of it
stands on.

Variants: ``prelabels``, ``checked`` (the analyst's labels on the detector's boxes, as
before players could be added) and ``checked_added`` (with the players the analyst added),
so the gain from adding missed players is measured against the same GSR.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv import soccertrack_positions
from bfcv.pilot import PilotError
from bfcv.pitch_control import PitchGrid
from bfcv.soccertrack_demo import BOX_DEPTH_M, BOX_WIDTH_M, in_area
from bfcv.team_review import TeamReviewConfig

Row = dict[str, Any]
# The duplicate filter of the pilot report configs, so box counts are the ones the report
# shows (``pilot_report.drop_duplicates``).
BOX_COUNT_OVERLAP = 0.5
BOX_COUNT_MAX_FIELD = 10
BOX_COUNT_COLUMNS = ["half", "frame", "team", "side", "ours", "gsr", "error"]
# Sensitivity of the box counts to the goal line (section 1, step 4 of the active plan):
# fixed before the analysis, every value reported, none chosen. All lie below GSR's
# 1.05 m grid, so on GSR's side they count the same players.
GOAL_LINE_TOLERANCES_M = (0.0, 0.1, 0.2, 0.3, 0.5)


def _in_box(x_m: np.ndarray, y_m: np.ndarray, right: bool) -> np.ndarray:
    """(n,) bool: our players inside the left or the right penalty area, as the report
    counts them (``soccertrack_demo.in_area``: edges included, nothing behind the goal
    line)."""
    xy = np.column_stack([np.asarray(x_m, float), np.asarray(y_m, float)])
    return in_area(xy, "right" if right else "left", BOX_DEPTH_M, BOX_WIDTH_M)


def _gsr_in_box(x_m: np.ndarray, y_m: np.ndarray, right: bool) -> np.ndarray:
    """(n,) bool: GSR players in the penalty area, or behind its goal line within the
    area's width (a player on the line that GSR places just behind it is in the box;
    the 2026-12-04 comparison counted so)."""
    x, y = np.asarray(x_m, float), np.asarray(y_m, float)
    length, width = soccertrack_positions.PITCH_M
    deep = x >= length - BOX_DEPTH_M if right else x <= BOX_DEPTH_M
    return deep & (np.abs(y - width / 2) <= BOX_WIDTH_M / 2)


def _in_box_or_behind(
    x_m: np.ndarray, y_m: np.ndarray, right: bool, behind_goal_m: float
) -> np.ndarray:
    """(n,) bool: in the penalty area (edges included) or behind its goal line by at most
    ``behind_goal_m`` within the area's width; one test for ours and GSR's alike."""
    x, y = np.asarray(x_m, float), np.asarray(y_m, float)
    length, width = soccertrack_positions.PITCH_M
    depth = length - x if right else x
    return (
        (depth >= -behind_goal_m)
        & (depth <= BOX_DEPTH_M)
        & (np.abs(y - width / 2) <= BOX_WIDTH_M / 2)
    )


def box_count_table(
    feet: pd.DataFrame,
    gsr: pd.DataFrame,
    names: Mapping[tuple[str, int], str],
    behind_goal_m: float | None = None,
) -> pd.DataFrame:
    """Outfield players in the penalty area at each corner kick, ours against GSR's, per
    team (``BOX_COUNT_COLUMNS``).

    Corner frames only (``kind == "corner"``); outfield players only (our goalkeeper
    labels and GSR's goalkeepers left out); per frame the one penalty area where GSR has
    more outfield players (the attacked box; a tie, an empty box included, leaves the
    frame out); our players after the report's duplicate filter and in the area as the
    report counts it, GSR's also behind the goal line (``_gsr_in_box``). Our team is GSR's side
    ``names`` gives it. ``side``: ``defenders`` for the team with more players in that
    box by GSR, ``attackers`` for the other, None on a tie. ``error``: GSR minus ours.

    ``behind_goal_m``: None for the definitions above; a number for one definition on
    both sides (``_in_box_or_behind``), which also picks the box and the sides.
    """
    if behind_goal_m is None:
        ours_in, gsr_in = _in_box, _gsr_in_box
    else:

        def ours_in(x: np.ndarray, y: np.ndarray, right: bool) -> np.ndarray:
            return _in_box_or_behind(x, y, right, behind_goal_m)

        gsr_in = ours_in
    from bfcv import pilot_report as pr

    rows: list[dict[str, Any]] = []
    corners = feet[feet["kind"] == "corner"]
    gsr_by = {(str(h), int(f)): g for (h, f), g in gsr.groupby(["half", "frame"])}
    for (half, frame), here in corners.groupby(["half", "frame"]):
        key = (str(half), int(frame))
        g = gsr_by.get(key)
        if g is None:
            continue
        g = g[g["role"] == "player"]
        gx, gy = g["x_m"].to_numpy(float), g["y_m"].to_numpy(float)
        n_left = int(gsr_in(gx, gy, False).sum())
        n_right = int(gsr_in(gx, gy, True).sum())
        if n_left == n_right:
            continue
        right = n_right > n_left
        g_side = g.loc[gsr_in(gx, gy, right), "side"].value_counts()
        kept = pr.drop_duplicates(here, BOX_COUNT_OVERLAP, BOX_COUNT_MAX_FIELD)
        kept = kept[~kept["keeper"].to_numpy(bool)]
        inside = kept[ours_in(kept["x_m"].to_numpy(float), kept["y_m"].to_numpy(float), right)]
        sides = soccertrack_positions.SIDES
        by_side = {s: int(g_side.get(s, 0)) for s in sides}
        for team in (0, 1):
            side = names.get((key[0], team))
            if side is None:
                continue
            theirs, other = by_side[side], by_side[sides[1 - sides.index(side)]]
            role = None if theirs == other else ("defenders" if theirs > other else "attackers")
            ours = int((inside["team"] == team).sum())
            rows.append({"half": key[0], "frame": key[1], "team": team, "side": role,
                         "ours": ours, "gsr": theirs, "error": theirs - ours})  # fmt: skip
    return pd.DataFrame(rows, columns=BOX_COUNT_COLUMNS)


def box_count_rows(
    feet: pd.DataFrame,
    gsr: pd.DataFrame,
    names: Mapping[tuple[str, int], str],
    variant: str,
    behind_goal_m: float | None = None,
    check: str = "box_counts",
    prefix: str = "",
) -> list[Row]:
    """``box_count_table`` as scorecard rows (``check: box_counts``): ``undercount_mean``
    (GSR minus ours, mean over team-frames), ``within_1`` and ``exact`` (shares with an
    error of at most 1, of 0), ``team_frames``; each also for ``defenders_`` and
    ``attackers_`` alone. ``prefix`` goes before every metric name."""
    table = box_count_table(feet, gsr, names, behind_goal_m)
    out: list[Row] = []
    for role, part in (("", table), ("defenders_", table[table["side"] == "defenders"]),
                       ("attackers_", table[table["side"] == "attackers"])):  # fmt: skip
        err = part["error"].to_numpy(float)
        values = {
            "undercount_mean": float(err.mean()) if len(err) else np.nan,
            "within_1": float((np.abs(err) <= 1).mean()) if len(err) else np.nan,
            "exact": float((err == 0).mean()) if len(err) else np.nan,
            "team_frames": float(len(err)),
        }
        out += [{"check": check, "variant": variant, "metric": f"{prefix}{role}{m}",
                 "value": v} for m, v in values.items()]  # fmt: skip
    return out


def goal_line_sensitivity_rows(
    feet: pd.DataFrame, gsr: pd.DataFrame, names: Mapping[tuple[str, int], str], variant: str
) -> list[Row]:
    """``box_count_rows`` with one definition for ours and GSR's at every tolerance of
    ``GOAL_LINE_TOLERANCES_M`` behind the goal line (``check: box_counts_goal_line``,
    metrics ``behind_<t>m/...``). Analysis only: the report's box is unchanged."""
    return [r for t in GOAL_LINE_TOLERANCES_M
            for r in box_count_rows(feet, gsr, names, variant, t, "box_counts_goal_line",
                                    f"behind_{t:.1f}m/")]  # fmt: skip


def gsr_on_review_frames(cfg: TeamReviewConfig, match: Path, pre: pd.DataFrame) -> pd.DataFrame:
    """GSR's players and goalkeepers on the frames ``pre`` labelled, per half."""
    parts = []
    for half in cfg.halves:
        frames = pre.loc[pre["half"] == half.name, "frame"].unique()
        if len(frames):
            labels = json.loads((match / half.gsr).read_text())
            parts.append(soccertrack_positions.gsr_positions(
                labels, half.name, frames, ("player", "goalkeeper")))  # fmt: skip
            del labels
    return pd.concat(parts, ignore_index=True)


def variant_rows(
    cfg: TeamReviewConfig, variant: str, feet: pd.DataFrame, gsr: pd.DataFrame, grid: PitchGrid
) -> list[Row]:
    """The pitch rows of one label variant (``prelabels``, ``checked`` or
    ``checked_added``): team purity overall and per role, and Pitch Control against GSR's
    positions under the same model. For ``checked`` also Pitch Control of the own boxes
    with GSR's teams (what the boxes alone cost). For ``checked`` and ``checked_added``
    how many GSR players have no box within ``max_match_m`` and the box counts at corner
    kicks (``box_count_rows``); for ``checked_added`` also their sensitivity to the goal
    line (``goal_line_sensitivity_rows``)."""
    pc = cfg.pitch_control
    assert pc is not None
    margin = cfg.pitch_margin_m
    pairs = soccertrack_positions.position_pairs(feet, gsr, cfg.max_match_m, margin)
    names = soccertrack_positions.name_teams(pairs, "swap")
    roles = gsr[["half", "frame", "track_id", "role"]]
    with_role = pairs.merge(roles, on=["half", "frame", "track_id"], how="left")
    rows: list[Row] = [{"check": "teams", "variant": variant, "metric": "purity",
                        "value": soccertrack_positions.team_purity(pairs, names)}]  # fmt: skip
    for role in ("player", "goalkeeper"):
        rows.append({"check": "teams", "variant": variant, "metric": f"purity_{role}",
                     "value": soccertrack_positions.team_purity(
                         with_role[with_role["role"] == role], names)})  # fmt: skip
    control = soccertrack_positions.pitch_control_rows(feet, gsr, names, grid, pc, margin)
    rows += [r for r in soccertrack_positions.team_score_rows({variant: np.nan},
                                                               {variant: control})
             if r["check"] == "pitch_control"]  # fmt: skip
    if variant == "checked":
        by_gsr = soccertrack_positions.gsr_teams(feet, pairs)
        sides = {(str(h), i): s for h in gsr["half"].unique()
                 for i, s in enumerate(soccertrack_positions.SIDES)}  # fmt: skip
        ref = soccertrack_positions.pitch_control_rows(by_gsr, gsr, sides, grid, pc, margin)
        rows += [r for r in soccertrack_positions.team_score_rows({"gsr_teams": np.nan},
                                                                   {"gsr_teams": ref})
                 if r["check"] == "pitch_control"]  # fmt: skip
    if variant in ("checked", "checked_added"):
        missed = int((pairs["kind"] == "missed").sum())
        rows += [
            {"check": "boxes", "variant": variant, "metric": "gsr_players",
             "value": float(len(gsr))},
            {"check": "boxes", "variant": variant, "metric": "gsr_players_no_box_3m",
             "value": float(missed)},
        ]  # fmt: skip
        rows += box_count_rows(feet, gsr, names, variant)
    if variant == "checked_added":
        rows += goal_line_sensitivity_rows(feet, gsr, names, variant)
    return rows


def image_rows(
    cfg: TeamReviewConfig,
    match: Path,
    pre: pd.DataFrame,
    variants: Mapping[str, tuple[Mapping[Any, Any], Mapping[str, str] | None]],
) -> list[Row]:
    """Step 9b: the labels against GSR's image boxes, foot to foot, per variant (its
    checked labels and left sides); with ``image_align: frame_median`` also before the
    per-frame alignment (``image_raw``)."""
    from bfcv import team_review as tr

    image_gsr = []
    for half in cfg.halves:
        frames = pre.loc[pre["half"] == half.name, "frame"].unique()
        if len(frames):
            labels = json.loads((match / half.gsr).read_text())
            image_gsr.append(tr.gsr_image_feet(labels, half.name, list(frames)))
            del labels
    image_gsr_all = pd.concat(image_gsr, ignore_index=True)
    rows: list[Row] = []
    for variant, (given, left) in variants.items():
        boxes = tr.with_labels(pre, given, left)
        pairs = tr.image_pairs(boxes, image_gsr_all, cfg.image_max_px)
        if cfg.image_align == "frame_median":
            rows += [r | {"check": "image_raw"} for r in tr.image_score_rows(pairs, variant)]
            aligned = tr.align_gsr(boxes, image_gsr_all)
            pairs = tr.image_pairs(boxes, aligned, cfg.image_max_px)
        rows += tr.image_score_rows(pairs, variant)
    return rows


def review_scores(cfg: TeamReviewConfig, workspace: Path, match: Path) -> list[Row]:
    """The scorecard rows (``check, variant, metric, value``) of a checked review.
    ``match`` is the match folder under ``VIDEO_LOCAL_DIR``.

    Raises:
        PilotError: if the pre-labels or clicks are missing, a frame is unconfirmed, or
            the config has no ``score.pitch_control``.
    """
    from bfcv import team_review as tr

    for p in (cfg.prelabels, cfg.clicks):
        if not (workspace / p).is_file():
            raise PilotError(f"missing input: {p}")
    saved = json.loads((workspace / cfg.clicks).read_text())
    if not all(v["confirmed"] for v in saved["frames"].values()):
        raise PilotError("not every set-piece frame is confirmed yet")
    pre = pd.read_parquet(workspace / cfg.prelabels)
    gsr = gsr_on_review_frames(cfg, match, pre)
    pc = cfg.pitch_control
    if pc is None:
        raise PilotError(f"{cfg.name} has no score.pitch_control section")
    grid = PitchGrid.build(pc.grid_nx, pc.grid_ny)
    checked = tr.checked_labels(saved)
    left_pre = left_checked = None
    if cfg.label_set == "role":
        left_pre = json.loads((workspace / cfg.sides).read_text())
        left_checked = {**left_pre, **saved.get("left", {})}
    variants = {"prelabels": ({}, left_pre), "checked": (checked, left_checked)}
    added = tr.checked_added(saved, pre, cfg.player_class)
    rows: list[Row] = []
    for variant, (given, left) in variants.items():
        rows += variant_rows(cfg, variant, tr.labelled_feet(pre, given, left), gsr, grid)
    feet_added = tr.labelled_feet(pre, checked, left_checked, added)
    rows += variant_rows(cfg, "checked_added", feet_added, gsr, grid)
    rows += tr.time_rows(saved)
    if cfg.match_by == "image":
        rows += image_rows(cfg, match, pre, variants)
        rows += tr.image_pass_rows(rows, cfg.pass_rule)
    else:
        rows += tr.pass_rows(rows, cfg.pass_rule)
    return rows
