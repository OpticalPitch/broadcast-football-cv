"""Step 9, ``bfcv eval`` of a ``team_review`` config: the pre-labels and the analyst's
checked labels against SoccerTrack v2 GSR (CC BY 4.0), the analyst's time, and the pass
rule.

Data source: GSR positions and image boxes of the match's halves. Only the frames the
review labelled are read. Nothing here is fitted on GSR, so there is no leakage into the
labels; GSR's pitch positions are themselves placed by the dataset's calibration, so the
pitch rows score agreement with it, the image rows (``match_by: image``) the boxes.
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
from bfcv.team_review import TeamReviewConfig

Row = dict[str, Any]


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
    """The pitch rows of one label variant (``prelabels`` or ``checked``): team purity
    overall and per role, and Pitch Control against GSR's positions under the same model.
    For ``checked`` also Pitch Control of the own boxes with GSR's teams (what the boxes
    alone cost) and how many GSR players have no box within ``max_match_m``."""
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
        missed = int((pairs["kind"] == "missed").sum())
        rows += [
            {"check": "boxes", "variant": "checked", "metric": "gsr_players",
             "value": float(len(gsr))},
            {"check": "boxes", "variant": "checked", "metric": "gsr_players_no_box_3m",
             "value": float(missed)},
        ]  # fmt: skip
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
    rows: list[Row] = []
    for variant, (given, left) in variants.items():
        rows += variant_rows(cfg, variant, tr.labelled_feet(pre, given, left), gsr, grid)
    rows += tr.time_rows(saved)
    if cfg.match_by == "image":
        rows += image_rows(cfg, match, pre, variants)
        rows += tr.image_pass_rows(rows, cfg.pass_rule)
    else:
        rows += tr.pass_rows(rows, cfg.pass_rule)
    return rows
