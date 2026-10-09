"""Pitch Control at pass reception.

Two consecutive touches of a clip by two players of the same team are a pass, the second
touch its reception. The reception spot is the bottom centre of the receiver's box on the
pitch; Pitch Control is the passing team's control at that spot, with the players of the
pass frame and with those of the reception frame (zero-velocity model of Project 1).
Frame indices are 1-based; positions are pitch metres with the origin at a corner.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bfcv.io import ClipInfo
from bfcv.pitch_control import PitchControlConfig, PitchGrid
from bfcv.touch.config import PassRule
from bfcv.touch.first_contact import HomographyOf, bottom_centres_m, control_at
from bfcv.touch.gt_boxes import GtBox

CHECK = "pass_reception"
OK = "ok"
PASS, TURNOVER, SAME_PLAYER, UNKNOWN = "pass", "turnover", "same_player", "unknown"
KINDS = (PASS, TURNOVER, SAME_PLAYER, UNKNOWN)
# One row per pass. status is "ok" or "no homography" (spot and Pitch Control empty).
PASS_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "status",
    "pass_frame",
    "reception_frame",
    "passer_id",
    "receiver_id",
    "team",
    "x_m",
    "y_m",
    "pc_pass",
    "pc_reception",
]


@dataclass(frozen=True)
class TouchPair:
    """Two consecutive touches of a clip.

    Attributes:
        kind: ``pass`` (two players of one team), ``turnover`` (two teams),
            ``same_player`` or ``unknown`` (a touch without a player id or without a box
            of the player with a team on its frame).
        first_frame, second_frame: frames of the two touches.
        first_id, second_id: their players, None without a player id.
        team: team of the first touch, None if unknown.
    """

    kind: str
    first_frame: int
    second_frame: int
    first_id: int | None
    second_id: int | None
    team: str | None


def _team(boxes: Mapping[int, Sequence[GtBox]], frame: int, track_id: int | None) -> str | None:
    if track_id is None:
        return None
    return next((b.team for b in boxes.get(frame, ()) if b.track_id == track_id), None)


def touch_pairs(
    touches: Sequence[tuple[int, int | None]], boxes: Mapping[int, Sequence[GtBox]]
) -> list[TouchPair]:
    """Every pair of consecutive touches, by frame.

    Args:
        touches: ``(frame_idx, track_id)`` per touch of one clip.
        boxes: player boxes by frame; a player's team is that of his box on the frame.
    """
    ordered = sorted(touches, key=lambda t: t[0])
    pairs = []
    for (frame_a, id_a), (frame_b, id_b) in zip(ordered, ordered[1:], strict=False):
        team_a, team_b = _team(boxes, frame_a, id_a), _team(boxes, frame_b, id_b)
        if team_a is None or team_b is None:
            kind = UNKNOWN
        elif id_a == id_b:
            kind = SAME_PLAYER
        else:
            kind = PASS if team_a == team_b else TURNOVER
        pairs.append(TouchPair(kind, frame_a, frame_b, id_a, id_b, team_a))
    return pairs


def pass_rows(
    clip: ClipInfo,
    pairs: Sequence[TouchPair],
    boxes: Mapping[int, Sequence[GtBox]],
    homography_of: HomographyOf,
    grid: PitchGrid,
    cfg: PitchControlConfig,
) -> list[dict[str, object]]:
    """A ``PASS_COLUMNS`` row for every pass among ``pairs``.

    Args:
        clip: the clip.
        pairs: ``touch_pairs`` of the clip.
        boxes: player boxes by frame.
        homography_of: image-to-pitch homography of a frame.
        grid, cfg: Pitch Control grid and model settings.
    """
    rows = []
    for pair in pairs:
        if pair.kind != PASS:
            continue
        row: dict[str, object] = {
            "split": clip.split,
            "clip_id": clip.clip_id,
            "action_class": clip.action_class,
            "status": "no homography",
            "pass_frame": pair.first_frame,
            "reception_frame": pair.second_frame,
            "passer_id": pair.first_id,
            "receiver_id": pair.second_id,
            "team": pair.team,
            "x_m": np.nan,
            "y_m": np.nan,
            "pc_pass": np.nan,
            "pc_reception": np.nan,
        }
        on_frame = list(boxes.get(pair.second_frame, ()))
        H = homography_of(pair.second_frame)
        if H is not None:
            xy = bottom_centres_m(on_frame, H)
            spot = xy[next(i for i, b in enumerate(on_frame) if b.track_id == pair.second_id)]
            teams = [b.team for b in on_frame]
            row |= {
                "status": OK,
                "x_m": float(spot[0]),
                "y_m": float(spot[1]),
                "pc_reception": control_at(xy, teams, pair.team, spot, grid, cfg),
            }
            at_pass, H_pass = list(boxes.get(pair.first_frame, ())), homography_of(pair.first_frame)
            if H_pass is not None:
                row["pc_pass"] = control_at(
                    bottom_centres_m(at_pass, H_pass),
                    [b.team for b in at_pass],
                    pair.team,
                    spot,
                    grid,
                    cfg,
                )
        rows.append(row)
    return rows


def pass_table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """``PASS_COLUMNS`` with fixed dtypes, also for no row."""
    df = pd.DataFrame(list(rows), columns=PASS_COLUMNS)
    return df.astype(
        {
            "split": "string",
            "clip_id": "string",
            "action_class": "string",
            "status": "string",
            "pass_frame": "int64",
            "reception_frame": "int64",
            "passer_id": "int64",
            "receiver_id": "int64",
            "team": "string",
            "x_m": "float64",
            "y_m": "float64",
            "pc_pass": "float64",
            "pc_reception": "float64",
        }
    )


def match_passes(
    reference: pd.DataFrame, found: pd.DataFrame, radius: int
) -> list[tuple[int, int]]:
    """One-to-one pairs ``(reference row, found row)`` of one clip, by position.

    Two passes can pair if both their frames are within ``radius`` frames. Pairs are
    taken by ascending summed frame distance, equal ones by reference, then by found row.
    """
    ref = reference[["pass_frame", "reception_frame"]].to_numpy()
    got = found[["pass_frame", "reception_frame"]].to_numpy()
    candidates = sorted(
        (int(abs(r - g).sum()), i, j)
        for i, r in enumerate(ref)
        for j, g in enumerate(got)
        if (abs(r - g) <= radius).all()
    )
    used_ref: set[int] = set()
    used_found: set[int] = set()
    out = []
    for _, i, j in candidates:
        if i not in used_ref and j not in used_found:
            used_ref.add(i)
            used_found.add(j)
            out.append((i, j))
    return out


def _median(values: Sequence[float]) -> float:
    kept = [v for v in values if not np.isnan(v)]
    return float(np.median(kept)) if kept else float("nan")


def _ratio(a: int, b: int) -> float:
    return a / b if b else float("nan")


def compare(
    found: pd.DataFrame,
    reference: pd.DataFrame,
    clips: Sequence[ClipInfo],
    radius: int,
    far_m: float,
) -> dict[str, dict[str, float]]:
    """A pass table against the reference from the labels.

    A found pass is matched if both its frames are within ``radius`` frames of a
    reference pass, and right if both players are the reference's as well. Spot and
    Pitch Control are compared on the right ones.

    Args:
        found, reference: ``PASS_COLUMNS`` tables.
        clips: the clips scored; a clip without a row in either table counts as none.
        radius: frames.
        far_m: spot errors above this many metres are counted.

    Returns:
        scope (action class, ``All``) -> metric -> value.
    """
    scopes = [*sorted({c.action_class for c in clips}), "All"]
    count = {
        s: dict.fromkeys(("n_reference", "n_found", "n_matched", "n_right"), 0) for s in scopes
    }
    spot: dict[str, list[float]] = {s: [] for s in scopes}
    pc_pass: dict[str, list[float]] = {s: [] for s in scopes}
    pc_reception: dict[str, list[float]] = {s: [] for s in scopes}
    for clip in clips:
        ref = reference[reference["clip_id"] == clip.clip_id].reset_index(drop=True)
        got = found[found["clip_id"] == clip.clip_id].reset_index(drop=True)
        pairs = match_passes(ref, got, radius)
        for s in (clip.action_class, "All"):
            count[s]["n_reference"] += len(ref)
            count[s]["n_found"] += len(got)
            count[s]["n_matched"] += len(pairs)
        for i, j in pairs:
            r, g = ref.iloc[i], got.iloc[j]
            if r["passer_id"] != g["passer_id"] or r["receiver_id"] != g["receiver_id"]:
                continue
            for s in (clip.action_class, "All"):
                count[s]["n_right"] += 1
                spot[s].append(float(np.hypot(g["x_m"] - r["x_m"], g["y_m"] - r["y_m"])))
                pc_pass[s].append(abs(float(g["pc_pass"] - r["pc_pass"])))
                pc_reception[s].append(abs(float(g["pc_reception"] - r["pc_reception"])))
    out = {}
    for s in scopes:
        c = count[s]
        out[s] = {
            **{k: float(v) for k, v in c.items()},
            "precision": _ratio(c["n_right"], c["n_found"]),
            "recall": _ratio(c["n_right"], c["n_reference"]),
            "spot_error_median_m": _median(spot[s]),
            "n_spot_error_far": float(sum(e > far_m for e in spot[s])),
            "pc_pass_abs_diff_median": _median(pc_pass[s]),
            "pc_reception_abs_diff_median": _median(pc_reception[s]),
        }
    return out


def describe(table: pd.DataFrame, clips: Sequence[ClipInfo]) -> dict[str, dict[str, float]]:
    """What a pass table says: passes and the median Pitch Control at the reception spot."""
    out = {}
    for scope in [*sorted({c.action_class for c in clips}), "All"]:
        ids = [c.clip_id for c in clips if scope in (c.action_class, "All")]
        rows = table[table["clip_id"].isin(ids)]
        per_clip = rows.groupby("clip_id").size().reindex(ids, fill_value=0)
        out[scope] = {
            "n_clips": float(len(ids)),
            "n_passes": float(len(rows)),
            "n_clips_without_a_pass": float((per_clip == 0).sum()),
            "pc_pass_median": _median(rows["pc_pass"].tolist()),
            "pc_reception_median": _median(rows["pc_reception"].tolist()),
        }
    return out


def result_rows(
    described: Mapping[str, Mapping[str, float]], compared: Mapping[str, Mapping[str, float]]
) -> list[dict[str, object]]:
    """Results table rows (``check``, ``variant``, ``metric``, ``value``)."""
    return [
        {"check": CHECK, "variant": scope, "metric": metric, "value": float(value)}
        for part in (described, compared)
        for scope, metrics in part.items()
        for metric, value in metrics.items()
    ]


def describe_lines(name: str, described: Mapping[str, Mapping[str, float]]) -> list[str]:
    """One line per scope of ``describe``."""
    return [
        f"{name} {scope}: {int(m['n_passes'])} passes in {int(m['n_clips'])} clips "
        f"({int(m['n_clips_without_a_pass'])} without one), median PC of the passing team at "
        f"the reception spot: pass frame {m['pc_pass_median']:.2f}, reception frame "
        f"{m['pc_reception_median']:.2f}"
        for scope, m in described.items()
    ]


def compare_lines(
    compared: Mapping[str, Mapping[str, float]], radius: int, far_m: float
) -> list[str]:
    """One line per scope of ``compare``."""
    lines = []
    for scope, m in compared.items():
        right = int(m["n_right"])
        lines.append(
            f"{scope}: labelled {int(m['n_reference'])}, found {int(m['n_found'])}, both frames "
            f"within +-{radius} {int(m['n_matched'])}, both players right {right}; precision "
            f"{right}/{int(m['n_found'])} ({100 * m['precision']:.1f}%), recall "
            f"{right}/{int(m['n_reference'])} ({100 * m['recall']:.1f}%); of the right ones spot "
            f"error median {m['spot_error_median_m']:.2f} m, over {far_m:g} m "
            f"{int(m['n_spot_error_far'])}, |PC difference| median pass frame "
            f"{m['pc_pass_abs_diff_median']:.3f}, reception frame "
            f"{m['pc_reception_abs_diff_median']:.3f}"
        )
    return lines


def pass_rule_line(m: Mapping[str, float], rule: PassRule, radius: int) -> tuple[str, bool]:
    """The pass rule over all clips as a line, and whether it is met."""
    precision_ok = m["precision"] >= rule.min_precision
    recall_ok = m["recall"] >= rule.min_recall
    met = bool(precision_ok and recall_ok)
    line = (
        f"pass rule +-{radius}: precision {100 * m['precision']:.1f}% "
        f"(>= {100 * rule.min_precision:.1f}%: {'yes' if precision_ok else 'no'}), recall "
        f"{100 * m['recall']:.1f}% (>= {100 * rule.min_recall:.1f}%: "
        f"{'yes' if recall_ok else 'no'}) -> {'met' if met else 'NOT met'}"
    )
    return line, met
