"""Pressure at receipt: the nearest opponent's distance and closing speed at a reception.

For every pass of a pass table (``bfcv.touch.pass_reception``) the opponent nearest the
receiver on the reception frame is taken, with his distance on the pitch and how fast that
distance shrank over the frames before the reception. Positions are the bottom centres of
the player boxes in pitch metres; frame indices are 1-based.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bfcv.io import ClipInfo
from bfcv.touch.config import PressureConfig
from bfcv.touch.first_contact import HomographyOf, bottom_centres_m
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.pass_reception import match_passes

CHECK = "pressure_at_receipt"
OK = "ok"
# One row per pass. status is "ok" or the reason there is no pressure; closing_mps is
# empty where the receiver or the opponent has no position on the earlier frame.
PRESSURE_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "status",
    "pass_frame",
    "reception_frame",
    "passer_id",
    "receiver_id",
    "opponent_id",
    "opp_dist_m",
    "closing_mps",
]


@dataclass(frozen=True)
class Pressure:
    """The pressure on a receiver, or why there is none.

    Attributes:
        status: ``ok``, ``no homography``, ``receiver without a box`` or ``no opponent``.
        opponent_id: the opponent nearest the receiver on the reception frame.
        dist_m: their distance on the pitch in metres.
        closing_mps: m/s by which that distance shrank over the frames before the
            reception, positive if the opponent comes nearer; NaN without both positions
            on the earlier frame.
    """

    status: str
    opponent_id: int | None = None
    dist_m: float = float("nan")
    closing_mps: float = float("nan")


def _positions(
    boxes: Sequence[GtBox], homography_of: HomographyOf, frame: int
) -> dict[int, np.ndarray] | None:
    """track_id -> (2,) pitch metres on a frame, None without a homography."""
    H = homography_of(frame)
    if H is None:
        return None
    on_frame = list(boxes)
    return dict(zip((b.track_id for b in on_frame), bottom_centres_m(on_frame, H), strict=True))


def pressure_at(
    receiver_id: int,
    team: str,
    frame: int,
    boxes: Mapping[int, Sequence[GtBox]],
    homography_of: HomographyOf,
    cfg: PressureConfig,
) -> Pressure:
    """The nearest opponent of a receiver and how fast he closes.

    Args:
        receiver_id: the receiver's track id.
        team: the receiver's team; every box of another team is an opponent.
        frame: the reception frame.
        boxes: player boxes by frame.
        homography_of: image-to-pitch homography of a frame.
        cfg: frames looked back and the frame rate.
    """
    on_frame = list(boxes.get(frame, ()))
    xy = _positions(on_frame, homography_of, frame)
    if xy is None:
        return Pressure("no homography")
    if receiver_id not in xy:
        return Pressure("receiver without a box")
    opponents = [b.track_id for b in on_frame if b.team is not None and b.team != team]
    if not opponents:
        return Pressure("no opponent")
    dist = {t: float(np.hypot(*(xy[t] - xy[receiver_id]))) for t in opponents}
    nearest = min(opponents, key=lambda t: (dist[t], t))
    closing = float("nan")
    before = _positions(
        boxes.get(frame - cfg.lookback_frames, ()), homography_of, frame - cfg.lookback_frames
    )
    if before is not None and receiver_id in before and nearest in before:
        earlier = float(np.hypot(*(before[nearest] - before[receiver_id])))
        closing = (earlier - dist[nearest]) / (cfg.lookback_frames / cfg.fps)
    return Pressure(OK, nearest, dist[nearest], closing)


def pressure_rows(
    passes: pd.DataFrame,
    boxes: Mapping[int, Sequence[GtBox]],
    homography_of: HomographyOf,
    cfg: PressureConfig,
) -> list[dict[str, object]]:
    """A ``PRESSURE_COLUMNS`` row for every pass of one clip.

    Args:
        passes: the clip's rows of a pass table (``PASS_COLUMNS``).
        boxes: player boxes by frame.
        homography_of: image-to-pitch homography of a frame.
        cfg: frames looked back and the frame rate.
    """
    rows = []
    for p in passes.itertuples(index=False):
        found = pressure_at(
            int(p.receiver_id), str(p.team), int(p.reception_frame), boxes, homography_of, cfg
        )
        rows.append(
            {
                "split": p.split,
                "clip_id": p.clip_id,
                "action_class": p.action_class,
                "status": found.status,
                "pass_frame": int(p.pass_frame),
                "reception_frame": int(p.reception_frame),
                "passer_id": int(p.passer_id),
                "receiver_id": int(p.receiver_id),
                "opponent_id": pd.NA if found.opponent_id is None else found.opponent_id,
                "opp_dist_m": found.dist_m,
                "closing_mps": found.closing_mps,
            }
        )
    return rows


def pressure_table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """``PRESSURE_COLUMNS`` with fixed dtypes, also for no row."""
    df = pd.DataFrame(list(rows), columns=PRESSURE_COLUMNS)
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
            "opponent_id": "Int64",
            "opp_dist_m": "float64",
            "closing_mps": "float64",
        }
    )


def _median(values: Sequence[float]) -> float:
    kept = [v for v in values if not np.isnan(v)]
    return float(np.median(kept)) if kept else float("nan")


def _scopes(clips: Sequence[ClipInfo]) -> list[str]:
    return [*sorted({c.action_class for c in clips}), "All"]


def describe(
    table: pd.DataFrame, clips: Sequence[ClipInfo], near_m: float
) -> dict[str, dict[str, float]]:
    """What a pressure table says, per action class and over all clips.

    Returns:
        scope -> ``n_passes``, ``n_ok`` (with a nearest opponent), ``opp_dist_median_m``,
        ``n_near`` (opponent within ``near_m``), ``n_closing`` (with a closing speed),
        ``closing_median_mps`` and ``n_closing_in`` (closing speed above 0).
    """
    out = {}
    for scope in _scopes(clips):
        ids = [c.clip_id for c in clips if scope in (c.action_class, "All")]
        rows = table[table["clip_id"].isin(ids)]
        ok = rows[rows["status"] == OK]
        closing = ok["closing_mps"].dropna()
        out[scope] = {
            "n_passes": float(len(rows)),
            "n_ok": float(len(ok)),
            "opp_dist_median_m": _median(ok["opp_dist_m"].tolist()),
            "n_near": float((ok["opp_dist_m"] <= near_m).sum()),
            "n_closing": float(len(closing)),
            "closing_median_mps": _median(closing.tolist()),
            "n_closing_in": float((closing > 0).sum()),
        }
    return out


def compare(
    found: pd.DataFrame,
    reference: pd.DataFrame,
    clips: Sequence[ClipInfo],
    radius: int,
    far_m: float,
) -> dict[str, dict[str, float]]:
    """A pressure table against the reference from the labels.

    Passes are paired as in the pass eval (both frames within ``radius`` frames); only
    pairs with both players right and a nearest opponent in both tables are compared.

    Args:
        found, reference: ``PRESSURE_COLUMNS`` tables.
        clips: the clips scored.
        radius: frames.
        far_m: distance differences above this many metres are counted.

    Returns:
        scope (action class, ``All``) -> metric -> value.
    """
    scopes = _scopes(clips)
    counted = ("n_right", "n_compared", "n_same_opponent", "n_dist_far", "n_closing_compared")
    count = {s: dict.fromkeys(counted, 0) for s in scopes}
    dist: dict[str, list[float]] = {s: [] for s in scopes}
    closing: dict[str, list[float]] = {s: [] for s in scopes}
    for clip in clips:
        ref = reference[reference["clip_id"] == clip.clip_id].reset_index(drop=True)
        got = found[found["clip_id"] == clip.clip_id].reset_index(drop=True)
        for i, j in match_passes(ref, got, radius):
            r, g = ref.iloc[i], got.iloc[j]
            if r["passer_id"] != g["passer_id"] or r["receiver_id"] != g["receiver_id"]:
                continue
            both = r["status"] == OK and g["status"] == OK
            d = abs(float(g["opp_dist_m"] - r["opp_dist_m"])) if both else float("nan")
            c = abs(float(g["closing_mps"] - r["closing_mps"])) if both else float("nan")
            for s in (clip.action_class, "All"):
                count[s]["n_right"] += 1
                if not both:
                    continue
                count[s]["n_compared"] += 1
                count[s]["n_same_opponent"] += int(r["opponent_id"] == g["opponent_id"])
                count[s]["n_dist_far"] += int(d > far_m)
                dist[s].append(d)
                if not np.isnan(c):
                    count[s]["n_closing_compared"] += 1
                    closing[s].append(c)
    return {
        s: {
            **{k: float(v) for k, v in count[s].items()},
            "opp_dist_abs_diff_median_m": _median(dist[s]),
            "closing_abs_diff_median_mps": _median(closing[s]),
        }
        for s in scopes
    }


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


def describe_lines(
    name: str, described: Mapping[str, Mapping[str, float]], near_m: float
) -> list[str]:
    """One line per scope of ``describe``."""
    return [
        f"{name} {scope}: {int(m['n_passes'])} passes, {int(m['n_ok'])} with a nearest "
        f"opponent, median distance {m['opp_dist_median_m']:.2f} m, within {near_m:g} m "
        f"{int(m['n_near'])}; closing speed for {int(m['n_closing'])}, median "
        f"{m['closing_median_mps']:.2f} m/s, closing in {int(m['n_closing_in'])}"
        for scope, m in described.items()
    ]


def compare_lines(compared: Mapping[str, Mapping[str, float]], far_m: float) -> list[str]:
    """One line per scope of ``compare``."""
    return [
        f"{scope}: passes with both players right {int(m['n_right'])}, compared "
        f"{int(m['n_compared'])}; same nearest opponent {int(m['n_same_opponent'])}, "
        f"|distance difference| median {m['opp_dist_abs_diff_median_m']:.2f} m, over "
        f"{far_m:g} m {int(m['n_dist_far'])}; |closing speed difference| median "
        f"{m['closing_abs_diff_median_mps']:.2f} m/s over {int(m['n_closing_compared'])}"
        for scope, m in compared.items()
    ]
