"""Analyst exports of a possession run (``docs/plans/ACTIVE.md``, step 2.4;
``docs/possession.md`` sections 6 and 8).

Three files beside ``run.json``, computed from the ``possession`` table (and the ``ball``
table's calibration flag) only; nothing here runs a model or changes a possession value:

- ``possession_spans.csv``: one row per maximal run of frames of one shot with one team
  possession value (contract table ``possession_spans``). A cut always ends a span: a cut
  resets every state, so a value is never carried across it.
- ``match_stats.json``: section 6.1's partition of source time, its derived durations and
  section 6.3's shares, each with its numerator and denominator, the limits that shape
  possession and every threshold used.
- ``quality_report.json``: section 6.2's overlapping measures (ball observation,
  calibration and evidence coverage of live view, ball states inside possession, unknown
  time after cuts), time by reason code, rejected balls and shot counts.

Every duration is a sum of the table's ``dur_s``, so the partition and the spans each sum
to the source duration. A share whose denominator is zero is null, never NaN. No share is
extrapolated beyond the segment's observed live time (section 6.3).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.engine import schema

# Bump when an export's content or layout changes.
EXPORT_VERSION = "1"
SPANS_FILE = "possession_spans.csv"
STATS_FILE = "match_stats.json"
QUALITY_FILE = "quality_report.json"
FILES = (SPANS_FILE, STATS_FILE, QUALITY_FILE)
# Floats in the files: twelve significant digits, so float noise (3.7199999999999998) is
# not written; seconds keep microseconds up to a day of video.
CSV_FLOAT = "%.12g"
# Relative tolerance of duration sums (floats summed in different orders).
SUM_RTOL = 1e-9

# Section 6.1's partition: its name in the export, by (view state, team possession).
PARTITION = ("replay", "other_view", "unknown_view", "stopped", "team_a", "team_b",
             "contested", "unattributed", "unknown_live")  # fmt: skip
_LIVE_ROW = {
    "none": "stopped",
    "A": "team_a",
    "B": "team_b",
    "contested": "contested",
    "unattributed": "unattributed",
    "unknown": "unknown_live",
}
_NON_LIVE_ROW = {"replay": "replay", "other_view": "other_view", "unknown": "unknown_view"}
SCOPE = (
    "Observed live time of this segment only: not claimed for the whole match or the "
    "unobserved time, and never extrapolated (docs/possession.md 6.3)."
)
REPLAY_NOTE = (
    "No replay detector exists (ACTIVE.md risk 5): a replay on the main camera counts as "
    "live view, so replay is 0 by construction, not by observation."
)
GAPS_NOTE = "Not recorded: the footage registry holds no source gaps."


class ExportError(ValueError):
    """Tables an export cannot be computed from."""


# ---------------------------------------------------------------------------------------
# Helpers


def _valid(poss: pd.DataFrame) -> pd.DataFrame:
    schema.validate("possession", poss)
    return poss.sort_values("frame").reset_index(drop=True)


def _ratio(num: float, den: float) -> float | None:
    return num / den if den > 0 else None


def _share(num: float, den: float, den_name: str) -> dict[str, Any]:
    return {"value": _ratio(num, den), "numerator_s": num, "denominator_s": den,
            "denominator": den_name}  # fmt: skip


def _seconds(dur: np.ndarray, mask: np.ndarray) -> float:
    return float(dur[mask].sum())


def _check_sum(what: str, total: float, source: float) -> None:
    if not math.isclose(total, source, rel_tol=SUM_RTOL, abs_tol=1e-12):
        raise ExportError(f"{what} sums to {total} s, the source to {source} s")


def _runs(values: np.ndarray, shots: np.ndarray) -> np.ndarray:
    """Start index of each maximal run of equal ``values`` within one shot."""
    if len(values) == 0:
        return np.zeros(0, dtype=np.int64)
    change = (values[1:] != values[:-1]) | (shots[1:] != shots[:-1])
    return np.concatenate([[0], np.flatnonzero(change) + 1]).astype(np.int64)


def _meta(kind: str, run_id: str, stage_key: str, commercial_status: str) -> dict[str, Any]:
    return {
        "export": kind,
        "export_version": EXPORT_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "run_id": run_id,
        "possession_stage_key": stage_key,
        "commercial_status": commercial_status,
    }


def _run_id(poss: pd.DataFrame) -> str:
    ids = poss["run_id"].unique()
    if len(ids) > 1:
        raise ExportError(f"possession: rows of several runs {sorted(ids)[:3]}")
    return str(ids[0]) if len(ids) else ""


# ---------------------------------------------------------------------------------------
# Spans


def possession_spans(poss: pd.DataFrame) -> pd.DataFrame:
    """``possession_spans``: one row per maximal run of one shot and one team value.

    ``end_reason`` is the reason code of the frame after the span when it is in the same
    shot; ``shot_end`` when the next frame starts another shot; ``run_end`` after the
    run's last frame.

    Raises:
        SchemaError: if ``poss`` breaks its contract.
    """
    p = _valid(poss)
    n = len(p)
    if n == 0:
        return schema.empty_table("possession_spans")
    team = p["team_possession"].to_numpy(str)
    shot = p["shot_id"].to_numpy(np.int64)
    frame = p["frame"].to_numpy(np.int64)
    t = p["t_s"].to_numpy(float)
    dur = p["dur_s"].to_numpy(float)
    reason = p["reason"].to_numpy(str)
    ev = p["evidence_mode"].to_numpy(str)
    observed = p["ball_obs"].to_numpy(str) == "observed"
    ctrl = p["controller_track_id"]

    start = _runs(team, shot)
    stop = np.append(start[1:], n)  # exclusive
    ends = []
    for b in stop:
        if b == n:
            ends.append("run_end")
        elif shot[b] != shot[b - 1]:
            ends.append("shot_end")
        else:
            ends.append(str(reason[b]))
    cum = np.concatenate([[0.0], np.cumsum(dur)])

    def part(mask: np.ndarray) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(np.where(mask, dur, 0.0))])
        return (c[stop] - c[start]) / (cum[stop] - cum[start])

    n_ctrl = [int(ctrl.iloc[a:b].dropna().nunique()) for a, b in zip(start, stop, strict=True)]
    spans = pd.DataFrame(
        {
            "run_id": p["run_id"].to_numpy(str)[start],
            "span_id": np.arange(len(start), dtype=np.int64),
            "shot_id": shot[start],
            "view_state": p["view_state"].to_numpy(str)[start],
            "team_possession": team[start],
            "first_frame": frame[start],
            "last_frame": frame[stop - 1],
            "n_frames": (stop - start).astype(np.int64),
            "start_t_s": t[start],
            "end_t_s": t[start] + (cum[stop] - cum[start]),
            "dur_s": cum[stop] - cum[start],
            "start_reason": reason[start],
            "end_reason": ends,
            "spatial_share": part(ev == "spatial"),
            "image_share": part(ev == "image"),
            "ball_observed_share": part(observed),
            "n_controllers": np.asarray(n_ctrl, dtype=np.int64),
        }
    )
    schema.validate("possession_spans", spans)
    _check_sum("spans", float(spans["dur_s"].sum()), float(dur.sum()))
    return spans


def read_spans(path: Path) -> pd.DataFrame:
    """A ``possession_spans.csv``, typed and validated.

    Raises:
        SchemaError: if it does not match the contract.
    """
    spec = schema.table_spec("possession_spans")
    dtypes = {"int": "int64", "float": "float64", "str": "string", "bool": "bool"}
    df = pd.read_csv(path, dtype={c.name: dtypes[c.kind] for c in spec.columns})
    for c in spec.columns:
        if c.kind == "str":
            df[c.name] = df[c.name].astype(object)
    schema.validate("possession_spans", df)
    return df


# ---------------------------------------------------------------------------------------
# Match statistics (section 6.1 and 6.3)


def partition(poss: pd.DataFrame) -> dict[str, float]:
    """Section 6.1's partition: seconds per row, in ``PARTITION`` order; the rows sum to
    the source duration.

    Raises:
        SchemaError: if ``poss`` breaks its contract.
        ExportError: if the rows do not sum to the source duration.
    """
    p = _valid(poss)
    dur = p["dur_s"].to_numpy(float)
    live = p["view_state"].to_numpy(str) == "live"
    row = np.where(
        live,
        p["team_possession"].map(_LIVE_ROW).to_numpy(object),
        p["view_state"].map(_NON_LIVE_ROW).to_numpy(object),
    )
    out = {name: _seconds(dur, row == name) for name in PARTITION}
    _check_sum("partition", sum(out.values()), float(dur.sum()))
    return out


def match_stats(
    poss: pd.DataFrame,
    *,
    params: Mapping[str, Any],
    source: Mapping[str, Any],
    stage_key: str,
    commercial_status: str,
) -> dict[str, Any]:
    """``match_stats.json``: the partition, derived durations and shares, every one with
    its denominator, plus the limits and thresholds behind them.

    Raises:
        SchemaError: if ``poss`` breaks its contract.
        ExportError: if the partition does not sum to the source duration.
    """
    p = _valid(poss)
    d = partition(p)
    dur = p["dur_s"].to_numpy(float)
    live = p["view_state"].to_numpy(str) == "live"
    k_in_play = _seconds(
        dur,
        live
        & (p["team_possession"].to_numpy(str) == "unknown")
        & (p["play_state"].to_numpy(str) == "in_play"),
    )
    known = d["team_a"] + d["team_b"]
    live_view = sum(d[k] for k in ("stopped", "team_a", "team_b", "contested",
                                   "unattributed", "unknown_live"))  # fmt: skip
    source_s = float(dur.sum())
    derived = {
        "source": source_s,
        "live_view": live_view,
        "in_play": known + d["contested"] + d["unattributed"] + k_in_play,
        "unobserved": d["replay"] + d["other_view"],
        "unknown": d["unknown_live"] + d["unknown_view"],
        "known_team": known,
    }
    first_t = float(p["t_s"].iloc[0]) if len(p) else 0.0
    return {
        **_meta("match_stats", _run_id(p), stage_key, commercial_status),
        "source": {
            k: source.get(k) for k in ("path", "fingerprint", "processed_fps", "team_a", "team_b")
        },  # fmt: skip
        "scope": SCOPE,
        "time": {"first_t_s": first_t, "end_t_s": first_t + source_s, "frames": len(p)},
        "durations_s": d,
        "derived_s": derived,
        "shares": {
            "team_a": _share(d["team_a"], known, "team_a + team_b"),
            "team_b": _share(d["team_b"], known, "team_a + team_b"),
            "known_team_of_live_view": _share(known, live_view, "live_view"),
            "known_team_of_source": _share(known, source_s, "source"),
        },
        "excluded_s": {
            k: d[k]
            for k in (
                "contested",
                "unattributed",
                "unknown_live",
                "stopped",
                "replay",
                "other_view",
                "unknown_view",
            )
        },  # fmt: skip
        "limits_s": {k: params.get(k) for k in ("t_flight_max", "t_loose_max")},
        "thresholds": dict(params),
        "replay_detected": False,
        "replay_note": REPLAY_NOTE,
        "registry_gaps_s": None,
        "registry_gaps_note": GAPS_NOTE,
    }


# ---------------------------------------------------------------------------------------
# Quality report (section 6.2)


def _cover(seconds: float, live_view: float) -> dict[str, Any]:
    return {"seconds": seconds, "share_of_live_view": _ratio(seconds, live_view)}


def quality_report(
    poss: pd.DataFrame,
    ball: pd.DataFrame,
    *,
    stage_key: str,
    commercial_status: str,
) -> dict[str, Any]:
    """``quality_report.json``: section 6.2's coverages of live view, ball states inside
    possession, unknown live time after cuts, time per reason code, rejected balls and
    shot counts.

    Unknown after cuts: in each live shot, the ``unknown`` time before its first player
    control (all of it when the shot has none). The run's first shot starts with the same
    reset as a cut; its part is also given apart (``seconds_after_run_start``).

    Raises:
        SchemaError: if a table breaks its contract.
        ExportError: if ``ball`` does not hold exactly the possession table's frames.
    """
    p = _valid(poss)
    schema.validate("ball", ball)
    b = ball.sort_values("frame")
    if not np.array_equal(b["frame"].to_numpy(np.int64), p["frame"].to_numpy(np.int64)):
        raise ExportError("ball and possession tables hold different frames")
    dur = p["dur_s"].to_numpy(float)
    live = p["view_state"].to_numpy(str) == "live"
    team = p["team_possession"].to_numpy(str)
    obs = p["ball_obs"].to_numpy(str)
    ev = p["evidence_mode"].to_numpy(str)
    control = p["ball_control"].to_numpy(str)
    height = p["ball_height"].to_numpy(str)
    shot = p["shot_id"].to_numpy(np.int64)
    reason = p["reason"].to_numpy(str)
    L = _seconds(dur, live)  # noqa: N806 (section 6.1's symbol)

    in_poss = live & np.isin(team, ("A", "B"))
    den = _seconds(dur, in_poss)
    states = {
        "in_flight": height == "in_flight",
        "loose": control == "loose",
        "ball_missing": obs == "missing",
        "ball_rejected": obs == "rejected",
    }
    any_state = np.logical_or.reduce(list(states.values()))
    inside: dict[str, Any] = {"denominator_s": den, "denominator": "team_a + team_b"}
    for name, mask in (*states.items(), ("any", any_state)):
        s = _seconds(dur, in_poss & mask)
        inside[name] = {"seconds": s, "share": _ratio(s, den)}

    # Unknown after cuts: per live shot, unknown time before the first player control.
    after = np.zeros(len(p), dtype=bool)
    live_shots = 0
    for sid in pd.unique(shot[live]):
        idx = np.flatnonzero(live & (shot == sid))
        live_shots += 1
        ctl = np.flatnonzero(control[idx] == "player")
        upto = idx if len(ctl) == 0 else idx[: ctl[0]]
        after[upto] = team[upto] == "unknown"
    k_total = _seconds(dur, live & (team == "unknown"))
    after_s = _seconds(dur, after)
    first_shot = shot == shot[0] if len(p) else np.zeros(0, dtype=bool)

    rejected = live & (obs == "rejected")
    boxes = _seconds(dur, live & np.isin(obs, ("observed", "rejected")))
    rej_runs = 0
    if rejected.any():
        starts = _runs(rejected, shot)
        rej_runs = int(rejected[starts].sum())

    reason_s = {r: _seconds(dur, reason == r) for r in schema.POSSESSION_REASONS}
    _check_sum("reason durations", sum(reason_s.values()), float(dur.sum()))
    n_shots = int(len(pd.unique(shot)))
    return {
        **_meta("quality_report", _run_id(p), stage_key, commercial_status),
        "live_view_s": L,
        "ball_observation": {
            k: _cover(_seconds(dur, live & (obs == k)), L) for k in schema.BALL_OBS
        },  # fmt: skip
        "calibration_valid": _cover(_seconds(dur, live & b["calib_valid"].to_numpy(bool)), L),
        "evidence": {k: _cover(_seconds(dur, live & (ev == k)), L) for k in ("spatial", "image")},
        "inside_possession": inside,
        "unknown_after_cuts": {
            "seconds": after_s,
            "seconds_after_run_start": _seconds(dur, after & first_shot),
            "share_of_unknown_live": _ratio(after_s, k_total),
            "live_shots": live_shots,
        },
        "reason_s": reason_s,
        "rejected_balls": {
            "seconds": _seconds(dur, rejected),
            "runs": rej_runs,
            "share_of_ball_boxes": _ratio(_seconds(dur, rejected), boxes),
        },
        "shots": {"total": n_shots, "live": live_shots, "cuts": max(n_shots - 1, 0)},
    }


# ---------------------------------------------------------------------------------------
# Files


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.partial")
    tmp.write_text(text)
    os.replace(tmp, path)


def _tidy(value: Any) -> Any:
    """Floats to ``CSV_FLOAT``'s twelve significant digits, recursively."""
    if isinstance(value, float):
        return float(CSV_FLOAT % value)
    if isinstance(value, Mapping):
        return {k: _tidy(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_tidy(v) for v in value]
    return value


def _json(value: Mapping[str, Any]) -> str:
    return json.dumps(_tidy(value), indent=2, allow_nan=False) + "\n"


def write_exports(
    directory: Path,
    poss: pd.DataFrame,
    ball: pd.DataFrame,
    *,
    params: Mapping[str, Any],
    source: Mapping[str, Any],
    stage_key: str,
    commercial_status: str,
) -> dict[str, Path]:
    """Compute all three exports, then write them into ``directory``; each file replaces
    an older one in one move. Nothing is written if any export fails.

    Raises:
        SchemaError, ExportError: as the export functions do.
    """
    spans = possession_spans(poss)
    stats = match_stats(poss, params=params, source=source, stage_key=stage_key,
                        commercial_status=commercial_status)  # fmt: skip
    quality = quality_report(poss, ball, stage_key=stage_key,
                             commercial_status=commercial_status)  # fmt: skip
    directory.mkdir(parents=True, exist_ok=True)
    texts = {
        SPANS_FILE: spans[schema.table_spec("possession_spans").names].to_csv(
            index=False, float_format=CSV_FLOAT
        ),
        STATS_FILE: _json(stats),
        QUALITY_FILE: _json(quality),
    }
    paths = {}
    for name, text in texts.items():
        paths[name] = directory / name
        _write_atomic(paths[name], text)
    return paths
