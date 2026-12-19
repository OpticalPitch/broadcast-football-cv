"""Possession evaluation (``docs/possession.md``, section 7; ``docs/plans/ACTIVE.md``,
sections 5.12 and 5.18): the metrics of 7.3 and the baseline arms P0 and P1 of 7.5.

Condition-independent: per-frame states, durations and times in, additive sums out, so
runs pool by adding. A reference state is one of ``A``, ``B``, ``contested``,
``unattributed``, ``stopped``, a non-live state, or ``unreferenced`` (not scored). A
predicted state is one of ``A``, ``B``, ``contested``, ``unattributed``, ``unknown``,
``stopped`` or a non-live state; :func:`pred_states` turns the stage's
``team_possession`` into it.

Units: seconds of source time, metres or pixels as the caller gives them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

TEAMS = ("A", "B")
UNREFERENCED = "unreferenced"
IN_PLAY_REF = ("A", "B", "contested", "unattributed")
# Condition E scores replays and other views as one state: the engine writes no ``replay``.
NON_LIVE = "non_live"
NON_LIVE_VIEWS = ("replay", "other_view")
EPS = 1e-9


def pred_states(team_possession: Sequence[str], view_state: Sequence[str]) -> NDArray[np.str_]:
    """The stage's ``team_possession`` as a predicted state: ``none`` on a live frame is
    ``stopped`` (the contract: team ``none`` on a live frame exactly when play is
    stopped); a non-live frame is its view state."""
    team = np.asarray(team_possession, dtype=object)
    view = np.asarray(view_state, dtype=object)
    out = np.where(team == "none", "stopped", team)
    return np.where(view == "live", out, view).astype(str)


def merge_non_live(states: Sequence[str]) -> NDArray[np.str_]:
    """``states`` with ``replay`` and ``other_view`` as ``non_live``."""
    s = np.asarray(states, dtype=object)
    return np.where(np.isin(s, NON_LIVE_VIEWS), NON_LIVE, s).astype(str)


# ---------------------------------------------------------------------------------------
# Transitions


@dataclass(frozen=True)
class Transition:
    """A change of team possession, at the start of the new team's first frame."""

    t: float
    to: str


def transitions(state: Sequence[str], t: Sequence[float]) -> list[Transition]:
    """Changes between consecutive A or B frames in time order; frames of any other state
    in between are skipped (a change across a stoppage counts)."""
    s = np.asarray(state, dtype=object)
    tt = np.asarray(t, dtype=np.float64)
    ab = np.flatnonzero((s == "A") | (s == "B"))
    if len(ab) < 2:
        return []
    change = ab[1:][s[ab[1:]] != s[ab[:-1]]]
    return [Transition(float(tt[i]), str(s[i])) for i in change]


def match_transitions(
    ref: Sequence[Transition], pred: Sequence[Transition], max_s: float
) -> list[float]:
    """Signed offsets (predicted minus reference, seconds) of a one-to-one matching of
    same-direction transitions within ``max_s``: the closest pairs first (ties to the
    earlier reference, then the earlier prediction)."""
    if not ref or not pred:
        return []
    pt = np.array([p.t for p in pred])
    order = np.argsort(pt, kind="stable")
    pt = pt[order]
    pairs = []
    for i, r in enumerate(ref):
        lo = np.searchsorted(pt, r.t - max_s - EPS, side="left")
        hi = np.searchsorted(pt, r.t + max_s + EPS, side="right")
        for k in range(lo, hi):
            j = int(order[k])
            if pred[j].to == r.to:
                d = pred[j].t - r.t
                pairs.append((abs(d), i, j, d))
    pairs.sort()
    used_r: set[int] = set()
    used_p: set[int] = set()
    out = []
    for _, i, j, d in pairs:
        if i in used_r or j in used_p:
            continue
        used_r.add(i)
        used_p.add(j)
        out.append(d)
    return out


# ---------------------------------------------------------------------------------------
# Scores


def near_boundary(
    ref: Sequence[str], t: Sequence[float], dur: Sequence[float], within_s: float
) -> NDArray[np.bool_]:
    """Frames whose interval comes within ``within_s`` of a change of the reference state
    (any state, ``unreferenced`` included)."""
    s = np.asarray(ref, dtype=object)
    tt = np.asarray(t, dtype=np.float64)
    end = tt + np.asarray(dur, dtype=np.float64)
    if len(s) < 2:
        return np.zeros(len(s), bool)
    b = tt[1:][s[1:] != s[:-1]]
    if not len(b):
        return np.zeros(len(s), bool)
    # The nearest boundary at or after each frame's start, and the last one before it.
    k = np.searchsorted(b, tt, side="left")
    after = b[np.clip(k, 0, len(b) - 1)]
    before = b[np.clip(k - 1, 0, len(b) - 1)]
    near_after = (k < len(b)) & (after < end + within_s - EPS)
    near_before = (k > 0) & (before > tt - within_s + EPS)
    return near_after | near_before


@dataclass
class Score:
    """Additive sums of one or more runs (seconds unless named otherwise)."""

    referenced: float = 0.0
    ref_ab: float = 0.0
    ref_in_play: float = 0.0
    both: float = 0.0
    match: float = 0.0
    state_match: float = 0.0
    confusion: Counter[tuple[str, str]] = field(default_factory=Counter)
    reasons: Counter[tuple[str, str]] = field(default_factory=Counter)
    n_ref_tr: int = 0
    n_pred_tr: int = 0
    offsets: list[float] = field(default_factory=list)
    share_errors: list[float] = field(default_factory=list)
    share_errors_both: list[float] = field(default_factory=list)

    def add(self, other: Score) -> None:
        for name in ("referenced", "ref_ab", "ref_in_play", "both", "match", "state_match"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.confusion.update(other.confusion)
        self.reasons.update(other.reasons)
        self.n_ref_tr += other.n_ref_tr
        self.n_pred_tr += other.n_pred_tr
        self.offsets += other.offsets
        self.share_errors += other.share_errors
        self.share_errors_both += other.share_errors_both


def pool(scores: Iterable[Score]) -> Score:
    out = Score()
    for s in scores:
        out.add(s)
    return out


def share_from_sums(s: Score) -> Score:
    """``s`` with the share errors of its summed seconds in place of its runs' own: a
    match's share error over all its windows (empty without A or B time on either side)."""

    def share(side: int, both: bool) -> float:
        team = Counter[str]()
        for pair, v in s.confusion.items():
            if pair[side] in TEAMS and (not both or pair[1 - side] in TEAMS):
                team[pair[side]] += v
        return _ratio(team["A"], team["A"] + team["B"])

    errors = [100.0 * (share(1, both) - share(0, both)) for both in (False, True)]
    own, on_both = ([e] if np.isfinite(e) else [] for e in errors)
    return replace(s, share_errors=own, share_errors_both=on_both)


def _a_share(state: NDArray[np.object_], dur: NDArray[np.float64]) -> float:
    a = float(dur[state == "A"].sum())
    b = float(dur[state == "B"].sum())
    return a / (a + b) if a + b > 0 else float("nan")


def _transition_sums(
    ref: NDArray[np.object_], pred: NDArray[np.object_], t: NDArray[np.float64], max_s: float
) -> tuple[int, int, list[float]]:
    """Reference and predicted transitions of consecutive frames, and the matched offsets.
    Predicted changes outside the referenced span are not counted as spurious."""
    rt, pt = transitions(ref, t), transitions(pred, t)
    span = np.flatnonzero(ref != UNREFERENCED)
    if len(span):
        lo, hi = t[span[0]], t[span[-1]]
        pt = [x for x in pt if lo - EPS <= x.t <= hi + EPS]
    return len(rt), len(pt), match_transitions(rt, pt, max_s)


def score_run(
    ref: Sequence[str],
    pred: Sequence[str],
    dur: Sequence[float],
    t: Sequence[float],
    keep: Sequence[bool] | None = None,
    reason: Sequence[str] | None = None,
    max_transition_s: float = 3.0,
    segment: Sequence[int] | None = None,
) -> Score:
    """The sums of one run: frames with ``keep`` false and ``unreferenced`` frames are not
    scored. Transitions come from all frames (they are moments, not frames) and are left
    out when ``keep`` is given, so a boundary-filtered score carries none. ``reason``
    (the stage's reason codes) splits reference A or B time into ``match``, ``wrong``
    and ``abstain`` by reason. With ``segment`` (an id per frame, negative for none),
    transitions are counted and matched inside each segment only, never across two."""
    r = np.asarray(ref, dtype=object)
    p = np.asarray(pred, dtype=object)
    d = np.asarray(dur, dtype=np.float64)
    tt = np.asarray(t, dtype=np.float64)
    if not (len(r) == len(p) == len(d) == len(tt)):
        raise ValueError("score_run: ref, pred, dur and t differ in length")
    scored = r != UNREFERENCED
    if keep is not None:
        scored &= np.asarray(keep, dtype=bool)
    r, p, d = r[scored], p[scored], d[scored]
    ref_ab = np.isin(r, TEAMS)
    pred_ab = np.isin(p, TEAMS)
    both = ref_ab & pred_ab
    hit = both & (p == r)
    s = Score(
        referenced=float(d.sum()),
        ref_ab=float(d[ref_ab].sum()),
        ref_in_play=float(d[np.isin(r, IN_PLAY_REF)].sum()),
        both=float(d[both].sum()),
        match=float(d[hit].sum()),
        state_match=float(d[r == p].sum()),
    )
    frame = pd.DataFrame({"r": r, "p": p, "d": d})
    for (rr, pp), v in frame.groupby(["r", "p"], sort=True)["d"].sum().items():
        s.confusion[(str(rr), str(pp))] += float(v)
    if reason is not None:
        rs = np.asarray(reason, dtype=object)[scored]
        kind = np.where(hit, "match", np.where(both, "wrong", "abstain"))
        sub = pd.DataFrame({"k": kind[ref_ab], "reason": rs[ref_ab], "d": d[ref_ab]})
        for (k, rc), v in sub.groupby(["k", "reason"], sort=True)["d"].sum().items():
            s.reasons[(str(k), str(rc))] += float(v)
    if keep is None:
        all_r, all_p = np.asarray(ref, dtype=object), np.asarray(pred, dtype=object)
        seg = np.zeros(len(tt), np.int64) if segment is None else np.asarray(segment)
        if len(seg) != len(tt):
            raise ValueError("score_run: segment differs in length")
        for k in np.unique(seg[seg >= 0]):
            on = seg == k
            n_ref, n_pred, off = _transition_sums(all_r[on], all_p[on], tt[on], max_transition_s)
            s.n_ref_tr += n_ref
            s.n_pred_tr += n_pred
            s.offsets += off
    share_r, share_p = _a_share(r, d), _a_share(p, d)
    if np.isfinite(share_r) and np.isfinite(share_p):
        s.share_errors.append(100.0 * (share_p - share_r))
    sb_r, sb_p = _a_share(r[both], d[both]), _a_share(p[both], d[both])
    if np.isfinite(sb_r) and np.isfinite(sb_p):
        s.share_errors_both.append(100.0 * (sb_p - sb_r))
    return s


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def metrics(s: Score) -> dict[str, float]:
    """Section 7.3's metrics of a score (rates per minute of referenced in-play time)."""
    off = np.abs(np.asarray(s.offsets, dtype=np.float64))
    minutes = s.ref_in_play / 60.0
    wrong = s.both - s.match
    pred_time = Counter[str]()
    ref_time = Counter[str]()
    for (r, p), v in s.confusion.items():
        pred_time[p] += v
        ref_time[r] += v
    out = {
        "referenced_s": s.referenced,
        "ref_ab_s": s.ref_ab,
        "conditional_accuracy": _ratio(s.match, s.both),
        "all_interval_accuracy": _ratio(s.match, s.ref_ab),
        "known_team_coverage": _ratio(s.both, s.ref_ab),
        "wrong_confident": _ratio(wrong, s.ref_ab),
        "state_accuracy": _ratio(s.state_match, s.referenced),
        "transitions_ref": float(s.n_ref_tr),
        "transitions_pred": float(s.n_pred_tr),
        "transitions_matched": float(len(off)),
        "transition_offset_median_s": float(np.median(off)) if len(off) else float("nan"),
        "transition_offset_p90_s": float(np.quantile(off, 0.9)) if len(off) else float("nan"),
        "transitions_missed_per_min": _ratio(s.n_ref_tr - len(off), minutes),
        "transitions_spurious_per_min": _ratio(s.n_pred_tr - len(off), minutes),
        "share_error_abs_mean_pts": (
            float(np.mean(np.abs(s.share_errors))) if s.share_errors else float("nan")
        ),
        "share_error_abs_max_pts": (
            float(np.max(np.abs(s.share_errors))) if s.share_errors else float("nan")
        ),
        "share_error_both_abs_mean_pts": (
            float(np.mean(np.abs(s.share_errors_both))) if s.share_errors_both else float("nan")
        ),
    }
    for state in ("contested", "unattributed", "unknown", "stopped"):
        out[f"pred_{state}_share"] = _ratio(pred_time[state], s.referenced)
    for state in ("unattributed", "stopped"):
        out[f"ref_{state}_share"] = _ratio(ref_time[state], s.referenced)
    return out


def same_frames_hits(
    ref: Sequence[str], a: Sequence[str], b: Sequence[str], dur: Sequence[float]
) -> tuple[float, float, float]:
    """On the reference A or B frames where arms ``a`` and ``b`` both decide: the seconds
    ``a`` matches, the seconds ``b`` matches, and those frames' seconds (section 8's
    comparison with P1). Sums, so runs pool by adding."""
    r = np.asarray(ref, dtype=object)
    pa = np.asarray(a, dtype=object)
    pb = np.asarray(b, dtype=object)
    d = np.asarray(dur, dtype=np.float64)
    on = np.isin(r, TEAMS) & np.isin(pa, TEAMS) & np.isin(pb, TEAMS)
    return (
        float(d[on & (pa == r)].sum()),
        float(d[on & (pb == r)].sum()),
        float(d[on].sum()),
    )


def wrong_spans(
    ref: Sequence[str],
    pred: Sequence[str],
    dur: Sequence[float],
    t: Sequence[float],
    reason: Sequence[str],
) -> pd.DataFrame:
    """The maximal runs of frames where the reference names one team and the prediction
    the other, in time order: ``ref``, ``pred``, ``first`` and ``last`` (frame positions),
    ``start_s``, ``seconds`` and the ``reason`` that holds longest in the run."""
    r, p = np.asarray(ref, dtype=object), np.asarray(pred, dtype=object)
    d, tt = np.asarray(dur, dtype=np.float64), np.asarray(t, dtype=np.float64)
    rs = np.asarray(reason, dtype=object)
    wrong = np.flatnonzero(np.isin(r, TEAMS) & np.isin(p, TEAMS) & (r != p))
    new = np.ones(len(wrong), bool)
    new[1:] = (np.diff(wrong) != 1) | (r[wrong[1:]] != r[wrong[:-1]])
    rows = []
    for run in np.split(wrong, np.flatnonzero(new)[1:]) if len(wrong) else ():
        held = Counter[str]()
        for i in run:
            held[str(rs[i])] += float(d[i])
        a, b = int(run[0]), int(run[-1])
        rows.append((str(r[a]), str(p[a]), a, b, float(tt[a]), float(d[run].sum()),
                     held.most_common(1)[0][0]))  # fmt: skip
    columns = ["ref", "pred", "first", "last", "start_s", "seconds", "reason"]
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------------------
# Selection and uncertainty over matches


def leave_one_match_out(
    scores: Mapping[str, Mapping[int, Score]],
    match_of: Mapping[str, str],
    choose: Callable[[Mapping[int, Score]], int],
) -> tuple[dict[str, int], int]:
    """``choose`` applied to the pooled scores per grid point (``scores``: run, then grid
    point): per held-out match on the other matches' runs, and once on all runs."""
    points = sorted(next(iter(scores.values())))

    def pooled(runs: Iterable[str]) -> dict[int, Score]:
        names = list(runs)
        return {i: pool(scores[r][i] for r in names) for i in points}

    folds = {
        m: choose(pooled(r for r in scores if match_of[r] != m))
        for m in sorted(set(match_of.values()))
    }
    return folds, choose(pooled(scores))


def bootstrap_ratio(
    num: Sequence[float], den: Sequence[float], draws: int, seed: int, level: float
) -> tuple[float, float]:
    """The central ``level`` interval of ``sum(num) / sum(den)`` under resampling the
    matches (one entry each) with replacement; draws without any ``den`` are left out, NaN
    if that is all of them. The same seed gives the same draws for every quantity."""
    n, d = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    pick = np.random.default_rng(seed).integers(0, len(n), size=(draws, len(n)))
    top, bottom = n[pick].sum(axis=1), d[pick].sum(axis=1)
    ok = bottom > 0
    if not ok.any():
        return float("nan"), float("nan")
    lo, hi = np.quantile(top[ok] / bottom[ok], [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------------------
# Baseline arms


def nearest_player(people: pd.DataFrame, ball: pd.DataFrame) -> pd.DataFrame:
    """Per frame of ``ball`` (``frame``, ``x``, ``y``; NaN where there is no ball), the
    nearest of ``people`` (``frame``, ``track_id``, ``team``, ``x``, ``y``): ``frame``,
    ``track_id``, ``team``, ``dist``; no row where the frame has no ball or no person.
    With a column ``unit`` in ``people`` each distance is divided by that player's unit
    (the box height, for distances in box heights)."""
    b = ball.dropna(subset=["x", "y"])
    m = people.merge(b[["frame", "x", "y"]], on="frame", suffixes=("", "_ball"))
    if m.empty:
        return pd.DataFrame({"frame": [], "track_id": [], "team": [], "dist": []})
    m["dist"] = np.hypot(m["x"] - m["x_ball"], m["y"] - m["y_ball"])
    if "unit" in m.columns:
        m["dist"] /= m["unit"]
    m = m.sort_values(["frame", "dist", "track_id"], kind="stable")
    first = m.drop_duplicates("frame", keep="first")
    return first[["frame", "track_id", "team", "dist"]].reset_index(drop=True)


def p0_states(frames: Sequence[int], nearest: pd.DataFrame) -> NDArray[np.str_]:
    """Arm P0: the team of the nearest player on each frame with a ball and a player;
    ``unknown`` elsewhere and where that player's team is not A or B."""
    team = nearest.set_index("frame")["team"].reindex(np.asarray(frames))
    out = team.where(team.isin(TEAMS), "unknown")
    return out.to_numpy(str)


def p1_states(
    frames: Sequence[int],
    people_px: pd.DataFrame,
    ball_px: pd.DataFrame,
    radius_px: float,
    frames_needed: int,
) -> NDArray[np.str_]:
    """Arm P1, the reference reel's rule: a player gains possession on the
    ``frames_needed``-th consecutive frame with the ball within ``radius_px`` of their
    foot point (``people_px``: ``frame``, ``track_id``, ``team``, ``x``, ``y``; ``ball_px``:
    ``frame``, ``x``, ``y``, NaN without a ball). The team holds until another player
    qualifies; of several qualifying on one frame the nearest. ``unknown`` before the
    first. A frame missing from a track's rows breaks its streak."""
    fr = np.asarray(frames, dtype=np.int64)
    b = ball_px.dropna(subset=["x", "y"])
    m = people_px.merge(b[["frame", "x", "y"]], on="frame", suffixes=("", "_ball"))
    m["dist"] = np.hypot(m["x"] - m["x_ball"], m["y"] - m["y_ball"])
    within = m[m["dist"] <= radius_px + EPS].sort_values(["track_id", "frame"], kind="stable")
    if within.empty:
        return np.full(len(fr), "unknown")
    f = within["frame"].to_numpy(np.int64)
    trk = within["track_id"].to_numpy(np.int64)
    new_run = np.ones(len(f), bool)
    new_run[1:] = (trk[1:] != trk[:-1]) | (f[1:] != f[:-1] + 1)
    run_id = np.cumsum(new_run)
    pos = np.arange(len(f)) - np.flatnonzero(new_run)[run_id - 1]
    qual = within[pos + 1 == frames_needed].sort_values(["frame", "dist", "track_id"])
    qual = qual.drop_duplicates("frame", keep="first")
    team = qual.set_index("frame")["team"].reindex(fr).ffill()
    return team.fillna("unknown").to_numpy(str)


def summary(scores: Mapping[str, Score]) -> pd.DataFrame:
    """One row of :func:`metrics` per name."""
    return pd.DataFrame({k: metrics(v) for k, v in scores.items()}).T
