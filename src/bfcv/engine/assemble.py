"""Assembly stage: people and ball in pitch metres (``docs/plans/ACTIVE.md``, step 1.7a,
section 5.7).

The stage reads ``frames``, ``shots``, ``tracklets``, ``tracklet_teams``, ``ball_image``
and ``calibration`` and writes ``tracks`` and ``ball``. It runs no model. Nothing is
carried across a cut: linking, gap fill and velocity work inside one shot, and
``match_track_id`` stays null.

1. People. Each tracklet row's foot point (box bottom middle) through its frame's
   homography; no metres where the calibration is invalid (``calib_valid`` false). A
   tracklet the teams stage cut (several ``tracklet_teams`` rows) is one tracklet per part.
2. Keepers (``keeper.rule: position``, G3). A tracklet of stage role player or unknown in
   a shot of ``shot_types``, with metres on at least ``min_calib_share`` of its rows, is
   a keeper when, on at least ``keeper_share`` of those rows, it is the non-referee person
   of its frame nearest one goal line and inside that goal's penalty area. Its team is
   the teams stage's side vote (``teams.side_vote``) on pitch x against the tracklets
   labelled by kit: role goalkeeper and ``keeper_side``; without a majority, role
   goalkeeper, team unknown (reason ``outlier``, as the teams stage).
3. Linking (``linking.mode``), per shot, by ``tracklets.associate``: one assignment,
   tracklets of known, different teams (A, B, referee) never linked. ``image`` measures
   foot-point distance in box heights times ``nominal_height_m`` (step 1.4's K1);
   ``pitch`` in metres between a tracklet's last and the next one's first row with
   metres (step 1.4's K2), so a tracklet without metres links to nothing. A track takes
   the ``track_id`` of its first tracklet. With ``inherit``, an unknown tracklet in a
   track whose known tracklets are all A (or all B) takes that team (``linked``).
4. Gap fill. Inside a track, between two consecutive rows with metres at most
   ``gap_fill_max_s`` apart: a row on every frame in between that has a valid
   calibration, on the straight line in pitch metres; the box keeps the interpolated
   width and height, placed at the foot point the inverse homography gives.
5. Velocity. A least-squares line over each track's positions within ``window_s``
   around the row (``bfcv.velocity``'s estimator, in sliding sums so a long track does not
   need a square matrix); null with fewer than ``min_samples`` positions in the window or
   a speed over ``max_speed_mps``.
6. Ball. The image box's ground contact point (``x_px``, ``y_px + diameter_px / 2``)
   through the homography on observed and bridged rows with a valid calibration.
   ``size_ratio``: the observed diameter over the image width a ball of ``diameter_m``
   would have lying at that ground point (the homography's metres per pixel along the
   image's x axis there). A raised ball projects farther from the camera than it is, where
   a ball would look smaller, so the ratio rises above 1. Velocity per shot as above
   (``ball_velocity``). ``projection_reliable``: metres, ``size_ratio`` at most
   ``air_ratio`` and speed (when known) at most ``v_flight_mps``. The thresholds are
   starting values; step 2.3 sets them (owner decision 4, section 5.7).

Units: metres and seconds throughout; pixels only for image boxes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.engine import schema
from bfcv.engine.run import EngineError, Stage, StageContext
from bfcv.engine.teams import side_vote
from bfcv.tracklets import Association, associate, pitch_distance

LINKINGS = ("none", "image", "pitch")
KEEPER_RULES = ("none", "position")
KEYS = frozenset(
    {"linking", "gap_fill_max_s", "velocity", "ball_velocity", "keeper", "ball", "shot_types"}
)
LINK_KEYS = frozenset(
    {"mode", "max_gap_s", "radius_m", "max_speed_mps", "min_frames", "inherit", "nominal_height_m"}
)
VELOCITY_KEYS = frozenset({"window_s", "min_samples", "max_speed_mps"})
KEEPER_KEYS = frozenset(
    {"rule", "keeper_share", "min_calib_share", "side_min_players", "side_min_share"}
)
BALL_KEYS = frozenset({"diameter_m", "air_ratio", "v_flight_mps"})
# Laws of the Game: the penalty area reaches 16.5 m into the pitch and 16.5 m beyond each
# goal post (goal 7.32 m wide), so 20.16 m either side of the centre line of the goal.
PENALTY_DEPTH_M = 16.5
PENALTY_HALF_WIDTH_M = 20.16
BOX = ["x1_px", "y1_px", "x2_px", "y2_px"]
TEAM_CODES = {"A": 0, "B": 1, "referee": 2}


# ---------------------------------------------------------------------------------------
# Parameters


def _exact(name: str, d: Any, keys: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(d, Mapping):
        raise EngineError(f"assemble: {name} must be a mapping")
    missing, unknown = sorted(keys - set(d)), sorted(set(d) - keys)
    if missing or unknown:
        raise EngineError(f"assemble: {name}: missing keys {missing}, unknown keys {unknown}")
    return d


@dataclass(frozen=True)
class LinkParams:
    mode: str
    max_gap_s: float
    radius_m: float
    max_speed_mps: float
    min_frames: int
    inherit: bool
    nominal_height_m: float

    @classmethod
    def from_dict(cls, d: Any) -> LinkParams:
        d = _exact("linking", d, LINK_KEYS)
        p = cls(
            mode=str(d["mode"]),
            max_gap_s=float(d["max_gap_s"]),
            radius_m=float(d["radius_m"]),
            max_speed_mps=float(d["max_speed_mps"]),
            min_frames=int(d["min_frames"]),
            inherit=bool(d["inherit"]),
            nominal_height_m=float(d["nominal_height_m"]),
        )
        if p.mode not in LINKINGS:
            raise EngineError(f"assemble: linking.mode must be one of {LINKINGS}")
        if p.nominal_height_m <= 0:
            raise EngineError("assemble: linking.nominal_height_m over 0")
        p.association()
        return p

    def association(self) -> Association:
        try:
            return Association.from_dict(
                {
                    "max_gap_s": self.max_gap_s,
                    "max_speed_mps": self.max_speed_mps,
                    "radius_m": self.radius_m,
                    "min_frames": self.min_frames,
                }
            )
        except ValueError as err:
            raise EngineError(f"assemble: linking: {err}") from err


@dataclass(frozen=True)
class VelocityParams:
    window_s: float
    min_samples: int
    max_speed_mps: float

    @classmethod
    def from_dict(cls, name: str, d: Any) -> VelocityParams:
        d = _exact(name, d, VELOCITY_KEYS)
        p = cls(float(d["window_s"]), int(d["min_samples"]), float(d["max_speed_mps"]))
        if p.window_s <= 0 or p.min_samples < 2 or p.max_speed_mps <= 0:
            raise EngineError(f"assemble: {name}: window_s and max_speed_mps over 0, "
                              "min_samples at least 2")  # fmt: skip
        return p

    def half_window(self, fps: float) -> int:
        """Frames each side of the row, as ``velocity.VelocityConfig``."""
        h = round(self.window_s * fps / 2)
        if h < 1:
            raise EngineError(f"assemble: velocity window {self.window_s} s is under a frame")
        return h


@dataclass(frozen=True)
class KeeperParams:
    rule: str
    keeper_share: float
    min_calib_share: float
    side_min_players: int
    side_min_share: float

    @classmethod
    def from_dict(cls, d: Any) -> KeeperParams:
        d = _exact("keeper", d, KEEPER_KEYS)
        p = cls(
            str(d["rule"]),
            float(d["keeper_share"]),
            float(d["min_calib_share"]),
            int(d["side_min_players"]),
            float(d["side_min_share"]),
        )
        if p.rule not in KEEPER_RULES:
            raise EngineError(f"assemble: keeper.rule must be one of {KEEPER_RULES}")
        shares = (p.keeper_share, p.min_calib_share, p.side_min_share)
        if not all(0 < s <= 1 for s in shares) or p.side_min_players < 1:
            raise EngineError("assemble: keeper shares in (0, 1], side_min_players at least 1")
        return p


@dataclass(frozen=True)
class BallParams:
    diameter_m: float
    air_ratio: float
    v_flight_mps: float

    @classmethod
    def from_dict(cls, d: Any) -> BallParams:
        d = _exact("ball", d, BALL_KEYS)
        p = cls(float(d["diameter_m"]), float(d["air_ratio"]), float(d["v_flight_mps"]))
        if min(p.diameter_m, p.air_ratio, p.v_flight_mps) <= 0:
            raise EngineError("assemble: ball values over 0")
        return p


@dataclass(frozen=True)
class AssembleParams:
    linking: LinkParams
    gap_fill_max_s: float
    velocity: VelocityParams
    ball_velocity: VelocityParams
    keeper: KeeperParams
    ball: BallParams
    shot_types: tuple[str, ...]

    @classmethod
    def from_dict(cls, d: Any) -> AssembleParams:
        d = _exact("parameters", d, KEYS)
        shot_types = tuple(str(t) for t in d["shot_types"])
        if not shot_types or set(shot_types) - set(schema.SHOT_TYPES):
            raise EngineError(f"assemble: shot_types must be some of {schema.SHOT_TYPES}")
        p = cls(
            linking=LinkParams.from_dict(d["linking"]),
            gap_fill_max_s=float(d["gap_fill_max_s"]),
            velocity=VelocityParams.from_dict("velocity", d["velocity"]),
            ball_velocity=VelocityParams.from_dict("ball_velocity", d["ball_velocity"]),
            keeper=KeeperParams.from_dict(d["keeper"]),
            ball=BallParams.from_dict(d["ball"]),
            shot_types=shot_types,
        )
        if p.gap_fill_max_s < 0:
            raise EngineError("assemble: gap_fill_max_s at least 0")
        return p


def check_params(params: Mapping[str, Any]) -> None:
    AssembleParams.from_dict(params)


# ---------------------------------------------------------------------------------------
# Geometry


def project_rows(h: NDArray[np.float64], pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Each point (N, 2) through its own homography (N, 3, 3); NaN where the homography
    is NaN or sends the point to infinity."""
    homo = np.column_stack([pts, np.ones(len(pts))])
    p = np.einsum("nij,nj->ni", h, homo)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = p[:, :2] / p[:, 2:3]
    out[~np.isfinite(out).all(axis=1)] = np.nan
    return out


def inverse_rows(h: NDArray[np.float64]) -> NDArray[np.float64]:
    """The inverse of each homography (N, 3, 3); NaN where it has none."""
    out = np.full_like(h, np.nan)
    ok = np.isfinite(h).all(axis=(1, 2))
    if ok.any():
        det = np.linalg.det(h[ok])
        good = np.flatnonzero(ok)[np.abs(det) > 1e-12]
        out[good] = np.linalg.inv(h[good])
    return out


def metres_per_px_x(h: NDArray[np.float64], pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pitch metres per image pixel along the image's x axis at each point (N, 2)."""
    left = project_rows(h, pts - [0.5, 0.0])
    right = project_rows(h, pts + [0.5, 0.0])
    return np.hypot(*(right - left).T)


def homographies(calibration: pd.DataFrame) -> tuple[dict[int, int], NDArray, NDArray]:
    """Frame to row index, the homographies (F, 3, 3) and their validity (F,)."""
    c = calibration.sort_values("frame", ignore_index=True)
    h = c[list(schema.H_COLUMNS)].to_numpy(np.float64, copy=True).reshape(-1, 3, 3)
    valid = c["valid"].to_numpy(bool)
    h[~valid] = np.nan
    index = dict(zip(c["frame"].astype(int), range(len(c)), strict=True))
    return index, h, valid


# ---------------------------------------------------------------------------------------
# Velocity


def window_velocity(
    frame: NDArray[np.int64],
    xy: NDArray[np.float64],
    fps: float,
    half_window: int,
    min_samples: int,
    max_speed_mps: float,
) -> NDArray[np.float64]:
    """(N, 2) m/s of one track's rows (frames unique, any order): the slope of a
    least-squares line over the rows within ``half_window`` frames, as
    ``velocity.track_velocity``; NaN where invalid."""
    n = len(frame)
    out = np.full((n, 2), np.nan)
    if n == 0:
        return out
    order = np.argsort(frame, kind="stable")
    t = np.asarray(frame, dtype=np.float64)[order]
    p = np.asarray(xy, dtype=np.float64)[order]
    lo = np.searchsorted(t, t - half_window, side="left")
    hi = np.searchsorted(t, t + half_window, side="right")

    def window(values: NDArray[np.float64]) -> NDArray[np.float64]:
        c = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(values, axis=0)])
        return c[hi] - c[lo]

    # Centre the times on each row before summing, so the sums stay small.
    count = (hi - lo).astype(np.float64)
    s_t, s_tt = window(t), window(t * t)
    s_p, s_tp = window(p), window(t[:, None] * p)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_mean = s_t / count
        denom = s_tt - count * t_mean**2
        slope = (s_tp - t_mean[:, None] * s_p) / denom[:, None]
    v = slope * fps
    ok = (count >= min_samples) & (denom > 1e-9) & (np.hypot(*v.T) <= max_speed_mps)
    v[~ok] = np.nan
    out[order] = v
    return out


def track_velocities(
    rows: pd.DataFrame, key: str, fps: float, params: VelocityParams
) -> NDArray[np.float64]:
    """(N, 2) m/s per row of ``rows`` (``frame``, ``key``, ``pitch_x_m``, ``pitch_y_m``),
    per ``key`` over its rows with metres; NaN elsewhere."""
    out = np.full((len(rows), 2), np.nan)
    has = rows["pitch_x_m"].notna().to_numpy()
    sub = rows[has]
    half = params.half_window(fps)
    pos = np.flatnonzero(has)
    frame = sub["frame"].to_numpy(np.int64)
    xy = sub[["pitch_x_m", "pitch_y_m"]].to_numpy(np.float64)
    for _, idx in sub.groupby(key, sort=False).indices.items():
        out[pos[idx]] = window_velocity(
            frame[idx], xy[idx], fps, half, params.min_samples, params.max_speed_mps
        )
    return out


# ---------------------------------------------------------------------------------------
# People


def cut_parts(tracklets: pd.DataFrame, teams: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both tables with every part of a tracklet the teams stage cut as a tracklet of its
    own: the first part keeps the id, later ones count up from the highest. ``tracklet_id``
    keeps the tracklet's."""
    rows = tracklets.assign(tracklet_id=tracklets["track_id"])
    if teams["track_id"].is_unique:
        return rows, teams
    teams = teams.sort_values(["track_id", "first_frame"], ignore_index=True)
    part = teams.groupby("track_id").cumcount().to_numpy()
    own = teams["track_id"].to_numpy(np.int64)
    ids = own.copy()
    ids[part > 0] = int(tracklets["track_id"].max()) + 1 + np.arange(int((part > 0).sum()))
    new = rows["track_id"].to_numpy(np.int64).copy()
    frame = rows["frame"].to_numpy(np.int64)
    cut = np.unique(own[part > 0])
    inside = ~np.isin(new, cut)
    for i in np.flatnonzero(np.isin(own, cut)):
        at = (rows["tracklet_id"].to_numpy() == own[i]) & (
            (frame >= teams["first_frame"].iloc[i]) & (frame <= teams["last_frame"].iloc[i])
        )
        new[at] = ids[i]
        inside |= at
    if not inside.all():
        raise EngineError("assemble: a tracklet row outside every part of its tracklet")
    return rows.assign(track_id=new), teams.assign(track_id=ids)


def people_rows(
    tracklets: pd.DataFrame, teams: pd.DataFrame, calibration: pd.DataFrame
) -> pd.DataFrame:
    """Every tracklet row with its tracklet's team, the stage role, ``team_reason``,
    ``calib_valid`` and metres where valid."""
    lab = teams.set_index("track_id")
    r = tracklets.sort_values(["frame", "track_id"], ignore_index=True)
    out = r.assign(
        team=r["track_id"].map(lab["team"]).to_numpy(),
        role=r["track_id"].map(lab["role"]).to_numpy(),
        team_conf_raw=r["track_id"].map(lab["team_conf_raw"]).astype(np.float64).to_numpy(),
        team_reason=r["track_id"].map(lab["reason"]).to_numpy(),
    )
    if out["team"].isna().any():
        raise EngineError("assemble: a tracklet without a tracklet_teams row")
    index, h, valid = homographies(calibration)
    at = np.array([index.get(int(f), -1) for f in out["frame"]], dtype=np.int64)
    if (at < 0).any():
        raise EngineError("assemble: a tracklet frame without a calibration row")
    out["calib_valid"] = valid[at]
    xy = project_rows(h[at], out[["foot_x_px", "foot_y_px"]].to_numpy(np.float64))
    out["pitch_x_m"], out["pitch_y_m"] = xy[:, 0], xy[:, 1]
    return out


def keeper_labels(
    rows: pd.DataFrame,
    shot_type: Mapping[int, str],
    params: KeeperParams,
    shot_types: Sequence[str],
    pitch: tuple[float, float],
) -> pd.DataFrame:
    """G3: ``track_id``, ``team``, ``reason`` of the tracklets found to be keepers
    (module docstring, step 2). ``rows``: ``people_rows`` output."""
    empty = pd.DataFrame({"track_id": [], "team": [], "reason": []})
    if params.rule == "none" or rows.empty:
        return empty
    length, width = pitch
    r = rows[rows["pitch_x_m"].notna() & (rows["role"] != "referee")]
    if r.empty:
        return empty
    x, y = r["pitch_x_m"].to_numpy(), r["pitch_y_m"].to_numpy()
    frame = r["frame"].to_numpy()
    inside_y = np.abs(y - width / 2) <= PENALTY_HALF_WIDTH_M
    hits = {}
    for g, gx in enumerate((0.0, length)):
        depth = np.abs(x - gx)
        nearest = pd.Series(depth).groupby(frame).transform("min").to_numpy()
        hits[g] = (depth <= nearest) & (depth <= PENALTY_DEPTH_M) & inside_y
    tr = r.assign(h0=hits[0], h1=hits[1])
    stats = tr.groupby("track_id").agg(
        n=("frame", "size"), h0=("h0", "mean"), h1=("h1", "mean"), role=("role", "first"),
        shot=("shot_id", "first"),
    )  # fmt: skip
    total = rows.groupby("track_id").size()
    stats["calib_share"] = stats["n"] / total.reindex(stats.index)
    best = stats[["h0", "h1"]].max(axis=1)
    pick = stats[
        stats["role"].isin(["player", "unknown"])
        & stats["shot"].map(lambda s: shot_type.get(int(s)) in shot_types)
        & (stats["calib_share"] >= params.min_calib_share)
        & (best >= params.keeper_share)
    ]
    if pick.empty:
        return empty
    kit = {
        int(t): str(team)
        for t, team, why in zip(rows["track_id"], rows["team"], rows["team_reason"], strict=True)
        if why == "kit"
    }
    kit = {t: v for t, v in kit.items() if t not in set(pick.index)}
    side_rows = rows[rows["pitch_x_m"].notna()][["frame", "track_id", "pitch_x_m"]]
    votes = side_vote(
        side_rows,
        kit,
        [int(t) for t in pick.index],
        params.side_min_players,
        params.side_min_share,
        "pitch_x_m",
    )
    teams = [votes.get(int(t)) for t in pick.index]
    return pd.DataFrame(
        {
            "track_id": pick.index.astype(np.int64),
            "team": [t if t is not None else "unknown" for t in teams],
            "reason": ["keeper_side" if t is not None else "outlier" for t in teams],
        }
    )


def apply_keepers(rows: pd.DataFrame, keepers: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with the keepers' role, team and reason (the margin kept)."""
    if keepers.empty:
        return rows
    k = keepers.set_index("track_id")
    hit = rows["track_id"].isin(k.index)
    out = rows.copy()
    out.loc[hit, "role"] = "goalkeeper"
    out.loc[hit, "team"] = rows.loc[hit, "track_id"].map(k["team"]).to_numpy()
    out.loc[hit, "team_reason"] = rows.loc[hit, "track_id"].map(k["reason"]).to_numpy()
    return out


def image_distance(nominal_height_m: float):  # type: ignore[no-untyped-def]
    """Step 1.4's image fallback: foot-point distance in mean box heights times a nominal
    height (not metres)."""

    def distance(last: pd.DataFrame, first: pd.DataFrame) -> NDArray[np.float64]:
        dx = (
            first["foot_x_px"].to_numpy(float)[None, :] - last["foot_x_px"].to_numpy(float)[:, None]
        )
        dy = (
            first["foot_y_px"].to_numpy(float)[None, :] - last["foot_y_px"].to_numpy(float)[:, None]
        )
        h = (first["h_px"].to_numpy(float)[None, :] + last["h_px"].to_numpy(float)[:, None]) / 2
        return np.hypot(dx, dy) / np.maximum(h, 1.0) * nominal_height_m

    return distance


def link_shot(rows: pd.DataFrame, params: LinkParams, fps: float) -> dict[int, int]:
    """Tracklet to track id for one shot's rows (``people_rows`` after the keepers):
    linked chains take their first tracklet's id, the rest keep their own."""
    ids = {int(t): int(t) for t in rows["track_id"].unique()}
    if params.mode == "none" or rows.empty:
        return ids
    team_of = {
        int(t): TEAM_CODES[str(v)]
        for t, v in rows.groupby("track_id")["team"].first().items()
        if v in TEAM_CODES
    }
    r = rows.assign(h_px=rows["y2_px"] - rows["y1_px"])
    if params.mode == "image":
        mapping = associate(
            r, fps, params.association(), teams=team_of,
            distance=image_distance(params.nominal_height_m),
        )  # fmt: skip
    else:
        # A tracklet's ends are its first and last rows with metres (as step 1.4's K2).
        r = r.rename(columns={"pitch_x_m": "x_m", "pitch_y_m": "y_m"}).dropna(subset=["x_m"])
        mapping = associate(r, fps, params.association(), teams=team_of, distance=pitch_distance)
    ids.update({int(k): int(v) for k, v in mapping.items()})
    return ids


def inherit_teams(rows: pd.DataFrame) -> pd.DataFrame:
    """Unknown tracklets of a track whose known tracklets are all A or all B take that
    team (``linked``)."""
    known = rows[rows["team"].isin(["A", "B"])]
    one = known.groupby("assembled")["team"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else "")
    one = one[one != ""]
    hit = (rows["team"] == "unknown") & rows["assembled"].isin(one.index)
    hit &= rows["role"] != "referee"
    out = rows.copy()
    out.loc[hit, "team"] = rows.loc[hit, "assembled"].map(one).to_numpy()
    out.loc[hit, "team_reason"] = "linked"
    return out


def fill_gaps(
    rows: pd.DataFrame, calibration: pd.DataFrame, max_gap_s: float, fps: float
) -> pd.DataFrame:
    """Interpolated rows of every track (``assembled``): see the module docstring, step 4.
    Returns only the new rows (``pos_source`` interpolated)."""
    cols = ["frame", "assembled", "shot_id", "team", "role", "team_conf_raw", "team_reason"]
    if max_gap_s <= 0 or rows.empty:
        return rows.iloc[:0]
    index, h, valid = homographies(calibration)
    hinv = inverse_rows(h)
    max_frames = max_gap_s * fps + 1e-9
    r = rows[rows["pitch_x_m"].notna()].sort_values(["assembled", "frame"])
    f = r["frame"].to_numpy(np.int64)
    same = r["assembled"].to_numpy()[1:] == r["assembled"].to_numpy()[:-1]
    gap = np.diff(f)
    starts = np.flatnonzero(same & (gap > 1) & (gap <= max_frames))
    if not len(starts):
        return rows.iloc[:0]
    w = (r["x2_px"] - r["x1_px"]).to_numpy()
    hgt = (r["y2_px"] - r["y1_px"]).to_numpy()
    px, py = r["pitch_x_m"].to_numpy(), r["pitch_y_m"].to_numpy()
    parts = []
    base = r[cols].to_numpy(dtype=object)
    for i in starts:
        new = np.arange(f[i] + 1, f[i + 1])
        at = np.array([index.get(int(k), -1) for k in new])
        keep = (at >= 0) & valid[np.maximum(at, 0)]
        new, at = new[keep], at[keep]
        if not len(new):
            continue
        a = (new - f[i]) / (f[i + 1] - f[i])
        xy = np.column_stack([px[i] + a * (px[i + 1] - px[i]), py[i] + a * (py[i + 1] - py[i])])
        foot = project_rows(hinv[at], xy)
        ww = w[i] + a * (w[i + 1] - w[i])
        hh = hgt[i] + a * (hgt[i + 1] - hgt[i])
        part = pd.DataFrame(np.repeat(base[i : i + 1], len(new), axis=0), columns=cols)
        part["frame"] = new
        part = part.assign(
            pitch_x_m=xy[:, 0], pitch_y_m=xy[:, 1], foot_x_px=foot[:, 0], foot_y_px=foot[:, 1],
            x1_px=foot[:, 0] - ww / 2, x2_px=foot[:, 0] + ww / 2, y1_px=foot[:, 1] - hh,
            y2_px=foot[:, 1], calib_valid=True,
        )  # fmt: skip
        parts.append(part[np.isfinite(foot).all(axis=1)])
    if not parts:
        return rows.iloc[:0]
    out = pd.concat(parts, ignore_index=True)
    return out.astype({"frame": np.int64, "assembled": np.int64, "shot_id": np.int64,
                       "team_conf_raw": np.float64})  # fmt: skip


def assemble_people(
    tracklets: pd.DataFrame,
    teams: pd.DataFrame,
    calibration: pd.DataFrame,
    shot_type: Mapping[int, str],
    params: AssembleParams,
    fps: float,
    pitch: tuple[float, float],
) -> pd.DataFrame:
    """Every person row after keepers, linking, inheritance and gap fill, with velocity:
    ``track_id`` (the tracklet, or its part where the teams stage cut it), ``tracklet_id``
    (the tracklet), ``assembled`` (the track), ``pos_source`` and ``vx_mps``, ``vy_mps`` (NaN
    without one)."""
    tracklets, teams = cut_parts(tracklets, teams)
    rows = people_rows(tracklets, teams, calibration)
    keepers = keeper_labels(rows, shot_type, params.keeper, params.shot_types, pitch)
    rows = apply_keepers(rows, keepers)
    ids: dict[int, int] = {}
    for _, g in rows.groupby("shot_id", sort=True):
        ids.update(link_shot(g, params.linking, fps))
    rows = rows.assign(assembled=rows["track_id"].map(ids).astype(np.int64))
    if params.linking.inherit:
        rows = inherit_teams(rows)
    rows = rows.assign(pos_source="observed")
    filled = fill_gaps(rows, calibration, params.gap_fill_max_s, fps)
    if len(filled):
        filled = filled.assign(pos_source="interpolated", track_id=-1, tracklet_id=-1, det_id=-1)
        rows = pd.concat([rows, filled], ignore_index=True)
    rows = rows.sort_values(["frame", "assembled"], ignore_index=True)
    v = track_velocities(rows, "assembled", fps, params.velocity)
    return rows.assign(vx_mps=v[:, 0], vy_mps=v[:, 1])


def tracks_table(run_id: str, people: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """The ``tracks`` table from ``assemble_people`` rows."""
    if people.empty:
        return schema.empty_table("tracks")
    p = people.drop(columns=["run_id", "source_frame", "t_s"], errors="ignore")
    p = p.merge(frames[["frame", "source_frame", "t_s"]], on="frame", validate="m:1")
    observed = (p["pos_source"] == "observed").to_numpy()
    speed = np.hypot(p["vx_mps"], p["vy_mps"])
    return pd.DataFrame(
        {
            "run_id": run_id,
            "frame": p["frame"].astype(np.int64),
            "source_frame": p["source_frame"].astype(np.int64),
            "t_s": p["t_s"].astype(np.float64),
            "shot_id": p["shot_id"].astype(np.int64),
            "track_id": p["assembled"].astype(np.int64),
            "match_track_id": pd.array([None] * len(p), dtype="Int64"),
            "tracklet_id": pd.array(np.where(observed, p["tracklet_id"], -1), dtype="Int64"),
            "det_id": pd.array(np.where(observed, p["det_id"], -1), dtype="Int64"),
            "role": p["role"].astype(str),
            **{c: p[c].astype(np.float64) for c in BOX},
            "foot_x_px": p["foot_x_px"].astype(np.float64),
            "foot_y_px": p["foot_y_px"].astype(np.float64),
            "pitch_x_m": p["pitch_x_m"].astype(np.float64),
            "pitch_y_m": p["pitch_y_m"].astype(np.float64),
            "pos_source": p["pos_source"].astype(str),
            "team": p["team"].astype(str),
            "team_conf_raw": p["team_conf_raw"].astype(np.float64),
            "team_reason": p["team_reason"].astype(str),
            "calib_valid": p["calib_valid"].astype(bool),
            "vx_mps": p["vx_mps"].astype(np.float64),
            "vy_mps": p["vy_mps"].astype(np.float64),
            "speed_mps": speed.astype(np.float64),
        }
    ).pipe(_null_negative)


def _null_negative(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("tracklet_id", "det_id"):
        df[c] = df[c].mask(df[c] < 0)
    return df


# ---------------------------------------------------------------------------------------
# Ball


def ball_positions(
    ball_image: pd.DataFrame, calibration: pd.DataFrame, params: BallParams
) -> pd.DataFrame:
    """``ball_image`` rows with ``calib_valid``, the ground point in metres (observed and
    bridged rows on valid frames) and ``size_ratio``."""
    b = ball_image.sort_values("frame", ignore_index=True)
    index, h, valid = homographies(calibration)
    at = np.array([index.get(int(f), -1) for f in b["frame"]], dtype=np.int64)
    if (at < 0).any():
        raise EngineError("assemble: a ball frame without a calibration row")
    contact = np.column_stack(
        [b["x_px"].to_numpy(np.float64), (b["y_px"] + b["diameter_px"] / 2).to_numpy(np.float64)]
    )
    hh = h[at]
    xy = project_rows(hh, contact)
    has = (b["ball_state"] != "missing").to_numpy() & valid[at] & np.isfinite(xy).all(axis=1)
    xy[~has] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = params.diameter_m / metres_per_px_x(hh, contact)
        ratio = b["diameter_px"].to_numpy(np.float64) / expected
    ratio[~has | ~np.isfinite(ratio)] = np.nan
    return b.assign(calib_valid=valid[at], pitch_x_m=xy[:, 0], pitch_y_m=xy[:, 1], size_ratio=ratio)


def ball_table(
    run_id: str,
    ball_image: pd.DataFrame,
    calibration: pd.DataFrame,
    params: AssembleParams,
    fps: float,
) -> pd.DataFrame:
    """The ``ball`` table (module docstring, step 6)."""
    if ball_image.empty:
        return schema.empty_table("ball")
    b = ball_positions(ball_image, calibration, params.ball)
    v = track_velocities(b, "shot_id", fps, params.ball_velocity)
    speed = np.hypot(v[:, 0], v[:, 1])
    has = b["pitch_x_m"].notna().to_numpy()
    with np.errstate(invalid="ignore"):
        reliable = (
            has
            & (b["size_ratio"].to_numpy() <= params.ball.air_ratio)
            & ~(speed > params.ball.v_flight_mps)
        )
    return pd.DataFrame(
        {
            "run_id": run_id,
            "frame": b["frame"].astype(np.int64),
            "source_frame": b["source_frame"].astype(np.int64),
            "t_s": b["t_s"].astype(np.float64),
            "shot_id": b["shot_id"].astype(np.int64),
            "x_px": b["x_px"].astype(np.float64),
            "y_px": b["y_px"].astype(np.float64),
            "diameter_px": b["diameter_px"].astype(np.float64),
            "ball_state": b["ball_state"].astype(str),
            "det_id": b["det_id"].astype("Int64"),
            "score_raw": b["score_raw"].astype(np.float64),
            "calib_valid": b["calib_valid"].astype(bool),
            "pitch_x_m": b["pitch_x_m"].astype(np.float64),
            "pitch_y_m": b["pitch_y_m"].astype(np.float64),
            "ground_assumed": True,
            "vx_mps": v[:, 0],
            "vy_mps": v[:, 1],
            "speed_mps": speed,
            "size_ratio": b["size_ratio"].astype(np.float64),
            "projection_reliable": reliable.astype(bool),
        }
    )


# ---------------------------------------------------------------------------------------
# The stage


def run(ctx: StageContext) -> Mapping[str, pd.DataFrame]:
    params = AssembleParams.from_dict(ctx.params)
    fps = float(ctx.source.processed_fps)
    if not math.isfinite(fps) or fps <= 0:
        raise EngineError(f"assemble: processed fps must be positive, got {fps}")
    frames = ctx.table("frames")
    shots = ctx.table("shots")
    calibration = ctx.table("calibration")
    shot_type = dict(zip(shots["shot_id"].astype(int), shots["shot_type"], strict=True))
    pitch = (float(ctx.source.pitch_length_m), float(ctx.source.pitch_width_m))
    people = assemble_people(
        ctx.table("tracklets"), ctx.table("tracklet_teams"), calibration, shot_type, params,
        fps, pitch,
    )  # fmt: skip
    return {
        "tracks": tracks_table(ctx.run_id, people, frames),
        "ball": ball_table(ctx.run_id, ctx.table("ball_image"), calibration, params, fps),
    }


ASSEMBLE = Stage(
    name="assemble",
    version="1",
    outputs=("tracks", "ball"),
    run=run,
    needs=("ingest", "shots", "track", "teams", "ball", "calibrate"),
    keys=KEYS,
    check=check_params,
)
