"""Pitch control model: Shaw / Spearman time-to-intercept, zero velocity.

Ported in Step 0, cut point 4, from the pitch control section of the thesis
``scripts/_pipeline_core.py`` @ ``v1.0-thesis`` (``time_to_intercept``,
``pitch_control_surface``, ``split_attack_defend``, ``summarise_surface``,
``expand_balls_to_frames``, ``process_track``) as driven by
``scripts/run_pc_soccana_tvcalib.py``. The result is the rows of
``pitch_control_soccana_tvcalib.parquet``. The thesis behaviour is kept as is,
including the attack direction taken from the ball half, which drives the known
``pc_in_box`` sign inversion (fixed later in A1, measured through eval).
``attack_team: clip`` (A2) departs from the thesis per-frame attacking team.

W3 (audit 2026-12-02): the thesis model (``model: logistic``, ``control_surface``) is a
smoothed Voronoi. With players at rest and only the difference of the two teams' fastest
times, the reaction time cancels and ``max_speed`` and ``sigma`` act as one length
scale. ``model: integrated`` (``space_control``) is Spearman's (2018) model, own code
from the paper: each player keeps their velocity through the reaction time and then
runs at ``max_speed``; the ball needs ``distance / ball_speed_mps`` from the kick spot
to a point, and control there only starts once it has arrived; then every player who
could be there takes the ball at rate ``lambda_per_s`` times the chance they have
arrived (a logistic of spread ``sigma`` around their time), until it is controlled.
There the reaction time, the speed and ``sigma`` each count, and a point two attackers
can reach is the attack's more than a point one can. An empty team is an error
(``EmptyTeamError``) in both models' product entry point ``surface``; the thesis
function keeps its 0.5.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from bfcv.pitch import PITCH_LENGTH_M, PITCH_WIDTH_M

# Penalty box in pitch metres: 16.5 m deep, 40.32 m wide, centred on the goal.
BOX_DEPTH_M = 16.5
BOX_Y_LO_M = 13.84
BOX_Y_HI_M = 54.16

# How the attacking team is chosen: per frame (thesis) or once per clip by vote.
ATTACK_TEAM_MODES = ("frame", "clip")
ATTACK_FALLBACKS = ("frame", "farther_from_goal")
MODELS = ("logistic", "integrated")
CONFIG_KEYS = frozenset(
    {"track", "grid_nx", "grid_ny", "max_speed", "reaction_time", "sigma", "attack_team",
     "attack_gate_m", "attack_fallback", "model", "lambda_per_s", "ball_speed_mps"}
)  # fmt: skip
# The integrated model's time step and horizon, and the uncontrolled share it stops at.
INTEGRATION_DT_S = 0.04
INTEGRATION_MAX_S = 10.0
INTEGRATION_TOL = 0.01


class EmptyTeamError(ValueError):
    """Control asked for with no player on one side (for instance after a team error)."""


@dataclass(frozen=True)
class PitchControlConfig:
    """Pitch control model settings.

    Attributes:
        track: value of the output ``track`` column (names the detector and
            calibration source).
        grid_nx: grid cells along the pitch length (x).
        grid_ny: grid cells along the pitch width (y).
        max_speed: player speed in m/s, the same for everyone.
        reaction_time: seconds before a player changes course: at rest in ``logistic``
            it cancels; in ``integrated`` a player keeps their velocity through it.
        sigma: seconds, spread of the logistic over the time-to-intercept difference
            (``logistic``) or of a player's arrival time (``integrated``).
        attack_team: ``"frame"``, the team of the player nearest the ball attacks
            in each frame (thesis); or ``"clip"``, one attacking team per clip by
            vote (``clip_attacking_team``), the per-frame rule only as fallback.
        attack_gate_m: metres, a frame votes only if its nearest player is at most
            this far from the ball. Set exactly when ``attack_team`` is ``"clip"``.
        attack_fallback: what decides when the clip's vote has no winner: ``"frame"``,
            the per-frame rule; or ``"farther_from_goal"``, one team per clip by
            ``clip_attacking_team_by_depth``. Only with ``attack_team: clip``.
        model: ``logistic`` (the thesis model, the default) or ``integrated`` (W3,
            Spearman 2018 with velocities and the ball's flight; ``space_control``).
        lambda_per_s: ``integrated``: rate at which a player who has arrived takes the
            ball, per second (4.3 in Spearman 2018).
        ball_speed_mps: ``integrated``: mean ball speed from the kick spot to a point.
    """

    track: str
    grid_nx: int
    grid_ny: int
    max_speed: float
    reaction_time: float
    sigma: float
    attack_team: str = "frame"
    attack_gate_m: float | None = None
    attack_fallback: str = "frame"
    model: str = "logistic"
    lambda_per_s: float = 4.3
    ball_speed_mps: float = 15.0

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}: {self.model!r}")
        if not (self.max_speed > 0 and self.sigma > 0 and self.reaction_time >= 0):
            raise ValueError("max_speed and sigma over 0, reaction_time at least 0")
        if not (self.lambda_per_s > 0 and self.ball_speed_mps > 0):
            raise ValueError("lambda_per_s and ball_speed_mps over 0")
        if self.attack_team not in ATTACK_TEAM_MODES:
            raise ValueError(
                f"attack_team must be one of {ATTACK_TEAM_MODES}: {self.attack_team!r}"
            )
        if (self.attack_team == "clip") != (self.attack_gate_m is not None):
            raise ValueError("attack_gate_m is set exactly when attack_team is 'clip'")
        if self.attack_fallback not in ATTACK_FALLBACKS:
            raise ValueError(
                f"attack_fallback must be one of {ATTACK_FALLBACKS}: {self.attack_fallback!r}"
            )
        if self.attack_fallback != "frame" and self.attack_team != "clip":
            raise ValueError("attack_fallback needs attack_team 'clip'")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PitchControlConfig:
        if unknown := sorted(set(d) - CONFIG_KEYS):
            raise ValueError(f"pitch_control: unknown keys {unknown}")
        gate = d.get("attack_gate_m")
        return cls(
            track=str(d["track"]),
            grid_nx=int(d["grid_nx"]),
            grid_ny=int(d["grid_ny"]),
            max_speed=float(d["max_speed"]),
            reaction_time=float(d["reaction_time"]),
            sigma=float(d["sigma"]),
            attack_team=str(d["attack_team"]),
            attack_gate_m=None if gate is None else float(gate),
            attack_fallback=str(d.get("attack_fallback", "frame")),
            model=str(d.get("model", "logistic")),
            lambda_per_s=float(d.get("lambda_per_s", 4.3)),
            ball_speed_mps=float(d.get("ball_speed_mps", 15.0)),
        )


@dataclass(frozen=True)
class PitchGrid:
    """Grid points and zone masks over the full pitch.

    Attributes:
        xx: (ny, nx) float64, x of each grid point in pitch metres.
        yy: (ny, nx) float64, y of each grid point in pitch metres.
        points: (ny * nx, 2) float64, ``xx`` and ``yy`` flattened in row order.
        box_left, box_right: (ny, nx) bool, penalty box at x = 0 and x = 105.
        third_left, third_right: (ny, nx) bool, outer thirds at x = 0 and x = 105.
    """

    xx: NDArray[np.float64]
    yy: NDArray[np.float64]
    points: NDArray[np.float64]
    box_left: NDArray[np.bool_]
    box_right: NDArray[np.bool_]
    third_left: NDArray[np.bool_]
    third_right: NDArray[np.bool_]

    @classmethod
    def build(cls, nx: int, ny: int) -> PitchGrid:
        """Grid of ``nx`` by ``ny`` points, edges included (``linspace``)."""
        xx, yy = np.meshgrid(
            np.linspace(0.0, PITCH_LENGTH_M, nx), np.linspace(0.0, PITCH_WIDTH_M, ny)
        )
        in_box_y = (yy >= BOX_Y_LO_M) & (yy <= BOX_Y_HI_M)
        return cls(
            xx=xx,
            yy=yy,
            points=np.column_stack([xx.ravel(), yy.ravel()]),
            box_left=(xx <= BOX_DEPTH_M) & in_box_y,
            box_right=(xx >= PITCH_LENGTH_M - BOX_DEPTH_M) & in_box_y,
            third_left=xx <= PITCH_LENGTH_M / 3,
            third_right=xx >= 2 * PITCH_LENGTH_M / 3,
        )


def time_to_intercept(
    player_xy: NDArray[np.float64], target_xy: NDArray[np.float64], cfg: PitchControlConfig
) -> NDArray[np.float64]:
    """(P, G) seconds for each of P players to reach each of G targets, from rest.

    Args:
        player_xy: (P, 2) player positions in pitch metres.
        target_xy: (G, 2) targets in pitch metres.
        cfg: reaction time and speed.
    """
    return cfg.reaction_time + cdist(player_xy, target_xy) / cfg.max_speed


def control_surface(
    att_xy: NDArray[np.float64],
    def_xy: NDArray[np.float64],
    grid: PitchGrid,
    cfg: PitchControlConfig,
) -> NDArray[np.float64]:
    """(ny, nx) attacking control probability in [0, 1] per grid point.

    Logistic of the difference between each team's fastest time-to-intercept (the
    thesis model, kept bit for bit). 0.5 everywhere if either team is empty; the
    product calls ``surface``, which refuses that.

    Args:
        att_xy: (A, 2) attacking player positions in pitch metres.
        def_xy: (D, 2) defending player positions in pitch metres.
        grid: grid points.
        cfg: model settings.
    """
    ny, nx = grid.xx.shape
    if len(att_xy) == 0 or len(def_xy) == 0:
        return np.full((ny, nx), 0.5)
    k = np.pi / (np.sqrt(3.0) * cfg.sigma)
    tti_att = time_to_intercept(att_xy, grid.points, cfg).min(axis=0)
    tti_def = time_to_intercept(def_xy, grid.points, cfg).min(axis=0)
    exponent = np.clip(k * (tti_att - tti_def), -500, 500)
    return (1.0 / (1.0 + np.exp(exponent))).reshape(ny, nx)


def time_to_reach(
    player_xy: NDArray[np.float64],
    velocity: NDArray[np.float64] | None,
    target_xy: NDArray[np.float64],
    cfg: PitchControlConfig,
) -> NDArray[np.float64]:
    """(P, G) seconds for each of P players to reach each of G targets: they keep their
    velocity for ``reaction_time``, then run straight at ``max_speed`` (Spearman 2018).

    Args:
        player_xy: (P, 2) positions in pitch metres.
        velocity: (P, 2) m/s, or None for players at rest.
        target_xy: (G, 2) targets in pitch metres.
    """
    start = np.asarray(player_xy, dtype=np.float64).reshape(-1, 2)
    if velocity is not None:
        start = start + np.asarray(velocity, dtype=np.float64).reshape(-1, 2) * cfg.reaction_time
    return cfg.reaction_time + cdist(start, target_xy) / cfg.max_speed


def ball_arrival(
    targets: NDArray[np.float64],
    ball_xy: tuple[float, float] | None,
    cfg: PitchControlConfig,
    elapsed_s: float = 0.0,
) -> NDArray[np.float64]:
    """(G,) seconds until a ball played from ``ball_xy`` reaches each target, ``elapsed_s``
    after the kick (never below 0); 0 everywhere without a ball (players race only)."""
    if ball_xy is None:
        return np.zeros(len(targets))
    flight = np.linalg.norm(targets - np.asarray(ball_xy, dtype=np.float64), axis=1)
    return np.maximum(flight / cfg.ball_speed_mps - elapsed_s, 0.0)


def space_control(
    att_xy: NDArray[np.float64],
    def_xy: NDArray[np.float64],
    grid: PitchGrid,
    cfg: PitchControlConfig,
    att_v: NDArray[np.float64] | None = None,
    def_v: NDArray[np.float64] | None = None,
    ball_xy: tuple[float, float] | None = None,
    elapsed_s: float = 0.0,
) -> NDArray[np.float64]:
    """(ny, nx) attacking control in [0, 1] by Spearman's (2018) integrated model.

    At each grid point, from the time the ball arrives (``ball_arrival``), the ball is
    still free with probability ``R``; each player takes it at rate ``lambda_per_s``
    times the chance they have arrived, ``1 / (1 + exp(-pi / (sqrt 3 sigma) (t - T)))``
    with ``T`` their ``time_to_reach``. With the rates held over a step of
    ``INTEGRATION_DT_S``, ``R`` falls by ``exp(-dt * (a + d))`` and the two teams take
    the fallen share as ``a`` to ``d`` (the exact solution of the step, so it cannot
    overshoot), until ``R`` is under ``INTEGRATION_TOL`` everywhere or after
    ``INTEGRATION_MAX_S``. The result is the attack's share of what was taken.

    Args:
        att_xy, def_xy: (A, 2) and (D, 2) positions in pitch metres.
        grid: grid points.
        cfg: model settings (``model`` is not read here).
        att_v, def_v: (A, 2) and (D, 2) velocities in m/s, or None for players at rest.
        ball_xy: where the ball is kicked from, or None (no flight time).
        elapsed_s: seconds since the kick (the flight left to each point is shorter).

    Raises:
        EmptyTeamError: if either team has no player.
    """
    if len(att_xy) == 0 or len(def_xy) == 0:
        raise EmptyTeamError(f"control with {len(att_xy)} attackers and {len(def_xy)} defenders")
    ny, nx = grid.xx.shape
    t_att = time_to_reach(att_xy, att_v, grid.points, cfg)
    t_def = time_to_reach(def_xy, def_v, grid.points, cfg)
    t_ball = ball_arrival(grid.points, ball_xy, cfg, elapsed_s)
    k = np.pi / (np.sqrt(3.0) * cfg.sigma)
    taken_att = np.zeros(len(t_ball))
    taken_def = np.zeros(len(t_ball))
    free = np.ones(len(t_ball))
    dt = INTEGRATION_DT_S
    for step in range(int(round(INTEGRATION_MAX_S / dt))):
        t = t_ball + (step + 0.5) * dt  # mid-step
        rate_att = cfg.lambda_per_s * _arrived(k * (t[None, :] - t_att)).sum(axis=0)
        rate_def = cfg.lambda_per_s * _arrived(k * (t[None, :] - t_def)).sum(axis=0)
        rate = rate_att + rate_def
        taken = free * -np.expm1(-dt * rate)
        share = np.divide(rate_att, rate, out=np.full_like(rate, 0.5), where=rate > 0)
        taken_att += taken * share
        taken_def += taken * (1 - share)
        free -= taken
        if free.max() < INTEGRATION_TOL:
            break
    total = taken_att + taken_def
    control = np.divide(taken_att, total, out=np.full_like(total, 0.5), where=total > 0)
    return control.reshape(ny, nx)


def _arrived(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """The logistic ``1 / (1 + exp(-z))``, without overflow."""
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def surface(
    att_xy: NDArray[np.float64],
    def_xy: NDArray[np.float64],
    grid: PitchGrid,
    cfg: PitchControlConfig,
    att_v: NDArray[np.float64] | None = None,
    def_v: NDArray[np.float64] | None = None,
    ball_xy: tuple[float, float] | None = None,
    elapsed_s: float = 0.0,
) -> NDArray[np.float64]:
    """(ny, nx) attacking control by ``cfg.model``: the product's entry point.

    ``logistic`` is the thesis ``control_surface`` and reads neither velocities nor the
    ball; ``integrated`` is ``space_control``.

    Raises:
        EmptyTeamError: if either team has no player (``control_surface`` alone would
            give 0.5 everywhere, which reads as an even contest).
    """
    if len(att_xy) == 0 or len(def_xy) == 0:
        raise EmptyTeamError(f"control with {len(att_xy)} attackers and {len(def_xy)} defenders")
    if cfg.model == "integrated":
        return space_control(att_xy, def_xy, grid, cfg, att_v, def_v, ball_xy, elapsed_s)
    return control_surface(att_xy, def_xy, grid, cfg)


def split_attack_defend(
    players_xy: NDArray[np.float64],
    team: NDArray[np.int64],
    ball_xy: tuple[float, float],
    att_team: int | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int | None]:
    """Split players into attack and defence by the player nearest the ball.

    The team of the nearest player attacks. Team -1 (referees, unassigned) is
    left out. With fewer than two teams everyone attacks and defence is empty.
    With three clusters (the thesis KMeans runs with k=3), defence is the first
    remaining team in sorted order and the third cluster is ignored.

    A given ``att_team`` (the clip's vote) attacks instead of the nearest
    player's team, even when it has no rows in this frame (then attack is
    empty); defence is the first other team in sorted order, as above.

    Args:
        players_xy: (N, 2) positions in pitch metres.
        team: (N,) team label per row.
        ball_xy: ball position in pitch metres.
        att_team: attacking team fixed for the clip, or None for the thesis rule.

    Returns:
        ``(att_xy, def_xy, att_team)``.
    """
    teams = [int(t) for t in np.unique(team) if t != -1]
    if att_team is not None:
        others = [t for t in teams if t != att_team]
        def_xy = players_xy[team == others[0]] if others else np.zeros((0, 2))
        return players_xy[team == att_team], def_xy, att_team
    if len(teams) < 2:
        return players_xy, np.zeros((0, 2)), teams[0] if teams else None
    ball = np.array(ball_xy)
    min_d = {t: np.linalg.norm(players_xy[team == t] - ball, axis=1).min() for t in teams}
    att_team = min(min_d, key=min_d.__getitem__)
    def_team = next(t for t in min_d if t != att_team)
    return players_xy[team == att_team], players_xy[team == def_team], att_team


def clip_attacking_team(
    detections: pd.DataFrame,
    ball_by_frame: Mapping[int, tuple[float, float]],
    gate_m: float,
) -> int | None:
    """The clip's attacking team: majority vote of the frames with a player at the ball.

    In each frame the player nearest the ball (team -1 left out) votes for his
    team if he is at most ``gate_m`` from the ball. At a set piece that is the
    taker; frames where the taker is missing (not detected, or dropped off the
    pitch) have their nearest player far away and do not vote, so they no longer
    flip the attacking team as the per-frame rule does.

    Args:
        detections: one clip's rows with ``frame_idx, x_m, y_m, team_kmeans``.
        ball_by_frame: ball position in pitch metres per ``frame_idx``; frames
            without one do not vote.
        gate_m: largest nearest-player distance in metres that still votes.

    Returns:
        The team with the most votes, or None on a tie or without votes.
    """
    votes: Counter[int] = Counter()
    for frame_idx, g in detections.groupby("frame_idx"):
        ball = ball_by_frame.get(int(frame_idx))
        team = g["team_kmeans"].to_numpy()
        keep = team != -1
        if ball is None or not keep.any():
            continue
        dist = np.linalg.norm(g[["x_m", "y_m"]].to_numpy()[keep] - np.asarray(ball), axis=1)
        nearest = int(np.argmin(dist))
        if dist[nearest] <= gate_m:
            votes[int(team[keep][nearest])] += 1
    ranked = votes.most_common(2)
    if not ranked or (len(ranked) == 2 and ranked[0][1] == ranked[1][1]):
        return None
    return ranked[0][0]


def clip_attacking_team_by_depth(
    detections: pd.DataFrame, ball_by_frame: Mapping[int, tuple[float, float]]
) -> int | None:
    """The clip's attacking team from where the teams stand, without the taker.

    At a set piece the defending side packs the space in front of its goal while the
    attacking side keeps players back. In each frame with exactly two teams, the team
    whose players are on average farther from the centre of the goal on the ball's
    side votes as attacking. Used when no player is seen at the ball
    (``clip_attacking_team`` has no winner).

    Args:
        detections: one clip's rows with ``frame_idx, x_m, y_m, team_kmeans``.
        ball_by_frame: ball position in pitch metres per ``frame_idx``; frames
            without one do not vote.

    Returns:
        The team with the most votes, or None on a tie or without votes.
    """
    votes: Counter[int] = Counter()
    for frame_idx, g in detections.groupby("frame_idx"):
        ball = ball_by_frame.get(int(frame_idx))
        team = g["team_kmeans"].to_numpy()
        teams = [int(t) for t in np.unique(team) if t != -1]
        if ball is None or len(teams) != 2:
            continue
        goal = np.array(
            [0.0 if ball[0] < PITCH_LENGTH_M / 2 else PITCH_LENGTH_M, PITCH_WIDTH_M / 2]
        )
        dist = np.linalg.norm(g[["x_m", "y_m"]].to_numpy() - goal, axis=1)
        mean = {t: float(dist[team == t].mean()) for t in teams}
        if mean[teams[0]] != mean[teams[1]]:
            votes[max(mean, key=mean.__getitem__)] += 1
    ranked = votes.most_common(2)
    if not ranked or (len(ranked) == 2 and ranked[0][1] == ranked[1][1]):
        return None
    return ranked[0][0]


def attacking_team_of_clip(
    detections: pd.DataFrame,
    ball_by_frame: Mapping[int, tuple[float, float]],
    cfg: PitchControlConfig,
) -> int | None:
    """One attacking team for the clip as ``cfg`` asks, None for the per-frame rule.

    ``attack_team: frame`` gives None. ``attack_team: clip`` gives the vote of the
    frames with a player at the ball, and without a winner what ``attack_fallback``
    names: None (``frame``) or the vote by depth (``farther_from_goal``).
    """
    if cfg.attack_team != "clip":
        return None
    assert cfg.attack_gate_m is not None
    att_team = clip_attacking_team(detections, ball_by_frame, cfg.attack_gate_m)
    if att_team is None and cfg.attack_fallback == "farther_from_goal":
        att_team = clip_attacking_team_by_depth(detections, ball_by_frame)
    return att_team


def summarise_surface(
    pc: NDArray[np.float64], ball_xy: tuple[float, float], grid: PitchGrid
) -> dict[str, float]:
    """The five per-frame summary metrics of a control surface.

    The attacking third and box are on the side of the ball: left if the ball is
    in the left half (x < 52.5 m), else right. ``pc_at_ball`` reads the grid
    point nearest the ball (Python ``round``, half to even). Region means are
    NaN if no grid point falls in the region.

    Args:
        pc: (ny, nx) attacking control probability, on ``grid``.
        ball_xy: ball position in pitch metres.
        grid: the grid ``pc`` was computed on.
    """
    bx, by = ball_xy
    ny, nx = pc.shape
    ix = int(np.clip(round((bx / PITCH_LENGTH_M) * (nx - 1)), 0, nx - 1))
    iy = int(np.clip(round((by / PITCH_WIDTH_M) * (ny - 1)), 0, ny - 1))
    if bx < PITCH_LENGTH_M / 2:
        att_third, att_box = grid.third_left, grid.box_left
    else:
        att_third, att_box = grid.third_right, grid.box_right
    return {
        "pc_mean": float(pc.mean()),
        "pc_at_ball": float(pc[iy, ix]),
        "pc_in_box": float(pc[att_box].mean()) if att_box.any() else np.nan,
        "pc_in_third": float(pc[att_third].mean()) if att_third.any() else np.nan,
        "pc_area_gt_0p5": float((pc > 0.5).mean()),
    }


def pitch_control_rows(
    detections: pd.DataFrame,
    ball_xy: tuple[float, float] | None,
    cfg: PitchControlConfig,
    *,
    att_team: int | None = None,
) -> pd.DataFrame:
    """Rows of ``pitch_control_soccana_tvcalib.parquet`` for one clip.

    One row per frame of ``detections``, using the clip's resting ball position
    for every frame. Frames without an attacker or a defender give no row, and
    neither does a clip without a ball position. With ``cfg.attack_team ==
    "clip"`` the attacking team is the clip's vote over these frames, the
    per-frame rule when the vote has no winner.

    Args:
        detections: the clip's rows of ``detections_soccana_tvcalib.parquet``
            (``split, clip_id, frame_idx, action_class, x_m, y_m, team_kmeans``).
        ball_xy: the clip's resting ball position in pitch metres, or None.
        cfg: model settings.
        att_team: attacking team decided by the caller (a vote over more frames
            than ``detections`` holds); None lets ``cfg.attack_team`` decide.
    """
    if detections.empty or ball_xy is None or np.isnan(ball_xy).any():
        return pd.DataFrame()
    grid = PitchGrid.build(cfg.grid_nx, cfg.grid_ny)
    bx, by = float(ball_xy[0]), float(ball_xy[1])
    if att_team is None:
        frames = detections["frame_idx"].unique()
        att_team = attacking_team_of_clip(detections, {int(f): (bx, by) for f in frames}, cfg)

    out: list[dict[str, Any]] = []
    for (split, clip_id, frame_idx), g in detections.groupby(["split", "clip_id", "frame_idx"]):
        players_xy = g[["x_m", "y_m"]].to_numpy()
        att_xy, def_xy, _ = split_attack_defend(
            players_xy, g["team_kmeans"].to_numpy(), (bx, by), att_team
        )
        if len(att_xy) == 0 or len(def_xy) == 0:
            continue
        pc = control_surface(att_xy, def_xy, grid, cfg)
        out.append(
            {
                "split": split,
                "clip_id": clip_id,
                "frame_idx": int(frame_idx),
                "track": cfg.track,
                "action_class": g["action_class"].iloc[0],
                "n_attackers": int(len(att_xy)),
                "n_defenders": int(len(def_xy)),
                "ball_x_m": bx,
                "ball_y_m": by,
                **summarise_surface(pc, (bx, by), grid),
            }
        )
    if not out:
        return pd.DataFrame()
    return pd.DataFrame(out).sort_values(["split", "clip_id", "frame_idx"]).reset_index(drop=True)
