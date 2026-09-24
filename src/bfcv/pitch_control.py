"""Pitch control model: Shaw / Spearman time-to-intercept, zero velocity.

Ported in Step 0, cut point 4, from the pitch control section of the thesis
``scripts/_pipeline_core.py`` @ ``v1.0-thesis`` (``time_to_intercept``,
``pitch_control_surface``, ``split_attack_defend``, ``summarise_surface``,
``expand_balls_to_frames``, ``process_track``) as driven by
``scripts/run_pc_soccana_tvcalib.py``. The result is the rows of
``pitch_control_soccana_tvcalib.parquet``. The thesis behaviour is kept as is,
including the attack direction taken from the ball half, which drives the known
``pc_in_box`` sign inversion (fixed later in A1, measured through eval).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.spatial.distance import cdist

from bfcv.calibration import PITCH_LENGTH_M, PITCH_WIDTH_M

# Penalty box in pitch metres: 16.5 m deep, 40.32 m wide, centred on the goal.
BOX_DEPTH_M = 16.5
BOX_Y_LO_M = 13.84
BOX_Y_HI_M = 54.16


@dataclass(frozen=True)
class PitchControlConfig:
    """Pitch control model settings.

    Attributes:
        track: value of the output ``track`` column (names the detector and
            calibration source).
        grid_nx: grid cells along the pitch length (x).
        grid_ny: grid cells along the pitch width (y).
        max_speed: player speed in m/s, the same for everyone.
        reaction_time: seconds before a player starts moving.
        sigma: seconds, spread of the logistic over the time-to-intercept difference.
    """

    track: str
    grid_nx: int
    grid_ny: int
    max_speed: float
    reaction_time: float
    sigma: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PitchControlConfig:
        return cls(
            track=str(d["track"]),
            grid_nx=int(d["grid_nx"]),
            grid_ny=int(d["grid_ny"]),
            max_speed=float(d["max_speed"]),
            reaction_time=float(d["reaction_time"]),
            sigma=float(d["sigma"]),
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

    Logistic of the difference between each team's fastest time-to-intercept.
    0.5 everywhere if either team is empty.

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


def split_attack_defend(
    players_xy: NDArray[np.float64], team: NDArray[np.int64], ball_xy: tuple[float, float]
) -> tuple[NDArray[np.float64], NDArray[np.float64], int | None]:
    """Split players into attack and defence by the player nearest the ball.

    The team of the nearest player attacks. Team -1 (referees, unassigned) is
    left out. With fewer than two teams everyone attacks and defence is empty.
    With three clusters (the thesis KMeans runs with k=3), defence is the first
    remaining team in sorted order and the third cluster is ignored.

    Args:
        players_xy: (N, 2) positions in pitch metres.
        team: (N,) team label per row.
        ball_xy: ball position in pitch metres.

    Returns:
        ``(att_xy, def_xy, att_team)``.
    """
    teams = [int(t) for t in np.unique(team) if t != -1]
    if len(teams) < 2:
        return players_xy, np.zeros((0, 2)), teams[0] if teams else None
    ball = np.array(ball_xy)
    min_d = {t: np.linalg.norm(players_xy[team == t] - ball, axis=1).min() for t in teams}
    att_team = min(min_d, key=min_d.__getitem__)
    def_team = next(t for t in min_d if t != att_team)
    return players_xy[team == att_team], players_xy[team == def_team], att_team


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
    detections: pd.DataFrame, ball_xy: tuple[float, float] | None, cfg: PitchControlConfig
) -> pd.DataFrame:
    """Rows of ``pitch_control_soccana_tvcalib.parquet`` for one clip.

    One row per frame of ``detections``, using the clip's resting ball position
    for every frame. Frames without an attacker or a defender give no row, and
    neither does a clip without a ball position.

    Args:
        detections: the clip's rows of ``detections_soccana_tvcalib.parquet``
            (``split, clip_id, frame_idx, action_class, x_m, y_m, team_kmeans``).
        ball_xy: the clip's resting ball position in pitch metres, or None.
        cfg: model settings.
    """
    if detections.empty or ball_xy is None or np.isnan(ball_xy).any():
        return pd.DataFrame()
    grid = PitchGrid.build(cfg.grid_nx, cfg.grid_ny)
    bx, by = float(ball_xy[0]), float(ball_xy[1])

    out: list[dict[str, Any]] = []
    for (split, clip_id, frame_idx), g in detections.groupby(["split", "clip_id", "frame_idx"]):
        players_xy = g[["x_m", "y_m"]].to_numpy()
        att_xy, def_xy, _ = split_attack_defend(players_xy, g["team_kmeans"].to_numpy(), (bx, by))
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
