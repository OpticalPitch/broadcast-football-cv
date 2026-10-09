"""First contact at a set piece: who wins it, where, and with what Pitch Control.

The first touch of a clip is the set-piece kick, the second the first contact. Its
player's team against the kick taker's team says which side wins it; the bottom centre
of his box, projected to the pitch, says where (the ball in the air would project to the
wrong place). Pitch Control is the attacking side's control at that spot, on the kick
frame and on the contact frame, with the zero-velocity model of Project 1. Frame indices
are 1-based; positions are pitch metres with the origin at a corner.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from bfcv.calibration import PITCH_LENGTH_M, PITCH_WIDTH_M, project_points
from bfcv.eval.gt_homography import fit_homography, label_correspondences
from bfcv.interfaces import FrameMotion, Homographies
from bfcv.io import ClipInfo
from bfcv.pitch_control import PitchControlConfig, PitchGrid, control_surface
from bfcv.touch.camera_motion import carry_homography
from bfcv.touch.gt_boxes import GtBox

CHECK = "first_contact"
OK = "ok"
ATTACKING, DEFENDING = "attacking", "defending"
# One row per clip. status is "ok" or the reason there is no first contact; the other
# columns are empty where they do not apply.
FIRST_CONTACT_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "status",
    "homography",
    "kick_frame",
    "contact_frame",
    "track_id",
    "side",
    "x_m",
    "y_m",
    "pc_kick",
    "pc_contact",
]

# frame_idx -> (3, 3) image pixels to pitch metres, None where there is none.
HomographyOf = Callable[[int], NDArray[np.float64] | None]


def label_homography(labels: Mapping[str, Any]) -> HomographyOf:
    """Homographies fitted from a clip's label boxes (``bfcv.eval.gt_homography``)."""
    points = label_correspondences(labels)

    def of(frame: int) -> NDArray[np.float64] | None:
        if frame not in points:
            return None
        return fit_homography(*points[frame])

    return of


def carried_homography(
    homographies: Homographies, motion: FrameMotion, max_seed_frame: int
) -> HomographyOf:
    """The cached homography of the first frames, carried on by the camera motion.

    The seed is the last frame up to ``max_seed_frame`` with a valid cached homography
    that is a frame of ``motion``; without one every frame is None.
    """
    in_motion = set(motion.frame_idx.tolist())
    seeds = [
        i
        for i, (frame, ok) in enumerate(
            zip(homographies.frame_idx, homographies.valid, strict=True)
        )
        if ok and frame <= max_seed_frame and int(frame) in in_motion
    ]

    def of(frame: int) -> NDArray[np.float64] | None:
        if not seeds:
            return None
        seed = seeds[-1]
        return carry_homography(
            homographies.H[seed], int(homographies.frame_idx[seed]), frame, motion
        )

    return of


def bottom_centres_m(boxes: Sequence[GtBox], H: NDArray[np.float64]) -> NDArray[np.float64]:
    """(N, 2) pitch metres of the bottom centre of each box."""
    px = np.array([[(b.x1_px + b.x2_px) / 2, b.y2_px] for b in boxes], dtype=np.float64)
    return project_points(H, px.reshape(-1, 2))


def control_at(
    xy_m: NDArray[np.float64],
    teams: Sequence[str | None],
    attacking: str,
    spot_m: NDArray[np.float64],
    grid: PitchGrid,
    cfg: PitchControlConfig,
) -> float:
    """The attacking team's control at the grid point nearest ``spot_m``.

    Args:
        xy_m: (N, 2) player positions in pitch metres.
        teams: team of each player; players without one are left out.
        attacking: the attacking team; every other team defends.
        spot_m: (2,) pitch metres.
        grid, cfg: as ``control_surface``.
    """
    is_att = np.array([t == attacking for t in teams], dtype=bool)
    is_def = np.array([t is not None and t != attacking for t in teams], dtype=bool)
    pc = control_surface(xy_m[is_att], xy_m[is_def], grid, cfg)
    ny, nx = pc.shape
    ix = int(np.clip(round((spot_m[0] / PITCH_LENGTH_M) * (nx - 1)), 0, nx - 1))
    iy = int(np.clip(round((spot_m[1] / PITCH_WIDTH_M) * (ny - 1)), 0, ny - 1))
    return float(pc[iy, ix])


@dataclass(frozen=True)
class FirstContact:
    """The first contact of one clip, or why there is none.

    Attributes:
        status: ``ok``, ``fewer than 2 touches``, ``taker without a team``, ``toucher
            without a box`` or ``no homography``.
        kick_frame, contact_frame: frames of the first and the second touch.
        track_id: the player of the second touch.
        side: ``attacking`` if he is of the kick taker's team, else ``defending``.
        xy_m: (2,) his box bottom centre on the contact frame, pitch metres.
        pc_kick, pc_contact: the attacking side's control at ``xy_m`` with the players
            of the kick frame and of the contact frame; NaN without a homography there.
    """

    status: str
    kick_frame: int | None = None
    contact_frame: int | None = None
    track_id: int | None = None
    side: str | None = None
    xy_m: NDArray[np.float64] | None = None
    pc_kick: float = float("nan")
    pc_contact: float = float("nan")


def first_contact(
    touches: Sequence[tuple[int, int | None]],
    boxes: Mapping[int, Sequence[GtBox]],
    homography_of: HomographyOf,
    grid: PitchGrid,
    cfg: PitchControlConfig,
) -> FirstContact:
    """The first contact from the touches of one clip.

    Args:
        touches: ``(frame_idx, track_id)`` per touch; the two earliest are the kick and
            the first contact.
        boxes: player boxes by frame.
        homography_of: image-to-pitch homography of a frame.
        grid, cfg: Pitch Control grid and model settings.
    """
    ordered = sorted(touches, key=lambda t: t[0])
    if len(ordered) < 2:
        return FirstContact("fewer than 2 touches")
    (kick_frame, taker), (frame, track_id) = ordered[0], ordered[1]

    def with_status(status: str) -> FirstContact:
        return FirstContact(status, kick_frame, frame, track_id)

    attacking = next((b.team for b in boxes.get(kick_frame, ()) if b.track_id == taker), None)
    if attacking is None:
        return with_status("taker without a team")
    on_frame = list(boxes.get(frame, ()))
    index = next((i for i, b in enumerate(on_frame) if b.track_id == track_id), None)
    if track_id is None or index is None:
        return with_status("toucher without a box")
    H = homography_of(frame)
    if H is None:
        return with_status("no homography")
    xy = bottom_centres_m(on_frame, H)
    spot = xy[index]
    pc_contact = control_at(xy, [b.team for b in on_frame], attacking, spot, grid, cfg)
    pc_kick = float("nan")
    at_kick, H_kick = list(boxes.get(kick_frame, ())), homography_of(kick_frame)
    if H_kick is not None:
        pc_kick = control_at(
            bottom_centres_m(at_kick, H_kick), [b.team for b in at_kick], attacking, spot, grid, cfg
        )
    return FirstContact(
        OK,
        kick_frame,
        frame,
        track_id,
        ATTACKING if on_frame[index].team == attacking else DEFENDING,
        spot,
        pc_kick,
        pc_contact,
    )


def first_contact_row(clip: ClipInfo, fc: FirstContact, homography: str) -> dict[str, object]:
    """The clip's row of the first contact table (``FIRST_CONTACT_COLUMNS``)."""
    x, y = (np.nan, np.nan) if fc.xy_m is None else fc.xy_m
    return {
        "split": clip.split,
        "clip_id": clip.clip_id,
        "action_class": clip.action_class,
        "status": fc.status,
        "homography": homography,
        "kick_frame": pd.NA if fc.kick_frame is None else fc.kick_frame,
        "contact_frame": pd.NA if fc.contact_frame is None else fc.contact_frame,
        "track_id": pd.NA if fc.track_id is None else fc.track_id,
        "side": pd.NA if fc.side is None else fc.side,
        "x_m": float(x),
        "y_m": float(y),
        "pc_kick": fc.pc_kick,
        "pc_contact": fc.pc_contact,
    }


def first_contact_table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """``FIRST_CONTACT_COLUMNS`` with fixed dtypes, also for no row."""
    df = pd.DataFrame(list(rows), columns=FIRST_CONTACT_COLUMNS)
    return df.astype(
        {
            "split": "string",
            "clip_id": "string",
            "action_class": "string",
            "status": "string",
            "homography": "string",
            "kick_frame": "Int64",
            "contact_frame": "Int64",
            "track_id": "Int64",
            "side": "string",
            "x_m": "float64",
            "y_m": "float64",
            "pc_kick": "float64",
            "pc_contact": "float64",
        }
    )


def _scopes(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    scopes = {str(a): rows for a, rows in table.groupby("action_class", sort=True)}
    scopes["All"] = table
    return scopes


def _median(values: pd.Series) -> float:
    values = values.dropna()
    return float(values.median()) if len(values) else float("nan")


def describe(table: pd.DataFrame) -> dict[str, dict[str, float]]:
    """What a first contact table says, per action class and over all clips.

    Returns:
        scope -> ``n_clips``, ``n_ok``, ``n_attacking`` (first contacts won by the
        attacking side) and the median ``pc_kick`` and ``pc_contact`` of the first
        contacts the attacking side wins and of those it loses.
    """
    out = {}
    for scope, rows in _scopes(table).items():
        ok = rows[rows["status"] == OK]
        won, lost = ok[ok["side"] == ATTACKING], ok[ok["side"] == DEFENDING]
        out[scope] = {
            "n_clips": float(len(rows)),
            "n_ok": float(len(ok)),
            "n_attacking": float(len(won)),
            "pc_kick_attacking": _median(won["pc_kick"]),
            "pc_kick_defending": _median(lost["pc_kick"]),
            "pc_contact_attacking": _median(won["pc_contact"]),
            "pc_contact_defending": _median(lost["pc_contact"]),
        }
    return out


def compare(
    found: pd.DataFrame, reference: pd.DataFrame, radius: int, far_m: float
) -> dict[str, dict[str, float]]:
    """A first contact table against the reference from the labels, as counts.

    A first contact is found if its frame is within ``radius`` frames of the reference's.
    Player, spot and Pitch Control are scored on the found ones; the side also on every
    clip where both tables have a first contact, whatever the frame.

    Args:
        found, reference: ``FIRST_CONTACT_COLUMNS`` tables, a row per clip each.
        radius: frames.
        far_m: spot errors above this many metres are counted.

    Returns:
        scope (action class, ``All``) -> metric -> value.
    """
    both = reference.merge(found, on="clip_id", suffixes=("_ref", ""), validate="one_to_one")
    both = both.rename(columns={"action_class_ref": "scope"})
    out = {}
    for scope, rows in [*both.groupby("scope", sort=True), ("All", both)]:
        ref_ok = rows[rows["status_ref"] == OK]
        pair = ref_ok[ref_ok["status"] == OK]
        hit = pair[(pair["contact_frame"] - pair["contact_frame_ref"]).abs() <= radius]
        error = np.hypot(hit["x_m"] - hit["x_m_ref"], hit["y_m"] - hit["y_m_ref"])
        out[str(scope)] = {
            "n_clips": float(len(rows)),
            "n_reference": float(len(ref_ok)),
            "n_picked": float(len(pair)),
            "n_kick_found": float(
                ((pair["kick_frame"] - pair["kick_frame_ref"]).abs() <= radius).sum()
            ),
            "n_found": float(len(hit)),
            "n_player_right": float((hit["track_id"] == hit["track_id_ref"]).sum()),
            "n_side_right": float((hit["side"] == hit["side_ref"]).sum()),
            "n_side_right_any_frame": float((pair["side"] == pair["side_ref"]).sum()),
            "spot_error_median_m": _median(error),
            "n_spot_error_far": float((error > far_m).sum()),
            "pc_kick_abs_diff_median": _median((hit["pc_kick"] - hit["pc_kick_ref"]).abs()),
            "pc_contact_abs_diff_median": _median(
                (hit["pc_contact"] - hit["pc_contact_ref"]).abs()
            ),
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
    """One line per scope: how often the attacking side wins and with what control."""
    lines = []
    for scope, m in described.items():
        n_ok, won = int(m["n_ok"]), int(m["n_attacking"])
        lines.append(
            f"{name} {scope}: {n_ok} of {int(m['n_clips'])} clips with a first contact, "
            f"attacking side wins {won}, defending {n_ok - won}; median PC at the spot, "
            f"attacking wins / defending wins: kick frame {m['pc_kick_attacking']:.2f} / "
            f"{m['pc_kick_defending']:.2f}, contact frame {m['pc_contact_attacking']:.2f} / "
            f"{m['pc_contact_defending']:.2f}"
        )
    return lines


def compare_lines(
    compared: Mapping[str, Mapping[str, float]], radius: int, far_m: float
) -> list[str]:
    """One line per scope of ``compare``, counts first."""
    lines = []
    for scope, m in compared.items():
        n = int(m["n_found"])
        lines.append(
            f"{scope}: reference {int(m['n_reference'])} of {int(m['n_clips'])} clips, picked "
            f"{int(m['n_picked'])}, kick within +-{radius} {int(m['n_kick_found'])}, first "
            f"contact within +-{radius} {n}; of those player right {int(m['n_player_right'])}, "
            f"side right {int(m['n_side_right'])} (any frame "
            f"{int(m['n_side_right_any_frame'])} of {int(m['n_picked'])}), spot error median "
            f"{m['spot_error_median_m']:.2f} m, over {far_m:g} m {int(m['n_spot_error_far'])}, "
            f"|PC difference| median kick {m['pc_kick_abs_diff_median']:.3f}, contact "
            f"{m['pc_contact_abs_diff_median']:.3f}"
        )
    return lines
