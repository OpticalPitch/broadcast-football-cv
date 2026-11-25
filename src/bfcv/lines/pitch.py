"""The pitch lines TVCalib calibrates on, and the camera it calibrates.

Coordinates are TVCalib's (``bfcv.calibration``): metres with the origin at the centre
spot, x along the touchlines in [-52.5, 52.5], y along the goal lines in [-34, 34] with
the main camera on the positive side, and z pointing down, so the crossbar is at
z = -2.44. Pixels are image pixels, origin top-left.

The 28 class names and their order are those of ``SoccerPitch.lines_classes`` of the
SoccerNet package (MIT), which TVCalib reads: a mask holds class ``k + 1`` for
``LINE_CLASSES[k]`` and 0 for the background. The geometry follows the Laws of the Game,
as TVCalib's pitch model does. The camera is TVCalib's model (``SNProjectiveCamera``,
MIT): ZXZ Euler angles pan, tilt, roll, a horizontal angle of view, square pixels and the
principal point in the image centre.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

HALF_LENGTH_M = 52.5
HALF_WIDTH_M = 34.0
PENALTY_AREA_LENGTH_M = 16.5
PENALTY_AREA_HALF_WIDTH_M = 20.16
GOAL_AREA_LENGTH_M = 5.5
GOAL_AREA_HALF_WIDTH_M = 9.16
PENALTY_MARK_M = 11.0
CIRCLE_RADIUS_M = 9.15
GOAL_HALF_WIDTH_M = 3.66
GOAL_HEIGHT_M = 2.44
LINE_WIDTH_M = 0.12

# SoccerPitch.lines_classes, in order (the trailing space of "Goal left post left " is in
# the original and in TVCalib's keys).
LINE_CLASSES: tuple[str, ...] = (
    "Big rect. left bottom",
    "Big rect. left main",
    "Big rect. left top",
    "Big rect. right bottom",
    "Big rect. right main",
    "Big rect. right top",
    "Circle central",
    "Circle left",
    "Circle right",
    "Goal left crossbar",
    "Goal left post left ",
    "Goal left post right",
    "Goal right crossbar",
    "Goal right post left",
    "Goal right post right",
    "Goal unknown",
    "Line unknown",
    "Middle line",
    "Side line bottom",
    "Side line left",
    "Side line right",
    "Side line top",
    "Small rect. left bottom",
    "Small rect. left main",
    "Small rect. left top",
    "Small rect. right bottom",
    "Small rect. right main",
    "Small rect. right top",
)
N_CLASSES = len(LINE_CLASSES) + 1  # with the background, the segmenter's outputs
GOAL_CLASSES = frozenset(c for c in LINE_CLASSES if c.startswith("Goal ") and "unknown" not in c)


def _segment(a: tuple[float, ...], b: tuple[float, ...]) -> NDArray[np.float64]:
    a3 = np.array([*a, 0.0][:3], dtype=np.float64)
    b3 = np.array([*b, 0.0][:3], dtype=np.float64)
    return np.stack([a3, b3])


def _arc(cx: float, radius: float, start_rad: float, end_rad: float) -> NDArray[np.float64]:
    t = np.linspace(start_rad, end_rad, 181)
    return np.stack([cx + radius * np.cos(t), radius * np.sin(t), np.zeros_like(t)], axis=1)


def _pitch_lines() -> dict[str, NDArray[np.float64]]:
    """Class name to (K, 3) polyline in pitch metres; the unknown classes have none."""
    L, W = HALF_LENGTH_M, HALF_WIDTH_M
    lines: dict[str, NDArray[np.float64]] = {}
    for side, sign in (("left", -1.0), ("right", 1.0)):
        for name, depth, half in (
            ("Big rect.", PENALTY_AREA_LENGTH_M, PENALTY_AREA_HALF_WIDTH_M),
            ("Small rect.", GOAL_AREA_LENGTH_M, GOAL_AREA_HALF_WIDTH_M),
        ):
            goal_x, inner_x = sign * L, sign * (L - depth)
            lines[f"{name} {side} bottom"] = _segment((goal_x, half), (inner_x, half))
            lines[f"{name} {side} top"] = _segment((goal_x, -half), (inner_x, -half))
            lines[f"{name} {side} main"] = _segment((inner_x, -half), (inner_x, half))
        # The penalty arc: the part of the circle around the penalty mark outside the area.
        mark_x = sign * (L - PENALTY_MARK_M)
        reach = np.arccos((PENALTY_AREA_LENGTH_M - PENALTY_MARK_M) / CIRCLE_RADIUS_M)
        centre = 0.0 if sign < 0 else np.pi
        lines[f"Circle {side}"] = _arc(mark_x, CIRCLE_RADIUS_M, centre - reach, centre + reach)
        # Posts named as SoccerNet names them: seen from the pitch, the left goal's left
        # post is at y = +3.66 and the right goal's left post at y = -3.66.
        top = -GOAL_HEIGHT_M
        y_left = GOAL_HALF_WIDTH_M if sign < 0 else -GOAL_HALF_WIDTH_M
        x = sign * L
        lines[f"Goal {side} crossbar"] = _segment(
            (x, -GOAL_HALF_WIDTH_M, top), (x, GOAL_HALF_WIDTH_M, top)
        )
        post_left = "Goal left post left " if sign < 0 else "Goal right post left"
        lines[post_left] = _segment((x, y_left, top), (x, y_left, 0.0))
        lines[f"Goal {side} post right"] = _segment((x, -y_left, top), (x, -y_left, 0.0))
    lines["Circle central"] = _arc(0.0, CIRCLE_RADIUS_M, 0.0, 2 * np.pi)
    lines["Middle line"] = _segment((0.0, -W), (0.0, W))
    lines["Side line bottom"] = _segment((-L, W), (L, W))
    lines["Side line top"] = _segment((-L, -W), (L, -W))
    lines["Side line left"] = _segment((-L, -W), (-L, W))
    lines["Side line right"] = _segment((L, -W), (L, W))
    return {name: lines[name] for name in LINE_CLASSES if name in lines}


PITCH_LINES: dict[str, NDArray[np.float64]] = _pitch_lines()


@dataclass(frozen=True)
class Camera:
    """A pinhole camera in TVCalib's parametrisation.

    Attributes:
        pan_rad, tilt_rad, roll_rad: ZXZ Euler angles; pan 0 and tilt pi/2 look along -y
            from the main camera's side, level with the pitch.
        aov_rad: horizontal angle of view.
        position_m: (3,) camera centre in pitch metres (z negative above the pitch).
        width_px, height_px: image size.
    """

    pan_rad: float
    tilt_rad: float
    roll_rad: float
    aov_rad: float
    position_m: tuple[float, float, float]
    width_px: int
    height_px: int

    def rotation(self) -> NDArray[np.float64]:
        """(3, 3) world to camera rotation; the third row is the viewing direction."""
        sp, cp = np.sin(self.pan_rad), np.cos(self.pan_rad)
        st, ct = np.sin(self.tilt_rad), np.cos(self.tilt_rad)
        sr, cr = np.sin(self.roll_rad), np.cos(self.roll_rad)
        return np.array(
            [
                [cp * cr - sp * sr * ct, sp * cr + cp * sr * ct, sr * st],
                [-sp * cr * ct - cp * sr, cp * cr * ct - sp * sr, cr * st],
                [sp * st, -cp * st, ct],
            ]
        )

    def focal_px(self) -> float:
        return 0.5 * self.width_px / np.tan(0.5 * self.aov_rad)

    def intrinsics(self) -> NDArray[np.float64]:
        f = self.focal_px()
        return np.array(
            [[f, 0.0, self.width_px / 2], [0.0, f, self.height_px / 2], [0.0, 0.0, 1.0]]
        )

    def to_camera(self, points_m: NDArray[np.float64]) -> NDArray[np.float64]:
        """(N, 3) pitch metres to (N, 3) camera coordinates; z is the depth."""
        return (np.asarray(points_m, np.float64) - np.asarray(self.position_m)) @ self.rotation().T

    def project(self, points_m: NDArray[np.float64]) -> NDArray[np.float64]:
        """(N, 3) pitch metres to (N, 2) pixels; points at or behind the camera give NaN."""
        cam = self.to_camera(points_m)
        uvw = cam @ self.intrinsics().T
        with np.errstate(divide="ignore", invalid="ignore"):
            px = uvw[:, :2] / uvw[:, 2:3]
        px[cam[:, 2] <= 0] = np.nan
        return px

    def ground_homography(self) -> NDArray[np.float64]:
        """(3, 3) homography from the pitch plane (x, y, 1) in metres to pixels."""
        P = self.intrinsics() @ np.hstack(
            [self.rotation(), -self.rotation() @ np.asarray(self.position_m)[:, None]]
        )
        return P[:, [0, 1, 3]]
