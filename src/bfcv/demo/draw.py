"""Images of the demo: the annotated video frame, the pitch view and the touch timeline.

Pure functions from a ``FrameScene`` and a ``ClipStory`` to an image or a matplotlib
figure. Colours and line widths are presentation and live here; nothing that changes a
number does.
"""

from __future__ import annotations

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Rectangle

from bfcv.calibration import PITCH_LENGTH_M, PITCH_WIDTH_M
from bfcv.demo.scene import ClipStory, FrameScene
from bfcv.interfaces import Image
from bfcv.touch.gt_boxes import GtBall

# RGB, 0 to 255. The two sides, players without a side, and the highlights.
# Label sides, and the pipeline's two team clusters (NC) in the same two colours.
TEAM_RGB = {
    "left": (38, 110, 201),
    "right": (214, 69, 65),
    "0": (38, 110, 201),
    "1": (214, 69, 65),
}
NO_TEAM_RGB = (150, 150, 150)
FOUND_RGB = (255, 196, 0)
LABEL_RGB = (40, 180, 99)
BALL_RGB = (255, 255, 255)
TURF = "#2f7d4f"
LINE = "#f2f2f2"

BOX_DEPTH_M = 16.5
BOX_WIDTH_M = 40.32
SIX_DEPTH_M = 5.5
SIX_WIDTH_M = 18.32
SPOT_M = 11.0
CIRCLE_M = 9.15


def _unit(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    return (rgb[0] / 255, rgb[1] / 255, rgb[2] / 255)


def _team_rgb(team: str | None) -> tuple[int, int, int]:
    return TEAM_RGB.get(team or "", NO_TEAM_RGB)


def draw_frame(
    image: Image,
    scene: FrameScene,
    ball: GtBall | tuple[float, float] | None,
    toucher: int | None,
    labelled: int | None,
) -> Image:
    """The video frame with player boxes, the ball and the touching players.

    Args:
        image: (H, W, 3) uint8 BGR frame; not modified.
        scene: the frame's players.
        ball: labelled ball box, tracked ball centre in pixels, or None.
        toucher: player of a detected touch on this frame, None without one.
        labelled: player of a hand label on this frame, None without one.

    Returns:
        (H, W, 3) uint8 RGB image.
    """
    out = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    for b in scene.boxes:
        p1, p2 = (round(b.x1_px), round(b.y1_px)), (round(b.x2_px), round(b.y2_px))
        cv2.rectangle(out, p1, p2, _team_rgb(b.team), 2)
        cv2.putText(
            out,
            str(b.track_id),
            (p1[0], p1[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            _team_rgb(b.team),
            2,
            cv2.LINE_AA,
        )
    # Label inside, detection outside, so both stay visible on the same player.
    for track_id, rgb, pad in ((labelled, LABEL_RGB, 4), (toucher, FOUND_RGB, 9)):
        box = next((b for b in scene.boxes if b.track_id == track_id), None)
        if track_id is None or box is None:
            continue
        p1 = (round(box.x1_px) - pad, round(box.y1_px) - pad)
        p2 = (round(box.x2_px) + pad, round(box.y2_px) + pad)
        cv2.rectangle(out, p1, p2, rgb, 4)
    if ball is not None:
        if isinstance(ball, GtBall):
            centre, radius = ball.centre_px, max(ball.diameter_px, 8.0)
        else:
            centre, radius = ball, 10.0
        cv2.circle(out, (round(centre[0]), round(centre[1])), round(radius), BALL_RGB, 2)
    return out


def _pitch_lines(ax) -> None:
    """Markings of a 105 by 68 m pitch, origin at a corner, metres."""
    half_w = PITCH_WIDTH_M / 2
    style = {"edgecolor": LINE, "facecolor": "none", "linewidth": 1.2, "zorder": 2}
    ax.add_patch(Rectangle((0, 0), PITCH_LENGTH_M, PITCH_WIDTH_M, **style))
    ax.plot([PITCH_LENGTH_M / 2] * 2, [0, PITCH_WIDTH_M], color=LINE, linewidth=1.2, zorder=2)
    ax.add_patch(Circle((PITCH_LENGTH_M / 2, half_w), CIRCLE_M, **style))
    for x0, sign in ((0.0, 1.0), (PITCH_LENGTH_M, -1.0)):
        for depth, width in ((BOX_DEPTH_M, BOX_WIDTH_M), (SIX_DEPTH_M, SIX_WIDTH_M)):
            ax.add_patch(Rectangle((x0, half_w - width / 2), sign * depth, width, **style))
        spot = x0 + sign * SPOT_M
        ax.plot([spot], [half_w], marker="o", markersize=2, color=LINE, zorder=2)
        # The part of the penalty arc outside the box.
        angle = float(np.degrees(np.arccos((BOX_DEPTH_M - SPOT_M) / CIRCLE_M)))
        centre_angle = 0.0 if sign > 0 else 180.0
        ax.add_patch(
            Arc(
                (spot, half_w),
                2 * CIRCLE_M,
                2 * CIRCLE_M,
                theta1=centre_angle - angle,
                theta2=centre_angle + angle,
                edgecolor=LINE,
                linewidth=1.2,
                zorder=2,
            )
        )


def draw_pitch(
    scene: FrameScene,
    story: ClipStory,
    show_control: bool,
    toucher: int | None,
    labelled: int | None,
) -> Figure:
    """Pitch view of one frame: players, control surface, passes, first contact.

    Args:
        scene: the frame's players on the pitch.
        story: the clip's stored tables.
        show_control: draw the attacking side's Pitch Control surface.
        toucher: player of a detected touch on this frame, None without one.
        labelled: player of a hand label on this frame, None without one.
    """
    fig = Figure(figsize=(8.4, 5.6), facecolor=TURF)
    ax = fig.add_subplot()
    ax.set_facecolor(TURF)
    if show_control and scene.control is not None and scene.attacking is not None:
        other = next((t for t in TEAM_RGB if t != scene.attacking), scene.attacking)
        ax.imshow(
            scene.control,
            extent=(0, PITCH_LENGTH_M, 0, PITCH_WIDTH_M),
            origin="lower",
            cmap=_two_colour_map(_team_rgb(other), _team_rgb(scene.attacking)),
            vmin=0,
            vmax=1,
            alpha=0.55,
            interpolation="bilinear",
            zorder=1,
        )
    _pitch_lines(ax)

    first = story.first_contact
    if first is not None and first.get("status") == "ok":
        ax.plot(
            [first["x_m"]],
            [first["y_m"]],
            marker="*",
            markersize=18,
            color=_unit(FOUND_RGB),
            markeredgecolor="black",
            linestyle="none",
            zorder=5,
            label="first contact",
        )
    for p in story.active_passes(scene.frame).itertuples():
        a, b = scene.position(int(p.passer_id)), scene.position(int(p.receiver_id))
        if a is None or b is None:
            continue
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops={"arrowstyle": "->", "color": "white", "linewidth": 2},
            zorder=4,
        )
        opponent = getattr(p, "opponent_id", None)
        c = None if opponent is None or np.isnan(opponent) else scene.position(int(opponent))
        if c is not None:
            ax.plot([b[0], c[0]], [b[1], c[1]], color="white", linestyle=":", linewidth=2, zorder=4)

    if scene.xy_m is not None:
        for box, (x, y) in zip(scene.boxes, scene.xy_m, strict=True):
            for track_id, rgb, size in ((toucher, FOUND_RGB, 19), (labelled, LABEL_RGB, 15)):
                if track_id is not None and box.track_id == track_id:
                    ax.plot([x], [y], marker="o", markersize=size, color=_unit(rgb), zorder=6)
            ax.plot(
                [x],
                [y],
                marker="o",
                markersize=11,
                color=_unit(_team_rgb(box.team)),
                markeredgecolor="white",
                zorder=7,
            )
            ax.text(
                x,
                y,
                str(box.track_id),
                color="white",
                fontsize=6,
                ha="center",
                va="center",
                zorder=8,
            )
    else:
        ax.text(
            PITCH_LENGTH_M / 2,
            PITCH_WIDTH_M / 2,
            "no homography on this frame",
            color="white",
            ha="center",
            va="center",
            zorder=8,
        )
    ax.set_xlim(-2, PITCH_LENGTH_M + 2)
    # Image rows grow downwards, and so does y on the label pitch: flip to match the video.
    ax.set_ylim(PITCH_WIDTH_M + 2, -2)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig


def _two_colour_map(low: tuple[int, int, int], high: tuple[int, int, int]):
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("control", [_unit(low), (1, 1, 1), _unit(high)])


def draw_timeline(story: ClipStory, frame: int, show_labels: bool) -> Figure:
    """Classifier score over the label window with detected and labelled touches.

    Args:
        story: the clip's stored tables.
        frame: the frame on screen, drawn as a vertical line.
        show_labels: draw the hand labels.
    """
    fig = Figure(figsize=(14, 2.4))
    ax = fig.add_subplot()
    s = story.scores
    if not s.empty:
        ax.fill_between(s["frame_idx"], s["score"], color="#9aa5b1", alpha=0.6, linewidth=0)
        ax.plot(s["frame_idx"], s["threshold"], color="#52606d", linestyle="--", linewidth=1)
    found = story.touch_frames
    ax.plot(
        found,
        [1.06] * len(found),
        marker="v",
        linestyle="none",
        color=_unit(FOUND_RGB),
        markeredgecolor="black",
        markersize=9,
        label="found",
        clip_on=False,
    )
    if show_labels:
        labelled = [t.frame_idx for t in story.labels]
        ax.plot(
            labelled,
            [1.18] * len(labelled),
            marker="v",
            linestyle="none",
            color=_unit(LABEL_RGB),
            markeredgecolor="black",
            markersize=9,
            label="hand label",
            clip_on=False,
        )
    ax.axvline(frame, color="#d64545", linewidth=1.5)
    ax.set_xlim(story.window.start_frame, story.window.end_frame)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("touch score")
    ax.set_xlabel("frame")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    fig.subplots_adjust(left=0.05, right=0.9, top=0.8, bottom=0.25)
    return fig
