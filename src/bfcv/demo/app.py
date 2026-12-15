"""Streamlit demo: ``uv run --group demo streamlit run src/bfcv/demo/app.py``.

Widgets and layout only. What a frame shows comes from ``bfcv.demo.scene``, how it looks
from ``bfcv.demo.draw``. Pass another config name after ``--`` to show other tables.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from bfcv.calibration import TVCalibCache
from bfcv.demo.draw import draw_frame, draw_pitch, draw_timeline
from bfcv.demo.scene import (
    ClipStory,
    DemoClip,
    DemoConfig,
    attacking_team,
    clip_story,
    demo_clips,
    frame_scene,
    load_demo_config,
    pipeline_player,
)
from bfcv.io import gsr_root, load_frame, load_labels
from bfcv.pitch_control import PitchGrid
from bfcv.touch.camera_motion import load_motion
from bfcv.touch.first_contact import label_homography
from bfcv.touch.gt_boxes import gt_ball_by_frame, gt_boxes_by_frame
from bfcv.touch.labels import load_touches, load_windows
from bfcv.touch.window_calib import window_homography
from bfcv.touch.window_teams import team_boxes_by_frame
from bfcv.workspace import workspace_root

# The workspace (BFCV_WORKSPACE, else the current directory), not the source tree.
REPO_ROOT = workspace_root()
DEFAULT_CONFIG = "touch_demo"


@st.cache_data(show_spinner=False)
def _config(name: str) -> DemoConfig:
    return load_demo_config(REPO_ROOT / "configs" / f"{name}.yaml")


def _clips(name: str, ball: str) -> list[DemoClip]:
    cfg = _config(name)
    windows = load_windows(REPO_ROOT / cfg.windows)
    first = _tables(name, ball)["first_contacts"]
    return [c for c in demo_clips(first, gsr_root(REPO_ROOT / ".env")) if c.clip_id in windows]


@st.cache_data(show_spinner=False)
def _tables(name: str, ball: str) -> dict[str, pd.DataFrame]:
    paths = _config(name).balls[ball].tables()
    return {key: pd.read_parquet(REPO_ROOT / path) for key, path in paths.items()}


@st.cache_resource(show_spinner="Reading the clip's labels", max_entries=4)
def _clip_labels(clip_path: str):
    labels = load_labels(Path(clip_path))
    return gt_boxes_by_frame(labels), gt_ball_by_frame(labels), label_homography(labels)


@st.cache_resource(show_spinner="Reading the pipeline's players and homographies", max_entries=4)
def _pipeline_scene(name: str, ball: str, clip_id: str):
    """NC: the clip's pipeline boxes with their team clusters, the key frame homographies
    carried by the camera motion, and the box table rows for naming labelled players."""
    scene = _config(name).balls[ball].pipeline
    rows = _pipeline_rows(str(REPO_ROOT / scene.player_teams))
    rows = rows[rows["clip_id"] == clip_id]
    homography_of = window_homography(
        _key_frames(str(REPO_ROOT / scene.window_homographies)).homographies(clip_id),
        _motion(str(REPO_ROOT / scene.camera_motion))[clip_id],
    )
    return team_boxes_by_frame(rows, "team"), homography_of, rows


@st.cache_resource(show_spinner=False)
def _pipeline_rows(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_resource(show_spinner=False)
def _key_frames(path: str) -> TVCalibCache:
    return TVCalibCache(Path(path))


@st.cache_resource(show_spinner=False)
def _motion(path: str):
    return load_motion(Path(path))


@st.cache_resource(show_spinner=False)
def _grid(nx: int, ny: int) -> PitchGrid:
    return PitchGrid.build(nx, ny)


def _story(name: str, ball: str, clip: DemoClip) -> ClipStory:
    cfg = _config(name)
    windows = load_windows(REPO_ROOT / cfg.windows)
    touches = load_touches(REPO_ROOT / cfg.touches)
    return clip_story(
        clip.clip_id, windows[clip.clip_id], touches.get(clip.clip_id, []), _tables(name, ball)
    )


def _fmt(value: object, pattern: str) -> str:
    return "n/a" if value is None or pd.isna(value) else pattern.format(value)


def _first_contact_card(story: ClipStory) -> None:
    st.subheader("First contact")
    first = story.first_contact
    if first is None or first["status"] != "ok":
        st.write("None found: " + ("no row" if first is None else str(first["status"])))
    else:
        st.metric("Won by", f"{str(first['side']).capitalize()}, #{int(first['track_id'])}")
        left, right = st.columns(2)
        left.metric("Control at the kick", _fmt(first["pc_kick"], "{:.2f}"))
        right.metric("Control at contact", _fmt(first["pc_contact"], "{:.2f}"))
        st.caption(
            f"Kick on frame {int(first['kick_frame'])}, contact on frame "
            f"{int(first['contact_frame'])}. Control is the attacking side's at the contact spot."
        )
    if len(story.labels) >= 2:
        kick, contact = story.labels[0], story.labels[1]
        st.caption(
            f"Hand labels: kick on frame {kick.frame_idx}, first contact on frame "
            f"{contact.frame_idx} by player {contact.track_id}."
        )


def _passes_card(story: ClipStory) -> None:
    st.subheader("Passes and pressure at receipt")
    if story.passes.empty:
        st.write("No pass found in this clip.")
        return
    shown = story.passes.rename(
        columns={
            "pass_frame": "pass",
            "reception_frame": "reception",
            "passer_id": "from",
            "receiver_id": "to",
            "pc_pass": "control at pass",
            "pc_reception": "control at reception",
            "opp_dist_m": "nearest opponent (m)",
            "closing_mps": "closing (m/s)",
        }
    )
    columns = [
        "pass",
        "reception",
        "from",
        "to",
        "team",
        "control at pass",
        "control at reception",
        "nearest opponent (m)",
        "closing (m/s)",
    ]
    st.dataframe(
        shown[[c for c in columns if c in shown.columns]].round(2),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Two touches in a row by two players of one team. Control is the passing team's at "
        "the reception spot; closing is positive when the nearest opponent comes closer."
    )


def _step(frames: list[int], frame: int, direction: int) -> int:
    later = [f for f in frames if f > frame]
    earlier = [f for f in frames if f < frame]
    if direction > 0:
        return later[0] if later else frame
    return earlier[-1] if earlier else frame


def main() -> None:
    st.set_page_config(page_title="Touches and Pitch Control", layout="wide")
    name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CONFIG
    cfg = _config(name)
    # A variant is shown only when all its tables exist; the others are named, not fatal.
    missing = {key: b.missing(REPO_ROOT) for key, b in cfg.balls.items()}
    shown = [key for key, paths in missing.items() if not paths]
    absent = "; ".join(
        f"{cfg.balls[key].label}: " + ", ".join(map(str, paths))
        for key, paths in missing.items()
        if paths
    )
    if not shown:
        st.error("Tables not found, run their configs first. " + absent)
        return

    try:
        clips = _clips(name, shown[0])
    except RuntimeError as e:
        st.error(f"{e}. The demo reads the SoccerNet GSR frames and labels from there.")
        return
    with st.sidebar:
        st.title("Set piece")
        clip = st.selectbox("Clip", clips, format_func=lambda c: f"{c.clip_id} · {c.action_class}")
        ball = st.radio("Ball", shown, format_func=lambda k: cfg.balls[k].label)
        if absent:
            st.caption("Not shown, tables not found (run their configs first). " + absent)
        show_control = st.toggle("Pitch Control surface", value=True)
        show_labels = st.toggle("Hand labels", value=True)
        st.caption(
            "With the ground-truth and the pipeline ball, player boxes, teams and "
            "homographies are the SoccerNet GSR labels. Pipeline only uses none of them: "
            "the tracker's boxes, team clusters fitted over the clip, TVCalib on key frames. "
            "Yellow marks what the pipeline found, green what was labelled by hand."
        )

    story = _story(name, ball, clip)
    boxes, gt_ball, homography_of = _clip_labels(str(clip.clip_path))
    pipeline_rows = None
    if cfg.balls[ball].pipeline is not None:
        boxes, homography_of, pipeline_rows = _pipeline_scene(name, ball, clip.clip_id)
    window = story.window
    key = f"frame/{clip.clip_id}"
    if key not in st.session_state:
        frames = story.touch_frames
        st.session_state[key] = frames[0] if frames else window.start_frame
    st.session_state[key] = min(max(st.session_state[key], window.start_frame), window.end_frame)

    def jump(direction: int) -> None:
        st.session_state[key] = _step(story.touch_frames, st.session_state[key], direction)

    st.title(f"{clip.clip_id} · {clip.action_class}")
    back, slider, forward = st.columns([1, 10, 1])
    back.button("◀ touch", on_click=jump, args=(-1,), width="stretch")
    forward.button("touch ▶", on_click=jump, args=(1,), width="stretch")
    frame = slider.slider(
        "Frame", window.start_frame, window.end_frame, key=key, label_visibility="collapsed"
    )

    toucher = story.toucher(frame)
    labelled = story.labelled_toucher(frame) if show_labels else None
    if pipeline_rows is not None:
        # The labels name ground-truth players; on pipeline boxes the paired box counts.
        labelled = pipeline_player(pipeline_rows, frame, labelled)
    found = [
        (int(f), None if pd.isna(t) else int(t))
        for f, t in zip(story.found["frame_idx"], story.found["track_id"], strict=True)
    ]
    scene = frame_scene(
        frame,
        boxes,
        homography_of,
        attacking_team(found, boxes),
        _grid(cfg.pitch_control.grid_nx, cfg.pitch_control.grid_ny),
        cfg.pitch_control,
    )
    video, pitch = st.columns(2)
    image = load_frame(clip.clip_path, frame)
    if image is None:
        video.warning(f"Frame {frame} is not on disk.")
    else:
        seen = (
            gt_ball.get(frame) if cfg.balls[ball].ball_track is None else story.ball_px.get(frame)
        )
        video.image(draw_frame(image, scene, seen, toucher, labelled), width="stretch")
    pitch.pyplot(draw_pitch(scene, story, show_control, toucher, labelled), width="stretch")
    if scene.attacking is not None:
        colour = {"left": "blue", "right": "red", "0": "blue", "1": "red"}[scene.attacking]
        pitch.caption(
            f"The {colour} side takes the set piece; the surface is {colour} where it would "
            "reach the ball first. Star: first contact found. Arrow: pass under way, dotted "
            "line to the receiver's nearest opponent."
        )
    st.pyplot(draw_timeline(story, frame, show_labels), width="stretch")

    first, passes, counts = st.columns([2, 4, 1])
    with first:
        _first_contact_card(story)
    with passes:
        _passes_card(story)
    with counts:
        st.subheader("Touches")
        st.metric("Found", len(story.found))
        st.metric("Labelled", len(story.labels))


if __name__ == "__main__":
    main()
