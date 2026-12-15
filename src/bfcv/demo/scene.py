"""What the demo shows for one clip and one frame, built from stored tables and labels.

No Streamlit and no drawing here, so everything is tested without a browser. The tables
are the ones ``bfcv run`` wrote for the touch detector and the three applications; the
only thing computed live is the Pitch Control surface of the frame on screen.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from bfcv.pitch_control import PitchControlConfig, PitchGrid, control_surface
from bfcv.touch.first_contact import HomographyOf, bottom_centres_m
from bfcv.touch.gt_boxes import GtBox
from bfcv.touch.labels import TouchLabel, TouchWindow

PASS_KEYS = ["clip_id", "pass_frame", "reception_frame", "passer_id", "receiver_id"]


@dataclass(frozen=True)
class PipelineScene:
    """NC: where a variant without labels takes its players and homographies from.

    Attributes:
        player_teams: box table with the team clusters of ``bfcv run touch_soccana_window_teams``.
        window_homographies: key frame homographies of ``bfcv run touch_soccana_window_calib``.
        camera_motion: camera motion table over the padded windows.
    """

    player_teams: Path
    window_homographies: Path
    camera_motion: Path

    def paths(self) -> dict[str, Path]:
        """Name -> path of every table the scene reads."""
        return {
            "player_teams": self.player_teams,
            "window_homographies": self.window_homographies,
            "camera_motion": self.camera_motion,
        }


@dataclass(frozen=True)
class BallTables:
    """The stored tables of one ball variant, all relative to the repo root.

    Attributes:
        label: name shown in the app.
        touches: touch table with the learned player (``TOUCH_COLUMNS`` of the detector).
        frame_scores: out-of-fold classifier score per frame.
        first_contacts, passes, pressure: the application tables.
        ball_track: per-frame ball track; None for the ground-truth ball, whose boxes
            come from the labels.
        pipeline: players, teams and homographies of the pipeline (NC); None for those
            of the labels.
    """

    label: str
    touches: Path
    frame_scores: Path
    first_contacts: Path
    passes: Path
    pressure: Path
    ball_track: Path | None
    pipeline: PipelineScene | None = None

    def tables(self) -> dict[str, Path]:
        """Name -> path of every table the variant reads."""
        paths = {
            "touches": self.touches,
            "frame_scores": self.frame_scores,
            "first_contacts": self.first_contacts,
            "passes": self.passes,
            "pressure": self.pressure,
        }
        return paths if self.ball_track is None else {**paths, "ball_track": self.ball_track}

    def missing(self, root: Path) -> list[Path]:
        """Tables of the variant (and of its pipeline scene) that are not files under root."""
        scene = {} if self.pipeline is None else self.pipeline.paths()
        return [p for p in [*self.tables().values(), *scene.values()] if not (root / p).is_file()]


@dataclass(frozen=True)
class DemoConfig:
    """Demo settings: which tables to show.

    Attributes:
        name: config name.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        balls: ball variant key -> its tables, in the order shown.
        pitch_control: model settings of the surface drawn per frame.
    """

    name: str
    windows: Path
    touches: Path
    balls: dict[str, BallTables]
    pitch_control: PitchControlConfig

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> DemoConfig:
        pc = d["pitch_control"]
        balls = {}
        for key, b in d["balls"].items():
            track = b.get("ball_track")
            scene = b.get("pipeline")
            balls[str(key)] = BallTables(
                label=str(b["label"]),
                touches=Path(b["touches"]),
                frame_scores=Path(b["frame_scores"]),
                first_contacts=Path(b["first_contacts"]),
                passes=Path(b["passes"]),
                pressure=Path(b["pressure"]),
                ball_track=None if track is None else Path(track),
                pipeline=None
                if scene is None
                else PipelineScene(
                    Path(scene["player_teams"]),
                    Path(scene["window_homographies"]),
                    Path(scene["camera_motion"]),
                ),
            )
        if not balls:
            raise ValueError("balls must name at least one variant")
        return cls(
            name=name,
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            balls=balls,
            pitch_control=PitchControlConfig(
                track=name,
                grid_nx=int(pc["grid_nx"]),
                grid_ny=int(pc["grid_ny"]),
                max_speed=float(pc["max_speed"]),
                reaction_time=float(pc["reaction_time"]),
                sigma=float(pc["sigma"]),
            ),
        )


def load_demo_config(path: Path) -> DemoConfig:
    with path.open() as f:
        return DemoConfig.from_dict(path.stem, yaml.safe_load(f))


@dataclass(frozen=True)
class DemoClip:
    """One clip the demo can show.

    Attributes:
        split: dataset split of the clip.
        clip_id: clip directory name, e.g. ``SNGS-050``.
        action_class: annotated action, e.g. ``Corner``.
        clip_path: path to the clip directory.
    """

    split: str
    clip_id: str
    action_class: str
    clip_path: Path


def demo_clips(first_contacts: pd.DataFrame, root: Path) -> list[DemoClip]:
    """The clips of a stored first contact table, which has one row per clip.

    Walking the dataset for the cohort reads every label file and takes about a minute
    from an external disk; the table already names split, clip and action.

    Args:
        first_contacts: table with ``split``, ``clip_id`` and ``action_class``.
        root: the ``gamestate-2024`` directory.
    """
    rows = first_contacts.drop_duplicates("clip_id").sort_values("clip_id")
    return [
        DemoClip(str(r.split), str(r.clip_id), str(r.action_class), root / r.split / r.clip_id)
        for r in rows.itertuples()
    ]


@dataclass(frozen=True)
class ClipStory:
    """Everything stored about one clip on one ball variant.

    Attributes:
        clip_id: clip directory name.
        window: the frames labelled exhaustively.
        labels: the hand-labelled touches, in frame order.
        found: detected touches, columns ``frame_idx`` and ``track_id``, in frame order.
        scores: classifier output, columns ``frame_idx``, ``score``, ``threshold``.
        first_contact: the clip's row of the first contact table, None without one.
        passes: the clip's passes with the pressure columns joined on.
        ball_px: frame_idx -> tracked ball centre in image pixels; empty for the
            ground-truth ball.
    """

    clip_id: str
    window: TouchWindow
    labels: tuple[TouchLabel, ...]
    found: pd.DataFrame
    scores: pd.DataFrame
    first_contact: dict[str, Any] | None
    passes: pd.DataFrame
    ball_px: dict[int, tuple[float, float]]

    @property
    def touch_frames(self) -> list[int]:
        """Frames of the detected touches, ascending."""
        return [int(f) for f in self.found["frame_idx"]]

    def toucher(self, frame: int) -> int | None:
        """Player of the detected touch on ``frame``, None if there is none."""
        row = self.found[self.found["frame_idx"] == frame]
        if row.empty or pd.isna(row["track_id"].iloc[0]):
            return None
        return int(row["track_id"].iloc[0])

    def labelled_toucher(self, frame: int) -> int | None:
        """Player of the hand label on ``frame``, None if there is none."""
        return next((t.track_id for t in self.labels if t.frame_idx == frame), None)

    def active_passes(self, frame: int) -> pd.DataFrame:
        """Passes under way on ``frame``: played at or before it, received at or after."""
        p = self.passes
        return p[(p["pass_frame"] <= frame) & (p["reception_frame"] >= frame)]


def _of_clip(table: pd.DataFrame, clip_id: str) -> pd.DataFrame:
    return table[table["clip_id"] == clip_id].reset_index(drop=True)


def clip_story(
    clip_id: str,
    window: TouchWindow,
    labels: Sequence[TouchLabel],
    tables: Mapping[str, pd.DataFrame],
) -> ClipStory:
    """Cut the stored tables down to one clip.

    Args:
        clip_id: clip directory name.
        window: the clip's label window.
        labels: the clip's hand labels.
        tables: the tables of ``BallTables.tables``, read as data frames.
    """
    found = _of_clip(tables["touches"], clip_id).sort_values("frame_idx")
    scores = _of_clip(tables["frame_scores"], clip_id).sort_values("frame_idx")
    first = _of_clip(tables["first_contacts"], clip_id)
    passes = _of_clip(tables["passes"], clip_id)
    pressure = _of_clip(tables["pressure"], clip_id)
    extra = [c for c in pressure.columns if c not in passes.columns]
    passes = passes.merge(pressure[PASS_KEYS + extra], on=PASS_KEYS, how="left")
    ball_px: dict[int, tuple[float, float]] = {}
    if "ball_track" in tables:
        track = _of_clip(tables["ball_track"], clip_id)
        track = track[track["x_px"].notna() & track["y_px"].notna()]
        ball_px = {
            int(f): (float(x), float(y))
            for f, x, y in zip(track["frame_idx"], track["x_px"], track["y_px"], strict=True)
        }
    return ClipStory(
        clip_id=clip_id,
        window=window,
        labels=tuple(sorted(labels, key=lambda t: t.frame_idx)),
        found=found[["frame_idx", "track_id"]].reset_index(drop=True),
        scores=scores[["frame_idx", "score", "threshold"]].reset_index(drop=True),
        first_contact=None if first.empty else first.iloc[0].to_dict(),
        passes=passes.sort_values("pass_frame").reset_index(drop=True),
        ball_px=ball_px,
    )


def attacking_team(
    touches: Sequence[tuple[int, int | None]], boxes: Mapping[int, Sequence[GtBox]]
) -> str | None:
    """Team of the kick taker, the player of the earliest touch; None if he has none."""
    if not touches:
        return None
    frame, taker = min(touches, key=lambda t: t[0])
    return next((b.team for b in boxes.get(frame, ()) if b.track_id == taker), None)


@dataclass(frozen=True)
class FrameScene:
    """One frame, ready to draw.

    Attributes:
        frame: frame index.
        boxes: the labelled player boxes of the frame.
        xy_m: (N, 2) pitch metres of each box's bottom centre; None without a homography.
        attacking: the attacking team (``left`` or ``right``, or a pipeline team cluster
            ``0`` or ``1``), None if unknown.
        control: (ny, nx) attacking control in [0, 1]; None without a homography or
            without an attacking team.
    """

    frame: int
    boxes: tuple[GtBox, ...]
    xy_m: NDArray[np.float64] | None
    attacking: str | None
    control: NDArray[np.float64] | None

    def position(self, track_id: int | None) -> NDArray[np.float64] | None:
        """(2,) pitch metres of a player, None if he is not on the frame."""
        if self.xy_m is None or track_id is None:
            return None
        index = next((i for i, b in enumerate(self.boxes) if b.track_id == track_id), None)
        return None if index is None else self.xy_m[index]


def frame_scene(
    frame: int,
    boxes: Mapping[int, Sequence[GtBox]],
    homography_of: HomographyOf,
    attacking: str | None,
    grid: PitchGrid,
    cfg: PitchControlConfig,
) -> FrameScene:
    """Players on the pitch and the attacking side's control for one frame.

    Args:
        frame: frame index.
        boxes: player boxes by frame.
        homography_of: image-to-pitch homography of a frame.
        attacking: the attacking team; every other team defends.
        grid, cfg: Pitch Control grid and model settings.
    """
    on_frame = tuple(boxes.get(frame, ()))
    H = homography_of(frame) if on_frame else None
    if H is None:
        return FrameScene(frame, on_frame, None, attacking, None)
    xy = bottom_centres_m(on_frame, H)
    control = None
    if attacking is not None:
        is_att = np.array([b.team == attacking for b in on_frame], dtype=bool)
        is_def = np.array([b.team is not None and b.team != attacking for b in on_frame])
        control = control_surface(xy[is_att], xy[is_def], grid, cfg)
    return FrameScene(frame, on_frame, xy, attacking, control)


def pipeline_player(rows: pd.DataFrame, frame: int, gt_track_id: int | None) -> int | None:
    """The pipeline box a labelled player is paired with on a frame (NC), or None.

    Args:
        rows: one clip's rows of the ``touch_soccana_window_teams`` table.
        frame: frame index.
        gt_track_id: the labelled player's ground-truth track id.
    """
    if gt_track_id is None:
        return None
    hit = rows[(rows["frame_idx"] == frame) & (rows["gt_track_id"] == gt_track_id)]
    return None if hit.empty else int(hit["track_id"].iloc[0])
