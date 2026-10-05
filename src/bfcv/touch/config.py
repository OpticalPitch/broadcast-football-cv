"""Configs of the touch labels (B1), the pose run (B2) and the ball track run (B3), loaded
from ``configs/<name>.yaml``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bfcv.touch.ball_track import ChainBallConfig
from bfcv.touch.camera_motion import LkMotionConfig

# Keys of ``bfcv annotate`` that a body part cannot take.
KEY_NEXT, KEY_PREV = "d", "a"
KEY_JUMP_NEXT, KEY_JUMP_PREV = "c", "z"
KEY_PLAY = " "
KEY_WINDOW_START, KEY_WINDOW_END = "[", "]"
KEY_DELETE = "x"
KEY_NEXT_TOUCH, KEY_PREV_TOUCH = "n", "p"
KEY_SAVE, KEY_QUIT = "s", "q"
RESERVED_KEYS = frozenset(
    {
        KEY_NEXT,
        KEY_PREV,
        KEY_JUMP_NEXT,
        KEY_JUMP_PREV,
        KEY_PLAY,
        KEY_WINDOW_START,
        KEY_WINDOW_END,
        KEY_DELETE,
        KEY_NEXT_TOUCH,
        KEY_PREV_TOUCH,
        KEY_SAVE,
        KEY_QUIT,
    }
)


@dataclass(frozen=True)
class TouchLabelConfig:
    """Where the touch labels live and how ``bfcv annotate`` behaves.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        touches: touch file (``bfcv.touch.labels.TOUCH_COLUMNS``), relative to the repo
            root. A missing file means no labels yet.
        windows: window file (``bfcv.touch.labels.WINDOW_COLUMNS``), relative to the
            repo root.
        body_part_keys: annotator key to body part, e.g. ``f`` to ``foot``.
        jump_frames: frames moved by the jump keys.
        playback_fps: frames per second during playback (clips are 25 fps).
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    touches: Path
    windows: Path
    body_part_keys: Mapping[str, str]
    jump_frames: int
    playback_fps: float

    @property
    def body_parts(self) -> tuple[str, ...]:
        return tuple(self.body_part_keys.values())

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> TouchLabelConfig:
        t = d["touch_labels"]
        keys = {str(k): str(v) for k, v in t["body_part_keys"].items()}
        for key in keys:
            if len(key) != 1:
                raise ValueError(f"body_part_keys: key {key!r} must be one character")
            if key in RESERVED_KEYS:
                raise ValueError(f"body_part_keys: key {key!r} is reserved by the annotator")
        if len(set(keys.values())) != len(keys):
            raise ValueError("body_part_keys: a body part is listed twice")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            touches=Path(t["touches"]),
            windows=Path(t["windows"]),
            body_part_keys=keys,
            jump_frames=int(t["jump_frames"]),
            playback_fps=float(t["playback_fps"]),
        )


def load_touch_label_config(path: Path) -> TouchLabelConfig:
    """Read a touch label config YAML."""
    with open(path) as f:
        return TouchLabelConfig.from_dict(path.stem, yaml.safe_load(f))


@dataclass(frozen=True)
class PoseModelConfig:
    """The pinned pose model.

    Attributes:
        model_url: download URL of the ONNX model (a zip holding one ``.onnx`` file).
        sha256: sha256 of the ``.onnx`` file.
        input_size: model input ``(width, height)`` in pixels.
        device: ONNX Runtime device, ``cpu`` for reproducible runs.
    """

    model_url: str
    sha256: str
    input_size: tuple[int, int]
    device: str


@dataclass(frozen=True)
class PoseRunConfig:
    """B2 pose run over the touch label windows.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        windows: window file (``bfcv.touch.labels.WINDOW_COLUMNS``), relative to the
            repo root; pose runs on the frames inside the windows.
        model: the pose model.
        nearest_k: players posed per frame, the ones nearest the ball.
        min_keypoint_score: keypoints below this score are not used for the height.
        output: pose table (``bfcv.touch.run.POSE_COLUMNS``), relative to the repo root.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    model: PoseModelConfig
    nearest_k: int
    min_keypoint_score: float
    output: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PoseRunConfig:
        p = d["pose"]
        width, height = (int(v) for v in p["input_size"])
        if int(p["nearest_k"]) < 1:
            raise ValueError("pose.nearest_k must be at least 1")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            model=PoseModelConfig(
                model_url=str(p["model_url"]),
                sha256=str(p["sha256"]),
                input_size=(width, height),
                device=str(p["device"]),
            ),
            nearest_k=int(p["nearest_k"]),
            min_keypoint_score=float(p["min_keypoint_score"]),
            output=Path(d["outputs"]["pose"]),
        )


def load_pose_run_config(path: Path) -> PoseRunConfig:
    """Read a pose run config YAML."""
    with open(path) as f:
        return PoseRunConfig.from_dict(path.stem, yaml.safe_load(f))


@dataclass(frozen=True)
class TrackPassRule:
    """Pass rule of the ball track, applied per action class.

    Attributes:
        min_hit_rate: ground-truth ball frames with the track on the ball, at least.
        touch_radius: frames before and after a touch that the touch condition looks at.
        min_touch_hit_both_sides: touches with the track on the ball both before and
            after the touch frame within ``touch_radius``, at least.
        max_off_rate: ground-truth ball frames with a track estimate off the ball, at most.
    """

    min_hit_rate: float
    touch_radius: int
    min_touch_hit_both_sides: float
    max_off_rate: float


@dataclass(frozen=True)
class BallTrackRunConfig:
    """B3 ball track run over the touch label windows, from cached ball boxes.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        boxes_dir: directory of the cached boxes (``bfcv.touch.ball_boxes``), ``~`` expanded.
        variant: detector variant of the cache.
        class_id: detector class id of the ball.
        track: tracker settings.
        camera_motion: camera motion table (``bfcv.touch.camera_motion``) for the static
            test, relative to the repo root; None runs on image positions only.
        baseline_min_score: the raw-box baseline takes the best box from this score.
        lost_run: lost runs longer than this many frames count as lost-run frames.
        touch_radii: frame radii around the touch frames that are scored, ascending.
        pass_rule: the pass rule.
        output: ball track table (``bfcv.touch.ball_track.TRACK_COLUMNS``), relative to
            the repo root.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    boxes_dir: Path
    variant: str
    class_id: int
    track: ChainBallConfig
    camera_motion: Path | None
    baseline_min_score: float
    lost_run: int
    touch_radii: tuple[int, ...]
    pass_rule: TrackPassRule
    output: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> BallTrackRunConfig:
        boxes, score = d["ball_boxes"], d["score"]
        camera_motion = d.get("paths", {}).get("camera_motion")
        rule = score["pass_rule"]
        radii = tuple(sorted(int(r) for r in score["touch_radii"]))
        if int(rule["touch_radius"]) not in radii:
            raise ValueError("score.pass_rule.touch_radius must be one of score.touch_radii")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            boxes_dir=Path(str(boxes["dir"])).expanduser(),
            variant=str(boxes["variant"]),
            class_id=int(boxes["class_id"]),
            track=ChainBallConfig.from_dict(d["ball_track"]),
            camera_motion=None if camera_motion is None else Path(camera_motion),
            baseline_min_score=float(d["baseline"]["min_score"]),
            lost_run=int(score["lost_run"]),
            touch_radii=radii,
            pass_rule=TrackPassRule(
                min_hit_rate=float(rule["min_hit_rate"]),
                touch_radius=int(rule["touch_radius"]),
                min_touch_hit_both_sides=float(rule["min_touch_hit_both_sides"]),
                max_off_rate=float(rule["max_off_rate"]),
            ),
            output=Path(d["outputs"]["ball_track"]),
        )


def load_ball_track_run_config(path: Path) -> BallTrackRunConfig:
    """Read a ball track run config YAML."""
    with open(path) as f:
        return BallTrackRunConfig.from_dict(path.stem, yaml.safe_load(f))


@dataclass(frozen=True)
class CameraMotionRunConfig:
    """B3 camera motion run over the padded touch label windows.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        windows: window file, relative to the repo root; only labelled clips run.
        boxes_dir, variant, class_id: the cached ball boxes, whose detector frames are
            the frames the motion is estimated on.
        motion: estimator settings.
        output: camera motion table (``bfcv.touch.camera_motion.MOTION_COLUMNS``),
            relative to the repo root.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    boxes_dir: Path
    variant: str
    class_id: int
    motion: LkMotionConfig
    output: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> CameraMotionRunConfig:
        boxes = d["ball_boxes"]
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            boxes_dir=Path(str(boxes["dir"])).expanduser(),
            variant=str(boxes["variant"]),
            class_id=int(boxes["class_id"]),
            motion=LkMotionConfig.from_dict(d["camera_motion"]),
            output=Path(d["outputs"]["camera_motion"]),
        )
