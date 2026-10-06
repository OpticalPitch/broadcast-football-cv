"""Configs of the touch labels (B1), the pose run (B2), the ball track run and the contact
run (B3), loaded from ``configs/<name>.yaml``."""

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
    """Pose run over the touch label windows (B2 on the ground-truth ball, B3 on the track).

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        windows: window file (``bfcv.touch.labels.WINDOW_COLUMNS``), relative to the
            repo root; pose runs on the frames inside the windows.
        ball_track: ball track table (``bfcv.touch.ball_track.TRACK_COLUMNS``) whose
            positions pick the players, relative to the repo root; None takes the
            ground-truth ball boxes.
        ball_max_bridge: lost runs of the track up to this many frames are interpolated,
            as the contact rule does (``ContactConfig.max_bridge``); None without a track.
        model: the pose model.
        nearest_k: players posed per frame, the ones nearest the ball.
        min_keypoint_score: keypoints below this score are not used for the height.
        output: pose table (``bfcv.touch.run.POSE_COLUMNS``), relative to the repo root.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    ball_track: Path | None
    ball_max_bridge: int | None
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
        ball_track, max_bridge = d.get("paths", {}).get("ball_track"), p.get("ball_max_bridge")
        if (ball_track is None) != (max_bridge is None):
            raise ValueError("paths.ball_track and pose.ball_max_bridge are set together")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            ball_track=None if ball_track is None else Path(ball_track),
            ball_max_bridge=None if max_bridge is None else int(max_bridge),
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


@dataclass(frozen=True)
class ContactConfig:
    """Trajectory change settings; all windows and gaps in frames.

    Attributes:
        half_window: the velocity before frame t is fitted to the observed positions in
            [t - half_window, t], the velocity after it to those in [t, t + half_window].
        min_samples: fewer observed positions on either side give no trajectory change.
        min_change: ball diameters per frame; a peak below it is no candidate.
        nms_radius: of two candidates within this many frames the larger one is kept.
        max_bridge: missing ball positions in runs up to this length are interpolated
            (used for the position at a candidate frame, never for the fits).
    """

    half_window: int
    min_samples: int
    min_change: float
    nms_radius: int
    max_bridge: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ContactConfig:
        return cls(
            half_window=int(d["half_window"]),
            min_samples=int(d["min_samples"]),
            min_change=float(d["min_change"]),
            nms_radius=int(d["nms_radius"]),
            max_bridge=int(d["max_bridge"]),
        )


@dataclass(frozen=True)
class ProximityConfig:
    """Body-to-ball distance settings of the contact rule.

    Attributes:
        max_dist: player heights; a candidate is a touch if a foot or the head of a posed
            player is within this distance of the ball centre.
        frame_radius: the distance is taken on the candidate frame and this many frames
            before and after it.
        min_keypoint_score: a body point whose keypoints score less is not used.
        min_height_ratio, max_height_ratio: bounds of keypoint height over the longer
            side of the player box; outside them the pose is not used (a cut-off or
            hidden player gets an invented skeleton).
    """

    max_dist: float
    frame_radius: int
    min_keypoint_score: float
    min_height_ratio: float
    max_height_ratio: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ProximityConfig:
        low, high = (float(v) for v in d["height_ratio"])
        return cls(
            max_dist=float(d["max_dist"]),
            frame_radius=int(d["frame_radius"]),
            min_keypoint_score=float(d["min_keypoint_score"]),
            min_height_ratio=low,
            max_height_ratio=high,
        )


@dataclass(frozen=True)
class FeatureConfig:
    """Per-frame features of the touch classifier (B5); all values in frames.

    Attributes:
        half_windows: half windows of the trajectory change, each as
            ``ContactConfig.half_window``. The first is the primary one: speeds, the
            turn angle and the observed counts are taken with it.
        offsets: the trajectory change is also given this many frames before and after
            the frame.
        peak_radius: the trajectory change is compared with its largest value within
            this many frames.
        proximity_radii: the smallest body distance is also taken over this many frames
            before and after the frame.
        trend_offset: the foot distance is compared with the one this many frames
            before and after the frame.
    """

    half_windows: tuple[int, ...]
    offsets: tuple[int, ...]
    peak_radius: int
    proximity_radii: tuple[int, ...]
    trend_offset: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FeatureConfig:
        half_windows = tuple(int(v) for v in d["half_windows"])
        if not half_windows:
            raise ValueError("features.half_windows must name at least one half window")
        return cls(
            half_windows=half_windows,
            offsets=tuple(int(v) for v in d["offsets"]),
            peak_radius=int(d["peak_radius"]),
            proximity_radii=tuple(int(v) for v in d["proximity_radii"]),
            trend_offset=int(d["trend_offset"]),
        )


@dataclass(frozen=True)
class ContactPassRule:
    """Pass rule of the contact rule for one action class, at ``radius`` frames.

    Attributes:
        min_precision, min_recall, min_attribution: lower bounds, as fractions.
    """

    min_precision: float
    min_recall: float
    min_attribution: float


@dataclass(frozen=True)
class ContactRunConfig:
    """B3 contact run over the touch label windows and its touch eval.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        ball: ``gt`` for the ground-truth ball boxes, ``track`` for a ball track table.
        ball_track: the table (``bfcv.touch.ball_track.TRACK_COLUMNS``) if ``ball`` is
            ``track``, relative to the repo root.
        camera_motion: camera motion table (``bfcv.touch.camera_motion``), relative to
            the repo root; None takes the trajectory change in image pixels.
        rule: ``kink``, the baseline: every trajectory change peak is a touch of the
            player whose box is nearest the ball. ``contact``: a peak is a touch if a
            foot or the head of a posed player is at the ball.
        pose: pose table (``bfcv.touch.run.POSE_COLUMNS``) of the ``contact`` rule,
            relative to the repo root; None for ``kink``.
        proximity: distance settings of the ``contact`` rule; None for ``kink``.
        pad_frames: frames before and after a window that the ground-truth ball covers
            (the ball track is padded by the box cache), so a touch at the window's edge
            has positions on both sides.
        contact: trajectory change settings.
        touch_radii: matching radii of the eval in frames, ascending.
        results_dir: directory of the eval results tables.
        pass_radius: matching radius of the pass rule, one of ``touch_radii``.
        pass_rule: bounds per action class; empty for a run without a pass rule.
        sweep_min_change, sweep_max_dist: threshold values of the diagnostic sweep of
            the ``contact`` rule; empty for no sweep.
        output: detected touches (``bfcv.touch.contact.TOUCH_COLUMNS``), relative to the
            repo root.
        candidates: all trajectory change peaks from the lowest sweep value with their
            nearest body point, same columns; None for ``kink``.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    ball: str
    ball_track: Path | None
    camera_motion: Path | None
    rule: str
    pose: Path | None
    proximity: ProximityConfig | None
    pad_frames: int
    contact: ContactConfig
    touch_radii: tuple[int, ...]
    results_dir: Path
    pass_radius: int | None
    pass_rule: Mapping[str, ContactPassRule]
    sweep_min_change: tuple[float, ...]
    sweep_max_dist: tuple[float, ...]
    output: Path
    candidates: Path | None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> ContactRunConfig:
        contact, paths = d["contact"], d.get("paths", {})
        ball, rule = str(contact["ball"]), str(contact["rule"])
        if ball not in ("gt", "track"):
            raise ValueError(f"contact.ball must be gt or track, not {ball!r}")
        if rule not in ("kink", "contact"):
            raise ValueError(f"contact.rule must be kink or contact, not {rule!r}")
        pose, candidates = paths.get("pose"), d["outputs"].get("candidates")
        if len({rule == "contact", pose is not None, "proximity" in d}) != 1:
            raise ValueError(
                "paths.pose and proximity are set if and only if contact.rule is contact"
            )
        if (rule == "contact") != (candidates is not None):
            raise ValueError("outputs.candidates is set if and only if contact.rule is contact")
        score = d["score"]
        radii = tuple(sorted(int(r) for r in score["touch_radii"]))
        raw_rule = dict(score.get("pass_rule", {}))
        pass_radius = raw_rule.pop("radius", None)
        if raw_rule and (pass_radius is None or int(pass_radius) not in radii):
            raise ValueError("score.pass_rule.radius must be one of score.touch_radii")
        sweep = score.get("sweep", {})
        ball_track, camera_motion = paths.get("ball_track"), paths.get("camera_motion")
        if (ball == "track") != (ball_track is not None):
            raise ValueError("paths.ball_track is set if and only if contact.ball is track")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            ball=ball,
            ball_track=None if ball_track is None else Path(ball_track),
            camera_motion=None if camera_motion is None else Path(camera_motion),
            rule=rule,
            pose=None if pose is None else Path(pose),
            proximity=ProximityConfig.from_dict(d["proximity"]) if rule == "contact" else None,
            pad_frames=int(contact["pad_frames"]),
            contact=ContactConfig.from_dict(contact),
            touch_radii=radii,
            results_dir=Path(score["results_dir"]),
            pass_radius=None if pass_radius is None else int(pass_radius),
            pass_rule={
                str(action): ContactPassRule(
                    min_precision=float(b["min_precision"]),
                    min_recall=float(b["min_recall"]),
                    min_attribution=float(b["min_attribution"]),
                )
                for action, b in raw_rule.items()
            },
            sweep_min_change=tuple(float(v) for v in sweep.get("min_change", ())),
            sweep_max_dist=tuple(float(v) for v in sweep.get("max_dist", ())),
            output=Path(d["outputs"]["touches"]),
            candidates=None if candidates is None else Path(candidates),
        )
