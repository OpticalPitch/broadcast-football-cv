"""Configs of the touch labels (B1), the pose run (B2), the ball track run and the contact
run (B3), the touch classifier and the kick from the rest (B5), the first contact, pass
reception and pressure applications, and the teams and homographies over the windows (NC1,
NC2), loaded from ``configs/<name>.yaml``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bfcv.calibration import TVCalibRunConfig
from bfcv.detection import SoccanaWeights, YoloPredictConfig, YoloTrackConfig
from bfcv.detection_cache import CachedDetectorConfig
from bfcv.pitch_control import PitchControlConfig
from bfcv.team_embedding import EmbeddingTeamConfig
from bfcv.touch.ball_track import ChainBallConfig
from bfcv.touch.camera_motion import LkMotionConfig
from bfcv.touch.tile_boxes import TileBoxConfig, TileRelinkConfig
from bfcv.tracking import ByteTrackConfig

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
class PipelineBoxes:
    """NB: where a touch config takes its player boxes from when not from the labels.

    Attributes:
        table: box table written by ``bfcv run touch_soccana_player_boxes``
            (``bfcv.touch.player_boxes.PLAYER_BOX_COLUMNS``), relative to the repo root.
        label_min_iou: the labels name ground-truth track ids. A labelled player is the
            pipeline box paired with its ground-truth box on the touch frame (Hungarian
            on the IoU), from this IoU on.
    """

    table: Path
    label_min_iou: float

    @classmethod
    def from_optional(cls, d: Mapping[str, Any]) -> PipelineBoxes | None:
        """The ``pipeline_boxes`` section of a touch config, None without one."""
        section = d.get("pipeline_boxes")
        if section is None:
            return None
        return cls(Path(section["table"]), float(section["label_min_iou"]))


@dataclass(frozen=True)
class ClipTable:
    """E1: clips cut from a video file in place of the SoccerNet cohort.

    Read from the ``cohort`` section (``clips`` and ``frames_dir``); with them a window
    run takes the rows of the clip table (``bfcv.match.CLIP_COLUMNS``) that have a
    window, their frames under ``<frames_dir>/<clip_id>/img1``, and no label file.

    Attributes:
        table: the clip table, relative to the repo root.
        frames_dir: directory of the clip directories, relative to the repo root.
    """

    table: Path
    frames_dir: Path

    @classmethod
    def from_cohort(cls, cohort: Mapping[str, Any]) -> ClipTable | None:
        """The clip table of a ``cohort`` section, None for the SoccerNet cohort."""
        table, frames_dir = cohort.get("clips"), cohort.get("frames_dir")
        if table is None and frames_dir is None:
            return None
        if table is None or frames_dir is None:
            raise ValueError("cohort.clips and cohort.frames_dir go together")
        return cls(Path(table), Path(frames_dir))


@dataclass(frozen=True)
class TrainedModel:
    """E1: the ``trained_model`` section of a classifier or attribution config.

    ``save`` fits the model on all labelled clips after the held-out run and writes it
    (``bfcv.touch.saved_model``); ``apply`` reads such a model and scores the clips of
    the window file with it, labels or not, with no held-out run. One of the two.

    Attributes:
        save: model directory to write, relative to the repo root, or None.
        apply: model directory to read, relative to the repo root, or None.
    """

    save: Path | None
    apply: Path | None

    @classmethod
    def from_optional(cls, d: Mapping[str, Any]) -> TrainedModel | None:
        """The section, None without one."""
        section = d.get("trained_model")
        if section is None:
            return None
        unknown = sorted(set(section) - {"save", "apply"})
        if unknown:
            raise ValueError(f"trained_model: unknown keys {unknown}")
        save, apply = section.get("save"), section.get("apply")
        if (save is None) == (apply is None):
            raise ValueError("trained_model takes save or apply, one of the two")
        return cls(
            save=None if save is None else Path(save), apply=None if apply is None else Path(apply)
        )

    def check_apply(self, ball: str, pipeline_boxes: PipelineBoxes | None) -> None:
        """A model is applied to clips without labels, so it needs inputs without them."""
        if self.apply is not None and (ball != "track" or pipeline_boxes is None):
            raise ValueError("trained_model.apply needs ball.source track and pipeline_boxes")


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
class MediaPipePoseConfig:
    """MediaPipe Pose Landmarker (BlazePose GHUM 3D) on one square crop per player (L1 pose
    round 2, ``pose.backend: mediapipe``).

    Attributes:
        weights: the ``.task`` file, relative to the repo root, downloaded once by hand.
        sha256: sha256 of the file.
        crop_margin: crop side over the box's longer edge (the model card's 25 % margin).
    """

    weights: Path
    sha256: str
    crop_margin: float


@dataclass(frozen=True)
class RFDetrKeypointConfig:
    """RF-DETR Keypoint Preview on one square crop per frame holding the posed players (L1
    pose round 2, ``pose.backend: rfdetr_keypoint``).

    Attributes:
        weights_file: checkpoint file under ``RFDETR_WEIGHTS_DIR``, downloaded by hand.
        sha256: sha256 of the file.
        device: torch device, ``cpu`` for reproducible runs.
        crop_margin: crop side over the longer edge of the posed boxes' union.
        min_crop_px: the crop is at least this many frame pixels, so players keep their
            native scale.
        min_score: people the model detects from this score on are matched to the boxes.
        match_min_iou: a box takes the person it is paired with (Hungarian on the IoU)
            from this IoU on; a box without one gets no pose.
    """

    weights_file: str
    sha256: str
    device: str
    crop_margin: float
    min_crop_px: int
    min_score: float
    match_min_iou: float


@dataclass(frozen=True)
class PoseTableConfig:
    """An existing pose table reduced to another skeleton, no inference (L1 pose round 2,
    ``pose.backend: table``, the diagnostic arm).

    Attributes:
        source: pose table (``bfcv.touch.run.POSE_COLUMNS``), relative to the repo root.
        skeleton: the skeleton it is reduced to; only ``coco17``.
    """

    source: Path
    skeleton: str


PoseModel = PoseModelConfig | MediaPipePoseConfig | RFDetrKeypointConfig | PoseTableConfig
POSE_BACKENDS = ("rtmlib", "mediapipe", "rfdetr_keypoint", "table")


def _pose_model(p: Mapping[str, Any]) -> PoseModel:
    """The model section of ``pose``, by ``backend`` (``rtmlib`` when absent)."""
    backend = str(p.get("backend", "rtmlib"))
    if backend == "rtmlib":
        width, height = (int(v) for v in p["input_size"])
        return PoseModelConfig(
            model_url=str(p["model_url"]),
            sha256=str(p["sha256"]),
            input_size=(width, height),
            device=str(p["device"]),
        )
    if backend == "mediapipe":
        cfg: PoseModel = MediaPipePoseConfig(
            weights=Path(p["weights"]),
            sha256=str(p["sha256"]),
            crop_margin=float(p["crop_margin"]),
        )
    elif backend == "rfdetr_keypoint":
        cfg = RFDetrKeypointConfig(
            weights_file=str(p["weights"]["file"]),
            sha256=str(p["weights"]["sha256"]),
            device=str(p["device"]),
            crop_margin=float(p["crop_margin"]),
            min_crop_px=int(p["min_crop_px"]),
            min_score=float(p["min_score"]),
            match_min_iou=float(p["match_min_iou"]),
        )
    elif backend == "table":
        if p["skeleton"] != "coco17":
            raise ValueError(f"pose.skeleton must be coco17, got {p['skeleton']}")
        return PoseTableConfig(source=Path(p["source"]), skeleton=str(p["skeleton"]))
    else:
        raise ValueError(f"pose.backend must be one of {POSE_BACKENDS}, got {backend}")
    if cfg.crop_margin < 1:
        raise ValueError("pose.crop_margin must be at least 1")
    return cfg


@dataclass(frozen=True)
class PoseRunConfig:
    """Pose run over the touch label windows (B2 on the ground-truth ball, B3 on the track).

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows: window file (``bfcv.touch.labels.WINDOW_COLUMNS``), relative to the
            repo root; pose runs on the frames inside the windows.
        ball_track: ball track table (``bfcv.touch.ball_track.TRACK_COLUMNS``) whose
            positions pick the players, relative to the repo root; None takes the
            ground-truth ball boxes.
        ball_max_bridge: lost runs of the track up to this many frames are interpolated,
            as the contact rule does (``ContactConfig.max_bridge``); None without a track.
        model: the pose model, by ``pose.backend``: rtmlib (the default, Body7),
            MediaPipe, RF-DETR Keypoint, or an existing table reduced to COCO 17.
        nearest_k: players posed per frame, the ones nearest the ball.
        min_keypoint_score: keypoints below this score are not used for the height.
        output: pose table (``bfcv.touch.run.POSE_COLUMNS``), relative to the repo root.
        pipeline_boxes: NB, the pipeline's player boxes in place of the labels' boxes;
            None for the ground-truth boxes.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    ball_track: Path | None
    ball_max_bridge: int | None
    model: PoseModel
    nearest_k: int
    min_keypoint_score: float
    output: Path
    pipeline_boxes: PipelineBoxes | None = None

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PoseRunConfig:
        p = d["pose"]
        if int(p["nearest_k"]) < 1:
            raise ValueError("pose.nearest_k must be at least 1")
        ball_track, max_bridge = d.get("paths", {}).get("ball_track"), p.get("ball_max_bridge")
        if (ball_track is None) != (max_bridge is None):
            raise ValueError("paths.ball_track and pose.ball_max_bridge are set together")
        return cls(
            name=name,
            pipeline_boxes=PipelineBoxes.from_optional(d),
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            ball_track=None if ball_track is None else Path(ball_track),
            ball_max_bridge=None if max_bridge is None else int(max_bridge),
            model=_pose_model(p),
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
class BallBoxCacheRunConfig:
    """B3 pre-work: the ball detector over the padded touch label windows, raw boxes from
    a score floor, one ``.npz`` per clip and variant (``bfcv.touch.ball_boxes``).

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows: window file (``bfcv.touch.labels``), relative to the repo root; only
            clips with a window run.
        pipeline_config: pipeline config YAML whose ``ball_detector`` gives the weights,
            the predict settings and the tiles, and whose ``seed`` is set; relative to the
            repo root.
        variants: variant name to the action class whose ``ball_detector`` tiles it runs
            with, or None for the full frame.
        conf_floor: boxes are kept from this score; thresholds come later.
        pad_frames: frames run before and after each window.
        out_dir: directory of the ``.npz`` files, relative to the repo root; never under
            ``data/``. A file that exists is kept and not run again.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    pipeline_config: Path
    variants: Mapping[str, str | None]
    conf_floor: float
    pad_frames: int
    out_dir: Path

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> BallBoxCacheRunConfig:
        section = d["ball_box_cache"]
        variants = {
            str(k): None if v is None else str(v) for k, v in dict(section["variants"]).items()
        }
        if not variants:
            raise ValueError("ball_box_cache.variants must name at least one variant")
        floor, pad = float(section["conf_floor"]), int(section["pad_frames"])
        if not 0.0 <= floor < 1.0:
            raise ValueError("ball_box_cache.conf_floor must be in [0, 1)")
        if pad < 0:
            raise ValueError("ball_box_cache.pad_frames must not be negative")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            pipeline_config=Path(d["paths"]["pipeline_config"]),
            variants=variants,
            conf_floor=floor,
            pad_frames=pad,
            out_dir=Path(section["out_dir"]),
        )


@dataclass(frozen=True)
class BallTrackRunConfig:
    """B3 ball track run over the touch label windows, from cached ball boxes.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        boxes_dir: directory of the cached boxes (``bfcv.touch.ball_boxes``), relative to the
            repo root or absolute, ``~`` expanded.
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

    clip_table: ClipTable | None = None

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
            clip_table=ClipTable.from_cohort(d["cohort"]),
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
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows: window file, relative to the repo root; only labelled clips run.
        boxes_dir, variant, class_id: the cached ball boxes, whose detector frames are
            the frames the motion is estimated on.
        lead_in_first_frame: None for the detector frames. With a frame, the motion is
            estimated on the lead-in instead: from that frame to the first detector
            frame of each clip, both included.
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
    lead_in_first_frame: int | None
    motion: LkMotionConfig
    output: Path

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> CameraMotionRunConfig:
        boxes = d["ball_boxes"]
        lead_in = d.get("lead_in")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            boxes_dir=Path(str(boxes["dir"])).expanduser(),
            variant=str(boxes["variant"]),
            class_id=int(boxes["class_id"]),
            lead_in_first_frame=None if lead_in is None else int(lead_in["first_frame"]),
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
        pipeline_boxes: NB, the pipeline's player boxes in place of the labels' boxes;
            None for the ground-truth boxes.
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
    pipeline_boxes: PipelineBoxes | None = None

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
            pipeline_boxes=PipelineBoxes.from_optional(d),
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


@dataclass(frozen=True)
class HistGbConfig:
    """``sklearn.ensemble.HistGradientBoostingClassifier`` arguments, all passed explicitly.

    Early stopping is off, so every fit runs ``max_iter`` iterations and uses no
    validation split.
    """

    max_iter: int
    learning_rate: float
    max_leaf_nodes: int
    min_samples_leaf: int
    l2_regularization: float
    class_weight: str | None
    random_state: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> HistGbConfig:
        class_weight = d["class_weight"]
        return cls(
            max_iter=int(d["max_iter"]),
            learning_rate=float(d["learning_rate"]),
            max_leaf_nodes=int(d["max_leaf_nodes"]),
            min_samples_leaf=int(d["min_samples_leaf"]),
            l2_regularization=float(d["l2_regularization"]),
            class_weight=None if class_weight is None else str(class_weight),
            random_state=int(d["random_state"]),
        )


@dataclass(frozen=True)
class Conv1dConfig:
    """Settings of the small 1D convolutional touch model, all passed explicitly.

    Every fit runs ``epochs`` passes over the training rows; there is no early stopping
    and no validation split.

    Attributes:
        channels: channels of both convolution layers.
        kernel: frames a convolution spans, odd.
        dropout: share of the units dropped before the output layer while training.
        epochs: passes over the training rows.
        learning_rate, weight_decay: of the Adam optimiser.
        batch_size: rows per step.
        seed: seed of the weights and of the row order.
    """

    channels: int
    kernel: int
    dropout: float
    epochs: int
    learning_rate: float
    weight_decay: float
    batch_size: int
    seed: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Conv1dConfig:
        if int(d["kernel"]) % 2 != 1:
            raise ValueError("classifier.model.kernel must be odd")
        return cls(
            channels=int(d["channels"]),
            kernel=int(d["kernel"]),
            dropout=float(d["dropout"]),
            epochs=int(d["epochs"]),
            learning_rate=float(d["learning_rate"]),
            weight_decay=float(d["weight_decay"]),
            batch_size=int(d["batch_size"]),
            seed=int(d["seed"]),
        )


MODEL_KINDS = ("hist_gb", "conv1d")
ModelConfig = HistGbConfig | Conv1dConfig


def _model(d: Mapping[str, Any]) -> ModelConfig:
    """Model settings by their ``kind``; without one the gradient-boosted trees."""
    kind = d.get("kind", "hist_gb")
    if kind not in MODEL_KINDS:
        raise ValueError(f"classifier model kind must be one of {MODEL_KINDS}, not {kind!r}")
    return Conv1dConfig.from_dict(d) if kind == "conv1d" else HistGbConfig.from_dict(d)


FOLD_UNITS = ("clip", "match")
FEATURE_GROUP_NAMES = ("trajectory", "proximity", "pose", "box")
# Groups that read the pose table: ``pose`` and ``box`` are the two parts of
# ``proximity`` (L1 pose round), so ``proximity`` needs poses too.
POSE_FEATURE_GROUPS = ("proximity", "pose")
# Groups of the attribution ranker, as ``bfcv.touch.attribution.ATTRIBUTION_FEATURE_GROUPS``.
ATTRIBUTION_GROUP_NAMES = ("box", "size", "motion", "pose")


def _fold_by(value: Any) -> str:
    if value not in FOLD_UNITS:
        raise ValueError(f"fold_by must be one of {FOLD_UNITS}, not {value!r}")
    return str(value)


def _feature_groups(value: Any) -> tuple[str, ...]:
    groups = tuple(str(g) for g in value)
    if not groups or any(g not in FEATURE_GROUP_NAMES for g in groups):
        raise ValueError(f"feature_groups must be taken from {FEATURE_GROUP_NAMES}, not {groups}")
    return groups


@dataclass(frozen=True)
class ClassifierDiagnostic:
    """A second pass of the protocol that is printed and not stored.

    Attributes:
        name: label of the printed line.
        feature_groups: feature groups the model sees (``bfcv.touch.features``).
        fold_by: unit that is held out, as ``ClassifierConfig.fold_by``.
        model: model of this pass; None takes the one of the stored run.
    """

    name: str
    feature_groups: tuple[str, ...]
    fold_by: str
    model: ModelConfig | None = None


@dataclass(frozen=True)
class ClassifierConfig:
    """Protocol of the touch classifier; all radii in frames.

    Attributes:
        label_radius: a frame is a positive if a label lies within this many frames.
        nms_radius: a detected touch is a frame whose score has no larger value within
            this many frames.
        fold_by: ``clip`` holds out one clip at a time, ``match`` all clips of one match.
        feature_groups: feature groups the model sees.
        inner_folds: folds over the training units that give the out-of-fold scores the
            threshold is picked from.
        threshold_grid: score thresholds to pick from, ascending.
        threshold_radius: the threshold with the best F1 at this matching radius is
            taken; of equal ones the lowest.
        model: model settings.
        diagnostics: further passes printed by ``bfcv run``.
        window_radius: every frame's feature row carries the rows of this many frames
            before and after it (``bfcv.touch.features.stack_window``); 0 for the frame
            alone.
    """

    label_radius: int
    nms_radius: int
    fold_by: str
    feature_groups: tuple[str, ...]
    inner_folds: int
    threshold_grid: tuple[float, ...]
    threshold_radius: int
    model: ModelConfig
    diagnostics: tuple[ClassifierDiagnostic, ...]
    window_radius: int = 0

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ClassifierConfig:
        grid = tuple(sorted(float(v) for v in d["threshold_grid"]))
        if not grid:
            raise ValueError("classifier.threshold_grid must name at least one threshold")
        if int(d["inner_folds"]) < 2:
            raise ValueError("classifier.inner_folds must be at least 2")
        window_radius = int(d.get("window_radius", 0))
        if window_radius < 0:
            raise ValueError("classifier.window_radius must not be negative")
        model = _model(d["model"])
        if isinstance(model, Conv1dConfig) and window_radius == 0:
            raise ValueError("a conv1d model needs classifier.window_radius of at least 1")
        return cls(
            label_radius=int(d["label_radius"]),
            nms_radius=int(d["nms_radius"]),
            fold_by=_fold_by(d["fold_by"]),
            feature_groups=_feature_groups(d["feature_groups"]),
            inner_folds=int(d["inner_folds"]),
            threshold_grid=grid,
            threshold_radius=int(d["threshold_radius"]),
            model=model,
            diagnostics=tuple(
                ClassifierDiagnostic(
                    name=str(g["name"]),
                    feature_groups=_feature_groups(g["feature_groups"]),
                    fold_by=_fold_by(g["fold_by"]),
                    model=None if g.get("model") is None else _model(g["model"]),
                )
                for g in d.get("diagnostics", ())
            ),
            window_radius=window_radius,
        )


@dataclass(frozen=True)
class ClassifierPassRule:
    """Pass rule of the touch classifier over all clips, at ``radius`` frames.

    Attributes:
        radius: matching radius, one of the eval's ``touch_radii``.
        min_f1, min_precision, min_recall: lower bounds, as fractions.
    """

    radius: int
    min_f1: float
    min_precision: float
    min_recall: float


@dataclass(frozen=True)
class ClassifierRunConfig:
    """B5 touch classifier over the touch label windows and its touch eval.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        ball: ``gt`` for the ground-truth ball boxes, ``track`` for a ball track table.
        ball_track: the table (``bfcv.touch.ball_track.TRACK_COLUMNS``) if ``ball`` is
            ``track``, relative to the repo root.
        camera_motion: camera motion table (``bfcv.touch.camera_motion``), relative to
            the repo root; None takes the trajectory features in image pixels.
        pose: pose table (``bfcv.touch.run.POSE_COLUMNS``), relative to the repo root;
            None for a run whose feature groups read no pose (L1 pose round).
        pad_frames: frames before and after a window that the ground-truth ball covers,
            as in ``ContactRunConfig``.
        contact: trajectory settings of the features. ``half_window`` is the first of
            ``features.half_windows`` and ``nms_radius`` that of the classifier;
            ``min_change`` is not used, the score threshold takes its place.
        proximity: body distance settings of the features; ``max_dist`` and
            ``frame_radius`` are not used, the distance is a feature and no gate.
        features: feature settings.
        classifier: protocol and model settings.
        touch_radii: matching radii of the eval in frames, ascending.
        results_dir: directory of the eval results tables.
        pass_rule: bounds over all clips; None for a run without a pass rule.
        output: detected touches (``bfcv.touch.contact.TOUCH_COLUMNS``), every one from
            a model that was not trained on its held-out unit, relative to the repo root.
        frame_scores: the out-of-fold score of every window frame
            (``bfcv.touch.classifier.SCORE_COLUMNS``), relative to the repo root. With
            ``trained_model.apply`` the scores of the applied model, fold ``applied``.
        pipeline_boxes: NB, the pipeline's player boxes in place of the labels' boxes;
            None for the ground-truth boxes.
        trained_model: E1, save the model fitted on all clips or apply a saved one;
            None for the held-out run alone.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    ball: str
    ball_track: Path | None
    camera_motion: Path | None
    pose: Path | None
    pad_frames: int
    contact: ContactConfig
    proximity: ProximityConfig
    features: FeatureConfig
    classifier: ClassifierConfig
    touch_radii: tuple[int, ...]
    results_dir: Path
    pass_rule: ClassifierPassRule | None
    output: Path
    frame_scores: Path
    pipeline_boxes: PipelineBoxes | None = None
    trained_model: TrainedModel | None = None

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> ClassifierRunConfig:
        ball_cfg, paths = d["ball"], d["paths"]
        ball = str(ball_cfg["source"])
        if ball not in ("gt", "track"):
            raise ValueError(f"ball.source must be gt or track, not {ball!r}")
        ball_track, camera_motion = paths.get("ball_track"), paths.get("camera_motion")
        if (ball == "track") != (ball_track is not None):
            raise ValueError("paths.ball_track is set if and only if ball.source is track")
        features = FeatureConfig.from_dict(d["features"])
        classifier = ClassifierConfig.from_dict(d["classifier"])
        pose = paths.get("pose")
        reads_pose = {
            g
            for groups in (
                classifier.feature_groups,
                *(x.feature_groups for x in classifier.diagnostics),
            )
            for g in groups
            if g in POSE_FEATURE_GROUPS
        }
        if pose is None and reads_pose:
            raise ValueError(f"feature groups {sorted(reads_pose)} need paths.pose")
        score = d["score"]
        radii = tuple(sorted(int(r) for r in score["touch_radii"]))
        if classifier.threshold_radius not in radii:
            raise ValueError("classifier.threshold_radius must be one of score.touch_radii")
        raw_rule = score.get("pass_rule")
        if raw_rule is not None and int(raw_rule["radius"]) not in radii:
            raise ValueError("score.pass_rule.radius must be one of score.touch_radii")
        low, high = (float(v) for v in d["proximity"]["height_ratio"])
        trained = TrainedModel.from_optional(d)
        pipeline_boxes = PipelineBoxes.from_optional(d)
        if trained is not None:
            if isinstance(classifier.model, Conv1dConfig):
                raise ValueError("trained_model is for the trees (HistGb) only")
            trained.check_apply(ball, pipeline_boxes)
            if trained.apply is not None and classifier.diagnostics:
                raise ValueError("trained_model.apply runs no diagnostics; leave them out")
        return cls(
            name=name,
            pipeline_boxes=pipeline_boxes,
            trained_model=trained,
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            ball=ball,
            ball_track=None if ball_track is None else Path(ball_track),
            camera_motion=None if camera_motion is None else Path(camera_motion),
            pose=None if pose is None else Path(pose),
            pad_frames=int(ball_cfg["pad_frames"]),
            contact=ContactConfig(
                half_window=features.half_windows[0],
                min_samples=int(ball_cfg["min_samples"]),
                min_change=float("nan"),
                nms_radius=classifier.nms_radius,
                max_bridge=int(ball_cfg["max_bridge"]),
            ),
            proximity=ProximityConfig(
                max_dist=float("nan"),
                frame_radius=0,
                min_keypoint_score=float(d["proximity"]["min_keypoint_score"]),
                min_height_ratio=low,
                max_height_ratio=high,
            ),
            features=features,
            classifier=classifier,
            touch_radii=radii,
            results_dir=Path(score["results_dir"]),
            pass_rule=None
            if raw_rule is None
            else ClassifierPassRule(
                radius=int(raw_rule["radius"]),
                min_f1=float(raw_rule["min_f1"]),
                min_precision=float(raw_rule["min_precision"]),
                min_recall=float(raw_rule["min_recall"]),
            ),
            output=Path(d["outputs"]["touches"]),
            frame_scores=Path(d["outputs"]["frame_scores"]),
        )


@dataclass(frozen=True)
class RestKickConfig:
    """The set-piece kick as the end of the ball's rest.

    Attributes:
        rest_diam: a tracklet rests while its boxes stay within this many ball diameters
            of its rest position.
        seed_boxes: the rest position is the median of this many first boxes.
        min_rest_boxes: a tracklet is a candidate for the resting ball from this many
            boxes at rest.
        max_seed_dist_diam: the candidate nearest the carried resting position is the
            ball if it lies within this many ball diameters of it.
        seed_frames: frames whose homography may map the resting position of the ball
            locator to pixels; the first valid one is used.
        replace_radius: classifier touches within this many frames of the kick are
            replaced by it.
    """

    rest_diam: float
    seed_boxes: int
    min_rest_boxes: int
    max_seed_dist_diam: float
    seed_frames: tuple[int, ...]
    replace_radius: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> RestKickConfig:
        return cls(
            rest_diam=float(d["rest_diam"]),
            seed_boxes=int(d["seed_boxes"]),
            min_rest_boxes=int(d["min_rest_boxes"]),
            max_seed_dist_diam=float(d["max_seed_dist_diam"]),
            seed_frames=tuple(int(f) for f in d["seed_frames"]),
            replace_radius=int(d["replace_radius"]),
        )


@dataclass(frozen=True)
class RestKickPassRule:
    """Pass rule of the kick from the rest, at ``radius`` frames.

    Attributes:
        radius: matching radius, one of the eval's ``touch_radii``.
        min_kick_recall: lower bound of the kick recall per action class, as a fraction.
            The third condition has no value here: F1 over all clips is not below that
            of the classifier touches alone, scored in the same eval.
    """

    radius: int
    min_kick_recall: Mapping[str, float]


@dataclass(frozen=True)
class RestKickRunConfig:
    """B5: the classifier touches with the kick taken from the end of the ball's rest.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        ball: ``track``; printed by the eval.
        ball_track_config: a ball track run config whose box cache, tracklet settings
            and window camera motion are used, relative to the repo root.
        lead_in_motion: camera motion from the seed frames to the box cache
            (``bfcv.touch.camera_motion``), relative to the repo root.
        ball_positions: resting ball per clip in pitch metres, written by a pipeline
            run with a ball fallback, relative to the repo root.
        homographies: the cached TVCalib homographies, relative to the repo root.
        clicks: the analyst's ball clicks, relative to the repo root.
        classifier_touches: touches of a classifier run (``TOUCH_COLUMNS``), relative to
            the repo root.
        rest_kick: settings.
        touch_radii: matching radii of the eval in frames, ascending.
        results_dir: directory of the eval results tables.
        pass_rule: bounds; None for a run without a pass rule.
        output: the merged touches (``TOUCH_COLUMNS``), relative to the repo root.
        kicks: one row per clip (``bfcv.touch.rest_kick.KICK_COLUMNS``), relative to the
            repo root.
        pipeline_boxes: NB, the pipeline's player boxes in place of the labels' boxes;
            None for the ground-truth boxes.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    ball: str
    ball_track_config: Path
    lead_in_motion: Path
    ball_positions: Path
    homographies: Path
    clicks: Path
    classifier_touches: Path
    rest_kick: RestKickConfig
    touch_radii: tuple[int, ...]
    results_dir: Path
    pass_rule: RestKickPassRule | None
    output: Path
    kicks: Path
    pipeline_boxes: PipelineBoxes | None = None

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> RestKickRunConfig:
        paths, score = d["paths"], d["score"]
        radii = tuple(sorted(int(r) for r in score["touch_radii"]))
        raw_rule = score.get("pass_rule")
        if raw_rule is not None and int(raw_rule["radius"]) not in radii:
            raise ValueError("score.pass_rule.radius must be one of score.touch_radii")
        return cls(
            name=name,
            pipeline_boxes=PipelineBoxes.from_optional(d),
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            ball="track",
            ball_track_config=Path(paths["ball_track_config"]),
            lead_in_motion=Path(paths["lead_in_motion"]),
            ball_positions=Path(paths["ball_positions"]),
            homographies=Path(paths["homographies"]),
            clicks=Path(paths["clicks"]),
            classifier_touches=Path(paths["classifier_touches"]),
            rest_kick=RestKickConfig.from_dict(d["rest_kick"]),
            touch_radii=radii,
            results_dir=Path(score["results_dir"]),
            pass_rule=None
            if raw_rule is None
            else RestKickPassRule(
                radius=int(raw_rule["radius"]),
                min_kick_recall={str(a): float(v) for a, v in raw_rule["min_kick_recall"].items()},
            ),
            output=Path(d["outputs"]["touches"]),
            kicks=Path(d["outputs"]["kicks"]),
        )


@dataclass(frozen=True)
class AttributionConfig:
    """Learned attribution of a touch to a player; all radii and offsets in frames.

    Attributes:
        n_candidates: the boxes nearest the ball on the touch frame that are ranked.
        train_offsets: a label trains on its own frame shifted by each of these offsets,
            since a detected touch is rarely exactly on the label.
        window_radius: the box distance is also summarised over this many frames before
            and after the frame.
        trend_offset: the box distance is compared with the one this many frames before
            and after the frame.
        pose_radius: the smallest body distance is also taken over this many frames
            before and after the frame.
        near_height: a candidate counts as near the ball within this many box heights.
        ball_diameter_m, player_height_m: real sizes behind the size ratio of ball
            diameter over box height.
        fold_by: ``clip`` or ``match``, the unit held out together.
        model: model settings.
        feature_groups: groups of ``ATTRIBUTION_FEATURE_GROUPS`` the ranker sees, in
            that order; all four by default.
    """

    n_candidates: int
    train_offsets: tuple[int, ...]
    window_radius: int
    trend_offset: int
    pose_radius: int
    near_height: float
    ball_diameter_m: float
    player_height_m: float
    fold_by: str
    model: HistGbConfig
    feature_groups: tuple[str, ...] = ATTRIBUTION_GROUP_NAMES

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AttributionConfig:
        offsets = tuple(int(v) for v in d["train_offsets"])
        if 0 not in offsets:
            raise ValueError("attribution.train_offsets must contain 0, the label frame")
        if int(d["n_candidates"]) < 2:
            raise ValueError("attribution.n_candidates must be at least 2")
        groups = tuple(str(g) for g in d.get("feature_groups", ATTRIBUTION_GROUP_NAMES))
        if not groups or any(g not in ATTRIBUTION_GROUP_NAMES for g in groups):
            raise ValueError(
                f"attribution.feature_groups must be taken from {ATTRIBUTION_GROUP_NAMES}, "
                f"not {groups}"
            )
        return cls(
            n_candidates=int(d["n_candidates"]),
            train_offsets=offsets,
            window_radius=int(d["window_radius"]),
            trend_offset=int(d["trend_offset"]),
            pose_radius=int(d["pose_radius"]),
            near_height=float(d["near_height"]),
            ball_diameter_m=float(d["ball_diameter_m"]),
            player_height_m=float(d["player_height_m"]),
            fold_by=_fold_by(d["fold_by"]),
            model=HistGbConfig.from_dict(d["model"]),
            feature_groups=tuple(g for g in ATTRIBUTION_GROUP_NAMES if g in groups),
        )


@dataclass(frozen=True)
class AttributionPassRule:
    """Pass rule of the learned attribution, at ``radius`` frames.

    Both conditions are taken against the input touches (the nearest box) scored in the
    same eval: attribution accuracy at least ``min_gain`` higher, and the number of
    first contacts with the right player not lower.

    Attributes:
        radius: matching radius, one of the eval's ``touch_radii``.
        min_gain: lower bound of the gain in attribution accuracy, as a fraction.
    """

    radius: int
    min_gain: float


@dataclass(frozen=True)
class AttributionRunConfig:
    """B5 learned attribution over the touches of an earlier run, and its touch eval.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        ball, ball_track, camera_motion, pose, pad_frames: the ball, the camera motion
            and the poses the features are taken from, as in ``ClassifierRunConfig``.
        contact: trajectory settings for the ball's velocity; ``min_change`` and
            ``nms_radius`` are not used.
        proximity: body distance settings; ``max_dist`` and ``frame_radius`` are not used.
        input_touches: the touches to attribute (``TOUCH_COLUMNS``), relative to the
            repo root. Their frames are kept, only ``track_id`` is rewritten.
        kicks: kick table of a kick-from-the-rest run
            (``bfcv.touch.rest_kick.KICK_COLUMNS``), relative to the repo root, or None.
            A touch on a clip's kick frame keeps its player.
        attribution: candidate, feature and model settings.
        touch_radii: matching radii of the eval in frames, ascending.
        results_dir: directory of the eval results tables.
        pass_rule: bounds; None for a run without a pass rule.
        output: the touches with the learned ``track_id``, relative to the repo root.
        candidates: every candidate of every touch with its score
            (``bfcv.touch.attribution.CANDIDATE_COLUMNS``), relative to the repo root.
        pipeline_boxes: NB, the pipeline's player boxes in place of the labels' boxes;
            None for the ground-truth boxes.
        trained_model: E1, save the ranker fitted on all clips or apply a saved one;
            None for the held-out run alone.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    ball: str
    ball_track: Path | None
    camera_motion: Path | None
    pose: Path | None
    pad_frames: int
    contact: ContactConfig
    proximity: ProximityConfig
    input_touches: Path
    kicks: Path | None
    attribution: AttributionConfig
    touch_radii: tuple[int, ...]
    results_dir: Path
    pass_rule: AttributionPassRule | None
    output: Path
    candidates: Path
    pipeline_boxes: PipelineBoxes | None = None
    trained_model: TrainedModel | None = None

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> AttributionRunConfig:
        ball_cfg, paths, score = d["ball"], d["paths"], d["score"]
        ball = str(ball_cfg["source"])
        if ball not in ("gt", "track"):
            raise ValueError(f"ball.source must be gt or track, not {ball!r}")
        ball_track, camera_motion = paths.get("ball_track"), paths.get("camera_motion")
        if (ball == "track") != (ball_track is not None):
            raise ValueError("paths.ball_track is set if and only if ball.source is track")
        radii = tuple(sorted(int(r) for r in score["touch_radii"]))
        raw_rule = score.get("pass_rule")
        if raw_rule is not None and int(raw_rule["radius"]) not in radii:
            raise ValueError("score.pass_rule.radius must be one of score.touch_radii")
        low, high = (float(v) for v in d["proximity"]["height_ratio"])
        kicks = paths.get("kicks")
        attribution = AttributionConfig.from_dict(d["attribution"])
        pose = paths.get("pose")
        if pose is None and "pose" in attribution.feature_groups:
            raise ValueError("attribution.feature_groups with pose need paths.pose")
        trained = TrainedModel.from_optional(d)
        pipeline_boxes = PipelineBoxes.from_optional(d)
        if trained is not None:
            trained.check_apply(ball, pipeline_boxes)
        return cls(
            name=name,
            pipeline_boxes=pipeline_boxes,
            trained_model=trained,
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            ball=ball,
            ball_track=None if ball_track is None else Path(ball_track),
            camera_motion=None if camera_motion is None else Path(camera_motion),
            pose=None if pose is None else Path(pose),
            pad_frames=int(ball_cfg["pad_frames"]),
            contact=ContactConfig(
                half_window=int(ball_cfg["half_window"]),
                min_samples=int(ball_cfg["min_samples"]),
                min_change=float("nan"),
                nms_radius=0,
                max_bridge=int(ball_cfg["max_bridge"]),
            ),
            proximity=ProximityConfig(
                max_dist=float("nan"),
                frame_radius=0,
                min_keypoint_score=float(d["proximity"]["min_keypoint_score"]),
                min_height_ratio=low,
                max_height_ratio=high,
            ),
            input_touches=Path(paths["input_touches"]),
            kicks=None if kicks is None else Path(kicks),
            attribution=attribution,
            touch_radii=radii,
            results_dir=Path(score["results_dir"]),
            pass_rule=None
            if raw_rule is None
            else AttributionPassRule(
                radius=int(raw_rule["radius"]), min_gain=float(raw_rule["min_gain"])
            ),
            output=Path(d["outputs"]["touches"]),
            candidates=Path(d["outputs"]["candidates"]),
        )


@dataclass(frozen=True)
class DepthModelConfig:
    """The pinned depth model.

    Attributes:
        model_id: Hugging Face model id.
        revision: commit of the model repository.
        input_px: side of the square model input in pixels.
        device: torch device.
    """

    model_id: str
    revision: str
    input_px: int
    device: str


@dataclass(frozen=True)
class DepthConfig:
    """Where the depth model looks and what is read from its map (B4).

    Attributes:
        n_candidates: boxes nearest the ball that get a depth, as the attribution's
            candidates.
        crop_min_px, crop_max_px: bounds of the side of the square crop around the ball.
        torso_x, torso_y: the part of a player box read as the player's depth, as
            ``(from, to)`` fractions of the box width and height.
        ring_diam: width of the ring around the ball in ball diameters.
    """

    n_candidates: int
    crop_min_px: int
    crop_max_px: int
    torso_x: tuple[float, float]
    torso_y: tuple[float, float]
    ring_diam: float


@dataclass(frozen=True)
class DepthRunConfig:
    """Depth run on the touch frames (B4).

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        ball: ``gt`` or ``track``.
        ball_track: ball track table, relative to the repo root; None for ``gt``.
        pad_frames: frames of ground-truth ball read before and after a window.
        max_bridge: lost runs of the ball up to this many frames are interpolated.
        input_touches: touch table (``TOUCH_COLUMNS``) whose frames get a depth, relative
            to the repo root.
        label_offsets: frames around each label that get a depth too, the training
            frames of the attribution.
        model: the depth model.
        depth: crop and region settings.
        output: depth table (``bfcv.touch.depth.DEPTH_COLUMNS``), relative to the repo
            root.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    ball: str
    ball_track: Path | None
    pad_frames: int
    max_bridge: int
    input_touches: Path
    label_offsets: tuple[int, ...]
    model: DepthModelConfig
    depth: DepthConfig
    output: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> DepthRunConfig:
        ball_cfg, paths, p = d["ball"], d["paths"], d["depth"]
        ball = str(ball_cfg["source"])
        if ball not in ("gt", "track"):
            raise ValueError(f"ball.source must be gt or track, not {ball!r}")
        ball_track = paths.get("ball_track")
        if (ball == "track") != (ball_track is not None):
            raise ValueError("paths.ball_track is set if and only if ball.source is track")
        low, high = int(p["crop_min_px"]), int(p["crop_max_px"])
        if not 0 < low <= high:
            raise ValueError("depth.crop_min_px must be positive and at most depth.crop_max_px")
        if int(p["n_candidates"]) < 2:
            raise ValueError("depth.n_candidates must be at least 2")
        regions = []
        for key in ("torso_x", "torso_y"):
            start, stop = (float(v) for v in p[key])
            if not 0 <= start < stop <= 1:
                raise ValueError(f"depth.{key} must be an ascending pair within 0 and 1")
            regions.append((start, stop))
        if float(p["ring_diam"]) <= 0:
            raise ValueError("depth.ring_diam must be positive")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            ball=ball,
            ball_track=None if ball_track is None else Path(ball_track),
            pad_frames=int(ball_cfg["pad_frames"]),
            max_bridge=int(ball_cfg["max_bridge"]),
            input_touches=Path(paths["input_touches"]),
            label_offsets=tuple(int(o) for o in p["label_offsets"]),
            model=DepthModelConfig(
                model_id=str(p["model_id"]),
                revision=str(p["revision"]),
                input_px=int(p["input_px"]),
                device=str(p["device"]),
            ),
            depth=DepthConfig(
                n_candidates=int(p["n_candidates"]),
                crop_min_px=low,
                crop_max_px=high,
                torso_x=regions[0],
                torso_y=regions[1],
                ring_diam=float(p["ring_diam"]),
            ),
            output=Path(d["outputs"]["depth"]),
        )


@dataclass(frozen=True)
class AppBoxes:
    """NC3: where an application takes its player boxes and their teams from when not
    from the labels.

    Attributes:
        table: box table with teams of ``bfcv run touch_soccana_window_teams``
            (``bfcv.touch.window_teams.TEAM_COLUMNS``), relative to the repo root.
        team_column: ``team`` (the window's clusters) or ``gt_side`` (the side of the
            paired ground-truth box, level L1).
    """

    table: Path
    team_column: str

    @classmethod
    def from_optional(cls, d: Mapping[str, Any]) -> AppBoxes | None:
        """The ``pipeline_boxes`` section of an application config, None without one."""
        section = d.get("pipeline_boxes")
        if section is None:
            return None
        column = str(section["team_column"])
        if column not in ("team", "gt_side"):
            raise ValueError(f"pipeline_boxes.team_column must be team or gt_side, not {column!r}")
        return cls(Path(section["table"]), column)


@dataclass(frozen=True)
class WindowHomographies:
    """NC3: the homographies of ``bfcv run touch_soccana_window_calib``, key frames carried by the
    camera motion (``homography: window``).

    Attributes:
        homographies: key frame table in the TVCalib cache format.
        camera_motion: camera motion table over the padded windows.
    """

    homographies: Path
    camera_motion: Path

    @classmethod
    def from_paths(cls, source: str, paths: Mapping[str, Any]) -> WindowHomographies | None:
        """The window homographies for ``homography: window``, None for another source.

        Raises:
            ValueError: if ``paths.window_homographies`` is set for another source or
                missing for ``window``.
        """
        given = paths.get("window_homographies")
        if (source == "window") != (given is not None):
            raise ValueError(
                "paths.window_homographies is set if and only if the homography is window"
            )
        if given is None:
            return None
        return cls(Path(given), Path(paths["camera_motion"]))


@dataclass(frozen=True)
class FirstContactRunConfig:
    """First contact at the set piece: who, where, with what Pitch Control.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        input_touches: touch table (``TOUCH_COLUMNS``) the first contact is taken from,
            relative to the repo root.
        homography: ``labels`` (fitted from the label boxes of the frame), ``carried``
            (the cached homography of the first frames, carried on by the camera motion)
            or ``window`` (NC2's key frames, carried by the camera motion).
        homographies: cached TVCalib homographies, relative to the repo root; None for
            ``labels``.
        lead_in_motion, camera_motion: camera motion tables up to the label window and
            over it, relative to the repo root; None for ``labels``.
        max_seed_frame: the carried homography starts from the last valid cached frame
            up to this one; None for ``labels``.
        pitch_control: model settings; the attacking team is the kick taker's.
        radius: a first contact within this many frames of the labelled one is found.
        far_m: spot errors above this many metres are counted.
        results_dir: where ``bfcv eval`` writes its table, relative to the repo root.
        output: first contact table (``FIRST_CONTACT_COLUMNS``), relative to the repo root.
        pipeline_boxes: NC3, the player boxes and teams; None for the labels'.
        window: NC3, the homographies for ``window``; None for another source.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    input_touches: Path
    homography: str
    homographies: Path | None
    lead_in_motion: Path | None
    camera_motion: Path | None
    max_seed_frame: int | None
    pitch_control: PitchControlConfig
    radius: int
    far_m: float
    results_dir: Path
    output: Path
    pipeline_boxes: AppBoxes | None = None
    window: WindowHomographies | None = None

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> FirstContactRunConfig:
        paths, fc, pc = d["paths"], d["first_contact"], d["pitch_control"]
        source = str(fc["homography"])
        if source not in ("labels", "carried", "window"):
            raise ValueError(
                f"first_contact.homography must be labels, carried or window, not {source!r}"
            )
        carried = {
            "paths.homographies": paths.get("homographies"),
            "paths.lead_in_motion": paths.get("lead_in_motion"),
            "paths.camera_motion": paths.get("camera_motion"),
            "first_contact.max_seed_frame": fc.get("max_seed_frame"),
        }
        for key, value in carried.items():
            if key == "paths.camera_motion" and source == "window":
                if value is None:
                    raise ValueError("paths.camera_motion is needed for the window homography")
                continue
            if (source == "carried") != (value is not None):
                raise ValueError(f"{key} is set if and only if the homography is carried")
        window = WindowHomographies.from_paths(source, paths)
        if window is not None:
            carried["paths.camera_motion"] = None
        if int(d["score"]["radius"]) < 0 or float(d["score"]["far_m"]) <= 0:
            raise ValueError("score.radius must not be negative and score.far_m positive")

        def path(key: str) -> Path | None:
            return None if carried[key] is None else Path(carried[key])

        seed = carried["first_contact.max_seed_frame"]
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            input_touches=Path(paths["input_touches"]),
            homography=source,
            homographies=path("paths.homographies"),
            lead_in_motion=path("paths.lead_in_motion"),
            camera_motion=path("paths.camera_motion"),
            max_seed_frame=None if seed is None else int(seed),
            pitch_control=PitchControlConfig(
                track=name,
                grid_nx=int(pc["grid_nx"]),
                grid_ny=int(pc["grid_ny"]),
                max_speed=float(pc["max_speed"]),
                reaction_time=float(pc["reaction_time"]),
                sigma=float(pc["sigma"]),
            ),
            radius=int(d["score"]["radius"]),
            far_m=float(d["score"]["far_m"]),
            results_dir=Path(d["score"]["results_dir"]),
            output=Path(d["outputs"]["first_contacts"]),
            pipeline_boxes=AppBoxes.from_optional(d),
            window=window,
        )


@dataclass(frozen=True)
class PassRule:
    """Bounds of the pass reception application over all clips.

    Attributes:
        min_precision: least share of the found passes that are labelled passes with
            both players right.
        min_recall: least share of the labelled passes found with both players right.
    """

    min_precision: float
    min_recall: float


@dataclass(frozen=True)
class PassReceptionRunConfig:
    """Pitch Control at pass reception, from a touch table.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        input_touches: touch table (``TOUCH_COLUMNS``) the passes are taken from,
            relative to the repo root.
        pitch_control: model settings; the attacking team is the passer's.
        radius: a pass with both frames within this many frames of a labelled pass
            is matched.
        far_m: spot errors above this many metres are counted.
        pass_rule: the bounds, None without a pass rule.
        results_dir: where ``bfcv eval`` writes its table, relative to the repo root.
        output: pass table (``PASS_COLUMNS``), relative to the repo root.
        pipeline_boxes: NC3, the player boxes and teams; None for the labels'.
        window: NC3, the window homographies; None for the label homography.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    input_touches: Path
    pitch_control: PitchControlConfig
    radius: int
    far_m: float
    pass_rule: PassRule | None
    results_dir: Path
    output: Path
    pipeline_boxes: AppBoxes | None = None
    window: WindowHomographies | None = None

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PassReceptionRunConfig:
        pc, score = d["pitch_control"], d["score"]
        source = str(d["pass_reception"]["homography"])
        if source not in ("labels", "window"):
            raise ValueError(f"pass_reception.homography must be labels or window, not {source!r}")
        if int(score["radius"]) < 0 or float(score["far_m"]) <= 0:
            raise ValueError("score.radius must not be negative and score.far_m positive")
        rule = score.get("pass_rule")
        if rule is not None:
            rule = PassRule(float(rule["min_precision"]), float(rule["min_recall"]))
            if not (0 <= rule.min_precision <= 1 and 0 <= rule.min_recall <= 1):
                raise ValueError("score.pass_rule bounds must be within 0 and 1")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            input_touches=Path(d["paths"]["input_touches"]),
            pitch_control=PitchControlConfig(
                track=name,
                grid_nx=int(pc["grid_nx"]),
                grid_ny=int(pc["grid_ny"]),
                max_speed=float(pc["max_speed"]),
                reaction_time=float(pc["reaction_time"]),
                sigma=float(pc["sigma"]),
            ),
            radius=int(score["radius"]),
            far_m=float(score["far_m"]),
            pass_rule=rule,
            results_dir=Path(score["results_dir"]),
            output=Path(d["outputs"]["passes"]),
            pipeline_boxes=AppBoxes.from_optional(d),
            window=WindowHomographies.from_paths(source, d["paths"]),
        )


@dataclass(frozen=True)
class PressureConfig:
    """How the pressure at a reception is read.

    Attributes:
        lookback_frames: the closing speed compares the distance on the reception frame
            with the one this many frames earlier.
        fps: clip frame rate in frames per second.
    """

    lookback_frames: int
    fps: float


@dataclass(frozen=True)
class PressureRunConfig:
    """Pressure at receipt for the passes of a pass table.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows, touches: label files (``bfcv.touch.labels``), relative to the repo root.
        passes: pass table (``PASS_COLUMNS``) of a pass reception run, relative to the
            repo root.
        pressure: lookback and frame rate.
        radius: passes pair with the labelled ones as in the pass eval, both frames
            within this many frames.
        near_m: an opponent within this many metres is counted as near.
        far_m: distance differences above this many metres are counted.
        results_dir: where ``bfcv eval`` writes its table, relative to the repo root.
        output: pressure table (``PRESSURE_COLUMNS``), relative to the repo root.
        pipeline_boxes: NC3, the player boxes and teams; None for the labels'.
        window: NC3, the window homographies (``pressure.homography: window``); None for
            the label homography.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    passes: Path
    pressure: PressureConfig
    radius: int
    near_m: float
    far_m: float
    results_dir: Path
    output: Path
    pipeline_boxes: AppBoxes | None = None
    window: WindowHomographies | None = None

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PressureRunConfig:
        p, score = d["pressure"], d["score"]
        source = str(p.get("homography", "labels"))
        if source not in ("labels", "window"):
            raise ValueError(f"pressure.homography must be labels or window, not {source!r}")
        if int(p["lookback_frames"]) < 1 or float(p["fps"]) <= 0:
            raise ValueError(
                "pressure.lookback_frames must be at least 1 and pressure.fps positive"
            )
        if int(score["radius"]) < 0 or float(score["near_m"]) <= 0 or float(score["far_m"]) <= 0:
            raise ValueError("score.radius must not be negative, near_m and far_m positive")
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            passes=Path(d["paths"]["passes"]),
            pressure=PressureConfig(int(p["lookback_frames"]), float(p["fps"])),
            radius=int(score["radius"]),
            near_m=float(score["near_m"]),
            far_m=float(score["far_m"]),
            results_dir=Path(score["results_dir"]),
            output=Path(d["outputs"]["pressure"]),
            pipeline_boxes=AppBoxes.from_optional(d),
            window=WindowHomographies.from_paths(source, d["paths"]),
        )


@dataclass(frozen=True)
class PlayerBoxesRunConfig:
    """NB: the pipeline's player tracker over the padded touch label windows.

    Attributes:
        name: config name.
        seed: seed set before every clip.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows: window file, relative to the repo root; only labelled clips run.
        touches: touch label file, for the labelled players the eval looks for.
        pad_frames: frames tracked before and after each window.
        weights: detector weights of the Ultralytics path; None with ``cached``.
        player_class: detector class id of players; other classes are dropped.
        tracker: tracker arguments of the Ultralytics path, as ``player_tracker`` of the
            pipeline configs; None with ``cached``.
        cached: the second source (ND): boxes from a detection cache
            (``bfcv.detection_cache``) through the standalone ByteTrack; None for the
            Ultralytics path, the default.
        parts_dir: ``<parts_dir>/<clip_id>.parquet`` per finished clip.
        output: box table (``bfcv.touch.player_boxes.PLAYER_BOX_COLUMNS``).
        pairs: pairs with the ground-truth boxes, written by ``eval``.
        min_iou: a pipeline box and a ground-truth box are a pair from this IoU.
        loose_iou: second, looser bound the touch coverage is also given at.
        results_dir: directory of the per-run results tables.
    """

    name: str
    seed: int
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    pad_frames: int
    weights: SoccanaWeights | None
    player_class: int
    tracker: YoloTrackConfig | None
    parts_dir: Path
    output: Path
    pairs: Path
    min_iou: float
    loose_iou: float
    results_dir: Path
    cached: CachedPlayersConfig | None = None

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PlayerBoxesRunConfig:
        boxes, score = d["player_boxes"], d["score"]
        if "detections" in boxes:
            if "weights" in d:
                raise ValueError("player_boxes: a detection cache runs no weights; drop them")
            cached = CachedPlayersConfig.from_dict(boxes["detections"], d["player_tracker"])
            weights, tracker = None, None
        else:
            cached = None
            weights = SoccanaWeights(**d["weights"])
            tracker = YoloTrackConfig.from_dict(d["player_tracker"], str(d["device"]))
        return cls(
            name=name,
            seed=int(d["seed"]),
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            pad_frames=int(boxes["pad_frames"]),
            weights=weights,
            player_class=int(d["player_class"]),
            tracker=tracker,
            parts_dir=Path(d["outputs"]["parts_dir"]),
            output=Path(d["outputs"]["player_boxes"]),
            pairs=Path(d["outputs"]["pairs"]),
            min_iou=float(score["min_iou"]),
            loose_iou=float(score["loose_iou"]),
            results_dir=Path(score["results_dir"]),
            cached=cached,
        )


@dataclass(frozen=True)
class CachedPlayersConfig:
    """Player boxes from a detection cache (ND step A), the second source of
    ``player_boxes``.

    Attributes:
        parts_dir: directory of the cache files, ``<clip_id>.npz`` per clip, relative to
            the repo root.
        detector: classes, threshold and merge the cached boxes are read with.
        tracker: standalone ByteTrack arguments.
    """

    parts_dir: Path
    detector: CachedDetectorConfig
    tracker: ByteTrackConfig

    @classmethod
    def from_dict(cls, parts_dir: str, tracker: Mapping[str, Any]) -> CachedPlayersConfig:
        """Read ``player_boxes.detections`` and the ``player_tracker`` section:
        ``classes``, ``conf``, ``agnostic_nms_iou`` and ``bytetrack``."""
        nms_iou = tracker.get("agnostic_nms_iou")
        cfg = cls(
            parts_dir=Path(parts_dir),
            detector=CachedDetectorConfig(
                classes=tuple(int(c) for c in tracker["classes"]),
                threshold=float(tracker["conf"]),
                agnostic_nms_iou=None if nms_iou is None else float(nms_iou),
            ),
            tracker=ByteTrackConfig.from_dict(tracker["bytetrack"]),
        )
        if not 0 <= cfg.detector.threshold < 1:
            raise ValueError("player_tracker.conf must be in [0, 1)")
        return cfg


@dataclass(frozen=True)
class DetectionCacheRunConfig:
    """ND step A: one RF-DETR pass over the padded touch label windows, every box of
    every class from a score floor, one ``.npz`` per clip (``bfcv.detection_cache``), and
    the ball class written out in the format of the B3 ball box cache.

    Attributes:
        name: config name.
        seed: seed set before every clip.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows: window file (``bfcv.touch.labels``), relative to the repo root.
        pipeline_config: pipeline config YAML whose ``detector`` section (RF-DETR) gives
            the weights, the resolution, the class map and ``num_threads``; relative to
            the repo root.
        device: torch device; None for the pipeline config's own.
        clips: clip ids to run, None for every labelled clip (a timing run takes one).
        pad_frames: frames run before and after each window.
        conf_floor: boxes are kept from this score; thresholds come later.
        out_dir: ``parts/<clip_id>.npz``, ``parts/<clip_id>.json`` and ``card.json``;
            relative to the repo root, never under ``data/``. A part that exists is
            kept, so the run resumes.
        ball_dir: directory of the ball box files, ``<clip_id>__<ball_variant>.npz``.
        ball_variant: variant name of those files.
        ball_class: pipeline class id of the ball.
        ball_floor: ball boxes are written from this score, the B3 cache's floor.
    """

    name: str
    seed: int
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    pipeline_config: Path
    device: str | None
    clips: tuple[str, ...] | None
    pad_frames: int
    conf_floor: float
    out_dir: Path
    ball_dir: Path
    ball_variant: str
    ball_class: int
    ball_floor: float

    @property
    def parts_dir(self) -> Path:
        return self.out_dir / "parts"

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> DetectionCacheRunConfig:
        s = d["detection_cache"]
        ball = s["ball_boxes"]
        clips = s.get("clips")
        device = s.get("device")
        cfg = cls(
            name=name,
            seed=int(d["seed"]),
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            pipeline_config=Path(s["pipeline_config"]),
            device=None if device is None else str(device),
            clips=None if clips is None else tuple(str(c) for c in clips),
            pad_frames=int(s["pad_frames"]),
            conf_floor=float(s["conf_floor"]),
            out_dir=Path(s["out_dir"]),
            ball_dir=Path(ball["dir"]),
            ball_variant=str(ball["variant"]),
            ball_class=int(ball["class_id"]),
            ball_floor=float(ball["conf_floor"]),
        )
        if not 0.0 <= cfg.conf_floor < 1.0:
            raise ValueError("detection_cache.conf_floor must be in [0, 1)")
        if cfg.ball_floor < cfg.conf_floor:
            raise ValueError("detection_cache.ball_boxes.conf_floor is under the cache's floor")
        if cfg.pad_frames < 0:
            raise ValueError("detection_cache.pad_frames must not be negative")
        return cfg


@dataclass(frozen=True)
class TileBoxesRunConfig:
    """NB step D2: boxes from a tile around the ball, added to the tracker's boxes.

    Attributes:
        name: config name.
        seed: seed set before every clip.
        splits, actions: the cohort, as in the pipeline configs.
        windows: window file, relative to the repo root; only labelled clips run.
        touches: touch label file, for the labelled players the eval looks for.
        pad_frames: frames before and after each window that get a tile.
        tracked: the tracker's box table (``bfcv run touch_soccana_player_boxes``) the tile boxes
            are added to.
        ball_track: ball track table the tile follows; None for the ground-truth ball.
        ball_max_bridge: lost runs of the ball track up to this many frames are
            interpolated; None for the ground-truth ball, which is taken as labelled.
        tile: tile size, the overlap bound and the ids of the added boxes.
        weights: detector weights.
        detector: detector arguments on the tile; every class it keeps is a player.
        parts_dir: ``<parts_dir>/<clip_id>.parquet`` per finished clip.
        output: box table (``bfcv.touch.player_boxes.PLAYER_BOX_COLUMNS``), the
            tracker's rows and the added ones.
        pairs: pairs with the ground-truth boxes, written by ``eval``.
        min_iou: a pipeline box and a ground-truth box are a pair from this IoU.
        loose_iou: second, looser bound the touch coverage is also given at.
        results_dir: directory of the per-run results tables.
    """

    name: str
    seed: int
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    pad_frames: int
    tracked: Path
    ball_track: Path | None
    ball_max_bridge: int | None
    tile: TileBoxConfig
    weights: SoccanaWeights
    detector: YoloPredictConfig
    parts_dir: Path
    output: Path
    pairs: Path
    min_iou: float
    loose_iou: float
    results_dir: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> TileBoxesRunConfig:
        tile, score, paths = d["tile_boxes"], d["score"], d["paths"]
        ball_track = paths.get("ball_track")
        return cls(
            name=name,
            seed=int(d["seed"]),
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            pad_frames=int(tile["pad_frames"]),
            tracked=Path(paths["player_boxes"]),
            ball_track=None if ball_track is None else Path(ball_track),
            ball_max_bridge=None if ball_track is None else int(tile["ball_max_bridge"]),
            tile=TileBoxConfig(
                tile_px=int(tile["tile_px"]),
                overlap_iou=float(tile["overlap_iou"]),
                link_min_iou=float(tile["link_min_iou"]),
                first_id=int(tile["first_id"]),
            ),
            weights=SoccanaWeights(**d["weights"]),
            detector=YoloPredictConfig.from_dict(d["detector"], str(d["device"])),
            parts_dir=Path(d["outputs"]["parts_dir"]),
            output=Path(d["outputs"]["player_boxes"]),
            pairs=Path(d["outputs"]["pairs"]),
            min_iou=float(score["min_iou"]),
            loose_iou=float(score["loose_iou"]),
            results_dir=Path(score["results_dir"]),
        )


@dataclass(frozen=True)
class TileRelinkRunConfig:
    """NB step D3: the box table of a ``tile_boxes`` run with the added boxes named by
    the tracker's tracks.

    Attributes:
        name: config name.
        splits, actions: the cohort, as in the pipeline configs.
        windows, touches: label files, for the eval.
        source: box table of the ``tile_boxes`` run, relative to the repo root.
        relink: reach and bounds of the ids.
        output: box table (``bfcv.touch.player_boxes.PLAYER_BOX_COLUMNS``).
        pairs: pairs with the ground-truth boxes, written by ``eval``.
        min_iou, loose_iou, results_dir: as ``PlayerBoxesRunConfig``.
    """

    name: str
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    source: Path
    relink: TileRelinkConfig
    output: Path
    pairs: Path
    min_iou: float
    loose_iou: float
    results_dir: Path

    @property
    def parts_dir(self) -> Path:
        """Nothing is written per clip; the directory of the table."""
        return self.output.parent

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> TileRelinkRunConfig:
        relink, score = d["tile_relink"], d["score"]
        return cls(
            name=name,
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            source=Path(d["paths"]["tile_boxes"]),
            relink=TileRelinkConfig(
                first_id=int(relink["first_id"]),
                track_frames=int(relink["track_frames"]),
                track_min_iou=float(relink["track_min_iou"]),
                link_min_iou=float(relink["link_min_iou"]),
            ),
            output=Path(d["outputs"]["player_boxes"]),
            pairs=Path(d["outputs"]["pairs"]),
            min_iou=float(score["min_iou"]),
            loose_iou=float(score["loose_iou"]),
            results_dir=Path(score["results_dir"]),
        )


@dataclass(frozen=True)
class WindowTeamsRunConfig:
    """NC1: the team clusters of the pipeline's player boxes over the label windows.

    Attributes:
        name: config name.
        seed: seed set before every clip.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows, touches: label files; the touches for the eval.
        boxes: box table of ``bfcv run touch_soccana_player_boxes``, relative to the repo root.
        pairs: its pairs with the ground-truth boxes (``bfcv eval touch_soccana_player_boxes``).
        team: the team assigner, as the ``team`` section of the pipeline configs;
            ``method: embedding_kmeans`` only.
        parts_dir: ``<parts_dir>/<clip_id>.parquet`` per finished clip.
        output: box table with teams (``bfcv.touch.window_teams.TEAM_COLUMNS``).
        lift_low: clips with a lift under this are counted.
        results_dir: directory of the per-run results tables.
    """

    name: str
    seed: int
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    touches: Path
    boxes: Path
    pairs: Path
    team: EmbeddingTeamConfig
    parts_dir: Path
    output: Path
    lift_low: float
    results_dir: Path

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> WindowTeamsRunConfig:
        team = d["window_teams"]["team"]
        if team["method"] != "embedding_kmeans":
            raise ValueError(
                f"window_teams: team.method must be embedding_kmeans, not {team['method']!r}"
            )
        return cls(
            name=name,
            seed=int(d["seed"]),
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            touches=Path(d["touch_labels"]["touches"]),
            boxes=Path(d["paths"]["player_boxes"]),
            pairs=Path(d["paths"]["pairs"]),
            team=EmbeddingTeamConfig.from_dict(team),
            parts_dir=Path(d["outputs"]["parts_dir"]),
            output=Path(d["outputs"]["player_teams"]),
            lift_low=float(d["score"]["lift_low"]),
            results_dir=Path(d["score"]["results_dir"]),
        )


@dataclass(frozen=True)
class WindowCalibRunConfig:
    """NC2: homographies over the label windows from TVCalib key frames.

    Attributes:
        name: config name.
        seed: seed set before every clip.
        splits, actions: the cohort, as in the pipeline configs.
        clip_table: E1, clips cut from a video in place of the cohort; None for it.
        windows: window file; only labelled clips run.
        pad_frames: frames before and after each window, as the camera motion run pads.
        every: a key frame every this many frames from the first padded frame.
        calibration: live TVCalib settings; ``max_frame`` is not used, the key frames
            are staged.
        camera_motion: camera motion table over the padded windows.
        parts_dir: ``<parts_dir>/<clip_id>.parquet`` per finished clip.
        work_dir: TVCalib's staged frames and output, per clip.
        output: key frame homographies in the cache format (``calibration.CACHE_COLUMNS``).
        errors: per ground-truth box errors, written by ``eval``.
        far_m: errors over this are counted, next to 2 m.
        results_dir: directory of the per-run results tables.
    """

    name: str
    seed: int
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    windows: Path
    pad_frames: int
    every: int
    calibration: TVCalibRunConfig
    camera_motion: Path
    parts_dir: Path
    work_dir: Path
    output: Path
    errors: Path
    far_m: float
    results_dir: Path

    clip_table: ClipTable | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> WindowCalibRunConfig:
        calib, out, score = d["window_calib"], d["outputs"], d["score"]
        every = int(calib["every"])
        if every < 1:
            raise ValueError(f"window_calib.every must be >= 1, not {every}")
        return cls(
            name=name,
            seed=int(d["seed"]),
            splits=tuple(d["cohort"]["splits"]),
            clip_table=ClipTable.from_cohort(d["cohort"]),
            actions=tuple(d["cohort"]["actions"]),
            windows=Path(d["touch_labels"]["windows"]),
            pad_frames=int(calib["pad_frames"]),
            every=every,
            calibration=TVCalibRunConfig.from_dict(d["calibration"]),
            camera_motion=Path(d["paths"]["camera_motion"]),
            parts_dir=Path(out["parts_dir"]),
            work_dir=Path(out["work_dir"]),
            output=Path(out["homographies"]),
            errors=Path(out["errors"]),
            far_m=float(score["far_m"]),
            results_dir=Path(score["results_dir"]),
        )
