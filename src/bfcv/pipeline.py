"""Stage wiring: config loading and the per-clip run.

``run_clip`` is the port of the thesis ``run_optimized_clip``
(``scripts/run_optimized_pipeline.py`` @ ``v1.0-thesis``), together with
``build_detection_rows`` (``scripts/_pipeline_core.py``). For one clip it yields the
rows of ``detections_soccana_tvcalib.parquet`` (phases 1 to 3, cut point 2), of
``ball_positions.parquet`` (phase 4, cut point 3) and of
``pitch_control_soccana_tvcalib.parquet`` (``scripts/run_pc_soccana_tvcalib.py``,
cut point 4). A2 configs with a ``ball_track`` section also yield the per-frame ball
track, which is not part of the port.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from bfcv.ball import (
    BallConfig,
    ClickFallbackLocator,
    GatedBallLocator,
    KalmanBallConfig,
    KalmanBallTracker,
    ThesisBallLocator,
)
from bfcv.calibration import (
    TVCalibCache,
    TVCalibRunConfig,
    on_pitch,
    project_points,
    valid_by_frame,
)
from bfcv.detection import (
    SoccanaWeights,
    UltralyticsDetector,
    UltralyticsTracker,
    YoloPredictConfig,
    YoloTrackConfig,
    load_yolo,
    pin_ultralytics_threads,
    resolve_weights,
)
from bfcv.detection_rfdetr import RFDetrConfig, RFDetrDetector, RFDetrWeights, load_rfdetr
from bfcv.detection_rfdetr import resolve_weights as resolve_rfdetr_weights
from bfcv.detection_rfdetr import weights_root as rfdetr_weights_root
from bfcv.determinism import set_num_threads
from bfcv.interfaces import (
    BallPosition,
    BallTrack,
    BallTracker,
    BallTrackFilter,
    Calibrator,
    Detections,
    Detector,
    Homographies,
    TeamAssigner,
    Tracker,
    Tracks,
)
from bfcv.io import (
    ClipFrames,
    ClipInfo,
    OutputPaths,
    frame_image_ids,
    load_ball_clicks,
    load_frame,
    load_labels,
)
from bfcv.pitch_control import PitchControlConfig, pitch_control_rows
from bfcv.team import HsvKMeansConfig, HsvKMeansTeamAssigner, thesis_xywh
from bfcv.team_embedding import (
    ColourHistEmbedder,
    EmbeddingKMeansTeamAssigner,
    EmbeddingTeamConfig,
    HfImageEmbedder,
)
from bfcv.tiling import TileConfig, TiledDetector
from bfcv.tracking import ByteTrackConfig, ByteTrackTracker, UntrackedDetector
from bfcv.video import NO_ACTION, VideoClip, VideoShots

# Columns of ``ball_positions.parquet``, also written when no clip has a ball.
BALL_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "x_pitch",
    "y_pitch",
    "n_raw_detections",
    "n_interpolated",
]

# Columns of the A2 per-frame ball track table, metres, m/s and m/s^2.
BALL_TRACK_COLUMNS = [
    "split",
    "clip_id",
    "action_class",
    "frame_idx",
    "x_m",
    "y_m",
    "vx_mps",
    "vy_mps",
    "ax_mps2",
    "ay_mps2",
    "observed",
    "ball_lost",
]


@dataclass(frozen=True)
class BallActionConfig:
    """A2 ball stage settings for one action class.

    Attributes:
        tiles: run the ball detector on overlapping tiles, None for the full frame.
        corner_radius_m: keep only candidates this close to a pitch corner, None
            for no corner gate.
    """

    tiles: TileConfig | None
    corner_radius_m: float | None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BallActionConfig:
        tiles, radius = d["tiles"], d["corner_radius_m"]
        return cls(
            tiles=None if tiles is None else TileConfig.from_dict(tiles),
            corner_radius_m=None if radius is None else float(radius),
        )


@dataclass(frozen=True)
class BallDetectorConfig:
    """A2 ball stage: raw ``predict`` without ByteTrack, gated per action class.

    Attributes:
        predict: Ultralytics detector arguments; None when the config names another
            detector backend, which reads ``classes`` and ``conf`` of the section itself.
        max_frame: the ball detector runs on frames ``1..max_frame`` only.
        pitch_margin_m: candidates up to this far outside the pitch are kept.
        by_action: settings per set-piece action class.
    """

    predict: YoloPredictConfig | None
    max_frame: int
    pitch_margin_m: float
    by_action: Mapping[str, BallActionConfig]

    @classmethod
    def from_dict(
        cls, d: Mapping[str, Any], device: str, *, yolo: bool = True
    ) -> BallDetectorConfig:
        return cls(
            predict=YoloPredictConfig.from_dict(d, device) if yolo else None,
            max_frame=int(d["max_frame"]),
            pitch_margin_m=float(d["pitch_margin_m"]),
            by_action={str(a): BallActionConfig.from_dict(v) for a, v in d["by_action"].items()},
        )


@dataclass(frozen=True)
class BallFallbackConfig:
    """A2 fallback for clips without a ball: the analyst clicks the resting ball.

    Attributes:
        clicks: click file (``bfcv.io.CLICK_COLUMNS``), relative to the repo root,
            written by ``bfcv click``. A missing file means no clicks yet.
    """

    clicks: Path

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BallFallbackConfig:
        return cls(clicks=Path(d["clicks"]))


@dataclass(frozen=True)
class DetectorBackendConfig:
    """The ``detector`` section (L1 option (b)): another detector and tracker than the
    Ultralytics path, behind the same ``Detector`` and ``Tracker`` protocols.

    The classes and thresholds stay where the pipeline config has them:
    ``player_tracker.classes`` and ``.conf``, ``ball_detector.classes`` and ``.conf``.

    Attributes:
        backend: ``rfdetr``, the only one.
        weights: checkpoint under ``RFDETR_WEIGHTS_DIR``, pinned by checksum.
        resolution: square input size in pixels, None for the checkpoint's own.
        player: detector arguments for players and referees.
        ball: detector arguments for the ball.
        tracker: standalone ByteTrack arguments for the player tracker.
        device: torch device.
    """

    backend: str
    weights: RFDetrWeights
    resolution: int | None
    player: RFDetrConfig
    ball: RFDetrConfig
    tracker: ByteTrackConfig
    device: str

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], device: str) -> DetectorBackendConfig:
        """Read ``detector``, and ``classes`` and ``conf`` of ``player_tracker`` and
        ``ball_detector``, from a whole pipeline config."""
        s = d["detector"]
        if s["backend"] != "rfdetr":
            raise ValueError(
                f"unknown detector.backend {s['backend']!r}; use rfdetr, or leave the "
                "section out for the Ultralytics path"
            )
        if "ball_detector" not in d:
            raise ValueError("a detector backend needs ball_detector (A2), not ball_tracker")
        class_map = {int(k): int(v) for k, v in s["class_map"].items()}
        nms_iou = s.get("agnostic_nms_iou")
        resolution = s.get("resolution")
        sha = s["weights"].get("sha256")
        return cls(
            backend=str(s["backend"]),
            weights=RFDetrWeights(
                file=str(s["weights"]["file"]), sha256=None if sha is None else str(sha)
            ),
            resolution=None if resolution is None else int(resolution),
            player=RFDetrConfig.from_dict(
                d["player_tracker"], class_map, None if nms_iou is None else float(nms_iou)
            ),
            ball=RFDetrConfig.from_dict(d["ball_detector"], class_map, None),
            tracker=ByteTrackConfig.from_dict(s["tracker"]),
            device=device,
        )


@dataclass(frozen=True)
class PipelineConfig:
    """One experiment, loaded from ``configs/<name>.yaml``.

    Attributes:
        name: config name (file stem).
        seed: seed for ``bfcv.determinism.set_deterministic``.
        homographies: cached TVCalib parquet, relative to the repo root.
        splits: SoccerNet splits to walk, in order.
        actions: set-piece action classes to keep.
        frame_window: half-width of the pitch control window in frames. The window
            is centred on frame ``frame_window + 1`` (clipped to the clip length).
        fitting_window: frames ``1..fitting_window`` are tracked and used to fit
            team clusters.
        weights: Ultralytics detector weights; None with a ``detector`` backend.
        player_class: detector class id of players.
        referee_class: detector class id of referees.
        player_pitch_margin_m: player rows are kept if their foot point lands at
            most this far outside the pitch (thesis 0). Referee rows stay strict.
        player_tracker: Ultralytics tracker arguments for players and referees; None
            with a ``detector`` backend.
        ball_tracker: thesis ball stage, ByteTrack arguments for the ball. Exactly
            one of ``ball_tracker`` and ``ball_detector`` is set.
        ball_detector: A2 ball stage, raw detector and gates per action class.
        team: team assignment settings; the ``team.method`` key picks the assigner,
            ``hsv_kmeans`` (thesis) or ``embedding_kmeans`` (A1).
        ball: resting ball position rules.
        ball_track: A2 per-frame ball track settings, None for no track. Needs
            ``ball_detector``.
        ball_fallback: A2 analyst-click fallback, None for none. Needs
            ``ball_detector``. With it, ``ball_positions`` gets an ``autonomous``
            column.
        pitch_control: pitch control model settings.
        max_loss_ndc: the loss guard (H1c, ``calibration_guard.max_loss_ndc``): a frame
            whose TVCalib loss is over it has no usable homography. None for no guard.
        detector: another detector and tracker backend (L1 option (b), ``detector``
            section); None for the Ultralytics path, which every config without the
            section takes.
        num_threads: torch threads for the detector (``num_threads``); None leaves the
            library default (Ultralytics: ``min(8, cpu_count - 1)``). Outputs are
            bit-reproducible only on one machine at one thread count.
    """

    name: str
    seed: int
    homographies: Path
    splits: tuple[str, ...]
    actions: tuple[str, ...]
    frame_window: int
    fitting_window: int
    weights: SoccanaWeights | None
    player_class: int
    referee_class: int
    player_pitch_margin_m: float
    player_tracker: YoloTrackConfig | None
    ball_tracker: YoloTrackConfig | None
    ball_detector: BallDetectorConfig | None
    team: HsvKMeansConfig | EmbeddingTeamConfig
    ball: BallConfig
    ball_track: KalmanBallConfig | None
    ball_fallback: BallFallbackConfig | None
    pitch_control: PitchControlConfig
    max_loss_ndc: float | None
    detector: DetectorBackendConfig | None = None
    num_threads: int | None = None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> PipelineConfig:
        device = str(d["device"])
        backend = DetectorBackendConfig.from_dict(d, device) if "detector" in d else None
        cfg = cls(
            name=name,
            seed=int(d["seed"]),
            homographies=Path(d["paths"]["homographies"]),
            splits=tuple(d["cohort"]["splits"]),
            actions=tuple(d["cohort"]["actions"]),
            frame_window=int(d["windows"]["frame_window"]),
            fitting_window=int(d["windows"]["fitting_window"]),
            weights=None if backend is not None else SoccanaWeights(**d["weights"]),
            player_class=int(d["player_class"]),
            referee_class=int(d["referee_class"]),
            player_pitch_margin_m=float(d["player_pitch_margin_m"]),
            player_tracker=(
                None
                if backend is not None
                else YoloTrackConfig.from_dict(d["player_tracker"], device)
            ),
            ball_tracker=(
                YoloTrackConfig.from_dict(d["ball_tracker"], device)
                if "ball_tracker" in d
                else None
            ),
            ball_detector=(
                BallDetectorConfig.from_dict(d["ball_detector"], device, yolo=backend is None)
                if "ball_detector" in d
                else None
            ),
            team=_team_config(d["team"]),
            ball=BallConfig.from_dict(d["ball"]),
            ball_track=(KalmanBallConfig.from_dict(d["ball_track"]) if "ball_track" in d else None),
            ball_fallback=(
                BallFallbackConfig.from_dict(d["ball_fallback"]) if "ball_fallback" in d else None
            ),
            pitch_control=PitchControlConfig.from_dict(d["pitch_control"]),
            max_loss_ndc=(
                float(d["calibration_guard"]["max_loss_ndc"]) if "calibration_guard" in d else None
            ),
            detector=backend,
            num_threads=None if d.get("num_threads") is None else int(d["num_threads"]),
        )
        tracked = backend.player.classes if backend is not None else cfg.player_tracker.classes
        if tracked != (cfg.player_class, cfg.referee_class):
            raise ValueError("player_tracker.classes must be [player_class, referee_class]")
        if (cfg.ball_tracker is None) == (cfg.ball_detector is None):
            raise ValueError("set exactly one of ball_tracker (thesis) and ball_detector (A2)")
        if cfg.ball_detector is not None:
            missing = [a for a in cfg.actions if a not in cfg.ball_detector.by_action]
            if missing:
                raise ValueError(f"ball_detector.by_action has no entry for {missing}")
        if cfg.ball_track is not None and cfg.ball_detector is None:
            raise ValueError("ball_track needs ball_detector (A2), not ball_tracker")
        if cfg.ball_fallback is not None and cfg.ball_detector is None:
            raise ValueError("ball_fallback needs ball_detector (A2), not ball_tracker")
        return cfg


def _team_config(d: Mapping[str, Any]) -> HsvKMeansConfig | EmbeddingTeamConfig:
    method = d["method"]
    if method == "hsv_kmeans":
        return HsvKMeansConfig.from_dict(d)
    if method == "embedding_kmeans":
        return EmbeddingTeamConfig.from_dict(d)
    raise ValueError(f"unknown team.method {method!r}; use hsv_kmeans or embedding_kmeans")


def team_assigner(
    cfg: HsvKMeansConfig | EmbeddingTeamConfig, *, local_files_only: bool
) -> TeamAssigner:
    """The team assigner of a ``team`` section."""
    if isinstance(cfg, HsvKMeansConfig):
        return HsvKMeansTeamAssigner(cfg)
    embedder = HfImageEmbedder(cfg.model, local_files_only=local_files_only)
    extra = [] if cfg.colour is None else [ColourHistEmbedder(cfg.colour)]
    return EmbeddingKMeansTeamAssigner(cfg, embedder, extra)


def load_config(path: Path) -> PipelineConfig:
    """Read a pipeline config YAML."""
    with open(path) as f:
        return PipelineConfig.from_dict(path.stem, yaml.safe_load(f))


@dataclass(frozen=True)
class BallStage:
    """Ball stage for one action class.

    Attributes:
        detector: detects ball boxes, one frame per call, after the player tracker.
        locator: turns the boxes into one resting position per clip.
        max_frame: the detector runs on tracked frames ``1..max_frame`` only.
        track: turns the same boxes into a per-frame track, None for no track.
    """

    detector: Tracker
    locator: BallTracker
    max_frame: int
    track: BallTrackFilter | None = None


@dataclass(frozen=True)
class Stages:
    """Stage instances for one run.

    ``ball`` maps each cohort action class to its ball stage; the thesis maps every
    action to the same one.
    """

    calibrator: Calibrator
    player: Tracker
    teams: TeamAssigner
    ball: Mapping[str, BallStage]


def _ball_stages(cfg: PipelineConfig, weights_path: Path, repo_root: Path) -> dict[str, BallStage]:
    if cfg.ball_tracker is not None:
        thesis = BallStage(
            detector=UltralyticsTracker.from_weights(weights_path, cfg.ball_tracker),
            locator=ThesisBallLocator(cfg.ball),
            max_frame=cfg.fitting_window,
        )
        return dict.fromkeys(cfg.actions, thesis)

    bd = cfg.ball_detector
    assert bd is not None and bd.predict is not None  # checked in PipelineConfig.from_dict
    return _a2_ball_stages(cfg, UltralyticsDetector(load_yolo(weights_path), bd.predict), repo_root)


def _a2_ball_stages(cfg: PipelineConfig, raw: Detector, repo_root: Path) -> dict[str, BallStage]:
    """The A2 ball stage per action class over a raw ball detector: tiles, the gated
    locator, the click fallback and the per-frame track, as the config has them."""
    bd = cfg.ball_detector
    assert bd is not None  # checked in PipelineConfig.from_dict
    clicks = (
        None
        if cfg.ball_fallback is None
        else load_ball_clicks(repo_root / cfg.ball_fallback.clicks)
    )
    stages = {}
    for action in cfg.actions:
        a = bd.by_action[action]
        detector: Detector = raw if a.tiles is None else TiledDetector(raw, a.tiles)
        locator: BallTracker = GatedBallLocator(cfg.ball, bd.pitch_margin_m, a.corner_radius_m)
        if clicks is not None:
            locator = ClickFallbackLocator(locator, clicks)
        stages[action] = BallStage(
            detector=UntrackedDetector(detector),
            locator=locator,
            max_frame=bd.max_frame,
            track=(
                None
                if cfg.ball_track is None
                else KalmanBallTracker(cfg.ball_track, bd.pitch_margin_m, a.corner_radius_m)
            ),
        )
    return stages


def build_stages(cfg: PipelineConfig, repo_root: Path, *, local_files_only: bool = False) -> Stages:
    """Instantiate the stages. Loads the player and ball detector copies from the
    pinned weights. A config with a ``detector`` section gets that backend's detector
    and a standalone ByteTrack in their place; everything else is built the same.
    ``num_threads``, when set, is applied here, before any model runs."""
    if cfg.detector is not None:
        if cfg.num_threads is not None:
            set_num_threads(cfg.num_threads)
        return _backend_stages(cfg, cfg.detector, repo_root, local_files_only)
    assert cfg.weights is not None and cfg.player_tracker is not None  # no backend
    if cfg.num_threads is not None:
        pin_ultralytics_threads(cfg.num_threads)
    weights_path = resolve_weights(cfg.weights, local_files_only=local_files_only)
    return Stages(
        calibrator=TVCalibCache(repo_root / cfg.homographies, cfg.max_loss_ndc),
        player=UltralyticsTracker.from_weights(weights_path, cfg.player_tracker),
        teams=team_assigner(cfg.team, local_files_only=local_files_only),
        ball=_ball_stages(cfg, weights_path, repo_root),
    )


def _backend_stages(
    cfg: PipelineConfig, backend: DetectorBackendConfig, repo_root: Path, local_files_only: bool
) -> Stages:
    """Stages on the RF-DETR backend: one model from a local, checksum-pinned file for
    players and ball, and a standalone ByteTrack for the players. Nothing is downloaded.

    Raises:
        RuntimeError, FileNotFoundError, ValueError: if the weights directory, the file
            or its pinned checksum is missing or wrong.
    """
    path = resolve_rfdetr_weights(backend.weights, rfdetr_weights_root(repo_root / ".env"))
    model = load_rfdetr(path, backend.device, backend.resolution)
    return Stages(
        calibrator=TVCalibCache(repo_root / cfg.homographies, cfg.max_loss_ndc),
        player=ByteTrackTracker(RFDetrDetector(model, backend.player), backend.tracker),
        teams=team_assigner(cfg.team, local_files_only=local_files_only),
        ball=_a2_ball_stages(cfg, RFDetrDetector(model, backend.ball), repo_root),
    )


@dataclass(frozen=True)
class ClipRun:
    """Pipeline output for one clip.

    Attributes:
        detections: rows of ``detections_soccana_tvcalib.parquet``.
        ball: the clip's row of ``ball_positions.parquet``, empty if no ball was found.
        pitch_control: rows of ``pitch_control_soccana_tvcalib.parquet``, empty if no
            ball was found.
        skip_reason: None on success, else all tables are empty and this says why.
        ball_track: rows of the per-frame ball track, empty without a track stage.
    """

    detections: pd.DataFrame
    ball: pd.DataFrame
    pitch_control: pd.DataFrame
    skip_reason: str | None
    ball_track: pd.DataFrame = field(default_factory=pd.DataFrame)


def _concat(parts: Sequence[Tracks]) -> Tracks:
    return Tracks(
        detections=Detections(
            frame_idx=np.concatenate([p.detections.frame_idx for p in parts]),
            bbox_xyxy_px=np.concatenate([p.detections.bbox_xyxy_px for p in parts]),
            score=np.concatenate([p.detections.score for p in parts]),
            class_id=np.concatenate([p.detections.class_id for p in parts]),
        ),
        track_id=np.concatenate([p.track_id for p in parts]),
    )


def _take(tracks: Tracks, mask: np.ndarray) -> Tracks:
    d = tracks.detections
    return Tracks(
        detections=Detections(
            frame_idx=d.frame_idx[mask],
            bbox_xyxy_px=d.bbox_xyxy_px[mask],
            score=d.score[mask],
            class_id=d.class_id[mask],
        ),
        track_id=tracks.track_id[mask],
    )


def _feet(xywh: np.ndarray) -> np.ndarray:
    """(N, 2) float32 bottom-centre of float32 ``[x, y, w, h]`` boxes, in pixels."""
    return np.column_stack([xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3]])


def _ball_row(
    clip: ClipInfo, ball: BallPosition | None, with_autonomous: bool = False
) -> pd.DataFrame:
    """The clip's row of ``ball_positions.parquet``, or an empty frame. The
    ``autonomous`` column is added only on request (configs with a fallback), so the
    thesis schema stays as it was."""
    if ball is None:
        return pd.DataFrame()
    row = {
        "split": clip.split,
        "clip_id": clip.clip_id,
        "action_class": clip.action_class,
        "x_pitch": ball.x_m,
        "y_pitch": ball.y_m,
        "n_raw_detections": ball.n_raw_detections,
        "n_interpolated": ball.n_interpolated,
    }
    if with_autonomous:
        row["autonomous"] = ball.autonomous
    return pd.DataFrame([row])


def _ball_track_rows(clip: ClipInfo, track: BallTrack) -> pd.DataFrame:
    """The clip's rows of the ball track table, one per frame of the track."""
    return pd.DataFrame(
        {
            "split": clip.split,
            "clip_id": clip.clip_id,
            "action_class": clip.action_class,
            "frame_idx": track.frame_idx,
            "x_m": track.xy_m[:, 0],
            "y_m": track.xy_m[:, 1],
            "vx_mps": track.v_mps[:, 0],
            "vy_mps": track.v_mps[:, 1],
            "ax_mps2": track.a_mps2[:, 0],
            "ay_mps2": track.a_mps2[:, 1],
            "observed": track.observed,
            "ball_lost": track.lost,
        },
        columns=BALL_TRACK_COLUMNS,
    )


_NO_DETECTIONS = Detections(
    frame_idx=np.empty(0, dtype=np.int64),
    bbox_xyxy_px=np.empty((0, 4)),
    score=np.empty(0),
    class_id=np.empty(0, dtype=np.int64),
)


def _clip_frames(clip: ClipInfo) -> tuple[int, dict[int, Any]]:
    """Frame count of a clip and ``frame_idx -> image id`` (None: no such image).

    A SoccerNet clip takes both from its label file, as the thesis did. A clip without
    a label file (A5, cut from a video) takes them from its JPEGs.
    """
    try:
        labels = load_labels(clip.clip_path)
    except FileNotFoundError:
        frames = list(ClipFrames(clip.clip_path))
        if not frames:
            raise
        return max(frames), {f: f for f in frames}
    return len(labels["images"]), frame_image_ids(labels)


def run_clip(clip: ClipInfo, stages: Stages, cfg: PipelineConfig) -> ClipRun:
    """Detect, track, team-assign and project one clip, then ball and pitch control.

    Frames ``1..min(n_frames, fitting_window)`` are tracked (frames without an
    ``image_id`` or JPEG are skipped and do not advance the trackers). Rows are kept
    for the pitch control window, frames with a valid homography only: players with
    a team label whose foot point lands on the pitch, then referees (``track_id=-2``,
    ``team_kmeans=-1``, HSV NaN). The ball is located from the ball boxes of every
    tracked frame up to the ball stage's ``max_frame`` with a valid homography, not
    only the pitch control window. The clip's action class picks the ball stage.
    Pitch control runs on the kept rows, with the resting ball in every frame. A
    ball track stage, if set, gets the same boxes and every frame the ball detector
    ran on, valid homography or not.
    """
    try:
        n_frames, image_ids = _clip_frames(clip)
    except Exception as e:
        return ClipRun(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), f"labels: {e}")

    pc_centre = min(cfg.frame_window + 1, n_frames)
    pc_lo = max(1, pc_centre - cfg.frame_window)
    pc_hi = min(n_frames, pc_centre + cfg.frame_window)
    fit_hi = min(n_frames, cfg.fitting_window)

    # A video clip may name no action (A5): then there is no ball stage.
    ball_stage = stages.ball.get(clip.action_class)
    stages.player.reset()
    if ball_stage is not None:
        ball_stage.detector.reset()

    homographies: Homographies | None
    try:
        homographies = stages.calibrator.homographies(clip.clip_id)
        H_by_frame = valid_by_frame(homographies)
    except KeyError:
        homographies, H_by_frame = None, {}

    fitted: list[Tracks] = []
    balls: list[Tracks] = []
    ball_frames: list[int] = []
    pc_frames: list[int] = []
    n_homog_fail = 0
    for frame_idx in range(1, fit_hi + 1):
        if image_ids.get(frame_idx) is None:
            continue
        image = load_frame(clip.clip_path, frame_idx)
        if image is None:
            continue
        tracks = stages.player.update(image, frame_idx)
        ball = (
            ball_stage.detector.update(image, frame_idx)
            if ball_stage is not None and frame_idx <= ball_stage.max_frame
            else None
        )
        if ball is not None:
            ball_frames.append(frame_idx)
        if frame_idx not in H_by_frame:
            n_homog_fail += 1
            continue
        fitted.append(tracks)
        if ball is not None:
            balls.append(ball)
        if pc_lo <= frame_idx <= pc_hi:
            pc_frames.append(frame_idx)

    if not pc_frames or homographies is None:
        reason = f"no valid PC frames (homog_fail={n_homog_fail})"
        return ClipRun(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), reason)

    all_tracks = _concat(fitted)
    players = _take(all_tracks, all_tracks.detections.class_id == cfg.player_class)
    referees = _take(all_tracks, all_tracks.detections.class_id == cfg.referee_class)
    teams = stages.teams.assign(players, ClipFrames(clip.clip_path))

    # HSV columns hold the thesis features; other assigners leave them NaN.
    hsv = teams.features if teams.features.shape[1] == 3 else np.full((len(players), 3), np.nan)
    player_xywh = thesis_xywh(players.detections.bbox_xyxy_px)
    referee_xywh = thesis_xywh(referees.detections.bbox_xyxy_px)
    meta = {"split": clip.split, "clip_id": clip.clip_id, "action_class": clip.action_class}
    rows: list[dict[str, Any]] = []
    for frame_idx in pc_frames:
        H = H_by_frame[frame_idx]

        idx = np.flatnonzero(players.detections.frame_idx == frame_idx)
        if len(idx) > 0:
            # Project every player box of the frame in one call, as the thesis did.
            pitch_xy = project_points(H, _feet(player_xywh[idx]))
            for j, k in enumerate(idx):
                team = int(teams.team[k])
                if team < 0:
                    continue
                x_m, y_m = float(pitch_xy[j, 0]), float(pitch_xy[j, 1])
                if not on_pitch(x_m, y_m, cfg.player_pitch_margin_m):
                    continue
                x, y, w, h = player_xywh[k]
                rows.append(
                    {
                        **meta,
                        "frame_idx": frame_idx,
                        "track_id": int(players.track_id[k]),
                        "x_m": x_m,
                        "y_m": y_m,
                        "team_kmeans": team,
                        "is_referee": False,
                        "conf": float(players.detections.score[k]),
                        "hsv_h": float(hsv[k, 0]),
                        "hsv_s": float(hsv[k, 1]),
                        "hsv_v": float(hsv[k, 2]),
                        "x1_px": float(x),
                        "y1_px": float(y),
                        "x2_px": float(x + w),
                        "y2_px": float(y + h),
                    }
                )

        idx = np.flatnonzero(referees.detections.frame_idx == frame_idx)
        if len(idx) > 0:
            pitch_xy = project_points(H, _feet(referee_xywh[idx]))
            for j, k in enumerate(idx):
                x_m, y_m = float(pitch_xy[j, 0]), float(pitch_xy[j, 1])
                if not on_pitch(x_m, y_m):
                    continue
                x, y, w, h = referee_xywh[k]
                rows.append(
                    {
                        **meta,
                        "frame_idx": frame_idx,
                        "track_id": -2,
                        "x_m": x_m,
                        "y_m": y_m,
                        "team_kmeans": -1,
                        "is_referee": True,
                        "conf": float(referees.detections.score[k]),
                        "hsv_h": float("nan"),
                        "hsv_s": float("nan"),
                        "hsv_v": float("nan"),
                        "x1_px": float(x),
                        "y1_px": float(y),
                        "x2_px": float(x + w),
                        "y2_px": float(y + h),
                    }
                )

    detections = pd.DataFrame(rows)
    # Also without any ball boxes, so a fallback can still place the ball.
    ball_detections = _concat(balls).detections if balls else _NO_DETECTIONS
    ball = (
        None
        if ball_stage is None
        else ball_stage.locator.locate(clip.clip_id, ball_detections, homographies)
    )
    ball_xy = None if ball is None else (ball.x_m, ball.y_m)
    pitch_control = pitch_control_rows(detections, ball_xy, cfg.pitch_control)
    ball_track = pd.DataFrame()
    if ball_stage is not None and ball_stage.track is not None:
        frames = np.array(ball_frames, dtype=np.int64)
        track = ball_stage.track.track(clip.clip_id, ball_detections, homographies, frames)
        ball_track = _ball_track_rows(clip, track)
    ball_row = _ball_row(clip, ball, with_autonomous=cfg.ball_fallback is not None)
    return ClipRun(detections, ball_row, pitch_control, None, ball_track)


@dataclass(frozen=True)
class PipelineRun:
    """Pipeline output for a whole cohort, as the thesis wrote it.

    Attributes:
        detections: ``detections_soccana_tvcalib.parquet``, clips in discovery order.
        ball: ``ball_positions.parquet``, one row per clip with a ball, discovery order.
        pitch_control: ``pitch_control_soccana_tvcalib.parquet``, sorted by
            ``split, clip_id, frame_idx`` (thesis ``run_pc_soccana_tvcalib.py``).
        skipped: ``(clip_id, reason)`` of every skipped clip.
        ball_track: A2 per-frame ball track, clips in discovery order, empty (with
            its columns) without a track stage.
    """

    detections: pd.DataFrame
    ball: pd.DataFrame
    pitch_control: pd.DataFrame
    skipped: list[tuple[str, str]] = field(default_factory=list)
    ball_track: pd.DataFrame = field(default_factory=pd.DataFrame)


def _stack(parts: Sequence[pd.DataFrame], columns: list[str] | None = None) -> pd.DataFrame:
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)


def run_pipeline(
    clips: Sequence[ClipInfo],
    stages: Stages,
    cfg: PipelineConfig,
    on_clip: Callable[[int, ClipInfo, ClipRun], None] | None = None,
) -> PipelineRun:
    """Run every clip and combine the per-clip tables, as thesis ``main`` did.

    Args:
        clips: the cohort in discovery order.
        stages: stage instances, shared across clips.
        cfg: experiment config.
        on_clip: called after each clip with its position, info and result.
    """
    runs: list[ClipRun] = []
    skipped: list[tuple[str, str]] = []
    for i, clip in enumerate(clips):
        run = run_clip(clip, stages, cfg)
        if on_clip is not None:
            on_clip(i, clip, run)
        if run.skip_reason is not None:
            skipped.append((clip.clip_id, run.skip_reason))
            continue
        runs.append(run)

    pitch_control = _stack([r.pitch_control for r in runs])
    if not pitch_control.empty:
        pitch_control = pitch_control.sort_values(["split", "clip_id", "frame_idx"])
        pitch_control = pitch_control.reset_index(drop=True)
    return PipelineRun(
        detections=_stack([r.detections for r in runs]),
        ball=_stack([r.ball for r in runs], BALL_COLUMNS),
        pitch_control=pitch_control,
        skipped=skipped,
        ball_track=_stack([r.ball_track for r in runs], BALL_TRACK_COLUMNS),
    )


def write_run(run: PipelineRun, outputs: OutputPaths, repo_root: Path) -> list[Path]:
    """Write the tables to their ``outputs`` paths; returns the files written. The
    ball track is written only if ``outputs`` has a path for it."""
    tables = [run.detections, run.ball, run.pitch_control]
    if outputs.ball_track is not None:
        tables.append(run.ball_track)
    written = []
    for table, rel in zip(tables, outputs.all(), strict=True):
        path = repo_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, engine="pyarrow", index=False)
        written.append(path)
    return written


@dataclass(frozen=True)
class VideoRunConfig:
    """The video part of a pipeline config (``videos`` and ``calibration`` sections). Here,
    not in ``bfcv.video``, because it needs TVCalib's run settings (research), and
    ``bfcv.video`` is on the product path (audit 2026-12-02 C2).

    Attributes:
        clips: the clips, in run order.
        frames_dir: where the frames of each clip are written, ``<frames_dir>/<clip_id>``,
            relative to the repo root.
        work_dir: scratch directory of the TVCalib runs, relative to the repo root.
        jpeg_quality: quality of the written frames, 1 to 100.
        calibration: settings of the live TVCalib run.
        shots: shot segmentation of every file, None for one shot per entry.
        fps: frame rate the clips are written at, None for the rate of each file.
            Ranges in the config (``start_s``, ``anchor_frame``, shots) stay in the
            file's own seconds and frames.
    """

    clips: tuple[VideoClip, ...]
    frames_dir: Path
    work_dir: Path
    jpeg_quality: int
    calibration: TVCalibRunConfig
    shots: VideoShots | None = None
    fps: float | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], actions: Sequence[str]) -> VideoRunConfig:
        """Read the sections; ``actions`` are the action classes that have a ball stage."""
        v = d["videos"]
        cfg = cls(
            clips=tuple(VideoClip.from_dict(c) for c in v["clips"]),
            frames_dir=Path(v["frames_dir"]),
            work_dir=Path(v["work_dir"]),
            jpeg_quality=int(v["jpeg_quality"]),
            calibration=TVCalibRunConfig.from_dict(d["calibration"]),
            shots=VideoShots.from_dict(v["shots"]) if "shots" in v else None,
            fps=None if v.get("fps") is None else float(v["fps"]),
        )
        if not cfg.clips:
            raise ValueError("videos.clips must name at least one clip")
        ids = [c.clip_id for c in cfg.clips]
        if len(set(ids)) != len(ids):
            raise ValueError(f"videos.clips: clip_id must be unique: {ids}")
        for c in cfg.clips:
            if any(bad in name for name in (c.clip_id, c.split) for bad in ("__", "/")):
                raise ValueError(f"clip_id and split must not contain '__' or '/': {c.clip_id!r}")
            if c.action_class not in (*actions, NO_ACTION):
                raise ValueError(
                    f"{c.clip_id}: action_class must be one of {[*actions, NO_ACTION]}"
                )
        if cfg.fps is not None and cfg.fps <= 0:
            raise ValueError("videos.fps must be positive")
        if not 1 <= cfg.jpeg_quality <= 100:
            raise ValueError("videos.jpeg_quality must be between 1 and 100")
        if cfg.shots is not None:
            ranged = [c.clip_id for c in cfg.clips if c.has_range]
            if ranged:
                raise ValueError(
                    f"with videos.shots a clip takes no start_s or end_s, the shots cut "
                    f"the file: {ranged}"
                )
        return cfg
