"""Step 9, ``bfcv run`` of a ``team_review`` config: the pre-labels and kick frames of every
set piece of a match, for the analyst to check (``bfcv teams``).

Per half: the set pieces (the analyst's kick times, or the dataset's events), a short
window of tracking around each kick, the teams by colour over the half's windows (k-means,
k = 2), the goalkeepers by the learned kit feature, and the side each team defends. The
steps are functions of data (``set_piece_entries``, ``track_windows``, ``label_half``);
``make_prelabels`` reads the video and writes the files.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from bfcv import soccertrack_demo, soccertrack_labels, soccertrack_positions
from bfcv.frame_reader import frame_reader
from bfcv.interfaces import Tracks
from bfcv.pilot import Log, PilotError, progress
from bfcv.pilot.camera import (
    LINE_CHECK_FILE,
    ToPitch,
    calibration_key,
    drift_flags,
    drift_reference,
    frame_drift,
    kick_frame_lines,
    line_card,
    log_lines,
    review_arm,
)
from bfcv.pilot.models import keeper_feature_model, tiled_detector
from bfcv.team import fit_global_kmeans
from bfcv.team_review import TeamReviewConfig
from bfcv.tracking import ByteTrackTracker
from bfcv.video import probe, video_root
from bfcv.workspace import code_revision

# (frame, Tracks rows of the kick frame, (n,) uid per row), per kick frame.
EventRows = dict[int, tuple[Tracks, np.ndarray]]


@dataclass(frozen=True)
class HalfPieces:
    """The set pieces of one half; with typed kicks, the goal each attacks (``attacks``)
    and the kick as typed (``typed``), by set piece."""

    pieces: list[Any]
    attacks: dict[str, str]
    typed: dict[str, Any]


@dataclass(frozen=True)
class HalfLabels:
    """One half labelled: the pre-label rows (``team_review.PRELABEL_COLUMNS``), which vote
    set the sides, and the team (``A`` or ``B``) that defends the left goal."""

    table: pd.DataFrame
    side_source: dict[str, Any]
    left: str


@dataclass(frozen=True)
class PrelabelRun:
    """What ``make_prelabels`` wrote: the run card's set-piece entries."""

    set_pieces: list[dict[str, Any]]


def half_set_pieces(
    cfg: TeamReviewConfig,
    match: Path,
    workspace: Path,
    half: Any,
    refined: Any,
    bas: Any,
    eight: Any,
) -> HalfPieces:
    """The set pieces of ``half``: the analyst's typed kicks (at the locked frames when
    ``refined`` holds them, W1), else the dataset's events.

    Raises:
        PilotError: if the typed kicks cannot be read or a kick frame is not locked.
    """
    from bfcv import team_review as tr

    if cfg.kicks is None:
        ball = None
        if isinstance(cfg.corners(half), soccertrack_demo.BallCorners):
            assert half.ball is not None
            ball = soccertrack_labels.load_ball(match / half.ball)
        pieces = soccertrack_demo.set_pieces(bas, eight, half.name, cfg.kinds,
                                             cfg.corners(half), 25.0, ball)  # fmt: skip
        return HalfPieces(pieces, {}, {})
    fps = probe(match / half.video).fps
    try:
        kicked = tr.read_kicks(workspace / cfg.kicks, half.name, fps, cfg.kinds, refined)
    except ValueError as e:
        raise PilotError(str(e)) from e
    typed = tr.typed_kicks(workspace / cfg.kicks, half.name, fps, cfg.kinds)
    return HalfPieces(
        [sp for sp, _ in kicked],
        {sp.set_piece: a for sp, a in kicked},
        {k.set_piece: k for k in typed},
    )


def track_windows(
    frames: Iterable[tuple[int, np.ndarray]],
    windows: Mapping[int, Sequence[int]],
    tracker: Any,
    crop: Any,
    player_class: int,
    on_kick: Callable[[int, np.ndarray], None],
) -> tuple[dict[int, list[np.ndarray]], EventRows]:
    """Each kick's window tracked afresh (``tracker.reset``) as its last frame arrives
    from ``frames`` (ascending, the windows' frames), keeping only the frames a later
    window still needs. ``on_kick(frame, image)`` is called once per kick frame.

    Returns:
        the torso HSV samples per track uid over all windows, and per kick frame its
        tracked rows and their uids (``soccertrack_positions.window_samples``).
    """
    pending = sorted(windows)
    buffer: dict[int, np.ndarray] = {}
    samples: dict[int, list[np.ndarray]] = {}
    event_rows: EventRows = {}
    next_uid = 0
    for frame, image in frames:
        buffer[frame] = image
        while pending and windows[pending[0]][-1] <= frame:
            f = pending.pop(0)
            tracker.reset()
            tracked = [(w, tracker.update(buffer[w], w)) for w in windows[f]]
            own, rows, uids, next_uid = soccertrack_positions.window_samples(
                tracked, buffer, crop, player_class, f, next_uid
            )
            samples |= own
            event_rows[f] = (rows, uids)
            on_kick(f, buffer[f])
            keep_from = windows[pending[0]][0] if pending else frame + 1
            for w in [w for w in buffer if w < keep_from]:
                del buffer[w]
    return samples, event_rows


def label_half(
    cfg: TeamReviewConfig,
    half: str,
    pieces: Sequence[Any],
    event_rows: EventRows,
    label_map: Mapping[int, int],
    image_of: Callable[[int], np.ndarray],
    arm: ToPitch,
    crop: Callable[[np.ndarray, np.ndarray], np.ndarray],
    embed: Callable[[np.ndarray], np.ndarray],
) -> HalfLabels:
    """The pre-labels of one half's kick frames.

    Each player or referee box gets its feet on the pitch (``arm``) and its colour team
    (``label_map`` of its track uid). The player boxes' kit features
    (``embed(stack of crop(image, box))``) find the goalkeepers: the box per frame and
    goal farthest from the half's two team centres (``keepers.tau``, ``thirds_m``). The
    outfield players then vote which team defends which goal (``half_defender``).
    """
    from bfcv import team_feature as tf
    from bfcv import team_review as tr

    table, crops = [], []
    for sp in pieces:
        rows, uids = event_rows[sp.frame]
        d = rows.detections
        image = image_of(sp.frame)
        feet = np.c_[(d.bbox_xyxy_px[:, 0] + d.bbox_xyxy_px[:, 2]) / 2, d.bbox_xyxy_px[:, 3]]
        xy = arm(feet) if len(feet) else np.zeros((0, 2))
        for k in range(len(d)):
            if int(d.class_id[k]) not in (cfg.player_class, cfg.referee_class):
                continue
            table.append({
                "half": half, "set_piece": sp.set_piece, "kind": sp.kind,
                "frame": sp.frame, "box": k, "x1_px": d.bbox_xyxy_px[k, 0],
                "y1_px": d.bbox_xyxy_px[k, 1], "x2_px": d.bbox_xyxy_px[k, 2],
                "y2_px": d.bbox_xyxy_px[k, 3], "score": float(d.score[k]),
                "class_id": int(d.class_id[k]), "x_m": float(xy[k, 0]),
                "y_m": float(xy[k, 1]), "team": label_map.get(int(uids[k]), -1),
            })  # fmt: skip
            if int(d.class_id[k]) == cfg.player_class:
                crops.append(crop(image, d.bbox_xyxy_px[k]))
    t = pd.DataFrame(table)
    players = (t["class_id"] == cfg.player_class).to_numpy()
    off = ~soccertrack_positions.on_pitch(t["x_m"].to_numpy(), t["y_m"].to_numpy(),
                                          cfg.pitch_margin_m)  # fmt: skip
    score = np.full(len(t), -np.inf)
    kmeans = cfg.team.kmeans
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        z = embed(np.stack(crops)).astype(np.float64)
        on = ~off[players]
        centres, _ = tf.team_fit(z[on], kmeans, cosine=True)
        score[np.flatnonzero(players)] = tf.outlier_scores(z, centres, cosine=True)
    score[off] = -np.inf  # a box off the pitch is no goalkeeper candidate
    goal = tr.box_keepers(t["frame"].to_numpy(), t["x_m"].to_numpy(), score,
                          cfg.keepers.tau, cfg.keepers.thirds_m)  # fmt: skip
    goal[~players] = -1
    outfield = t[players & ~off & (goal < 0)][["frame", "kind", "x_m", "y_m", "team"]]
    defender, source = tr.half_defender(outfield, cfg.side_from_takers_m)
    t["label"] = tr.prelabel(t["team"].to_numpy(), goal, defender, t["class_id"].to_numpy(),
                             off, cfg.player_class, cfg.referee_class,
                             role_only=cfg.label_set == "role")  # fmt: skip
    left = "A" if defender.get(0, 0) == 0 else "B"
    return HalfLabels(t[tr.PRELABEL_COLUMNS], source, left)


def set_piece_entries(
    half: str,
    pieces: Sequence[Any],
    typed_kicks: bool,
    attacks: Mapping[str, str],
    typed: Mapping[str, Any],
    drift: Mapping[tuple[str, int], tuple[float, int]],
) -> list[dict[str, Any]]:
    """The run card's entry per set piece: the set piece, with typed kicks the goal it
    attacks and the kick as typed, and the camera drift where it was checked (W4)."""
    entries = []
    for sp in pieces:
        e = {"half": half, **asdict(sp)}
        if typed_kicks:
            e |= {"attacks": attacks[sp.set_piece], "typed_time": typed[sp.set_piece].time,
                  "typed_frame": typed[sp.set_piece].frame}  # fmt: skip
        if (half, sp.frame) in drift:
            e |= {"drift_m": drift[half, sp.frame][0], "drift_marks": drift[half, sp.frame][1]}
        entries.append(e)
    return entries


def make_prelabels(cfg: TeamReviewConfig, workspace: Path, log: Log = progress) -> PrelabelRun:
    """Write the pre-labels (``cfg.prelabels``), the kick frames (``frames/``), the run
    card (``run.json``), with ``label_set: role`` the sides (``cfg.sides``), with a
    marks check the held-out marks (``calibration_marks.csv``), and with a line check
    how far each half's painted lines sit from the calibration (``line_check.json``).

    Raises:
        PilotError: if an input is missing or refused, or the pre-labels exist.
    """
    from bfcv import team_feature as tf
    from bfcv import team_review as tr

    try:
        root = video_root(workspace / ".env")
    except RuntimeError as e:
        raise PilotError(str(e)) from e
    match = root / cfg.match_dir
    out = workspace / cfg.out_dir
    if (workspace / cfg.prelabels).is_file():
        raise PilotError(f"{cfg.prelabels} exists; the pre-labels are written once")
    try:
        arm = review_arm(cfg, root, workspace, out / "calibration_marks.csv", log)
        reference = drift_reference(cfg, root, workspace)
    except ValueError as e:  # CalibrationRefused, or no reference frame
        raise PilotError(str(e)) from e
    drift_check = cfg.marks.drift if cfg.marks is not None else None
    bas = json.loads((match / cfg.events).read_text()) if cfg.events else None
    eight = json.loads((match / cfg.corners_file).read_text()) if cfg.corners_file else None
    tf_cfg, net = keeper_feature_model(cfg.keepers, cfg.device, workspace)
    try:
        tiled = tiled_detector(cfg, workspace)
    except (RuntimeError, FileNotFoundError, ValueError) as e:
        raise PilotError(str(e)) from e
    tracker = ByteTrackTracker(
        tiled, replace(cfg.detector.tracker, frame_rate=cfg.by_track.frame_rate)
    )
    log(f"  runtime: video_reader {cfg.runtime.video_reader}, tile_batch "
        f"{cfg.runtime.tile_batch}, device {cfg.device}")  # fmt: skip
    (out / "frames").mkdir(parents=True, exist_ok=True)
    refined = None
    if cfg.kick_frames is not None:
        refined = tr.load_session_file(workspace / cfg.kick_frames)
        if refined is None:
            raise PilotError(f"no locked kick frames in {cfg.kick_frames}; lock them with "
                             f"`bfcv teams {cfg.name}` first")  # fmt: skip
    parts, listed = [], []
    sides: dict[str, str] = {}  # step 9b: the team the vote puts in the left goal
    side_source: dict[str, dict[str, Any]] = {}  # per half: which vote set it
    drift: dict[tuple[str, int], tuple[float, int]] = {}
    lines: dict[str, dict[str, float]] = {}  # per half, the painted lines' offsets
    start = time.perf_counter()
    for half in cfg.halves:
        if half.gsr is not None:
            labels = json.loads((match / half.gsr).read_text())
            last = soccertrack_positions.gsr_frame_count(labels)
            del labels
        else:
            last = probe(match / half.video).n_frames
        hp = half_set_pieces(cfg, match, workspace, half, refined, bas, eight)
        if not hp.pieces:
            continue
        windows = {sp.frame: cfg.by_track.frames(sp.frame, last) for sp in hp.pieces}
        needed = sorted({w for ws in windows.values() for w in ws})

        def on_kick(frame: int, image: np.ndarray, name: str = half.name) -> None:
            cv2.imwrite(str(workspace / cfg.frame_image(name, frame)), image,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])  # fmt: skip
            if reference is not None and drift_check is not None:
                drift[name, frame] = frame_drift(reference, image, arm, drift_check)

        samples, event_rows = track_windows(
            frame_reader(cfg.runtime.video_reader)(match / half.video, needed, log),
            windows, tracker, cfg.team.crop, cfg.player_class, on_kick,
        )  # fmt: skip
        _, label_map = fit_global_kmeans(samples, cfg.team.kmeans)
        labelled = label_half(
            cfg, half.name, hp.pieces, event_rows, label_map,
            lambda f, name=half.name: cv2.imread(str(workspace / cfg.frame_image(name, f))),
            arm,
            lambda image, box: tf.context_crop(image, box, tf_cfg.crop_hw, tf_cfg.context),
            lambda crops: tf.embed(net, crops, tf_cfg),
        )  # fmt: skip
        side_source[half.name] = labelled.side_source
        sides[half.name] = labelled.left
        parts.append(labelled.table)
        listed += set_piece_entries(half.name, hp.pieces, cfg.kicks is not None, hp.attacks,
                                    hp.typed, drift)  # fmt: skip
        if flagged := drift_flags(half.name, hp.pieces, drift, drift_check):
            log(f"  {half.name}: camera moved or drift unknown at {', '.join(flagged)}; "
                "check the calibration")  # fmt: skip
        if cfg.line_check is not None:
            kick_images = (cv2.imread(str(workspace / cfg.frame_image(half.name, f)))
                           for f in sorted({sp.frame for sp in hp.pieces}))  # fmt: skip
            lines[half.name] = kick_frame_lines(kick_images, arm, cfg.line_check)
            log_lines(half.name, lines[half.name], cfg.line_check, log)
        log(f"  {half.name}: {len(hp.pieces)} set pieces, {len(labelled.table)} boxes, "
            f"labels {labelled.table['label'].value_counts().to_dict()}")  # fmt: skip
    if not parts:
        raise PilotError("no set piece in the match")
    pd.concat(parts, ignore_index=True).to_parquet(workspace / cfg.prelabels, index=False)
    if cfg.label_set == "role":
        (workspace / cfg.sides).write_text(json.dumps(sides, indent=1))
    if lines:
        (out / LINE_CHECK_FILE).write_text(json.dumps(line_card(cfg, workspace, lines), indent=2))
    revision = code_revision()
    (out / "run.json").write_text(json.dumps({
        "config": cfg.name, "commit": revision.commit, "dirty": revision.dirty,
        "set_pieces": listed, "sides": side_source,
        "calibration": calibration_key(cfg, workspace),
        "seconds": round(time.perf_counter() - start, 1),
    }, indent=2))  # fmt: skip
    return PrelabelRun(listed)
