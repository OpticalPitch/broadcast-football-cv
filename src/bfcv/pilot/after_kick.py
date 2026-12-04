"""Roadmap B5, second step: each set piece near the box from its kick to
``after_kick.seconds`` later.

T2 on tiles finds the players (cached per set piece, named by a hash of what makes the
boxes), ByteTrack tracks them, roadmap B2's linking joins the tracklets (W5: by team and
kit), the feet go onto the pitch by the review's calibration, and the team checked at the
kick is carried along each track. ``pitch_tracks`` and ``follow_set_piece`` work on
cached boxes alone; ``detect_boxes`` runs the detector.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv import tracklets
from bfcv.frame_reader import frame_reader
from bfcv.interfaces import Detections
from bfcv.pilot import Log, progress
from bfcv.pilot.camera import ToPitch, review_arm
from bfcv.pilot.models import keeper_feature_model, tiled_detector
from bfcv.pilot_report import PilotReportConfig
from bfcv.team_review import TeamReviewConfig
from bfcv.tracking import ByteTrackTracker
from bfcv.video import video_fingerprint, video_root

Key = tuple[str, str]  # (half, set piece)
# Per set piece: the checked players at the kick, the team taking it, the goal attacked.
Checked = tuple[pd.DataFrame, str, str]
BOX_COLUMNS = ["frame", "score", "class_id", "x1_px", "y1_px", "x2_px", "y2_px"]
CACHE_VERSION = "after_kick_v3"  # v2 W2: seam merge, balanced tiles; v3: video fingerprint


class Replay:
    """``Detector`` over boxes found before: the rows of one frame from a cache."""

    def __init__(self, rows: Mapping[int, pd.DataFrame]) -> None:
        self._rows = rows

    def detect(self, image: np.ndarray, frame_idx: int) -> Detections:
        g = self._rows.get(frame_idx)
        n = 0 if g is None else len(g)
        return Detections(
            frame_idx=np.full(n, frame_idx, dtype=np.int64),
            bbox_xyxy_px=np.zeros((0, 4))
            if g is None
            else g[["x1_px", "y1_px", "x2_px", "y2_px"]].to_numpy(float),
            score=np.zeros(0) if g is None else g["score"].to_numpy(float),
            class_id=np.zeros(0, dtype=np.int64) if g is None else g["class_id"].to_numpy(),
        )


def plan_frames(
    near_rows: Sequence[Mapping[str, Any]], fps: float, seconds: float, every: int
) -> dict[Key, list[int]]:
    """Per set piece, the frames from its kick to ``seconds`` later, every ``every``."""
    span = int(round(seconds * fps))
    return {
        (r["half"], r["set_piece"]): list(range(r["frame"], r["frame"] + span + 1, every))
        for r in near_rows
    }


def cache_paths(
    planned: Mapping[Key, list[int]],
    videos: Mapping[str, Path],
    review: TeamReviewConfig,
    kits: bool,
    cache: Path,
) -> dict[Key, Path]:
    """Per set piece, its box cache: named by a hash of what makes the boxes (video, by
    name, size and content at both ends; frames, tiles, detector, player class, kit
    model), so a change to any of them is never served from an old file.

    Raises:
        FileNotFoundError: if a video is missing.
    """
    from bfcv.pilot_report import content_key

    paths = {}
    fingerprints = {half: video_fingerprint(path) for half, path in videos.items()}
    for key, frames in planned.items():
        made_by = {
            "version": CACHE_VERSION,
            "video": fingerprints[key[0]], "frames": frames, "tiles": asdict(review.tiles),
            "detector": asdict(review.detector), "player_class": review.player_class,
            "kits": review.keepers.sha256 if kits else None,
        }  # fmt: skip
        if review.runtime.tile_batch != 1:  # bit-identical on MPS, unchecked elsewhere
            made_by["tile_batch"] = review.runtime.tile_batch
        paths[key] = cache / f"{key[0]}_{key[1]}_{content_key(made_by)}.parquet"
    return paths


def detect_boxes(
    todo: Sequence[Key],
    planned: Mapping[Key, list[int]],
    videos: Mapping[str, Path],
    review: TeamReviewConfig,
    kits: bool,
    paths: Mapping[Key, Path],
    workspace: Path,
    log: Log = progress,
) -> dict[Key, pd.DataFrame]:
    """The player boxes (``BOX_COLUMNS``, with ``kits`` also ``f0..`` the learned kit
    feature) of the ``todo`` set pieces on their planned frames, each written to its
    cache path.

    Raises:
        RuntimeError: if the detector or the kit model cannot be loaded.
    """
    from bfcv import team_feature as tf

    tf_cfg, net = None, None
    try:
        tiled = tiled_detector(review, workspace)
        if kits:
            tf_cfg, net = keeper_feature_model(review.keepers, review.device, workspace)
    except (FileNotFoundError, ValueError) as e:
        raise RuntimeError(f"no detector for the seconds after the kick: {e}") from e
    feature_cols = [] if tf_cfg is None else [f"f{i}" for i in range(tf_cfg.dim)]
    detections: dict[Key, pd.DataFrame] = {}
    for half, video in videos.items():
        mine = {k: set(planned[k]) for k in todo if k[0] == half}
        if not mine:
            continue
        got: dict[Key, list] = {k: [] for k in mine}
        start = time.perf_counter()
        wanted = sorted(set().union(*mine.values()))
        for frame, image in frame_reader(review.runtime.video_reader)(video, wanted, log):
            found = tiled.detect(image, frame)
            keep = found.class_id == review.player_class
            boxes = found.bbox_xyxy_px[keep]
            scores = found.score[keep]
            z = np.zeros((len(boxes), 0))
            if tf_cfg is not None and len(boxes):
                crops = np.stack([tf.context_crop(image, b, tf_cfg.crop_hw, tf_cfg.context)
                                  for b in boxes])  # fmt: skip
                z = tf.embed(net, crops, tf_cfg).astype(np.float64)
            for k, fs in mine.items():
                if frame in fs:
                    got[k] += [(frame, float(sc), review.player_class, *map(float, b),
                                *map(float, zz))
                               for b, sc, zz in zip(boxes, scores, z, strict=True)]  # fmt: skip
        for k, rows in got.items():
            df = pd.DataFrame(rows, columns=[*BOX_COLUMNS, *feature_cols])
            df.to_parquet(paths[k], index=False)
            detections[k] = df
        log(f"  after the kick, {half}: {len(mine)} set pieces in "
            f"{time.perf_counter() - start:.0f} s")  # fmt: skip
    return detections


def pitch_tracks(
    det: pd.DataFrame, frames: Sequence[int], arm: ToPitch, bytetrack: Any
) -> pd.DataFrame:
    """ByteTrack over one set piece's cached boxes, the feet of each tracked box on the
    pitch: ``window, frame, track_id, x1_px .. y2_px, x_m, y_m`` (empty if none)."""
    tracker = ByteTrackTracker(
        Replay({int(f): g for f, g in det.groupby("frame")}),  # type: ignore[arg-type]
        bytetrack,
    )
    blank = np.zeros((1, 1, 3), dtype=np.uint8)
    parts = []
    for frame in frames:
        t = tracker.update(blank, frame)
        if not len(t.detections):
            continue
        b = t.detections.bbox_xyxy_px
        xy = arm(np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]]))
        parts.append(pd.DataFrame({
            "window": "w", "frame": frame, "track_id": t.track_id,
            "x1_px": b[:, 0], "y1_px": b[:, 1], "x2_px": b[:, 2], "y2_px": b[:, 3],
            "x_m": xy[:, 0], "y_m": xy[:, 1],
        }))  # fmt: skip
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def follow_set_piece(
    cfg: PilotReportConfig,
    row: Mapping[str, Any],
    tracks: pd.DataFrame,
    det: pd.DataFrame,
    checked: Checked,
    fps: float,
) -> Any:
    """One set piece after its kick (``pilot_report.AfterKick``) from its pitch tracks.

    The tracklets are linked (with kit features when ``appearance_weight`` is over 0;
    never across the teams checked at the kick), each linked player takes the team of
    its box at the kick, and the control curve runs on the players so carried. With
    ``after_kick.velocity`` the players move; a corner's ball flies from its flag.

    Players the analyst added at the kick (``added``) have no track: they are left out of
    the teams carried onto tracks and of ``tracked_share``, which describes what the
    detector followed. The kick spot still reads every checked player."""
    from bfcv import pilot_report as pr

    ak = cfg.after_kick
    assert ak is not None
    players, taking, goal = checked
    detected = players[~players["added"].to_numpy(bool)] if "added" in players else players
    if tracks.empty:
        return pr.after_kick(
            pr.window_objects(pd.DataFrame(columns=["frame", "player", "x_m", "y_m"]), {},
                              taking),
            goal, row["frame"], fps, cfg.pitch_control, ak, cfg.display_grid_m, cfg.levels,
            cfg.marked_within_m, 0.0,
        )  # fmt: skip
    features = None
    if ak.association.appearance_weight > 0:
        cols = [c for c in det.columns if c.startswith("f") and c[1:].isdigit()]
        z = pr.box_features(tracks, det, cols)
        tracks = tracks.assign(**{c: z[:, i] for i, c in enumerate(cols)})
        features = tracklets.tracklet_features(tracks, cols)
    kick = tracks[tracks["frame"] == row["frame"]]
    kick_teams = pr.track_teams(kick, detected, ak.min_iou)
    linked = tracklets.associate(tracks, fps, ak.association, kick_teams, features)
    tracks = tracks[tracks["track_id"].isin(list(linked))]
    tracks = tracks.assign(player=tracks["track_id"].map(linked))
    teams = pr.carry_teams(tracks[tracks["frame"] == row["frame"]], detected, ak.min_iou)
    share = len(teams) / max(len(detected), 1)
    objects = pr.window_objects(tracks, teams, taking)
    if ak.velocity is not None:
        objects = pr.with_velocities(objects, fps, ak.velocity)
    kick_xy = pr.kick_spot(pr.kick_objects(players, taking), goal, row["kind"])
    return pr.after_kick(objects, goal, row["frame"], fps, cfg.pitch_control, ak,
                         cfg.display_grid_m, cfg.levels, cfg.marked_within_m, share,
                         kick_xy)  # fmt: skip


def after_kick_all(
    cfg: PilotReportConfig,
    review: TeamReviewConfig,
    videos: Mapping[str, Path],
    fps: float,
    near_rows: Sequence[Mapping[str, Any]],
    checked: Mapping[Key, Checked],
    cache: Path,
    workspace: Path,
    log: Log = progress,
) -> dict[Key, Any]:
    """Every set piece of ``near_rows`` after its kick; the boxes from the cache where
    there, else detected; each curve also written to ``cache``.

    Raises:
        RuntimeError: if boxes must be found and the detector cannot be loaded.
        soccertrack_calibration.CalibrationRefused: if the review's calibration is.
    """
    ak = cfg.after_kick
    assert ak is not None
    cache.mkdir(parents=True, exist_ok=True)
    planned = plan_frames(near_rows, fps, ak.seconds, ak.every)
    kits = ak.association.appearance_weight > 0
    paths = cache_paths(planned, videos, review, kits, cache)
    detections = {k: pd.read_parquet(p) for k, p in paths.items() if p.is_file()}
    if todo := [k for k in planned if k not in detections]:
        detections |= detect_boxes(todo, planned, videos, review, kits, paths, workspace, log)
    arm = review_arm(review, video_root(workspace / ".env"), workspace, log=log)
    out: dict[Key, Any] = {}
    for r in near_rows:
        key = (r["half"], r["set_piece"])
        det = detections[key]
        tracks = pitch_tracks(det, planned[key], arm, ak.bytetrack)
        out[key] = follow_set_piece(cfg, r, tracks, det, checked[key], fps)
        if not tracks.empty:
            out[key].curve.to_csv(cache / f"{key[0]}_{key[1]}_curve.csv", index=False)
    return out
