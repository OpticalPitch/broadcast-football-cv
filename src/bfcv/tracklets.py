"""Roadmap B2: offline tracklet association at set pieces.

ByteTrack follows players frame by frame and loses them where they bunch up: in the box
at a set piece, a track ends at an occlusion and the player comes back under a new id,
or not at all for a while. The report is made after the match, so the whole window is
known when the tracks are joined. ``associate`` links each tracklet to the one that
starts after it ends, where a player could have run from the one end to the other start
in the gap (after the idea of GTATrack, the SoccerTrack Challenge 2025 winner, arXiv
2602.00484; its code and licence were not found, so this is own code). ``fill_gaps``
then puts the linked player on the straight line between the two ends for the frames in
between.

Scored against GSR's tracks on the pitch (``score_rows``): per window and GSR player, how
many own ids carry it (1.0 is perfect; scorecard S4) and how many of its frames have an
own position within ``max_match_m`` (coverage, the S2 side).

Frames are 1-based video frames; pitch positions are metres, origin at a corner.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bfcv.soccertrack_positions import match_frame
from bfcv.tiling import TileConfig
from bfcv.tracking import ByteTrackConfig

# One row per own box: the window it belongs to, the frame, the tracker's id (-1 for none),
# the box and its foot on the pitch.
TRACK_COLUMNS = [
    "window", "frame", "track_id", "score", "x1_px", "y1_px", "x2_px", "y2_px", "x_m", "y_m",
]  # fmt: skip
VARIANTS = ("bytetrack", "associated", "filled")


@dataclass(frozen=True)
class Association:
    """How tracklets are joined.

    Attributes:
        max_gap_s: the longest gap between a tracklet's last frame and the next one's
            first frame that may be bridged.
        max_speed_mps: how fast a player may have run through the gap.
        radius_m: added to the distance a player can cover, for foot and calibration
            error.
        min_frames: tracklets with fewer boxes are left out (detector noise).
    """

    max_gap_s: float
    max_speed_mps: float
    radius_m: float
    min_frames: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Association:
        cfg = cls(
            max_gap_s=float(d["max_gap_s"]),
            max_speed_mps=float(d["max_speed_mps"]),
            radius_m=float(d["radius_m"]),
            min_frames=int(d["min_frames"]),
        )
        if not (cfg.max_gap_s > 0 and cfg.max_speed_mps > 0 and cfg.radius_m >= 0):
            raise ValueError("tracklets.association: max_gap_s, max_speed_mps over 0")
        if cfg.min_frames < 1:
            raise ValueError("tracklets.association.min_frames: at least 1")
        return cfg


def associate(tracks: pd.DataFrame, fps: float, cfg: Association) -> dict[int, int]:
    """``track_id`` to a player id for one window's ``TRACK_COLUMNS`` rows (ids of -1 and
    tracklets under ``min_frames`` left out).

    Every pair (a, b) with b starting after a ends, within ``max_gap_s``, and b's first
    position within ``max_speed_mps * gap + radius_m`` of a's last is a candidate; they
    are taken greedily, closest relative to that reach first, each tracklet with at most
    one successor and one predecessor. A chain of linked tracklets is one player.
    """
    t = tracks[tracks["track_id"] >= 0]
    sizes = t.groupby("track_id").size()
    keep = sizes[sizes >= cfg.min_frames].index
    t = t[t["track_id"].isin(keep)].sort_values(["track_id", "frame"])
    if t.empty:
        return {}
    first = t.groupby("track_id").first()
    last = t.groupby("track_id").last()
    ids = list(first.index)
    candidates = []
    for a in ids:
        for b in ids:
            gap = (first.at[b, "frame"] - last.at[a, "frame"]) / fps
            if a == b or gap <= 0 or gap > cfg.max_gap_s:
                continue
            reach = cfg.max_speed_mps * gap + cfg.radius_m
            d = float(
                np.hypot(
                    first.at[b, "x_m"] - last.at[a, "x_m"], first.at[b, "y_m"] - last.at[a, "y_m"]
                )
            )
            if d <= reach:
                candidates.append((d / reach, int(a), int(b)))
    successor: dict[int, int] = {}
    predecessor: dict[int, int] = {}
    for _, a, b in sorted(candidates):
        if a in successor or b in predecessor:
            continue
        successor[a] = b
        predecessor[b] = a
    player: dict[int, int] = {}
    for a in ids:
        if a in predecessor:
            continue
        chain, node = int(a), int(a)
        while True:
            player[node] = chain
            if node not in successor:
                break
            node = successor[node]
    return player


def fill_gaps(rows: pd.DataFrame, frames: Sequence[int]) -> pd.DataFrame:
    """One window's rows with a ``player`` column, plus a row on the straight line
    between the two ends for each of ``frames`` a player misses inside its own span
    (``interpolated`` True, no box)."""
    out = [rows.assign(interpolated=False)]
    wanted = np.asarray(sorted(frames))
    for pid, g in rows.groupby("player"):
        g = g.sort_values("frame")
        have = g["frame"].to_numpy()
        missing = wanted[(wanted > have[0]) & (wanted < have[-1]) & ~np.isin(wanted, have)]
        if not len(missing):
            continue
        x = np.interp(missing, have, g["x_m"].to_numpy(float))
        y = np.interp(missing, have, g["y_m"].to_numpy(float))
        out.append(
            pd.DataFrame(
                {
                    "window": g["window"].iloc[0],
                    "frame": missing,
                    "track_id": -1,
                    "player": pid,
                    "x_m": x,
                    "y_m": y,
                    "interpolated": True,
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def variants(
    tracks: pd.DataFrame, frames: Mapping[str, Sequence[int]], fps: float, cfg: Association
) -> dict[str, pd.DataFrame]:
    """The three variants of every window, each as rows with a ``player`` id:
    ``bytetrack`` (the tracker's ids), ``associated`` (linked), ``filled`` (linked, gaps
    filled). ``frames``: per window, the frames it was run on."""
    out: dict[str, list[pd.DataFrame]] = {v: [] for v in VARIANTS}
    for window, g in tracks.groupby("window", sort=True):
        g = g[g["track_id"] >= 0]
        out["bytetrack"].append(g.assign(player=g["track_id"]))
        linked = associate(g, fps, cfg)
        a = g[g["track_id"].isin(list(linked))]
        a = a.assign(player=a["track_id"].map(linked))
        out["associated"].append(a)
        out["filled"].append(fill_gaps(a, frames[str(window)]))
    return {v: pd.concat(parts, ignore_index=True) for v, parts in out.items() if parts}


def frame_matches(own: pd.DataFrame, gsr: pd.DataFrame, max_match_m: float) -> pd.DataFrame:
    """One row per GSR player and frame: ``gsr``'s columns plus ``player``, the own id
    whose position is matched to it within ``max_match_m`` (one-to-one per frame,
    Hungarian), or -1. ``own``: rows with ``window, frame, player, x_m, y_m``; ``gsr``:
    rows with ``window, frame, track_id, x_m, y_m``."""
    parts = []
    own_by = {k: g for k, g in own.groupby(["window", "frame"], sort=False)}
    for key, g in gsr.groupby(["window", "frame"], sort=True):
        o = own_by.get(key, own.iloc[:0])
        pairs = match_frame(
            o[["x_m", "y_m"]].to_numpy(float), g[["x_m", "y_m"]].to_numpy(float), max_match_m
        )
        player = np.full(len(g), -1, dtype=np.int64)
        for i, j, _ in pairs:
            player[j] = int(o["player"].iloc[i])
        parts.append(g.assign(player=player))
    if not parts:
        return gsr.assign(player=pd.Series(dtype=np.int64))
    return pd.concat(parts, ignore_index=True)


def score_rows(matches: pd.DataFrame) -> pd.DataFrame:
    """Per window and GSR player (``frame_matches`` rows): its frames, the frames an own
    position covers, the own ids that carry it and the switches between them."""
    out = []
    for (window, tid), h in matches.groupby(["window", "track_id"], sort=True):
        matched = h[h["player"] >= 0]
        seq = matched.sort_values("frame")["player"].to_numpy()
        out.append(
            {
                "window": window,
                "gsr_track": int(tid),
                "frames": len(h),
                "covered": len(matched),
                "ids": int(matched["player"].nunique()),
                "switches": int((seq[1:] != seq[:-1]).sum()) if len(seq) > 1 else 0,
            }
        )
    return pd.DataFrame(
        out, columns=["window", "gsr_track", "frames", "covered", "ids", "switches"]
    )


def summary(scores: pd.DataFrame) -> dict[str, float]:
    """Coverage over all GSR player frames, own ids per covered GSR player (S4) and id
    switches per GSR player."""
    covered = scores[scores["covered"] > 0]
    return {
        "coverage": float(scores["covered"].sum() / max(scores["frames"].sum(), 1)),
        "ids_per_player": float(covered["ids"].mean()) if len(covered) else float("nan"),
        "switches_per_player": float(scores["switches"].mean()) if len(scores) else float("nan"),
    }


@dataclass(frozen=True)
class TrackletsConfig:
    """A ``tracklets:`` run (roadmap B2) on one SoccerTrack v2 match.

    Attributes:
        name: config name.
        match_dir: the match folder under ``VIDEO_LOCAL_DIR``.
        halves: per half name, its video and GSR file (relative to the match folder).
        events: the 12-class events file; its free kicks are the windows.
        before_s, after_s: a window runs from this long before the kick to this long after.
        every: every this many frames are run.
        pipeline_config: the pipeline config whose RF-DETR detector is used (T2).
        device: torch device of the detector.
        tiles: the tiling of the panorama.
        player_class: the class id of players (goalkeepers merged into them).
        calibration: ``intrinsics``, ``homography``, ``keypoints`` and ``smoothing`` of
            the keypoints arm, relative to the match folder.
        bytetrack: the tracker's settings (its ``frame_rate`` the rate after ``every``).
        association: how tracklets are joined.
        max_match_m: an own position this close to a GSR player covers it.
        out_dir: outputs, relative to the repo root.
        results_dir: directory of the eval results tables.
    """

    name: str
    match_dir: Path
    halves: tuple[tuple[str, str, str], ...]
    events: str
    before_s: float
    after_s: float
    every: int
    pipeline_config: Path
    device: str
    tiles: TileConfig
    player_class: int
    calibration: Mapping[str, Any]
    bytetrack: ByteTrackConfig
    association: Association
    max_match_m: float
    out_dir: Path
    results_dir: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> TrackletsConfig:
        s, score = d["tracklets"], d["score"]
        cfg = cls(
            name=name,
            match_dir=Path(s["match_dir"]),
            halves=tuple((str(h["name"]), str(h["video"]), str(h["gsr"])) for h in s["halves"]),
            events=str(s["events"]),
            before_s=float(s["window"]["before_s"]),
            after_s=float(s["window"]["after_s"]),
            every=int(s["every"]),
            pipeline_config=Path(s["pipeline_config"]),
            device=str(s["device"]),
            tiles=TileConfig.from_dict(s["tiles"]),
            player_class=int(s["player_class"]),
            calibration=dict(s["calibration"]),
            bytetrack=ByteTrackConfig.from_dict(s["bytetrack"]),
            association=Association.from_dict(s["association"]),
            max_match_m=float(score["max_match_m"]),
            out_dir=Path(s["out_dir"]),
            results_dir=Path(score["results_dir"]),
        )
        if not cfg.halves:
            raise ValueError("tracklets.halves: at least one")
        if cfg.before_s < 0 or cfg.after_s <= 0 or cfg.every < 1:
            raise ValueError("tracklets: window before_s at least 0, after_s over 0, every >= 1")
        if not cfg.max_match_m > 0:
            raise ValueError("score.max_match_m: over 0")
        return cfg

    @property
    def detections(self) -> Path:
        return self.out_dir / "detections.parquet"

    @property
    def windows(self) -> Path:
        return self.out_dir / "windows.json"
