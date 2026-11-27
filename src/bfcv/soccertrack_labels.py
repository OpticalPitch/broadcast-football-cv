"""Phase 1 of the SoccerTrack v2 labelling plan: the labels the dataset already has.

On every ``every``-th MOT frame of each match, the MOT person boxes with the role and side
of their tied GSR track, as pre-labels in the A6 dataset layout (``bfcv.dataset``): a
frozen frame list, the frames as JPEGs, the pre-label boxes and one COCO file per split
for the annotation tool. Phase 2 of the plan adds referees, the ball and ignore regions to
the same frames by hand.

A MOT frame ``m`` is video and GSR frame ``m + 1 + offset`` of the match's MOT half (A5,
step 0 for the ten matches). MOT tracks are tied to GSR tracks once per match by
``tie_tracks`` on their feet taken to the pitch through the released calibration, and
checked by a second tie on their motion alone, where a static calibration error cancels.
Labels are written only if every MOT track is tied, the two ties agree, and every tied
GSR track keeps one role and one side over the frames.

GSR is read to make labels, as the plan allows. Nothing here is a product part.

Frames are 1-based indices into the half video; MOT frames are 0-based indices into the
MOT clip. Boxes are ``(x1, y1, x2, y2)`` in video pixels; pitch positions are metres with
the origin at a pitch corner.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from bfcv.dataset import SPLITS
from bfcv.soccertrack_positions import mot_feet, tie_tracks

# Image pixels (n, 2) to pitch metres (n, 2).
ToPitch = Callable[[np.ndarray], np.ndarray]

# One row per derived box: the pre-label box with where it came from.
DERIVED_COLUMNS = [
    "split", "match", "image", "frame_idx", "mot_frame", "mot_track", "gsr_track", "role",
    "side", "class", "x1_px", "y1_px", "x2_px", "y2_px",
]  # fmt: skip


@dataclass(frozen=True)
class LabelMatch:
    """One match of the label set.

    Attributes:
        match_dir: the match folder under ``VIDEO_LOCAL_DIR``; its name is the match.
        split: ``train``, ``valid`` or ``test``.
        half: the half the MOT clip was cut from.
        offset: MOT frame ``m`` is video and GSR frame ``m + 1 + offset`` of that half.
        video, gsr, mot, intrinsics, homography: files relative to the match folder.
    """

    match_dir: Path
    split: str
    half: str
    offset: int
    video: str
    gsr: str
    mot: str
    intrinsics: str
    homography: str

    @property
    def name(self) -> str:
        return self.match_dir.name

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> LabelMatch:
        m = cls(
            match_dir=Path(d["match_dir"]),
            split=str(d["split"]),
            half=str(d["half"]),
            offset=int(d["offset"]),
            video=str(d["video"]),
            gsr=str(d["gsr"]),
            mot=str(d["mot"]),
            intrinsics=str(d["intrinsics"]),
            homography=str(d["homography"]),
        )
        if m.match_dir.is_absolute() or ".." in m.match_dir.parts or not m.match_dir.parts:
            raise ValueError(f"{m.match_dir}: a match folder lies under VIDEO_LOCAL_DIR")
        if m.split not in SPLITS:
            raise ValueError(f"{m.name}: split must be train, valid or test, got {m.split!r}")
        return m

    def settings(self) -> dict[str, Any]:
        return {
            "match_dir": self.match_dir.as_posix(),
            "split": self.split,
            "half": self.half,
            "offset": self.offset,
            "video": self.video,
            "mot": self.mot,
        }


@dataclass(frozen=True)
class SoccerTrackLabelsConfig:
    """A ``soccertrack_labels:`` run (labelling plan, phase 1).

    Attributes:
        name: config name (file stem).
        matches: the matches and their split.
        every: MOT frames 0, ``every``, ``2 * every``, ... are labelled.
        roles: GSR role to class; GSR objects of other roles are not read.
        classes: class names in category order, the A6 dataset's, so phase 2 adds its
            classes to the same categories.
        ignore_class: the ignore label of phase 2, for the annotation tool; None for none.
        ignore_splits: the splits whose frames may carry it.
        jpeg_quality: quality of the written frames, 1 to 100.
        min_boxes: frames with fewer MOT boxes are counted in the checks.
        min_steps: displacements a pair of tracks needs in common for the tie by motion.
        out_dir: the dataset directory, relative to the repo root.
        results_dir: where ``eval`` writes its results table.
    """

    name: str
    matches: tuple[LabelMatch, ...]
    every: int
    roles: Mapping[str, str]
    classes: tuple[str, ...]
    ignore_class: str | None
    ignore_splits: tuple[str, ...]
    jpeg_quality: int
    min_boxes: int
    min_steps: int
    out_dir: Path
    results_dir: Path

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> SoccerTrackLabelsConfig:
        s = d["soccertrack_labels"]
        ignore = s.get("ignore")
        cfg = cls(
            name=name,
            matches=tuple(LabelMatch.from_dict(m) for m in s["matches"]),
            every=int(s["every"]),
            roles={str(k): str(v) for k, v in s["roles"].items()},
            classes=tuple(str(c) for c in s["classes"]),
            ignore_class=None if ignore is None else str(ignore["name"]),
            ignore_splits=() if ignore is None else tuple(str(x) for x in ignore["splits"]),
            jpeg_quality=int(s["jpeg_quality"]),
            min_boxes=int(s["min_boxes"]),
            min_steps=int(s["min_steps"]),
            out_dir=Path(s["out_dir"]),
            results_dir=Path(s["results_dir"]),
        )
        if cfg.every < 1 or cfg.min_boxes < 0 or cfg.min_steps < 1:
            raise ValueError("soccertrack_labels: every and min_steps at least 1, min_boxes >= 0")
        if not 1 <= cfg.jpeg_quality <= 100:
            raise ValueError("soccertrack_labels.jpeg_quality must be between 1 and 100")
        if len(set(cfg.classes)) != len(cfg.classes) or not cfg.classes:
            raise ValueError("soccertrack_labels.classes must be unique names")
        unknown = sorted(set(cfg.roles.values()) - set(cfg.classes))
        if unknown:
            raise ValueError(f"soccertrack_labels.roles: {unknown} is not one of the classes")
        names = [m.name for m in cfg.matches]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"soccertrack_labels.matches: listed twice: {twice}")
        for split in SPLITS:
            if not any(m.split == split for m in cfg.matches):
                raise ValueError(f"soccertrack_labels.matches: no match in {split}")
        if cfg.ignore_class is not None:
            if cfg.ignore_class in cfg.classes:
                raise ValueError(f"ignore.name: {cfg.ignore_class!r} is one of the classes")
            if not cfg.ignore_splits or set(cfg.ignore_splits) - set(SPLITS):
                raise ValueError("ignore.splits names at least one of train, valid, test")
        return cfg

    @property
    def label_names(self) -> tuple[str, ...]:
        """The labels of the annotation tool: the classes, then the ignore label."""
        return self.classes if self.ignore_class is None else (*self.classes, self.ignore_class)

    @property
    def frames(self) -> Path:
        """The frozen frame list (``bfcv.dataset.FRAME_COLUMNS``)."""
        return self.out_dir / "frames.parquet"

    @property
    def manifest(self) -> Path:
        """Settings the frame list was made with, and the checksums."""
        return self.out_dir / "manifest.json"

    @property
    def prelabel_boxes(self) -> Path:
        """The pre-label boxes (``bfcv.dataset.BOX_COLUMNS`` and ``score``)."""
        return self.out_dir / "prelabels.parquet"

    def prelabels(self, split: str) -> Path:
        """COCO file with the pre-labels of a split, to load into the annotation tool."""
        return self.out_dir / "prelabels" / f"{split}.json"

    @property
    def derived(self) -> Path:
        """Every pre-label box with its MOT and GSR origin, role and side
        (``DERIVED_COLUMNS``): the team or kit classifier's labels."""
        return self.out_dir / "derived.parquet"

    @property
    def checks(self) -> Path:
        """The checks of the label set, per match."""
        return self.out_dir / "checks.json"

    def settings(self) -> dict[str, Any]:
        """What fixes the frame list: one made under other settings is another dataset."""
        return {
            "matches": [m.settings() for m in self.matches],
            "every": self.every,
            "jpeg_quality": self.jpeg_quality,
        }


def mot_frames(mot: pd.DataFrame, every: int) -> list[int]:
    """MOT frames 0, ``every``, ... up to the last MOT frame of the file."""
    return list(range(0, int(mot["mot_frame"].max()) + 1, every))


def motion_ties(feet: pd.DataFrame, gsr: pd.DataFrame, min_steps: int) -> dict[int, int]:
    """MOT track to GSR track by motion alone: Hungarian on the median distance between a
    MOT track's displacement and a GSR track's from one given frame to the next.

    A calibration error that does not change over time cancels in the displacements,
    so this tie does not depend on where on the pitch the calibration is off.

    Args:
        feet: ``frame, mot_track, x_m, y_m`` (``frame`` the GSR frame), every frame given.
        gsr: ``frame, track_id, x_m, y_m``.
        min_steps: displacements a pair needs in common; pairs with fewer are not tied.
    """
    f = feet.pivot_table(index="frame", columns="mot_track", values=["x_m", "y_m"])
    g = gsr.pivot_table(index="frame", columns="track_id", values=["x_m", "y_m"])
    common = f.index.intersection(g.index)
    fx, fy = f["x_m"].loc[common].diff(), f["y_m"].loc[common].diff()
    gx, gy = g["x_m"].loc[common].diff(), g["y_m"].loc[common].diff()
    mot_ids, gsr_ids = list(fx.columns), list(gx.columns)
    cost = np.full((len(mot_ids), len(gsr_ids)), np.inf)
    for i, a in enumerate(mot_ids):
        for j, b in enumerate(gsr_ids):
            d = np.hypot(fx[a] - gx[b], fy[a] - gy[b]).dropna()
            if len(d) >= min_steps:
                cost[i, j] = float(np.median(d))
    rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
    return {
        int(mot_ids[r]): int(gsr_ids[c])
        for r, c in zip(rows, cols, strict=True)
        if np.isfinite(cost[r, c])
    }


@dataclass(frozen=True)
class MatchLabels:
    """The derived boxes of one match and what was checked on the way.

    Attributes:
        boxes: ``DERIVED_COLUMNS`` without ``split``, ``match`` and ``image``, which the
            caller adds.
        checks: numbers of the checks, by name.
        problems: what stops the label set; empty when the match may be written.
    """

    boxes: pd.DataFrame
    checks: dict[str, float]
    problems: list[str]


def match_labels(
    mot: pd.DataFrame,
    gsr: pd.DataFrame,
    frames: Sequence[int],
    offset: int,
    to_pitch: ToPitch,
    roles: Mapping[str, str],
    size_px: tuple[int, int],
    min_boxes: int,
    min_steps: int,
) -> MatchLabels:
    """The MOT boxes of the given MOT frames with the role and side of their tied GSR track.

    Args:
        mot: ``bfcv.soccertrack.load_mot`` boxes of the match.
        gsr: ``GSR_COLUMNS`` of the MOT half, at least on frames ``m + 1 + offset``, of
            the roles in ``roles``.
        frames: the MOT frames to label.
        offset: MOT frame ``m`` is video and GSR frame ``m + 1 + offset``.
        to_pitch: the mapping the tracks are tied by (the released calibration).
        roles: GSR role to class.
        size_px: ``(width, height)`` of the video; boxes are clipped to it.
        min_boxes: frames with fewer MOT boxes are counted.
        min_steps: as ``motion_ties``.
    """
    problems: list[str] = []
    width, height = size_px
    feet = mot_feet(mot, frames)
    feet["frame"] = feet["mot_frame"] + 1 + offset
    xy = to_pitch(feet[["x_px", "y_px"]].to_numpy(float))
    feet = feet.assign(x_m=xy[:, 0], y_m=xy[:, 1])
    own_gsr = gsr[gsr["frame"].isin(set(feet["frame"]))]
    ties = tie_tracks(feet, own_gsr)
    by_motion = motion_ties(feet, own_gsr, min_steps)

    tracks = sorted(int(t) for t in feet["mot_track"].unique())
    untied = [t for t in tracks if t not in ties]
    if untied:
        problems.append(f"MOT tracks not tied to a GSR track: {untied}")
    differ = [t for t in tracks if t in ties and by_motion.get(t) != ties[t]]
    if differ:
        problems.append(f"MOT tracks tied otherwise by motion: {differ}")

    labels = own_gsr[own_gsr["track_id"].isin(set(ties.values()))]
    per_track = labels.groupby("track_id")[["role", "side"]].nunique()
    mixed = sorted(int(t) for t in per_track.index[(per_track > 1).any(axis=1)])
    if mixed:
        problems.append(f"GSR tracks with more than one role or side: {mixed}")
    first = labels.groupby("track_id")[["role", "side"]].first()

    own = mot[mot["mot_frame"].isin(set(frames))].copy()
    own["gsr_track"] = own["track_id"].map(ties)
    own = own.dropna(subset=["gsr_track"]).astype({"gsr_track": np.int64})
    own["role"] = own["gsr_track"].map(first["role"])
    own["side"] = own["gsr_track"].map(first["side"])
    coords = own[["x1_px", "y1_px", "x2_px", "y2_px"]].to_numpy(float)
    clipped = coords.copy()
    clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(0, width)
    clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(0, height)
    kept = (clipped[:, 2] > clipped[:, 0]) & (clipped[:, 3] > clipped[:, 1])
    n_clipped = int(((clipped != coords).any(axis=1) & kept).sum())
    boxes = pd.DataFrame(
        {
            "frame_idx": own["mot_frame"].to_numpy() + 1 + offset,
            "mot_frame": own["mot_frame"].to_numpy(),
            "mot_track": own["track_id"].to_numpy(),
            "gsr_track": own["gsr_track"].to_numpy(),
            "role": own["role"].astype(str).to_numpy(),
            "side": own["side"].astype(str).to_numpy(),
            "class": own["role"].map(roles).astype(str).to_numpy(),
            "x1_px": clipped[:, 0],
            "y1_px": clipped[:, 1],
            "x2_px": clipped[:, 2],
            "y2_px": clipped[:, 3],
        }
    )[kept].reset_index(drop=True)

    merged = feet.assign(gsr_track=feet["mot_track"].map(ties)).merge(
        own_gsr[["frame", "track_id", "x_m", "y_m"]].rename(columns={"track_id": "gsr_track"}),
        on=["frame", "gsr_track"],
        suffixes=("", "_gsr"),
    )
    merged["d"] = np.hypot(merged["x_m"] - merged["x_m_gsr"], merged["y_m"] - merged["y_m_gsr"])
    per_tie = merged.groupby("mot_track")["d"].median()
    counts = mot[mot["mot_frame"].isin(set(frames))].groupby("mot_frame").size()
    counts = counts.reindex(list(frames), fill_value=0)
    per_frame = boxes.groupby(["mot_frame", "class"]).size().unstack(fill_value=0)
    checks: dict[str, float] = {
        "frames": float(len(frames)),
        "boxes": float(len(boxes)),
        "mot_tracks": float(len(tracks)),
        "tied": float(len(tracks) - len(untied)),
        "tied_share": float((len(tracks) - len(untied)) / max(len(tracks), 1)),
        "motion_agree": float(len(tracks) - len(untied) - len(differ)),
        "tie_median_m": float(merged["d"].median()) if len(merged) else float("nan"),
        "tie_median_m_worst_track": float(per_tie.max()) if len(per_tie) else float("nan"),
        "frames_under_min_boxes": float((counts < min_boxes).sum()),
        "boxes_clipped": float(n_clipped),
        "boxes_dropped": float((~kept).sum()),
    }
    for name in sorted(set(roles.values())):
        checks[f"boxes_{name}"] = float((boxes["class"] == name).sum())
        if name in per_frame:
            checks[f"{name}_per_frame_min"] = float(per_frame[name].min())
            checks[f"{name}_per_frame_max"] = float(per_frame[name].max())
    for side in sorted(set(boxes["side"])):
        checks[f"boxes_side_{side}"] = float((boxes["side"] == side).sum())
    return MatchLabels(boxes, checks, problems)


def attach_attributes(
    coco: Mapping[str, Any], boxes: pd.DataFrame, columns: Sequence[str]
) -> dict[str, Any]:
    """The COCO dict of ``bfcv.dataset.coco_dict`` with each annotation given an
    ``attributes`` dict of the named columns, which CVAT reads as attributes.

    ``boxes`` must be in the order ``coco_dict`` wrote them: grouped by image in the
    order of the frame list, file order inside an image.
    """
    annotations = coco["annotations"]
    if len(annotations) != len(boxes):
        raise ValueError(f"{len(annotations)} annotations against {len(boxes)} boxes")
    rows = boxes[list(columns)].to_dict("records")
    out = dict(coco)
    out["annotations"] = [
        {**a, "attributes": {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}}
        for a, r in zip(annotations, rows, strict=True)
    ]
    return out
