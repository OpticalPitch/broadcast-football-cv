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

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from bfcv.dataset import SPLITS, even_cut, label_changes
from bfcv.soccertrack_positions import CENTRE_M, mot_feet, tie_tracks
from bfcv.soccertrack_seeds import DetectorSeeds

# Image pixels (n, 2) to pitch metres (n, 2).
ToPitch = Callable[[np.ndarray], np.ndarray]

# One row per ball seed: the box and the ball position (corner origin) it comes from.
SEED_COLUMNS = [
    "split", "match", "image", "frame_idx", "ball_x_m", "ball_y_m", "status", "class",
    "x1_px", "y1_px", "x2_px", "y2_px",
]  # fmt: skip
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
class BallSeeds:
    """Ball seeds for phase 2: the dataset's ball position taken into the image.

    Attributes:
        file: the ball file of a half, relative to the match folder, with ``{match}`` and
            ``{half}`` in it.
        size_ratio: side of the seed box over the median height of the MOT boxes nearest
            to it (a ball of 0.22 m against players of about 1.75 m).
        nearest: how many MOT boxes set that height.
        min_px: the smallest side of a seed box.
    """

    file: str
    size_ratio: float
    nearest: int
    min_px: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BallSeeds:
        b = cls(str(d["file"]), float(d["size_ratio"]), int(d["nearest"]), float(d["min_px"]))
        if b.size_ratio <= 0 or b.nearest < 1 or b.min_px < 1:
            raise ValueError("ball: size_ratio over 0, nearest and min_px at least 1")
        return b


PILOT_CUTS = ("even", "run")


@dataclass(frozen=True)
class Pilot:
    """A phase 2 pilot: ``frames`` of one match's labelled frames.

    Attributes:
        name: the pilot's folder under the dataset directory and its eval variant.
        match: the match.
        frames: how many of its frames.
        cut: ``even``, an even cut of the match's frames (``seed``), or ``run``, the
            consecutive labelled frames from ``start_frame`` on.
        seed: seed of the even cut.
        start_frame: 1-based video frame of a labelled frame, where a run starts.
        detector_seeds: the pilot's own detector seeds, in place of the config's for its
            frames (the test tasks seeded by the R3 detector); None for the config's.
    """

    name: str
    match: str
    frames: int
    cut: str = "even"
    seed: int = 0
    start_frame: int | None = None
    detector_seeds: DetectorSeeds | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Pilot:
        start = d.get("start_frame")
        own = d.get("detector_seeds")
        pilot = cls(
            name=str(d.get("name", "pilot")),
            match=str(d["match"]),
            frames=int(d["frames"]),
            cut=str(d.get("cut", "even")),
            seed=int(d.get("seed", 0)),
            start_frame=None if start is None else int(start),
            detector_seeds=None if own is None else DetectorSeeds.from_dict(own),
        )
        if pilot.frames < 1:
            raise ValueError("pilot.frames must be at least 1")
        if pilot.cut not in PILOT_CUTS:
            raise ValueError(f"pilot.cut must be one of {PILOT_CUTS}")
        if (pilot.cut == "run") != (pilot.start_frame is not None):
            raise ValueError("pilot.start_frame is set for a run and only for a run")
        if not re.fullmatch(r"[a-z0-9_]+", pilot.name):
            raise ValueError("pilot.name: lower-case letters, digits and _ only")
        return pilot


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
        ball: ball seeds among the pre-labels (phase 2), None for none.
        detector_seeds: referee seeds and moved ball seeds from a
            ``soccertrack_seeds`` run (phase 2), None for none.
        pilots: the phase 2 pilots (a ``pilots`` list, or one ``pilot``).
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
    ball: BallSeeds | None = None
    detector_seeds: DetectorSeeds | None = None
    pilots: tuple[Pilot, ...] = ()

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> SoccerTrackLabelsConfig:
        s = d["soccertrack_labels"]
        ignore = s.get("ignore")
        if s.get("pilot") is not None and s.get("pilots") is not None:
            raise ValueError("soccertrack_labels: pilot or pilots, not both")
        pilots = s.get("pilots") or ([] if s.get("pilot") is None else [s["pilot"]])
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
            ball=None if s.get("ball") is None else BallSeeds.from_dict(s["ball"]),
            detector_seeds=(
                None
                if s.get("detector_seeds") is None
                else DetectorSeeds.from_dict(s["detector_seeds"])
            ),
            pilots=tuple(Pilot.from_dict(p) for p in pilots),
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
        if cfg.detector_seeds is not None and (cfg.ball is None or "referee" not in cfg.classes):
            raise ValueError("detector_seeds need the ball section and a class named referee")
        if cfg.ball is not None and "ball" not in cfg.classes:
            raise ValueError("soccertrack_labels: ball seeds need a class named ball")
        for pilot in cfg.pilots:
            if pilot.match not in names:
                raise ValueError(f"pilot.match: {pilot.match} is not one of the matches")
        pilot_names = [p.name for p in cfg.pilots]
        if len(set(pilot_names)) != len(pilot_names):
            raise ValueError(f"soccertrack_labels.pilots: names twice in {pilot_names}")
        reserved = {"prelabels", "pseudo", "audit", "ignore", *SPLITS}
        if reserved & set(pilot_names):
            raise ValueError(f"pilot.name: {sorted(reserved & set(pilot_names))} is reserved")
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
    def ball_seeds(self) -> Path:
        """The ball seeds with the ball position they come from (``SEED_COLUMNS``)."""
        return self.out_dir / "ball_seeds.parquet"

    def pilot_dir(self, pilot: Pilot) -> Path:
        """A pilot: ``images/`` to upload, ``prelabels.json`` for them, and where the
        export of the corrected pilot is expected, ``corrected.json``."""
        return self.out_dir / pilot.name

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


def load_ball(path: Path) -> pd.DataFrame:
    """A half's ball file as ``frame_idx, ball_x_m, ball_y_m, status``, one row per video
    frame, positions moved to the corner origin (the file has the centre origin, as GSR).

    Raises:
        ValueError: if the file says its y is flipped, or its rows are not frames 1 to n.
    """
    with np.load(path, allow_pickle=False) as z:
        if bool(z["y_flipped"]):
            raise ValueError(f"{path}: y is flipped; GSR's y is not")
        frame = np.asarray(z["frame"], dtype=np.int64)
        if not np.array_equal(frame, np.arange(1, len(frame) + 1)):
            raise ValueError(f"{path}: rows are not video frames 1 to {len(frame)}")
        return pd.DataFrame(
            {
                "frame_idx": frame,
                "ball_x_m": np.asarray(z["x"], dtype=np.float64) + CENTRE_M[0],
                "ball_y_m": np.asarray(z["y"], dtype=np.float64) + CENTRE_M[1],
                "status": np.asarray(z["status"], dtype=np.int64),
            }
        )


def ball_seed_boxes(
    ball: pd.DataFrame,
    persons: pd.DataFrame,
    to_video: Callable[[np.ndarray], np.ndarray],
    seeds: BallSeeds,
    size_px: tuple[int, int],
) -> pd.DataFrame:
    """One seed box per frame of ``persons`` where the ball's position falls in the image.

    The box is square, its bottom centre at the ball's position taken into the image (right
    for a ball on the ground, off for one in the air), its side ``seeds.size_ratio`` times
    the median height of the ``seeds.nearest`` person boxes with the nearest feet, at
    least ``seeds.min_px``, clipped to the image.

    Args:
        ball: ``load_ball`` rows.
        persons: the frame's person boxes: ``frame_idx`` and pixel corners.
        to_video: (n, 2) pitch metres (corner origin) to (n, 2) video pixels.
        size_px: ``(width, height)`` of the video.

    Returns:
        ``frame_idx, ball_x_m, ball_y_m, status, x1_px, y1_px, x2_px, y2_px``.
    """
    width, height = size_px
    frames = sorted(int(f) for f in persons["frame_idx"].unique())
    rows = ball.set_index("frame_idx").reindex(frames).dropna(subset=["ball_x_m", "ball_y_m"])
    if rows.empty:
        return pd.DataFrame(columns=SEED_COLUMNS[3:7] + SEED_COLUMNS[8:])
    px = to_video(rows[["ball_x_m", "ball_y_m"]].to_numpy(float))
    by_frame = {f: g for f, g in persons.groupby("frame_idx")}
    out = []
    for (frame, r), (u, v) in zip(rows.iterrows(), px, strict=True):
        if not (0 <= u < width and 0 <= v < height):
            continue
        own = by_frame[frame]
        feet_u = ((own["x1_px"] + own["x2_px"]) / 2).to_numpy(float)
        feet_v = own["y2_px"].to_numpy(float)
        near = np.argsort(np.hypot(feet_u - u, feet_v - v))[: seeds.nearest]
        h = float(np.median((own["y2_px"] - own["y1_px"]).to_numpy(float)[near]))
        side = max(seeds.min_px, seeds.size_ratio * h)
        out.append(
            (
                int(frame), float(r["ball_x_m"]), float(r["ball_y_m"]), int(r["status"]),
                max(0.0, u - side / 2), max(0.0, v - side),
                min(float(width), u + side / 2), min(float(height), v),
            )
        )  # fmt: skip
    return pd.DataFrame(out, columns=SEED_COLUMNS[3:7] + SEED_COLUMNS[8:])


def pilot_frames(frames: pd.DataFrame, pilot: Pilot) -> pd.DataFrame:
    """The pilot's rows of the frame list, in frame order: an even cut of the match's
    frames (``bfcv.dataset.even_cut``), or the run of ``frames`` labelled frames from
    ``start_frame`` on.

    Raises:
        ValueError: if a run's start is no labelled frame of the match, or fewer than
            ``frames`` labelled frames follow it.
    """
    own = frames[frames["match"] == pilot.match].sort_values("frame_idx")
    if pilot.cut == "even":
        keep = even_cut(len(own), pilot.frames, pilot.seed)
        return own.iloc[keep].reset_index(drop=True)
    at = np.flatnonzero(own["frame_idx"].to_numpy() == pilot.start_frame)
    if len(at) == 0:
        raise ValueError(f"{pilot.name}: frame {pilot.start_frame} is not a labelled frame")
    run = own.iloc[at[0] : at[0] + pilot.frames]
    if len(run) < pilot.frames:
        raise ValueError(f"{pilot.name}: only {len(run)} labelled frames from the start on")
    return run.reset_index(drop=True)


def track_counts(coco: Mapping[str, Any], classes: Sequence[str]) -> dict[str, float]:
    """Per class, from a CVAT COCO export: the tracks (distinct ``track_id``
    attributes), their keyframes (``keyframe`` true) and the boxes that come from tracks.
    Empty if no box carries a ``track_id``, as in an export without tracks."""
    names = {c["id"]: str(c["name"]) for c in coco["categories"]}
    tracked = [
        (names[a["category_id"]], a["attributes"])
        for a in coco["annotations"]
        if "track_id" in (a.get("attributes") or {})
    ]
    if not tracked:
        return {}
    out: dict[str, float] = {}
    for c in classes:
        own = [attrs for name, attrs in tracked if name == c]
        out[f"{c}_tracks"] = float(len({attrs["track_id"] for attrs in own}))
        out[f"{c}_track_keyframes"] = float(sum(bool(attrs.get("keyframe")) for attrs in own))
        out[f"{c}_track_boxes"] = float(len(own))
    return out


def class_changes(
    prelabels: pd.DataFrame, corrected: pd.DataFrame, classes: Sequence[str]
) -> dict[str, dict[str, int]]:
    """``bfcv.dataset.label_changes`` per class: what the correction kept, moved, added
    and removed of each class (a box whose class changed counts as removed and added)."""
    return {
        c: label_changes(
            prelabels[prelabels["class"] == c],
            corrected[corrected["class"] == c],
            match_iou=0.5,
            same_iou=0.9,
        )
        for c in classes
    }
