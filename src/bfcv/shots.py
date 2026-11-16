"""Shot segmentation of a video file (A6): cuts, shots and a main-camera flag per shot.

A broadcast clip mixes the main camera with close-ups, replays and views from behind the
goal. This module cuts a file into shots on frame differences and says for each shot
whether it looks like the main camera. Own code on OpenCV and NumPy only; where a signal
needs player boxes, the caller passes them in through a callback, so no detector is
imported here.

Frames are 1-based indices into the file, in decoding order from its start, never
seconds. A shot is an inclusive frame range.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from bfcv.interfaces import Image

# Heights in pixels, (N,) float, of the player boxes found in one (H, W, 3) BGR frame.
PlayerHeights = Callable[[Image], NDArray[np.floating]]

# Height of the text strip over each thumbnail of a contact sheet, in pixels.
_LABEL_PX = 16


@dataclass(frozen=True)
class CutConfig:
    """Cut detection on the difference of neighbouring frames.

    Attributes:
        width_px: frames are scaled to this width before the histogram is taken.
        bins: HSV histogram bins (hue, saturation, value).
        threshold: Bhattacharyya distance in [0, 1] between the histograms of two
            neighbouring frames from which the pair can be a cut.
        ratio: the distance must also be at least this many times the median distance
            of the ``window`` pairs before it, so a fast pan is not a cut.
        window: number of preceding frame pairs the ratio looks at.
        min_shot_frames: a shot shorter than this (a wipe, a flash) is kept as its own
            shot and is never main camera.
    """

    width_px: int
    bins: tuple[int, int, int]
    threshold: float
    ratio: float
    window: int
    min_shot_frames: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CutConfig:
        cfg = cls(
            width_px=int(d["width_px"]),
            bins=tuple(int(b) for b in d["bins"]),  # type: ignore[arg-type]
            threshold=float(d["threshold"]),
            ratio=float(d["ratio"]),
            window=int(d["window"]),
            min_shot_frames=int(d["min_shot_frames"]),
        )
        if cfg.width_px < 1 or len(cfg.bins) != 3 or min(cfg.bins) < 1:
            raise ValueError("cut.width_px and the three cut.bins must be at least 1")
        if not 0 < cfg.threshold <= 1 or cfg.ratio < 1 or cfg.window < 1:
            raise ValueError("cut: threshold in (0, 1], ratio and window at least 1")
        if cfg.min_shot_frames < 1:
            raise ValueError("cut.min_shot_frames must be at least 1")
        return cfg


@dataclass(frozen=True)
class MainCameraConfig:
    """Signals of a shot and the rule that makes it main camera.

    Both signals are measured on ``sample_frames`` frames spread over the shot. A
    criterion that is None is not used; a shot is main camera when it is long enough
    and meets every criterion that is set.

    Attributes:
        sample_frames: frames per shot the signals are measured on.
        green_lo, green_hi: OpenCV HSV bounds (hue 0 to 179) of the pitch colour.
        green_share_min: least share of pitch-coloured pixels, median over the samples.
        box_height_lo, box_height_hi: bounds on the median player box height as a share
            of the frame height (the main camera shows small players, a close-up large
            ones).
        min_boxes: least number of player boxes, median over the samples.
    """

    sample_frames: int
    green_lo: tuple[int, int, int]
    green_hi: tuple[int, int, int]
    green_share_min: float | None
    box_height_lo: float | None
    box_height_hi: float | None
    min_boxes: int | None

    @property
    def needs_boxes(self) -> bool:
        """True if a criterion on player boxes is set."""
        return any(v is not None for v in (self.box_height_lo, self.box_height_hi, self.min_boxes))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MainCameraConfig:
        def opt(key: str) -> float | None:
            return None if d[key] is None else float(d[key])

        cfg = cls(
            sample_frames=int(d["sample_frames"]),
            green_lo=tuple(int(v) for v in d["green_lo"]),  # type: ignore[arg-type]
            green_hi=tuple(int(v) for v in d["green_hi"]),  # type: ignore[arg-type]
            green_share_min=opt("green_share_min"),
            box_height_lo=opt("box_height_lo"),
            box_height_hi=opt("box_height_hi"),
            min_boxes=None if d["min_boxes"] is None else int(d["min_boxes"]),
        )
        if cfg.sample_frames < 1:
            raise ValueError("main_camera.sample_frames must be at least 1")
        if len(cfg.green_lo) != 3 or len(cfg.green_hi) != 3:
            raise ValueError("main_camera.green_lo and green_hi are HSV triples")
        if (
            cfg.box_height_lo is not None
            and cfg.box_height_hi is not None
            and cfg.box_height_lo >= cfg.box_height_hi
        ):
            raise ValueError("main_camera.box_height_lo must be below box_height_hi")
        return cfg


@dataclass(frozen=True)
class ShotConfig:
    """The ``shots`` settings of a config: cut detection and the main-camera rule."""

    cut: CutConfig
    main_camera: MainCameraConfig

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ShotConfig:
        return cls(
            cut=CutConfig.from_dict(d["cut"]),
            main_camera=MainCameraConfig.from_dict(d["main_camera"]),
        )


@dataclass(frozen=True)
class ShotsRunConfig:
    """A ``shots:`` run: the shots of every file under a directory, as one table.

    The table is what the main-camera signal and its thresholds are chosen from, so the
    run measures both signals and may leave every criterion unset.

    Attributes:
        name: config name (file stem).
        root: directory of the files, relative to ``VIDEO_LOCAL_DIR``.
        glob: pattern of the files under ``root``, e.g. ``*/*.mp4`` for one folder per
            match.
        table: the per-shot table, relative to the repo root.
        cache_dir: where the shots of each file are kept, relative to the repo root.
        sheets_dir: where one contact sheet per file is written, None for none.
        thumb_width_px: width of a thumbnail on the contact sheet.
        sheet_columns: thumbnails per row of the contact sheet.
        shots: cut detection and the main-camera rule.
        detector: arguments of the player detector behind the box signals, None to
            leave them out. Read by the caller, which owns the detector.
    """

    name: str
    root: Path
    glob: str
    table: Path
    cache_dir: Path
    sheets_dir: Path | None
    thumb_width_px: int
    sheet_columns: int
    shots: ShotConfig
    detector: Mapping[str, Any] | None

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> ShotsRunConfig:
        s = d["shots"]
        cfg = cls(
            name=name,
            root=Path(s["root"]),
            glob=str(s["glob"]),
            table=Path(s["table"]),
            cache_dir=Path(s["cache_dir"]),
            sheets_dir=None if s["sheets_dir"] is None else Path(s["sheets_dir"]),
            thumb_width_px=int(s["thumb_width_px"]),
            sheet_columns=int(s["sheet_columns"]),
            shots=ShotConfig.from_dict(s),
            detector=s["detector"],
        )
        if cfg.thumb_width_px < 1 or cfg.sheet_columns < 1:
            raise ValueError("shots.thumb_width_px and shots.sheet_columns must be at least 1")
        if cfg.root.is_absolute() or ".." in cfg.root.parts:
            raise ValueError("shots.root is a directory under VIDEO_LOCAL_DIR")
        return cfg

    def written(self) -> list[Path]:
        """Every path the run writes to, relative to the repo root."""
        paths = [self.table, self.cache_dir]
        return paths if self.sheets_dir is None else [*paths, self.sheets_dir]


@dataclass(frozen=True)
class Shot:
    """One camera shot of a file.

    Attributes:
        first_frame, last_frame: inclusive 1-based frame range in the file.
        green_share: share of pitch-coloured pixels in [0, 1], median over the samples.
        box_height: median player box height as a share of the frame height, median
            over the samples; NaN without boxes.
        n_boxes: player boxes per sampled frame, median; NaN when no detector ran.
        main_camera: the flag, by the rule of ``MainCameraConfig``.
    """

    first_frame: int
    last_frame: int
    green_share: float
    box_height: float
    n_boxes: float
    main_camera: bool

    @property
    def n_frames(self) -> int:
        return self.last_frame - self.first_frame + 1


def _frames(path: Path) -> Iterator[tuple[int, Image]]:
    """Decode a file in order from its start: ``(1-based frame index, BGR image)``.

    Raises:
        ValueError: if the file cannot be opened as a video.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {path}")
        index = 0
        while True:
            ok, image = capture.read()
            if not ok:
                return
            index += 1
            yield index, image
    finally:
        capture.release()


def _signature(image: Image, cut: CutConfig) -> NDArray[np.float32]:
    """Normalised HSV histogram of the frame scaled to ``cut.width_px``."""
    height = max(1, round(image.shape[0] * cut.width_px / image.shape[1]))
    small = cv2.resize(image, (cut.width_px, height), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(cut.bins), [0, 180, 0, 256, 0, 256])
    return (hist / max(float(hist.sum()), 1.0)).astype(np.float32)


def cut_scores(path: Path, cut: CutConfig) -> NDArray[np.float64]:
    """Histogram distance of every pair of neighbouring frames of a file.

    Returns:
        (T - 1,) float64 for a file of T frames; ``scores[i]`` compares frames
        ``i + 1`` and ``i + 2`` (1-based). Bhattacharyya distance, 0 for equal
        histograms, 1 for disjoint ones.

    Raises:
        ValueError: if the file cannot be opened or holds no frame.
    """
    scores: list[float] = []
    previous: NDArray[np.float32] | None = None
    for _, image in _frames(path):
        current = _signature(image, cut)
        if previous is not None:
            scores.append(float(cv2.compareHist(previous, current, cv2.HISTCMP_BHATTACHARYYA)))
        previous = current
    if previous is None:
        raise ValueError(f"no frame in {path}")
    return np.array(scores, dtype=np.float64)


def find_cuts(scores: NDArray[np.floating], cut: CutConfig) -> list[int]:
    """First frames (1-based) of the shots that start on a cut.

    A pair of frames is a cut when its score is at least ``cut.threshold`` and at least
    ``cut.ratio`` times the median score of the ``cut.window`` pairs before it. The
    first pair of a file has nothing before it and is compared with the pairs after
    it, so a file that opens in a pan does not open with a cut.

    Args:
        scores: (T - 1,) scores as returned by ``cut_scores``.
    """
    cuts = []
    for i, score in enumerate(scores):
        if score < cut.threshold:
            continue
        around = scores[max(0, i - cut.window) : i] if i > 0 else scores[1 : 1 + cut.window]
        if len(around) == 0 or score >= cut.ratio * float(np.median(around)):
            cuts.append(i + 2)
    return cuts


def shot_ranges(n_frames: int, cuts: Sequence[int]) -> list[tuple[int, int]]:
    """Inclusive 1-based ``(first, last)`` frame ranges of the shots between the cuts."""
    starts = [1, *cuts]
    ends = [*(c - 1 for c in cuts), n_frames]
    return list(zip(starts, ends, strict=True))


def sample_frames(first_frame: int, last_frame: int, k: int) -> list[int]:
    """Up to ``k`` frames spread over a shot: the middle of each of ``k`` equal parts."""
    n = last_frame - first_frame + 1
    k = min(k, n)
    return [first_frame + int((i + 0.5) * n / k) for i in range(k)]


def green_share(image: Image, lo: Sequence[int], hi: Sequence[int]) -> float:
    """Share in [0, 1] of the pixels of a BGR frame inside the HSV bounds ``lo..hi``."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
    return float(np.count_nonzero(mask)) / mask.size


def is_main_camera(
    *,
    n_frames: int,
    green_share: float,
    box_height: float,
    n_boxes: float,
    cut: CutConfig,
    rule: MainCameraConfig,
) -> bool:
    """The main-camera rule: long enough, and every criterion that is set holds.

    A NaN signal fails the criterion on it, so a shot without boxes is not main camera
    under a box criterion.
    """
    if n_frames < cut.min_shot_frames:
        return False
    checks = []
    if rule.green_share_min is not None:
        checks.append(green_share >= rule.green_share_min)
    if rule.box_height_lo is not None:
        checks.append(box_height >= rule.box_height_lo)
    if rule.box_height_hi is not None:
        checks.append(box_height <= rule.box_height_hi)
    if rule.min_boxes is not None:
        checks.append(n_boxes >= rule.min_boxes)
    return all(checks)


def _median(values: Sequence[float]) -> float:
    """Median that ignores NaN; NaN when nothing is left."""
    kept = [v for v in values if not math.isnan(v)]
    return float(np.median(kept)) if kept else float("nan")


def _flagged(
    signals: Sequence[tuple[int, int, float, float, float]], cfg: ShotConfig
) -> list[Shot]:
    return [
        Shot(
            first_frame=first,
            last_frame=last,
            green_share=green,
            box_height=height,
            n_boxes=boxes,
            main_camera=is_main_camera(
                n_frames=last - first + 1,
                green_share=green,
                box_height=height,
                n_boxes=boxes,
                cut=cfg.cut,
                rule=cfg.main_camera,
            ),
        )
        for first, last, green, height, boxes in signals
    ]


def _signals(
    path: Path, cfg: ShotConfig, player_heights: PlayerHeights | None
) -> list[tuple[int, int, float, float, float]]:
    """``(first, last, green_share, box_height, n_boxes)`` per shot, two passes over the file."""
    scores = cut_scores(path, cfg.cut)
    ranges = shot_ranges(len(scores) + 1, find_cuts(scores, cfg.cut))
    shot_of = {
        frame: i
        for i, (first, last) in enumerate(ranges)
        for frame in sample_frames(first, last, cfg.main_camera.sample_frames)
    }
    green: list[list[float]] = [[] for _ in ranges]
    height: list[list[float]] = [[] for _ in ranges]
    boxes: list[list[float]] = [[] for _ in ranges]
    last_wanted = max(shot_of)
    for frame, image in _frames(path):
        i = shot_of.get(frame)
        if i is not None:
            rule = cfg.main_camera
            green[i].append(green_share(image, rule.green_lo, rule.green_hi))
            if player_heights is not None:
                h = np.asarray(player_heights(image), dtype=np.float64)
                boxes[i].append(float(len(h)))
                height[i].append(float(np.median(h)) / image.shape[0] if len(h) else math.nan)
        if frame >= last_wanted:
            break
    return [
        (first, last, _median(green[i]), _median(height[i]), _median(boxes[i]))
        for i, (first, last) in enumerate(ranges)
    ]


def _check_boxes(cfg: ShotConfig, player_heights: PlayerHeights | None) -> None:
    if cfg.main_camera.needs_boxes and player_heights is None:
        raise ValueError("the main-camera rule needs player boxes, and no detector was given")


def detect_shots(
    path: Path, cfg: ShotConfig, player_heights: PlayerHeights | None = None
) -> list[Shot]:
    """Cut a video file into shots and flag the main-camera ones.

    Args:
        path: video file.
        cfg: cut detection and main-camera settings.
        player_heights: returns the player box heights in pixels of one frame; called
            on the sampled frames only. None leaves the box signals NaN.

    Returns:
        The shots in file order; together they cover every frame once.

    Raises:
        ValueError: if the file cannot be opened or holds no frame, or if the rule has
            a box criterion and ``player_heights`` is None.
    """
    _check_boxes(cfg, player_heights)
    return _flagged(_signals(path, cfg, player_heights), cfg)


def _none_if_nan(value: float) -> float | None:
    return None if math.isnan(value) else value


def _nan_if_none(value: float | None) -> float:
    return math.nan if value is None else float(value)


def load_or_detect(
    path: Path, cfg: ShotConfig, cache_file: Path, player_heights: PlayerHeights | None = None
) -> list[Shot]:
    """``detect_shots`` with the shot ranges and signals kept in a JSON file.

    The file is reused while the video (path and size), the cut settings and the
    sampling are the same, and, when ``player_heights`` is given, only if it holds box
    signals. The main-camera flag is not stored: it is taken from the stored signals
    with the thresholds of ``cfg``, so new thresholds need no new scan.
    """
    _check_boxes(cfg, player_heights)
    rule = cfg.main_camera
    key = {
        "file": str(path),
        "bytes": path.stat().st_size if path.is_file() else None,
        "cut": asdict(cfg.cut),
        "sample_frames": rule.sample_frames,
        "green_lo": list(rule.green_lo),
        "green_hi": list(rule.green_hi),
    }
    # A JSON round trip, so tuples compare as the lists the file holds.
    key = json.loads(json.dumps(key))
    if cache_file.is_file():
        done = json.loads(cache_file.read_text())
        if done.get("key") == key and (done.get("boxes") or player_heights is None):
            signals = [
                (
                    int(s["first_frame"]),
                    int(s["last_frame"]),
                    _nan_if_none(s["green_share"]),
                    _nan_if_none(s["box_height"]),
                    _nan_if_none(s["n_boxes"]),
                )
                for s in done["shots"]
            ]
            return _flagged(signals, cfg)

    signals = _signals(path, cfg, player_heights)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    stored = {
        "key": key,
        "boxes": player_heights is not None,
        "shots": [
            {
                "first_frame": first,
                "last_frame": last,
                "green_share": _none_if_nan(green),
                "box_height": _none_if_nan(height),
                "n_boxes": _none_if_nan(boxes),
            }
            for first, last, green, height, boxes in signals
        ],
    }
    cache_file.write_text(json.dumps(stored, indent=2))
    return _flagged(signals, cfg)


def shot_thumbnails(path: Path, shots: Sequence[Shot], width_px: int) -> list[Image]:
    """The middle frame of each shot, scaled to ``width_px``, in shot order."""
    middle = {(s.first_frame + s.last_frame) // 2: i for i, s in enumerate(shots)}
    thumbs: dict[int, Image] = {}
    if not middle:
        return []
    last_wanted = max(middle)
    for frame, image in _frames(path):
        i = middle.get(frame)
        if i is not None:
            height = max(1, round(image.shape[0] * width_px / image.shape[1]))
            thumbs[i] = cv2.resize(image, (width_px, height), interpolation=cv2.INTER_AREA)
        if frame >= last_wanted:
            break
    return [thumbs[i] for i in sorted(thumbs)]


def contact_sheet(thumbs: Sequence[Image], labels: Sequence[str], columns: int) -> Image:
    """A grid of thumbnails, row by row, each under a strip with its label.

    Args:
        thumbs: BGR images of one size.
        labels: one short text per thumbnail.
        columns: thumbnails per row.

    Returns:
        (H, W, 3) BGR image; empty (0, 0, 3) without thumbnails.
    """
    if not thumbs:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    h, w = thumbs[0].shape[:2]
    rows = math.ceil(len(thumbs) / columns)
    sheet = np.zeros((rows * (h + _LABEL_PX), columns * w, 3), dtype=np.uint8)
    for i, (thumb, label) in enumerate(zip(thumbs, labels, strict=True)):
        y, x = (i // columns) * (h + _LABEL_PX), (i % columns) * w
        cv2.putText(
            sheet, label, (x + 2, y + _LABEL_PX - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255)
        )
        sheet[y + _LABEL_PX : y + _LABEL_PX + h, x : x + w] = thumb
    return sheet
