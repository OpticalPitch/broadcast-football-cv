"""Detector dataset from video files (A6): frames, a split by match, labels in COCO format.

Frames are sampled from the main-camera shots of each file (``bfcv.shots``): one
candidate every ``stride_s`` seconds, near duplicates dropped, then an even cut to a fixed
number per match. The split is by match, named in the config, never by frame or clip.
The current detector pre-labels the frames; the boxes are corrected by hand in an
external annotation tool and read back from its COCO export.

Everything is written under the config's ``out_dir``, which is also the directory a
training run reads: ``<split>/<image>.jpg`` and ``<split>/_annotations.coco.json``.

A config can name an ``ignore`` label (round R2 of A6): coarse boxes over the bench and
the crowd, drawn in the evaluation splits only. They are no class: the training layout
never holds them, they go to ``ignore/<split>.json``, and an evaluation leaves out a
prediction that lies in one and matches no labelled box.

Frames are 1-based indices into the file. Boxes are ``(x1, y1, x2, y2)`` in pixels, origin
top-left. COCO files carry ``[x, y, width, height]``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from bfcv.eval.detection import box_iou
from bfcv.interfaces import Detector, Image
from bfcv.shots import Shot, ShotConfig, _frames
from bfcv.video import probe

SPLITS = ("train", "valid", "test")
ANNOTATIONS_FILE = "_annotations.coco.json"

# One row per sampled frame. ``image`` is the file name, unique in the dataset; the file
# lies at ``<out_dir>/<split>/<image>``.
FRAME_COLUMNS = [
    "split",
    "match",
    "file",
    "shot",
    "frame_idx",
    "image",
    "width_px",
    "height_px",
    "sha256",
]
# One row per box.
BOX_COLUMNS = ["split", "image", "class", "x1_px", "y1_px", "x2_px", "y2_px"]


@dataclass(frozen=True)
class Match:
    """One match: a folder of files that all go into the same split.

    Attributes:
        folder: folder under the dataset root, either a name or ``<source>/<name>`` when
            the matches lie in several source directories.
        competition: league of the match.
        snow: True if snow covers the pitch or its lines.
        split: ``train``, ``valid`` or ``test``.
        team: the team the clips follow, for the overlap of teams between the splits;
            empty if unknown.
        frames: frames kept for this match; None takes ``sampling.per_match``.
    """

    folder: str
    competition: str
    snow: bool
    split: str
    team: str = ""
    frames: int | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Match:
        return cls(
            folder=str(d["folder"]),
            competition=str(d["competition"]),
            snow=bool(d["snow"]),
            split=str(d["split"]),
            team=str(d.get("team", "")),
            frames=None if d.get("frames") is None else int(d["frames"]),
        )


@dataclass(frozen=True)
class SamplingConfig:
    """How frames are taken from the main-camera shots.

    Attributes:
        stride_s: seconds between two candidates of a shot. A time, not a frame count,
            because the files do not share a frame rate; see ``stride_frames``.
        min_diff: a candidate is dropped when its mean absolute grey difference to the
            last kept frame of the same shot is below this, in grey levels (0 to 255).
        diff_size: ``(width, height)`` the frames are scaled to for that difference.
        per_match: frames kept per match, an even cut over its candidates, unless the
            match names its own count.
        seed: seed of the cut.
    """

    stride_s: float
    min_diff: float
    diff_size: tuple[int, int]
    per_match: int
    seed: int

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SamplingConfig:
        cfg = cls(
            stride_s=float(d["stride_s"]),
            min_diff=float(d["min_diff"]),
            diff_size=(int(d["diff_size"][0]), int(d["diff_size"][1])),
            per_match=int(d["per_match"]),
            seed=int(d["seed"]),
        )
        if cfg.stride_s <= 0 or cfg.per_match < 1 or cfg.min_diff < 0 or min(cfg.diff_size) < 1:
            raise ValueError(
                "sampling: stride_s over 0, per_match and diff_size at least 1, min_diff >= 0"
            )
        return cfg


@dataclass(frozen=True)
class DatasetRunConfig:
    """A ``dataset:`` run.

    Attributes:
        name: config name (file stem).
        root: directory the match folders are named from, relative to
            ``VIDEO_LOCAL_DIR``; ``.`` when they lie in several source directories.
        glob: pattern of the files inside a match folder.
        out_dir: the dataset directory, relative to the repo root.
        results_dir: where ``eval`` writes its results table.
        jpeg_quality: quality of the written frames, 1 to 100.
        classes: class names in category order.
        split_frozen: True once the owner has approved the split; training refuses a
            dataset whose split is not frozen.
        matches: the matches and their split.
        shots: cut detection and the main-camera rule, as chosen on the shot table.
        shots_detector: arguments of the player detector behind the box signals of the
            main-camera rule, None if the rule uses none.
        sampling: frame sampling.
        prelabel: the ``prelabel`` section: detector arguments for players and for the
            ball. Read by the caller, which owns the detectors.
        class_names: detector class id to class name, for the pre-labels.
        ignore_class: name of the label for regions an evaluation leaves out, None for
            a dataset without such regions.
        ignore_splits: the splits whose frames may carry that label.
    """

    name: str
    root: Path
    glob: str
    out_dir: Path
    results_dir: Path
    jpeg_quality: int
    classes: tuple[str, ...]
    split_frozen: bool
    matches: tuple[Match, ...]
    shots: ShotConfig
    shots_detector: Mapping[str, Any] | None
    sampling: SamplingConfig
    prelabel: Mapping[str, Any]
    class_names: Mapping[int, str]
    ignore_class: str | None = None
    ignore_splits: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, name: str, d: Mapping[str, Any]) -> DatasetRunConfig:
        s = d["dataset"]
        ignore = s.get("ignore")
        cfg = cls(
            name=name,
            root=Path(s["root"]),
            glob=str(s["glob"]),
            out_dir=Path(s["out_dir"]),
            results_dir=Path(s["results_dir"]),
            jpeg_quality=int(s["jpeg_quality"]),
            classes=tuple(str(c) for c in s["classes"]),
            split_frozen=bool(s["split_frozen"]),
            matches=tuple(Match.from_dict(m) for m in s["matches"]),
            shots=ShotConfig.from_dict(s["shots"]),
            shots_detector=s["shots"].get("detector"),
            sampling=SamplingConfig.from_dict(s["sampling"]),
            prelabel=s["prelabel"],
            class_names={int(k): str(v) for k, v in s["prelabel"]["class_names"].items()},
            ignore_class=None if ignore is None else str(ignore["name"]),
            ignore_splits=() if ignore is None else tuple(str(x) for x in ignore["splits"]),
        )
        if cfg.root.is_absolute() or ".." in cfg.root.parts:
            raise ValueError("dataset.root is a directory under VIDEO_LOCAL_DIR")
        if not 1 <= cfg.jpeg_quality <= 100:
            raise ValueError("dataset.jpeg_quality must be between 1 and 100")
        if len(set(cfg.classes)) != len(cfg.classes) or not cfg.classes:
            raise ValueError("dataset.classes must be unique names")
        if not cfg.matches:
            raise ValueError(
                "dataset.matches names no match: list the match folders and their split first"
            )
        folders = [m.folder for m in cfg.matches]
        twice = sorted({f for f in folders if folders.count(f) > 1})
        if twice:
            raise ValueError(
                f"dataset.matches: a match is in one split only, listed twice: {twice}"
            )
        for m in cfg.matches:
            folder = Path(m.folder)
            if folder.is_absolute() or ".." in folder.parts or not folder.parts:
                raise ValueError(f"{m.folder}: a match folder lies under dataset.root")
            if m.split not in SPLITS:
                raise ValueError(f"{m.folder}: split must be train, valid or test, got {m.split!r}")
            if m.frames is not None and m.frames < 1:
                raise ValueError(f"{m.folder}: frames must be at least 1")
        for split in SPLITS:
            if not any(m.split == split for m in cfg.matches):
                raise ValueError(f"dataset.matches: no match in {split}")
        unknown = sorted(set(cfg.class_names.values()) - set(cfg.classes))
        if unknown:
            raise ValueError(f"prelabel.class_names: {unknown} is not one of the classes")
        if cfg.ignore_class is not None:
            if cfg.ignore_class in cfg.classes:
                raise ValueError(f"ignore.name: {cfg.ignore_class!r} is one of the classes")
            if not cfg.ignore_splits or set(cfg.ignore_splits) - set(SPLITS):
                raise ValueError("ignore.splits names at least one of train, valid, test")
        return cfg

    @property
    def frames(self) -> Path:
        """The frozen frame list."""
        return self.out_dir / "frames.parquet"

    @property
    def manifest(self) -> Path:
        """Settings the frame list was sampled with, and the checksums."""
        return self.out_dir / "manifest.json"

    @property
    def shots_cache(self) -> Path:
        return self.out_dir / "shots"

    @property
    def prelabel_boxes(self) -> Path:
        """The pre-label boxes as a table, with their scores."""
        return self.out_dir / "prelabels.parquet"

    @property
    def labels(self) -> Path:
        """The corrected boxes as a table, written by ``eval``."""
        return self.out_dir / "labels.parquet"

    def prelabels(self, split: str) -> Path:
        """COCO file with the pre-labels of a split, to load into the annotation tool."""
        return self.out_dir / "prelabels" / f"{split}.json"

    def corrected(self, split: str) -> Path:
        """Where the COCO export of the corrected split is expected."""
        return self.out_dir / "corrected" / f"{split}.json"

    def dropped(self, split: str) -> Path:
        """The frames of a pseudo-labelled split that its label file leaves out (A6,
        PR 8), next to that file; they stay in the frame list and out of the layout."""
        return self.out_dir / "corrected" / f"{split}.dropped.json"

    @property
    def pseudo_dir(self) -> Path:
        """The teachers' boxes, the decision per frame and the score distributions."""
        return self.out_dir / "pseudo"

    @property
    def audit_dir(self) -> Path:
        """The audit sample of the pseudo-labels: its images, pre-labels and the hand
        correction."""
        return self.out_dir / "audit"

    def annotations(self, split: str) -> Path:
        """The checked labels of a split in the layout a training run reads."""
        return self.out_dir / split / ANNOTATIONS_FILE

    def ignore_regions(self, split: str) -> Path:
        """The checked ignore regions of a split, apart from the training layout."""
        return self.out_dir / "ignore" / f"{split}.json"

    @property
    def label_names(self) -> tuple[str, ...]:
        """The labels of the annotation tool: the classes, then the ignore label."""
        return self.classes if self.ignore_class is None else (*self.classes, self.ignore_class)

    def written(self) -> list[Path]:
        """Every path a run or an eval writes to, relative to the repo root."""
        return [self.out_dir, self.results_dir]

    def cap(self, match: Match) -> int:
        """Frames kept for a match: its own count, or ``sampling.per_match``."""
        return self.sampling.per_match if match.frames is None else match.frames

    def settings(self) -> dict[str, Any]:
        """What fixes the frame list: a frame list sampled under other settings is
        another dataset."""
        return {
            "root": self.root.as_posix(),
            "glob": self.glob,
            "matches": [
                {"folder": m.folder, "split": m.split, "frames": self.cap(m)} for m in self.matches
            ],
            "cut": asdict(self.shots.cut),
            "main_camera": asdict(self.shots.main_camera),
            "sampling": asdict(self.sampling),
            "jpeg_quality": self.jpeg_quality,
        }


def stride_frames(stride_s: float, fps: float) -> int:
    """Frames between two candidates in a file of ``fps`` frames per second, at least 1."""
    return max(1, round(stride_s * fps))


def candidate_frames(first_frame: int, last_frame: int, stride: int) -> list[int]:
    """Frames of a shot a stride apart, starting half a stride in (the middle of a shot
    shorter than the stride), so no candidate sits on a cut."""
    offset = min(stride // 2, (last_frame - first_frame) // 2)
    return list(range(first_frame + offset, last_frame + 1, stride))


def grey_signature(image: Image, size: tuple[int, int]) -> NDArray[np.uint8]:
    """The frame as a ``(height, width)`` uint8 grey image of ``size = (width, height)``."""
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def keep_distinct(signatures: Sequence[NDArray[np.uint8]], min_diff: float) -> list[bool]:
    """Which frames of one shot to keep, in order: the first, and every frame whose mean
    absolute grey difference to the last kept one is at least ``min_diff``."""
    keep: list[bool] = []
    last: NDArray[np.int16] | None = None
    for sig in signatures:
        current = sig.astype(np.int16)
        distinct = last is None or float(np.mean(np.abs(current - last))) >= min_diff
        keep.append(distinct)
        if distinct:
            last = current
    return keep


def even_cut(n: int, k: int, seed: int) -> list[int]:
    """``k`` of ``n`` positions, evenly spaced with a seeded offset; all of them if
    ``n <= k``. Sorted, without repeats."""
    if n <= k:
        return list(range(n))
    phase = float(np.random.default_rng(seed).random())
    return [int((i + phase) * n / k) for i in range(k)]


def image_name(match: str, file: str, frame_idx: int) -> str:
    """File name of a sampled frame: match, file stem and frame, safe for any tool."""

    def safe(text: str) -> str:
        return re.sub(r"[^A-Za-z0-9.-]+", "_", text).strip("_")

    return f"{safe(match)}__{safe(Path(file).stem)}__{frame_idx:06d}.jpg"


def scan_candidates(
    path: Path, shots: Sequence[Shot], sampling: SamplingConfig
) -> list[tuple[int, int]]:
    """The distinct candidate frames of a file: ``(shot number, frame)``, in order.

    Candidates come from the main-camera shots only, ``sampling.stride_s`` apart at the
    frame rate of the file; the shot number counts every shot of the file from 1.

    Raises:
        ValueError: if the file cannot be opened.
    """
    stride = stride_frames(sampling.stride_s, probe(path).fps)
    wanted: dict[int, int] = {}
    for number, shot in enumerate(shots, start=1):
        if shot.main_camera:
            for frame in candidate_frames(shot.first_frame, shot.last_frame, stride):
                wanted[frame] = number
    if not wanted:
        return []
    signatures: dict[int, NDArray[np.uint8]] = {}
    last_wanted = max(wanted)
    for frame, image in _frames(path):
        if frame in wanted:
            signatures[frame] = grey_signature(image, sampling.diff_size)
        if frame >= last_wanted:
            break
    kept: list[tuple[int, int]] = []
    for number in sorted(set(wanted.values())):
        frames = [f for f in sorted(signatures) if wanted[f] == number]
        mask = keep_distinct([signatures[f] for f in frames], sampling.min_diff)
        kept.extend((number, f) for f, keep in zip(frames, mask, strict=True) if keep)
    return kept


def write_images(
    path: Path, frames: Sequence[int], targets: Sequence[Path], jpeg_quality: int
) -> list[tuple[int, int, str]]:
    """Write the given frames of a file as JPEGs.

    Args:
        path: video file.
        frames: 1-based frames, ascending.
        targets: one file per frame.
        jpeg_quality: 1 to 100.

    Returns:
        ``(width_px, height_px, sha256 of the written file)`` per frame.

    Raises:
        ValueError: if the file cannot be opened, lacks one of the frames, or a target
            cannot be written.
    """
    target_of = dict(zip(frames, targets, strict=True))
    info: dict[int, tuple[int, int, str]] = {}
    last_wanted = max(target_of, default=0)
    for frame, image in _frames(path) if target_of else ():
        target = target_of.get(frame)
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
                raise ValueError(f"cannot write {target}")
            sha = hashlib.sha256(target.read_bytes()).hexdigest()
            info[frame] = (int(image.shape[1]), int(image.shape[0]), sha)
        if frame >= last_wanted:
            break
    missing = [f for f in frames if f not in info]
    if missing:
        raise ValueError(f"{path} has no frame {missing[0]}")
    return [info[f] for f in frames]


def prelabel_image(
    detectors: Sequence[Detector], class_names: Mapping[int, str], image: Image
) -> list[tuple[str, float, float, float, float, float]]:
    """Boxes of one frame from the pre-label detectors: ``(class, x1, y1, x2, y2, score)``.

    Boxes of a class id that ``class_names`` does not name are left out.
    """
    rows = []
    for detector in detectors:
        found = detector.detect(image, 0)
        for box, score, class_id in zip(
            found.bbox_xyxy_px, found.score, found.class_id, strict=True
        ):
            name = class_names.get(int(class_id))
            if name is not None:
                rows.append((name, *(float(v) for v in box), float(score)))
    return rows


def coco_dict(
    frames: pd.DataFrame, boxes: pd.DataFrame, classes: Sequence[str]
) -> dict[str, list[dict[str, Any]]]:
    """The frames of one split and their boxes as a COCO detection dataset.

    Image ids count from 1 in the order of ``frames``, category ids from 1 in the order
    of ``classes``, annotation ids from 1 in image order.

    Args:
        frames: rows of the frame list (``FRAME_COLUMNS``) of one split.
        boxes: boxes (``BOX_COLUMNS``); rows of other images are ignored.
        classes: class names in category order.
    """
    category = {name: i for i, name in enumerate(classes, start=1)}
    by_image = {name: rows for name, rows in boxes.groupby("image", sort=False)}
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for image_id, frame in enumerate(frames.itertuples(index=False), start=1):
        images.append(
            {
                "id": image_id,
                "file_name": frame.image,
                "width": int(frame.width_px),
                "height": int(frame.height_px),
            }
        )
        rows = by_image.get(frame.image)
        # Records, not tuples: ``class`` is no attribute name.
        for box in () if rows is None else rows.to_dict("records"):
            w, h = float(box["x2_px"] - box["x1_px"]), float(box["y2_px"] - box["y1_px"])
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": category[box["class"]],
                    "bbox": [float(box["x1_px"]), float(box["y1_px"]), w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
    return {
        "images": images,
        "categories": [{"id": i, "name": name} for name, i in category.items()],
        "annotations": annotations,
    }


def import_corrected(
    coco: Mapping[str, Any],
    frames: pd.DataFrame,
    classes: Sequence[str],
    ignore_class: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Read the corrected COCO file of one split and check it against the frame list.

    Categories are matched by name and images by file name (a directory in front of it
    is ignored), so the ids the annotation tool gave do not matter.

    Args:
        coco: the parsed file.
        frames: rows of the frame list (``FRAME_COLUMNS``) of the split.
        classes: the class names.
        ignore_class: a further category the file may hold, for ignore regions; its
            boxes come back under that name, for the caller to take apart.

    Returns:
        The boxes (``BOX_COLUMNS``), in frame list order and then file order, and notes
        on what was repaired or looks wrong: boxes clipped to the image, boxes outside
        it (dropped), frames with more than one ball.

    Raises:
        ValueError: if the file has an image that is not in the frame list, lacks one
            that is, names an unknown category, gives an image another size, or has a
            box on an unknown image or category.
    """
    split = str(frames["split"].iloc[0])
    known = {f.image: f for f in frames.itertuples(index=False)}
    image_of: dict[Any, str] = {}
    for image in coco["images"]:
        name = Path(str(image["file_name"])).name
        if name not in known:
            raise ValueError(f"{split}: image {name} is not in the frame list")
        frame = known[name]
        if (int(image["width"]), int(image["height"])) != (frame.width_px, frame.height_px):
            raise ValueError(f"{split}: image {name} has another size than in the frame list")
        image_of[image["id"]] = name
    missing = sorted(set(known) - set(image_of.values()))
    if missing:
        raise ValueError(
            f"{split}: {len(missing)} images missing from the file, first {missing[0]}"
        )
    class_of: dict[Any, str] = {}
    known_names = classes if ignore_class is None else [*classes, ignore_class]
    for category in coco["categories"]:
        if category["name"] not in known_names:
            raise ValueError(f"{split}: unknown category {category['name']!r}")
        class_of[category["id"]] = str(category["name"])

    order = {name: i for i, name in enumerate(known)}
    rows: list[tuple[int, list[Any]]] = []
    problems: list[str] = []
    for annotation in coco["annotations"]:
        if annotation["image_id"] not in image_of:
            raise ValueError(f"{split}: a box on unknown image id {annotation['image_id']}")
        if annotation["category_id"] not in class_of:
            raise ValueError(f"{split}: a box of unknown category id {annotation['category_id']}")
        name = image_of[annotation["image_id"]]
        frame = known[name]
        x, y, w, h = (float(v) for v in annotation["bbox"])
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(frame.width_px), x + w), min(float(frame.height_px), y + h)
        if x2 <= x1 or y2 <= y1:
            problems.append(f"{name}: a box outside the image or without area was dropped")
            continue
        if (x1, y1, x2, y2) != (x, y, x + w, y + h):
            problems.append(f"{name}: a box was clipped to the image")
        rows.append(
            (order[name], [split, name, class_of[annotation["category_id"]], x1, y1, x2, y2])
        )
    rows.sort(key=lambda r: r[0])
    boxes = pd.DataFrame([r for _, r in rows], columns=BOX_COLUMNS)
    balls = boxes[boxes["class"] == "ball"].groupby("image", sort=False).size()
    problems += [f"{name}: {n} balls" for name, n in balls.items() if n > 1]
    return boxes, problems


def label_changes(
    prelabels: pd.DataFrame, corrected: pd.DataFrame, match_iou: float, same_iou: float
) -> dict[str, int]:
    """What the correction did to the pre-labels, as box counts.

    Per image the two sets of boxes are paired one to one (Hungarian on IoU, pairs under
    ``match_iou`` do not count). A pair with another class is ``reclassified``; a pair
    of the same class is ``kept`` at an IoU of ``same_iou`` or more, else ``moved``.
    Corrected boxes without a partner are ``added``, pre-labels without one ``removed``.

    Args:
        prelabels, corrected: boxes with ``BOX_COLUMNS``.
    """
    counts = {"kept": 0, "moved": 0, "reclassified": 0, "added": 0, "removed": 0}
    coords = ["x1_px", "y1_px", "x2_px", "y2_px"]
    before = {name: rows for name, rows in prelabels.groupby("image", sort=False)}
    after = {name: rows for name, rows in corrected.groupby("image", sort=False)}
    for name in sorted(set(before) | set(after)):
        old, new = before.get(name), after.get(name)
        n_old, n_new = (0 if old is None else len(old)), (0 if new is None else len(new))
        paired = 0
        if old is not None and new is not None:
            iou = box_iou(old[coords].to_numpy(float), new[coords].to_numpy(float))
            for i, j in zip(*linear_sum_assignment(-iou), strict=True):
                if iou[i, j] < match_iou:
                    continue
                paired += 1
                if old["class"].iloc[i] != new["class"].iloc[j]:
                    counts["reclassified"] += 1
                elif iou[i, j] >= same_iou:
                    counts["kept"] += 1
                else:
                    counts["moved"] += 1
        counts["removed"] += n_old - paired
        counts["added"] += n_new - paired
    return counts


def frames_checksum(frames: pd.DataFrame) -> str:
    """sha256 over the split, name and content checksum of every frame, in name order."""
    lines = sorted(
        f"{f.split} {f.image} {f.sha256}" for f in frames[FRAME_COLUMNS].itertuples(index=False)
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def dataset_checksum(
    frames_sha256: str,
    labels_sha256: Mapping[str, str],
    ignore_sha256: Mapping[str, str] | None = None,
) -> str:
    """One checksum of the dataset a training run and a detector round pin: the frame
    list, the checked label file of every split, and the ignore regions of the splits
    that have them. Without ignore regions it is the checksum of before."""
    lines = [f"frames {frames_sha256}", *(f"{s} {labels_sha256[s]}" for s in sorted(labels_sha256))]
    regions = ignore_sha256 or {}
    lines += [f"ignore {s} {regions[s]}" for s in sorted(regions)]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def read_boxes(coco: Mapping[str, Any], split: str) -> pd.DataFrame:
    """The boxes of a COCO file written by ``coco_dict``, as a table (``BOX_COLUMNS``)."""
    image_of = {image["id"]: str(image["file_name"]) for image in coco["images"]}
    class_of = {category["id"]: str(category["name"]) for category in coco["categories"]}
    rows = []
    for annotation in coco["annotations"]:
        x, y, w, h = (float(v) for v in annotation["bbox"])
        name = image_of[annotation["image_id"]]
        rows.append([split, name, class_of[annotation["category_id"]], x, y, x + w, y + h])
    return pd.DataFrame(rows, columns=BOX_COLUMNS)
