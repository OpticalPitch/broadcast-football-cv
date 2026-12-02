"""Plain video files as pipeline input (A5).

A video is cut into the frame layout the stages already read: ``<clip dir>/img1/000001.jpg``
and onwards, 1-based. Nothing downstream knows whether a clip came from SoccerNet GSR or
from a file. By default one config entry is one continuous camera shot. With a
``videos.shots`` section (A6) the file is cut into shots first (``bfcv.shots``) and an
entry gives one clip per main-camera shot; ``anchor_frame`` names the dead-ball frame
that becomes frame 1 of the clip. With ``videos.fps`` (E1) the frames are resampled to
that rate on extraction, nearest frame, so the frame-based settings of the chain (set
for 25 fps) hold for a file of any rate; frame 1 stays the first frame of the range.

Video files stay outside the repo; their directory comes from ``VIDEO_LOCAL_DIR`` in
``.env``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
from dotenv import load_dotenv

from bfcv.io import FRAMES_DIR, ClipInfo, frame_path
from bfcv.shots import Shot, ShotConfig

if TYPE_CHECKING:  # research (TVCalib); read only by the `videos:` run
    from bfcv.calibration import TVCalibRunConfig

ENV_VAR = "VIDEO_LOCAL_DIR"
SOURCE_FILE = "source.json"
# The split column of every table; a video belongs to no SoccerNet split.
VIDEO_SPLIT = "video"
NO_ACTION = "none"


@dataclass(frozen=True)
class VideoInfo:
    """What the container says about a video.

    Attributes:
        width_px, height_px: frame size.
        fps: frames per second.
        n_frames: frame count; containers may be off by a few frames.
    """

    width_px: int
    height_px: int
    fps: float
    n_frames: int


@dataclass(frozen=True)
class VideoClip:
    """One continuous camera shot of a video file.

    Attributes:
        clip_id: name of the clip in every table, unique in the config.
        split: the split column of every table; ``video`` unless the clip is a re-encoded
            SoccerNet clip that keeps its split so the eval finds its ground truth.
        file: video file, relative to ``VIDEO_LOCAL_DIR``.
        start_s: where the clip starts, seconds from the start of the file. For a set
            piece this is the dead ball before the kick, as in the SoccerNet clips.
        end_s: where it ends; None for the end of the file.
        action_class: ``Corner``, ``Direct free-kick`` or ``none``. It picks the ball
            stage; ``none`` runs no ball stage, and so no pitch control.
        anchor_frame: 1-based frame of the file that becomes frame 1 of the clip, the
            dead ball of a set piece; None for ``start_s``. Not together with
            ``start_s`` or ``end_s``.
    """

    clip_id: str
    file: Path
    start_s: float
    end_s: float | None
    action_class: str
    split: str = VIDEO_SPLIT
    anchor_frame: int | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> VideoClip:
        end = d.get("end_s")
        anchor = d.get("anchor_frame")
        clip = cls(
            clip_id=str(d["clip_id"]),
            file=Path(d["file"]),
            start_s=float(d.get("start_s", 0.0)),
            end_s=None if end is None else float(end),
            action_class=str(d.get("action_class", NO_ACTION)),
            split=str(d.get("split", VIDEO_SPLIT)),
            anchor_frame=None if anchor is None else int(anchor),
        )
        if clip.start_s < 0 or (clip.end_s is not None and clip.end_s <= clip.start_s):
            raise ValueError(f"{clip.clip_id}: start_s must be >= 0 and end_s after it")
        if clip.anchor_frame is not None:
            if clip.anchor_frame < 1:
                raise ValueError(f"{clip.clip_id}: anchor_frame must be at least 1")
            if clip.has_range:
                raise ValueError(f"{clip.clip_id}: anchor_frame or start_s and end_s, not both")
        return clip

    @property
    def has_range(self) -> bool:
        """True if the clip names a range in seconds."""
        return self.start_s != 0.0 or self.end_s is not None


@dataclass(frozen=True)
class VideoShots:
    """The ``videos.shots`` section: cut every file into shots before it is run.

    Attributes:
        config: cut detection and the main-camera rule.
        cache_dir: where the shots of each file are kept, relative to the repo root.
        detector: arguments of the player detector behind the box signals, None when
            the rule uses no boxes. Read by the caller, which owns the detector.
    """

    config: ShotConfig
    cache_dir: Path
    detector: Mapping[str, Any] | None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> VideoShots:
        return cls(
            config=ShotConfig.from_dict(d),
            cache_dir=Path(d["cache_dir"]),
            detector=d.get("detector"),
        )


@dataclass(frozen=True)
class ClipCut:
    """A clip as it is cut from its file by frames.

    Attributes:
        clip: the clip, under the id its tables carry.
        first_frame: 1-based frame of the file that becomes frame 1 of the clip.
        last_frame: last frame of the file in the clip, inclusive; None for the end of
            the file.
    """

    clip: VideoClip
    first_frame: int
    last_frame: int | None


@dataclass(frozen=True)
class VideoRunConfig:
    """The video part of a pipeline config (``videos`` and ``calibration`` sections).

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
        from bfcv.calibration import TVCalibRunConfig  # research (TVCalib)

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


def video_root(env_file: Path | None = None) -> Path:
    """Return the directory under ``VIDEO_LOCAL_DIR``.

    Raises:
        RuntimeError: if the variable is unset or the directory does not exist.
    """
    load_dotenv(env_file)
    base = os.environ.get(ENV_VAR)
    if not base:
        raise RuntimeError(f"{ENV_VAR} is not set; add it to .env")
    root = Path(base)
    if not root.is_dir():
        raise RuntimeError(f"video directory not found at {root}")
    return root


def video_fingerprint(path: Path, span: int = 1 << 20) -> str:
    """The file's name, byte size and the sha256 of its first and last ``span`` bytes:
    tells two videos of one name apart (a re-export, another match's file) without
    reading gigabytes. MP4 keeps its frame index (``moov``) at one of the two ends.

    Raises:
        FileNotFoundError: if there is no such file.
    """
    size = path.stat().st_size
    digest = hashlib.sha256(f"{path.name}\0{size}".encode())
    with open(path, "rb") as f:
        digest.update(f.read(span))
        f.seek(max(0, size - span))
        digest.update(f.read(span))
    return f"{path.name}:{size}:{digest.hexdigest()[:16]}"


def probe(path: Path) -> VideoInfo:
    """Read size, frame rate and frame count of a video file.

    Raises:
        ValueError: if the file cannot be opened as a video.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {path}")
        info = VideoInfo(
            width_px=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height_px=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(capture.get(cv2.CAP_PROP_FPS)),
            n_frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        capture.release()
    if info.width_px <= 0 or info.height_px <= 0 or info.fps <= 0:
        raise ValueError(f"no video stream in {path}")
    return info


def frame_range(info: VideoInfo, start_s: float, end_s: float | None) -> tuple[int, int]:
    """0-based first frame and one past the last frame of ``[start_s, end_s)``."""
    first = round(start_s * info.fps)
    last = info.n_frames if end_s is None else min(info.n_frames, round(end_s * info.fps))
    return first, last


def resample_indices(first: int, last: int, fps_in: float, fps_out: float) -> list[int]:
    """0-based frames of a file that make up ``[first, last)`` at another frame rate.

    Output frame ``k`` (0-based) lies ``k / fps_out`` seconds after frame ``first`` and
    takes the nearest frame of the file, ties to the later one. ``first`` is always the
    first frame; at a higher output rate a frame of the file can repeat.

    Args:
        first, last: 0-based first frame and one past the last frame of the file.
        fps_in: frame rate of the file.
        fps_out: frame rate to write at.
    """
    if fps_in <= 0 or fps_out <= 0:
        raise ValueError("frame rates must be positive")
    ratio = fps_in / fps_out
    picks: list[int] = []
    k = 0
    while (pick := first + math.floor(k * ratio + 0.5)) < last:
        picks.append(pick)
        k += 1
    return picks


def _write_frames(
    path: Path,
    clip_dir: Path,
    picks: Sequence[int],
    source: dict[str, Any],
    jpeg_quality: int,
    empty: str,
) -> int:
    """Write the 0-based frames ``picks`` of a file, ascending, as ``img1/000001.jpg``
    and onwards, unless ``source`` says the directory already holds them. A frame named
    twice is written twice.

    Frames are decoded in order from the start of the file, not by seeking, so the same
    file always gives the same frames.

    Raises:
        ValueError: with the message ``empty`` if the range holds no frame.
    """
    marker = clip_dir / SOURCE_FILE
    if marker.is_file():
        done = json.loads(marker.read_text())
        if {k: v for k, v in done.items() if k != "n_written"} == source:
            return int(done["n_written"])

    frames_dir = clip_dir / FRAMES_DIR
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old in frames_dir.glob("*.jpg"):
        old.unlink()
    marker.unlink(missing_ok=True)
    capture = cv2.VideoCapture(str(path))
    n_written = 0
    i = 0
    try:
        for index in range(picks[-1] + 1 if picks else 0):
            ok, image = capture.read()
            if not ok:
                break
            while i < len(picks) and picks[i] == index:
                n_written += 1
                i += 1
                target = frame_path(clip_dir, n_written)
                if not cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
                    raise ValueError(f"cannot write {target}")
    finally:
        capture.release()
    if n_written == 0:
        raise ValueError(empty)
    marker.write_text(json.dumps({**source, "n_written": n_written}, indent=2))
    return n_written


def _picks_and_source(
    info: VideoInfo, first: int, last: int, fps: float | None
) -> tuple[Sequence[int], dict[str, Any]]:
    """The frames to write and what the card records about the rate; nothing is added
    to the card without resampling, so clip directories written before stay valid."""
    if fps is None:
        return range(first, last), {}
    return resample_indices(first, last, info.fps, fps), {"fps_out": fps}


def extract_frames(
    path: Path,
    clip_dir: Path,
    start_s: float,
    end_s: float | None,
    jpeg_quality: int,
    fps: float | None = None,
) -> int:
    """Write the frames of ``[start_s, end_s)`` as ``img1/000001.jpg`` and onwards.

    Frames are decoded in order from the start of the file, not by seeking, so the same
    file always gives the same frames. A clip directory written from the same file,
    range and quality is left as it is.

    Args:
        path: video file.
        clip_dir: directory of the clip; gets ``img1/`` and ``source.json``.
        start_s, end_s: the range in seconds; ``end_s`` None for the end of the file.
        jpeg_quality: 1 to 100.
        fps: frame rate to write at (``resample_indices``), None for the file's own.

    Returns:
        Number of frames in the clip directory.

    Raises:
        ValueError: if the file cannot be opened or the range holds no frame.
    """
    info = probe(path)
    first, last = frame_range(info, start_s, end_s)
    picks, rate = _picks_and_source(info, first, last, fps)
    source = {
        "file": str(path),
        "bytes": path.stat().st_size,
        "start_s": start_s,
        "end_s": end_s,
        "jpeg_quality": jpeg_quality,
        **asdict(info),
        **rate,
    }
    empty = f"no frame between {start_s} s and {end_s} s in {path}"
    return _write_frames(path, clip_dir, picks, source, jpeg_quality, empty)


def extract_frame_range(
    path: Path,
    clip_dir: Path,
    first_frame: int,
    last_frame: int | None,
    jpeg_quality: int,
    fps: float | None = None,
) -> int:
    """Write the frames ``first_frame .. last_frame`` of a file as ``img1/000001.jpg``
    and onwards, so ``first_frame`` becomes frame 1 of the clip.

    As ``extract_frames``, with the range in 1-based frames of the file in place of
    seconds: the range a shot or an anchor frame names.

    Args:
        path: video file.
        clip_dir: directory of the clip; gets ``img1/`` and ``source.json``.
        first_frame: 1-based first frame.
        last_frame: 1-based last frame, inclusive; None for the end of the file.
        jpeg_quality: 1 to 100.
        fps: frame rate to write at (``resample_indices``), None for the file's own.

    Returns:
        Number of frames in the clip directory.

    Raises:
        ValueError: if the file cannot be opened or the range holds no frame.
    """
    if first_frame < 1 or (last_frame is not None and last_frame < first_frame):
        raise ValueError("first_frame must be at least 1 and last_frame not before it")
    info = probe(path)
    last = info.n_frames if last_frame is None else min(info.n_frames, last_frame)
    picks, rate = _picks_and_source(info, first_frame - 1, last, fps)
    source = {
        "file": str(path),
        "bytes": path.stat().st_size,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "jpeg_quality": jpeg_quality,
        **asdict(info),
        **rate,
    }
    empty = f"no frame between frame {first_frame} and frame {last_frame} in {path}"
    return _write_frames(path, clip_dir, picks, source, jpeg_quality, empty)


def plan_clips(clip: VideoClip, shots: Sequence[Shot] | None) -> tuple[list[ClipCut], list[str]]:
    """The clips one config entry gives, as frame ranges of its file.

    - With shots and no anchor: one clip per main-camera shot, named
      ``<clip_id>-s<number of the shot in the file>``.
    - With an anchor: one clip under the entry's own id, from the anchor frame to the
      end of its shot, or to the end of the file without shots.

    Args:
        clip: the entry; it has an anchor frame or ``shots`` is given.
        shots: the shots of the file in order, None when the file is not cut.

    Returns:
        The clips, and a line for each one that cannot be cut (an anchor outside the
        main camera or past the file).
    """
    anchor = clip.anchor_frame
    if shots is None:
        if anchor is None:
            raise ValueError(f"{clip.clip_id}: no shots and no anchor_frame to cut by")
        return [ClipCut(clip, anchor, None)], []
    if anchor is None:
        width = max(2, len(str(len(shots))))
        return [
            ClipCut(
                replace(clip, clip_id=f"{clip.clip_id}-s{i:0{width}d}"), s.first_frame, s.last_frame
            )
            for i, s in enumerate(shots, start=1)
            if s.main_camera
        ], []
    for i, s in enumerate(shots, start=1):
        if s.first_frame <= anchor <= s.last_frame:
            if not s.main_camera:
                return [], [f"anchor_frame {anchor} lies in shot {i}, which is not main camera"]
            return [ClipCut(clip, anchor, s.last_frame)], []
    return [], [f"anchor_frame {anchor} is past the last frame of the file"]


def clip_info(clip: VideoClip, clip_dir: Path) -> ClipInfo:
    """The clip as the pipeline takes it: frame 1 is the first frame of the range."""
    return ClipInfo(
        split=clip.split,
        clip_id=clip.clip_id,
        clip_path=clip_dir,
        action_class=clip.action_class,
        action_position=1,
    )
