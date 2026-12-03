"""Sparse frame reads that seek past long gaps and give exactly what the sequential read
gives (perf branch, 2026-12-02).

``soccertrack.iter_frames`` decodes every frame from the start of the video up to the last
one asked for: a late kick of a 47-minute half decodes some 70 000 frames to use 21. That
reader stays the reference. ``seek_frames`` here reads the same frames in the same order
with the same pixels, and it gets them with OpenCV's own seek: the same FFmpeg decoder,
the same conversion to BGR. It seeks across a gap longer than the stream's longest
keyframe interval (OpenCV seeks to the keyframe before the frame and decodes forward to
it) and grabs through shorter gaps without converting the frames it skips.

A seek is exact only when a frame's presentation time names its 1-based index without
doubt. ``mp4_timing`` reads that from the MP4 index (``moov``: ``stts``, ``ctts``,
``elst``, ``stss``), without decoding: one video track, every frame the same duration,
presentation times a gapless arithmetic run (B-frames allowed), at most one edit that
starts at the first presented frame and keeps all of them, and OpenCV's frame count and
frame rate agreeing with it. Any other input (another container, variable frame rate, an
edit list that drops or delays frames, an index that does not parse) is read by the
reference reader. After every seek the position OpenCV reports is checked; a mismatch
hands the frames still to come to the reference reader as well.

No new dependency: the parser is plain Python, the decoder is the pinned OpenCV's.
PyAV is not used: its macOS wheel links GPL libx264 and libx265, and loading it next to
OpenCV duplicates FFmpeg's Objective-C classes in one process.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from bfcv.interfaces import Image

# A ``moov`` larger than this is not read (a 47-minute 25 fps half has about 3 MB).
MAX_MOOV_BYTES = 256 << 20
READERS = ("sequential", "seek")


class NotIndexable(ValueError):
    """The video's frame index cannot be told exactly from its timestamps."""


@dataclass(frozen=True)
class Mp4Timing:
    """The one video track of an MP4, when its frame index is exact.

    Attributes:
        n_frames: frames in the track.
        timescale: ticks per second of the track's timestamps.
        delta: ticks per frame, the same for every frame.
        max_gop: the most frames from one keyframe to the next (or to the end).
        b_frames: whether presentation order differs from decoding order.
    """

    n_frames: int
    timescale: int
    delta: int
    max_gop: int
    b_frames: bool

    @property
    def fps(self) -> float:
        return self.timescale / self.delta


def _boxes(buf: bytes, start: int, end: int) -> Iterator[tuple[str, int, int]]:
    """``(type, payload start, box end)`` of the boxes in ``buf[start:end]``."""
    i = start
    while i + 8 <= end:
        size, kind = struct.unpack_from(">I4s", buf, i)
        head = 8
        if size == 1:
            if i + 16 > end:
                raise NotIndexable("truncated box header")
            size = struct.unpack_from(">Q", buf, i + 8)[0]
            head = 16
        elif size == 0:
            size = end - i
        if size < head or i + size > end:
            raise NotIndexable(f"malformed box {kind!r}")
        yield kind.decode("latin-1"), i + head, i + size
        i += size


def _child(buf: bytes, start: int, end: int, kind: str) -> tuple[int, int] | None:
    for k, a, b in _boxes(buf, start, end):
        if k == kind:
            return a, b
    return None


def _moov(path: Path) -> bytes:
    """The bytes of the file's top-level ``moov`` box (payload only)."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        pos = 0
        while pos + 8 <= size:
            f.seek(pos)
            head = f.read(16)
            if len(head) < 8:
                break
            box, kind = struct.unpack_from(">I4s", head)
            skip = 8
            if box == 1:
                if len(head) < 16:
                    break
                box = struct.unpack_from(">Q", head, 8)[0]
                skip = 16
            elif box == 0:
                box = size - pos
            if box < skip:
                raise NotIndexable("malformed top-level box")
            if kind == b"moov":
                if box > MAX_MOOV_BYTES:
                    raise NotIndexable(f"moov of {box} bytes")
                f.seek(pos + skip)
                return f.read(box - skip)
            pos += box
    raise NotIndexable("no moov box: not an MP4/MOV file")


def _full(buf: bytes, a: int) -> tuple[int, int]:
    """Version and the payload start after a full box's version and flags."""
    return buf[a], a + 4


def _track(buf: bytes, a: int, b: int, movie_scale: int) -> Mp4Timing | None:
    """The track's timing if it is a video track, else None."""
    mdia = _child(buf, a, b, "mdia")
    if mdia is None:
        raise NotIndexable("track without mdia")
    hdlr = _child(buf, *mdia, "hdlr")
    if hdlr is None or buf[hdlr[0] + 8 : hdlr[0] + 12] != b"vide":
        return None
    mdhd = _child(buf, *mdia, "mdhd")
    if mdhd is None:
        raise NotIndexable("video track without mdhd")
    v, p = _full(buf, mdhd[0])
    timescale = struct.unpack_from(">I", buf, p + (16 if v == 1 else 8))[0]
    minf = _child(buf, *mdia, "minf")
    stbl = None if minf is None else _child(buf, *minf, "stbl")
    if stbl is None:
        raise NotIndexable("video track without stbl")
    tables = {k: (x, y) for k, x, y in _boxes(buf, *stbl)}
    if "stts" not in tables or "stsz" not in tables or timescale <= 0:
        raise NotIndexable("video track without stts or stsz")

    _, p = _full(buf, tables["stts"][0])
    (n,) = struct.unpack_from(">I", buf, p)
    stts = np.frombuffer(buf, dtype=">u4", count=2 * n, offset=p + 4).reshape(n, 2)
    counts, deltas = stts[:, 0].astype(np.int64), stts[:, 1].astype(np.int64)
    n_frames = int(counts.sum())
    _, p = _full(buf, tables["stsz"][0])
    if struct.unpack_from(">I", buf, p + 4)[0] != n_frames:
        raise NotIndexable("stts and stsz count different frames")
    used = deltas[counts > 0]
    if n_frames < 1 or len(np.unique(used)) != 1 or used[0] <= 0:
        raise NotIndexable("variable frame rate: frames of different durations")
    delta = int(used[0])

    offsets = np.zeros(n_frames, dtype=np.int64)
    if "ctts" in tables:
        v, p = _full(buf, tables["ctts"][0])
        (n,) = struct.unpack_from(">I", buf, p)
        raw = np.frombuffer(buf, dtype=">u4", count=2 * n, offset=p + 4).reshape(n, 2)
        values = raw[:, 1].astype(np.int64)
        if v == 1:
            values = np.where(values >= 2**31, values - 2**32, values)
        if int(raw[:, 0].sum()) != n_frames:
            raise NotIndexable("ctts and stts count different frames")
        offsets = np.repeat(values, raw[:, 0].astype(np.int64))
    pts = np.arange(n_frames, dtype=np.int64) * delta + offsets
    shown = np.sort(pts)
    if np.any(np.diff(shown) != delta):
        raise NotIndexable("presentation times are not one frame apart")
    first = int(shown[0])

    edts = _child(buf, a, b, "edts")
    elst = None if edts is None else _child(buf, *edts, "elst")
    if elst is not None:
        v, p = _full(buf, elst[0])
        (n,) = struct.unpack_from(">I", buf, p)
        step = 20 if v == 1 else 12
        edits = [
            struct.unpack_from(">Qqi" if v == 1 else ">Iii", buf, p + 4 + i * step)
            for i in range(n)
        ]
        # Empty edits (media time -1) before the media only delay the whole track: FFmpeg
        # moves its start time, and OpenCV counts frames from there.
        media = [e for e in edits if e[1] != -1]
        if len(media) > 1 or any(e[1] == -1 for e in edits[len(edits) - len(media) :]):
            raise NotIndexable(f"edit list of {n} entries")
        if media:
            duration, media_time, rate = media[0]
            if media_time != first or rate != 1 << 16:
                raise NotIndexable("edit list does not start at the first presented frame")
            whole = n_frames * delta * movie_scale
            if duration != 0 and duration * timescale < whole - delta * movie_scale // 2:
                raise NotIndexable("edit list cuts frames from the end")
    elif first != 0:
        raise NotIndexable("first presented frame does not start at time 0")

    if "stss" in tables:
        _, p = _full(buf, tables["stss"][0])
        (n,) = struct.unpack_from(">I", buf, p)
        keys = np.frombuffer(buf, dtype=">u4", count=n, offset=p + 4).astype(np.int64)
        if n == 0 or keys[0] != 1:
            raise NotIndexable("the first frame is not a keyframe")
        max_gop = int(np.diff(np.append(keys, n_frames + 1)).max())
    else:
        max_gop = 1  # every frame is a keyframe
    return Mp4Timing(n_frames, int(timescale), delta, max_gop, bool(np.any(offsets != 0)))


def mp4_timing(path: Path) -> Mp4Timing:
    """The exact frame timing of an MP4/MOV file's one video track, from its index.

    Raises:
        NotIndexable: if the file is not such a file, or a frame's index cannot be told
            exactly from its presentation time (see the module docstring).
    """
    buf = _moov(path)
    movie_scale = 0
    if (mvhd := _child(buf, 0, len(buf), "mvhd")) is not None:
        v, p = _full(buf, mvhd[0])
        movie_scale = struct.unpack_from(">I", buf, p + (16 if v == 1 else 8))[0]
    if movie_scale <= 0:
        raise NotIndexable("no movie timescale")
    found = [t for k, a, b in _boxes(buf, 0, len(buf)) if k == "trak"
             if (t := _track(buf, a, b, movie_scale)) is not None]  # fmt: skip
    if len(found) != 1:
        raise NotIndexable(f"{len(found)} video tracks")
    return found[0]


def _check_capture(capture: cv2.VideoCapture, timing: Mp4Timing) -> None:
    if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != timing.n_frames:
        raise NotIndexable("OpenCV counts other frames than the index")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not abs(fps - timing.fps) <= 1e-6 * timing.fps:
        raise NotIndexable(f"OpenCV's frame rate {fps} is not the index's {timing.fps}")


def seek_frames(
    path: Path,
    frames: Iterable[int],
    on_fallback: Callable[[str], None] | None = None,
) -> Iterator[tuple[int, Image]]:
    """``soccertrack.iter_frames``'s frames, fetched by seeking where the index is exact.

    The given 1-based frames in ascending order, each once, BGR as OpenCV decodes them;
    raises ``ValueError`` as the reference does if the video ends before the last one.
    ``on_fallback(reason)`` is called when the reference reader takes over.
    """
    from bfcv import soccertrack

    wanted = sorted(set(frames))
    if not wanted:
        return
    if wanted[0] < 1:
        yield from soccertrack.iter_frames(path, wanted)
        return
    try:
        timing = mp4_timing(path)
    except (NotIndexable, OSError, struct.error) as e:
        if on_fallback is not None:
            on_fallback(f"{path.name}: sequential read ({e})")
        yield from soccertrack.iter_frames(path, wanted)
        return
    capture = cv2.VideoCapture(str(path))
    done = 0
    reason = None
    try:
        try:
            _check_capture(capture, timing)
        except NotIndexable as e:
            reason = str(e)
        position = 0  # frames consumed: the next read gives frame position + 1
        for frame in wanted if reason is None else ():
            if frame > timing.n_frames:
                break
            gap = frame - position - 1
            if gap > timing.max_gop:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
                position = frame - 1
            else:
                for _ in range(gap):
                    if not capture.grab():
                        reason = f"grab failed before frame {frame}"
                        break
                position += gap
            if reason is not None:
                break
            ok, image = capture.read()
            if not ok or int(round(capture.get(cv2.CAP_PROP_POS_FRAMES))) != frame:
                reason = f"OpenCV is not at frame {frame} after reading it"
                break
            position = frame
            done += 1
            yield frame, image
    finally:
        capture.release()
    rest = wanted[done:]
    if reason is not None:
        if on_fallback is not None:
            on_fallback(f"{path.name}: sequential read from frame {rest[0]} ({reason})")
        yield from soccertrack.iter_frames(path, rest)
    elif rest:
        raise ValueError(f"{path}: frames not in the video: {rest[:5]}")


def frame_reader(kind: str) -> Callable[..., Iterator[tuple[int, Image]]]:
    """The reader ``kind`` names: ``sequential`` (``soccertrack.iter_frames``, the
    reference) or ``seek`` (``seek_frames``)."""
    from bfcv import soccertrack

    if kind == "sequential":
        return lambda path, frames, on_fallback=None: soccertrack.iter_frames(path, frames)
    if kind == "seek":
        return seek_frames
    raise ValueError(f"video_reader: one of {READERS}, got {kind!r}")
