"""Synthetic broadcast frames with their line masks (L1 calibration round).

Own code, NumPy and OpenCV only. One frame per seed: a camera is drawn from the ranges of
TVCalib's main-camera prior until at least ``min_classes`` line classes are visible in
the mask, then the frame is painted:

- grass on the ground plane up to ``surround_m`` beyond the lines, with a random hue,
  mowing stripes along either axis and low and high frequency noise; everything else
  (beyond the grass and above the horizon) is stands, a random block texture;
- the lines 12 cm wide on the ground, so their pixel width follows the perspective, the
  goal posts and crossbars 12 cm thick at their height, with random brightness, opacity
  and wear;
- stand-ins for players standing on the pitch, scaled by the camera, and scoreboard-like
  boxes at the top; both take their pixels out of the mask;
- a lighting gradient, shadows, blur, noise and JPEG compression.

The mask is drawn at the segmenter's input size (``mask_size_px``), each visible class a
``mask_line_px`` wide polyline as in TVCalib's training masks, in ``LINE_CLASSES`` order.
Every range is in ``RenderConfig``; the values the round trains on are in its config.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, fields
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from bfcv.lines.pitch import (
    GOAL_CLASSES,
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    LINE_CLASSES,
    LINE_WIDTH_M,
    PITCH_LINES,
    Camera,
)

Range = tuple[float, float]


@dataclass(frozen=True)
class CameraRanges:
    """Uniform ranges of the camera, TVCalib's main-camera prior by default (degrees and
    metres; ``height_m`` above the pitch, so ``z = -height_m``)."""

    pan_deg: Range = (-45.0, 45.0)
    tilt_deg: Range = (45.0, 90.0)
    roll_deg: Range = (-10.0, 10.0)
    aov_deg: Range = (8.2, 90.0)
    x_m: Range = (-12.0, 12.0)
    y_m: Range = (40.0, 110.0)
    height_m: Range = (5.0, 40.0)


@dataclass(frozen=True)
class Appearance:
    """Ranges of the painting, each drawn uniformly per frame."""

    grass_hue: Range = (30.0, 80.0)  # OpenCV hue, 0..180
    grass_sat: Range = (60.0, 200.0)
    grass_val: Range = (50.0, 170.0)
    grass_noise: Range = (0.0, 0.10)  # relative brightness noise
    stripe_width_m: Range = (4.0, 8.0)
    stripe_contrast: Range = (0.0, 0.15)
    surround_m: Range = (2.0, 8.0)  # grass beyond the lines
    line_value: Range = (170.0, 255.0)
    line_alpha: Range = (0.5, 1.0)
    line_wear: Range = (0.0, 0.5)
    players: Range = (0.0, 22.0)
    player_height_m: Range = (1.7, 1.95)
    overlays: Range = (0.0, 2.0)
    gradient: Range = (0.0, 0.4)
    shadows: Range = (0.0, 2.0)
    shadow_dark: Range = (0.5, 0.85)
    noise_std: Range = (0.0, 8.0)
    blur_px: Range = (0.0, 1.5)
    jpeg_quality: Range = (30.0, 95.0)


@dataclass(frozen=True)
class RenderConfig:
    render_size_px: tuple[int, int] = (960, 540)
    mask_size_px: tuple[int, int] = (455, 256)
    mask_line_px: int = 5
    min_classes: int = 3
    min_class_px: int = 20
    max_tries: int = 200
    camera: CameraRanges = field(default_factory=CameraRanges)
    appearance: Appearance = field(default_factory=Appearance)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RenderConfig:
        def ranges(kind: type, values: dict[str, Any]) -> Any:
            names = {f.name for f in fields(kind)}
            unknown = set(values) - names
            if unknown:
                raise ValueError(f"render: unknown {kind.__name__} keys {sorted(unknown)}")
            return kind(**{k: (float(v[0]), float(v[1])) for k, v in values.items()})

        top = {k: v for k, v in d.items() if k not in ("camera", "appearance")}
        return cls(
            **{
                k: tuple(int(x) for x in v) if isinstance(v, list) else int(v)
                for k, v in top.items()
            },
            camera=ranges(CameraRanges, d.get("camera", {})),
            appearance=ranges(Appearance, d.get("appearance", {})),
        )

    def checksum(self) -> str:
        """sha256 of the settings, so a config can pin what it trained on."""
        return hashlib.sha256(repr(self).encode()).hexdigest()


@dataclass(frozen=True)
class Sample:
    """One rendered frame: (H, W, 3) BGR image at ``render_size_px``, (h, w) uint8 mask at
    ``mask_size_px``, the camera of the image and the tries it took."""

    image: NDArray[np.uint8]
    mask: NDArray[np.uint8]
    camera: Camera
    tries: int


def _u(rng: np.random.Generator, r: Range) -> float:
    return float(rng.uniform(r[0], r[1]))


def sample_camera(rng: np.random.Generator, r: CameraRanges, size: tuple[int, int]) -> Camera:
    return Camera(
        pan_rad=np.deg2rad(_u(rng, r.pan_deg)),
        tilt_rad=np.deg2rad(_u(rng, r.tilt_deg)),
        roll_rad=np.deg2rad(_u(rng, r.roll_deg)),
        aov_rad=np.deg2rad(_u(rng, r.aov_deg)),
        position_m=(_u(rng, r.x_m), _u(rng, r.y_m), -_u(rng, r.height_m)),
        width_px=size[0],
        height_px=size[1],
    )


def resample(polyline: NDArray[np.float64], step_m: float = 0.25) -> NDArray[np.float64]:
    """Points along a polyline no more than ``step_m`` apart."""
    out = [polyline[:1]]
    for a, b in zip(polyline[:-1], polyline[1:], strict=True):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step_m)), 1)
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + t * (b - a))
    return np.concatenate(out)


def visible_runs(cam: Camera, points_m: NDArray[np.float64], near_m: float = 0.5) -> list:
    """Index runs of consecutive points at least ``near_m`` in front of the camera."""
    ok = cam.to_camera(points_m)[:, 2] > near_m
    runs, start = [], None
    for i, v in enumerate(ok):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append(slice(start, i))
            start = None
    if start is not None:
        runs.append(slice(start, len(ok)))
    return [r for r in runs if r.stop - r.start >= 2]


def draw_mask(cam: Camera, cfg: RenderConfig) -> NDArray[np.uint8]:
    """Class mask at the camera's size; later classes overwrite earlier ones."""
    mask = np.zeros((cam.height_px, cam.width_px), np.uint8)
    for k, name in enumerate(LINE_CLASSES):
        if name not in PITCH_LINES:
            continue
        pts = resample(PITCH_LINES[name])
        for run in visible_runs(cam, pts):
            px = cam.project(pts[run])
            px = np.clip(px, -1e5, 1e5)
            cv2.polylines(mask, [np.round(px).astype(np.int32)], False, k + 1, cfg.mask_line_px)
    return mask


def visible_classes(mask: NDArray[np.uint8], min_px: int) -> int:
    counts = np.bincount(mask.ravel(), minlength=len(LINE_CLASSES) + 1)[1:]
    return int((counts >= min_px).sum())


def _ground_xy(cam: Camera) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """(H, W, 2) pitch point of each pixel's ray and whether the ray hits the ground."""
    h, w = cam.height_px, cam.width_px
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    # Accelerate's matmul raises spurious floating point flags on finite input.
    with np.errstate(all="ignore"):
        rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(cam.intrinsics()).T
        rays = rays @ cam.rotation()  # camera to world: R^T d, as row vectors
    c = np.asarray(cam.position_m)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -c[2] / rays[..., 2]
    hit = (rays[..., 2] > 1e-9) & (t > 0)
    xy = c[:2] + np.where(hit, t, 0.0)[..., None] * rays[..., :2]
    return xy, hit


def _smooth_noise(
    rng: np.random.Generator, size: tuple[int, int], cells: tuple[int, int]
) -> np.ndarray:
    small = rng.standard_normal((cells[1], cells[0])).astype(np.float32)
    return cv2.resize(small, size, interpolation=cv2.INTER_CUBIC)


def _crowd(rng: np.random.Generator, size: tuple[int, int]) -> np.ndarray:
    """Stands: small blocks of muted random colours, darker with distance from the pitch."""
    w, h = size
    rows, cols = int(rng.integers(30, 120)), int(rng.integers(60, 240))
    hsv = np.stack(
        [
            rng.uniform(0, 180, (rows, cols)),
            rng.uniform(0, 140, (rows, cols)),
            rng.uniform(20, 170, (rows, cols)) * rng.uniform(0.4, 1.0),
        ],
        axis=-1,
    ).astype(np.uint8)
    small = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
    stands = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return stands + rng.normal(0, 8, stands.shape).astype(np.float32)


def _paint_background(rng, cam: Camera, a: Appearance) -> tuple[np.ndarray, np.ndarray]:
    w, h = cam.width_px, cam.height_px
    xy, hit = _ground_xy(cam)
    s = _u(rng, a.surround_m)
    grass = (
        hit & (np.abs(xy[..., 0]) <= HALF_LENGTH_M + s) & (np.abs(xy[..., 1]) <= HALF_WIDTH_M + s)
    )
    hsv = np.uint8([[[_u(rng, a.grass_hue), _u(rng, a.grass_sat), _u(rng, a.grass_val)]]])
    base = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)[0, 0]
    axis = int(rng.integers(2))
    width = _u(rng, a.stripe_width_m)
    stripe = np.floor((xy[..., axis] + 100.0) / width) % 2
    contrast = _u(rng, a.stripe_contrast)
    level = 1.0 + contrast * (2 * stripe - 1)
    level *= 1.0 + _u(rng, a.grass_noise) * (
        0.6 * _smooth_noise(rng, (w, h), (8, 5)) + 0.4 * rng.standard_normal((h, w))
    )
    image = base[None, None, :] * level[..., None]
    stands = _crowd(rng, (w, h))
    image = np.where(grass[..., None], image, stands)
    return image.astype(np.float32), grass


def _paint_lines(rng, cam: Camera, image: np.ndarray, a: Appearance) -> None:
    h, w = image.shape[:2]
    layer = np.zeros((h, w), np.uint8)  # 8 bit, so the edges are anti-aliased
    half = LINE_WIDTH_M / 2
    f = cam.focal_px()
    for name, line in PITCH_LINES.items():
        pts = resample(line)
        for run in visible_runs(cam, pts):
            p = pts[run]
            if name in GOAL_CLASSES:
                depth = cam.to_camera(p)[:, 2]
                thick = int(np.clip(np.median(LINE_WIDTH_M * f / depth), 1, 50))
                px = np.clip(cam.project(p), -1e5, 1e5)
                cv2.polylines(
                    layer, [np.round(px).astype(np.int32)], False, 255, thick, cv2.LINE_AA
                )
                continue
            tangent = np.gradient(p[:, :2], axis=0)
            norm = np.linalg.norm(tangent, axis=1, keepdims=True)
            normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1) / np.maximum(norm, 1e-9)
            normal3 = np.column_stack([normal, np.zeros(len(p))])
            left = cam.project(p + half * normal3)
            right = cam.project(p - half * normal3)
            poly = np.concatenate([left, right[::-1]])
            if not np.isfinite(poly).all():
                continue
            poly = np.clip(poly, -1e5, 1e5)
            cv2.fillPoly(layer, [np.round(poly * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    cover = layer.astype(np.float32) / 255.0
    wear = _u(rng, a.line_wear)
    if wear > 0:
        cover *= np.clip(1.0 - wear * (0.5 + 0.5 * _smooth_noise(rng, (w, h), (60, 34))), 0, 1)
    alpha = _u(rng, a.line_alpha) * cover[..., None]
    colour = _u(rng, a.line_value) * rng.uniform(0.92, 1.0, 3).astype(np.float32)
    image *= 1 - alpha
    image += alpha * colour


def _paint_players(rng, cam: Camera, image: np.ndarray, a: Appearance) -> np.ndarray:
    h, w = image.shape[:2]
    occluded = np.zeros((h, w), np.uint8)
    teams = rng.uniform(0, 255, (2, 2, 3))  # shirt and shorts per team
    for _ in range(int(round(_u(rng, a.players)))):
        x = rng.uniform(-HALF_LENGTH_M, HALF_LENGTH_M)
        y = rng.uniform(-HALF_WIDTH_M, HALF_WIDTH_M)
        tall = _u(rng, a.player_height_m)
        foot, head = cam.project(np.array([[x, y, 0.0], [x, y, -tall]]))
        if not (np.isfinite(foot).all() and np.isfinite(head).all()):
            continue
        height = float(np.hypot(*(foot - head)))
        if height < 2 or height > 2 * h:
            continue
        shirt, shorts = (
            teams[int(rng.integers(2))] if rng.random() < 0.9 else rng.uniform(0, 255, (2, 3))
        )
        half_w = max(height * 0.14, 1.0)
        top = head + (foot - head) * 0.12
        hip = head + (foot - head) * 0.5
        knee = head + (foot - head) * 0.65
        for a_pt, b_pt, colour, scale in (
            (top, hip, shirt, 1.0),
            (hip, knee, shorts, 0.9),
            (knee, foot, rng.uniform(150, 255, 3), 0.6),
        ):
            quad = np.array(
                [
                    a_pt + [-half_w * scale, 0],
                    a_pt + [half_w * scale, 0],
                    b_pt + [half_w * scale, 0],
                    b_pt + [-half_w * scale, 0],
                ]
            )
            pts = np.round(quad).astype(np.int32)
            cv2.fillConvexPoly(image, pts, colour.tolist())
            cv2.fillConvexPoly(occluded, pts, 1)
        centre = tuple(int(v) for v in np.round(head + (foot - head) * 0.06))
        radius = max(int(round(height * 0.07)), 1)
        cv2.circle(image, centre, radius, rng.uniform(40, 200, 3).tolist(), -1)
        cv2.circle(occluded, centre, radius, 1, -1)
    return occluded


def _paint_overlays(rng, image: np.ndarray, a: Appearance) -> np.ndarray:
    h, w = image.shape[:2]
    occluded = np.zeros((h, w), np.uint8)
    for _ in range(int(round(_u(rng, a.overlays)))):
        bw, bh = int(rng.uniform(0.1, 0.3) * w), int(rng.uniform(0.04, 0.1) * h)
        x0 = int(rng.uniform(0.01, 0.99) * (w - bw))
        y0 = (
            int(rng.uniform(0.01, 0.12) * h)
            if rng.random() < 0.7
            else int(rng.uniform(0.8, 0.9) * h)
        )
        cv2.rectangle(image, (x0, y0), (x0 + bw, y0 + bh), rng.uniform(0, 255, 3).tolist(), -1)
        for _ in range(int(rng.integers(2, 6))):
            tx = x0 + int(rng.uniform(0.05, 0.8) * bw)
            cv2.rectangle(
                image, (tx, y0 + bh // 4), (tx + bw // 12, y0 + 3 * bh // 4), (240, 240, 240), -1
            )
        occluded[y0 : y0 + bh + 1, x0 : x0 + bw + 1] = 1
    return occluded


def _finish(rng, image: np.ndarray, a: Appearance) -> np.ndarray:
    h, w = image.shape[:2]
    g = _u(rng, a.gradient)
    angle = rng.uniform(0, 2 * np.pi)
    u, v = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    image *= (1.0 + g * (np.cos(angle) * u + np.sin(angle) * v))[..., None].astype(np.float32)
    for _ in range(int(round(_u(rng, a.shadows)))):
        n = int(rng.integers(3, 7))
        poly = np.round(rng.uniform([0, 0], [w, h], (n, 2))).astype(np.int32)
        shade = np.ones((h, w), np.float32)
        cv2.fillPoly(shade, [cv2.convexHull(poly)], _u(rng, a.shadow_dark))
        image *= cv2.GaussianBlur(shade, (0, 0), 3)[..., None]
    sigma = _u(rng, a.blur_px)
    if sigma > 0.05:
        image = cv2.GaussianBlur(image, (0, 0), sigma)
    image += rng.normal(0, _u(rng, a.noise_std), image.shape).astype(np.float32)
    out = np.clip(image, 0, 255).astype(np.uint8)
    q = int(round(_u(rng, a.jpeg_quality)))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out


def _remove_occluded(mask: np.ndarray, occluded: np.ndarray) -> np.ndarray:
    small = cv2.resize(
        occluded.astype(np.float32), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA
    )
    return np.where(small >= 0.5, 0, mask).astype(np.uint8)


def render(seed: int, cfg: RenderConfig) -> Sample:
    """The frame of one seed; the same seed and settings give the same frame."""
    rng = np.random.default_rng(seed)
    mw, mh = cfg.mask_size_px
    for tries in range(1, cfg.max_tries + 1):  # noqa: B007, kept in the sample
        cam = sample_camera(rng, cfg.camera, cfg.render_size_px)
        mask_cam = Camera(
            cam.pan_rad, cam.tilt_rad, cam.roll_rad, cam.aov_rad, cam.position_m, mw, mh
        )
        mask = draw_mask(mask_cam, cfg)
        if visible_classes(mask, cfg.min_class_px) >= cfg.min_classes:
            break
    else:
        raise RuntimeError(
            f"seed {seed}: no camera with {cfg.min_classes} classes in {cfg.max_tries} tries"
        )
    a = cfg.appearance
    image, _ = _paint_background(rng, cam, a)
    _paint_lines(rng, cam, image, a)
    occluded = _paint_players(rng, cam, image, a)
    occluded |= _paint_overlays(rng, image, a)
    image = _finish(rng, image, a)
    return Sample(image, _remove_occluded(mask, occluded), cam, tries)
