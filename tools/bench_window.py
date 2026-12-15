"""One late set piece of the club pilot, its frame reads and its detector, timed and
compared (perf branch; not product code).

    # readers: the frames the pilot asks of one late kick, sequential against seek
    uv run --group rfdetr python tools/bench_window.py read --half 2nd --kick 62699
    # every frame the pilot asks of both halves, seek against sequential, pixel for pixel
    uv run --group rfdetr python tools/bench_window.py verify-reads
    # the detector on one window's tiles: one tile per call against batches
    uv run --group rfdetr python tools/bench_window.py detect --half 2nd --kick 62699 \\
        --batch 1 --batch 2 --batch 3 --batch 5

Reads the production review config for the video, the detector, the tiles and the
device; writes nothing but its JSON summary to stdout (and ``--out``).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REVIEW = "configs/setpiece_team_check_118578_club.yaml"
REPORT = "configs/setpiece_report_118578_club.yaml"


def _review(workspace: Path) -> Any:
    from bfcv.team_review import TeamReviewConfig

    return TeamReviewConfig.from_dict(
        "setpiece_team_check_118578_club", yaml.safe_load((workspace / REVIEW).read_text())
    )


def _video(workspace: Path, half: str) -> Path:
    from bfcv.video import video_root

    review = _review(workspace)
    name = next(h.video for h in review.halves if h.name == half)
    return video_root(workspace / ".env") / review.match_dir / name


def window_frames(kick: int, fps: float = 25.0) -> dict[str, list[int]]:
    """The frames each step of the pilot asks of one kick (pilot configs' values)."""
    review = yaml.safe_load((Path(os.environ.get("BFCV_WORKSPACE", ".")) / REPORT).read_text())
    ak, clips = review["pilot_report"]["after_kick"], review["pilot_report"]["clips"]
    span = int(round(ak["seconds"] * fps))
    return {
        "prelabels": list(range(kick - 50, kick + 51, 5)),  # by_track: half_window 50, step 5
        "after_kick": list(range(kick, kick + span + 1, ak["every"])),
        "clip": list(
            range(
                kick - int(round(clips["before_s"] * fps)),
                kick + int(round(clips["after_s"] * fps)) + 1,
            )
        ),  # fmt: skip
    }


def read(workspace: Path, half: str, kick: int) -> dict[str, Any]:
    from bfcv.frame_reader import seek_frames
    from bfcv.soccertrack import iter_frames

    video = _video(workspace, half)
    out: dict[str, Any] = {"video": video.name, "kick": kick}
    for step, frames in window_frames(kick).items():
        row = {}
        for name, reader in (("sequential", iter_frames), ("seek", seek_frames)):
            t = time.perf_counter()
            got = [(f, im) for f, im in reader(video, frames)]
            row[f"{name}_s"] = round(time.perf_counter() - t, 3)
            row[f"{name}_frames"] = len(got)
            if name == "sequential":
                ref = got
            else:
                row["identical"] = [f for f, _ in got] == [f for f, _ in ref] and all(
                    np.array_equal(a, b) for (_, a), (_, b) in zip(got, ref, strict=True)
                )
        out[step] = row
    return out


def verify_reads(workspace: Path) -> dict[str, Any]:
    """Every frame the pilot asks of each half (pre-label windows, after-kick seconds,
    clips) and the first and last frames, read by both readers in step and compared."""
    from bfcv.frame_reader import mp4_timing, seek_frames
    from bfcv.soccertrack import iter_frames

    cards = json.loads((workspace / "outputs/setpiece_team_check_118578_club/run.json").read_text())
    out: dict[str, Any] = {}
    for half in ("1st", "2nd"):
        video = _video(workspace, half)
        timing = mp4_timing(video)
        wanted = {1, timing.n_frames}
        for p in cards["set_pieces"]:
            if p["half"] == half:
                for frames in window_frames(int(p["frame"])).values():
                    wanted |= set(frames)
        wanted_sorted = sorted(wanted)
        t = time.perf_counter()
        n = mismatched = 0
        fallbacks: list[str] = []
        pairs = zip(iter_frames(video, wanted_sorted),
                    seek_frames(video, wanted_sorted, fallbacks.append), strict=True)  # fmt: skip
        for (fa, a), (fb, b) in pairs:
            n += 1
            if fa != fb or not np.array_equal(a, b):
                mismatched += 1
        out[half] = {"video": video.name, "timing": timing.__dict__, "frames": len(wanted),
                     "compared": n, "mismatched": mismatched, "fallbacks": fallbacks,
                     "seconds": round(time.perf_counter() - t, 1)}  # fmt: skip
    return out


def verify_calls(workspace: Path, report_run: Path) -> dict[str, Any]:
    """The reader calls the pilot makes, each as the pipeline makes it (one per half and
    consumer: pre-label windows of every set piece, after-kick seconds of the near-box
    free kicks in ``report_run``'s table, clips of every reported set piece), read by both
    readers in step and compared frame by frame."""
    import pandas as pd

    from bfcv.frame_reader import seek_frames
    from bfcv.soccertrack import iter_frames

    cards = json.loads((workspace / "outputs/setpiece_team_check_118578_club/run.json").read_text())
    table = pd.read_csv(report_run / "set_pieces.csv")
    report = yaml.safe_load((workspace / REPORT).read_text())["pilot_report"]
    kinds = set(report["after_kick"]["kinds"])
    out: dict[str, Any] = {}
    for half in ("1st", "2nd"):
        video = _video(workspace, half)
        here = table[table["half"] == half]
        calls = {
            "prelabels": sorted({f for p in cards["set_pieces"] if p["half"] == half
                                 for f in window_frames(int(p["frame"]))["prelabels"]}),
            "after_kick": sorted({f for r in here.itertuples() if r.near_box and r.kind in kinds
                                  for f in window_frames(int(r.frame))["after_kick"]}),
            "clips": sorted({f for r in here.itertuples()
                             for f in window_frames(int(r.frame))["clip"]}),
        }  # fmt: skip
        for name, wanted in calls.items():
            t = time.perf_counter()
            n = mismatched = 0
            fallbacks: list[str] = []
            pairs = zip(iter_frames(video, wanted), seek_frames(video, wanted, fallbacks.append),
                        strict=True)  # fmt: skip
            for (fa, a), (fb, b) in pairs:
                n += 1
                mismatched += int(fa != fb or not np.array_equal(a, b))
            out[f"{half}/{name}"] = {"frames": len(wanted), "compared": n,
                                     "mismatched": mismatched, "fallbacks": fallbacks,
                                     "seconds": round(time.perf_counter() - t, 1)}  # fmt: skip
    return out


def detect(
    workspace: Path, half: str, kick: int, batches: list[int], variants: list[str]
) -> dict[str, Any]:
    import torch

    from bfcv.detection_rfdetr import load_rfdetr, model_device, resolve_weights, weights_root
    from bfcv.determinism import set_deterministic, set_num_threads
    from bfcv.frame_reader import seek_frames
    from bfcv.player_detector import player_detectors

    review = _review(workspace)
    det = review.detector
    weights = resolve_weights(det.weights, weights_root(workspace / ".env"))
    if det.num_threads is not None:
        set_num_threads(det.num_threads)
    set_deterministic(det.seed)
    t = time.perf_counter()
    model = load_rfdetr(weights, review.device, det.resolution)
    load_s = time.perf_counter() - t
    calls = [0, 0]

    def hook(_m: Any, inputs: Any, _o: Any) -> None:
        calls[0] += 1
        calls[1] += int(inputs[0].shape[0])

    model.model.model.register_forward_hook(hook)
    frames = [(f, im) for f, im in seek_frames(_video(workspace, half),
                                               window_frames(kick)["after_kick"])]  # fmt: skip
    model.predict(frames[0][1][:, :1080, ::-1].copy(), threshold=0.5)  # moves it to the device
    out: dict[str, Any] = {"device": model_device(model), "resolution": model.model.resolution,
                           "frames": len(frames), "model_load_s": round(load_s, 2),
                           "torch": torch.__version__}  # fmt: skip
    ref = None
    runs: list[tuple[str, Any, int]] = [(f"batch_{b}", model, b) for b in batches]
    for v in variants:  # rfdetr's optimized predictors: a weight snapshot each
        t = time.perf_counter()
        try:
            if v == "inference_eager":
                pred = model.inference(compile=False)
            else:  # inference_compiled: the backend rfdetr picks (inductor on MPS)
                pred = model.inference(compile=True, batch_size=5)
        except Exception as e:  # noqa: BLE001  (an unsupported backend is a result)
            out[v] = {"error": f"{type(e).__name__}: {e}"[:300]}
            continue
        out[f"{v}_startup_s"] = round(time.perf_counter() - t, 2)
        runs.append((v, pred, 5))
    for label, runner, b in runs:
        _, tiled = player_detectors(det, runner, review.tiles, tile_batch=b)
        tiled.detect(frames[0][1], frames[0][0])  # warm-up, not timed
        calls[:] = [0, 0]
        t = time.perf_counter()
        found = [tiled.detect(im, f) for f, im in frames]
        sec = time.perf_counter() - t
        row: dict[str, Any] = {
            "seconds": round(sec, 3), "per_frame_ms": round(1e3 * sec / len(frames), 1),
            "forward_calls": calls[0], "forward_images": calls[1],
            "boxes": int(sum(len(d) for d in found)),
        }  # fmt: skip
        if ref is None:
            ref = found
        else:
            same = [
                len(a) == len(x) and np.array_equal(a.class_id, x.class_id)
                and np.array_equal(a.bbox_xyxy_px, x.bbox_xyxy_px)
                and np.array_equal(a.score, x.score)
                for a, x in zip(ref, found, strict=True)
            ]  # fmt: skip
            row["bitwise_frames"] = int(sum(same))
            counts = [len(a) == len(x) for a, x in zip(ref, found, strict=True)]
            row["same_count_frames"] = int(sum(counts))
            dmax = [float(np.abs(a.bbox_xyxy_px - x.bbox_xyxy_px).max(initial=0))
                    for a, x, c in zip(ref, found, counts, strict=True) if c]  # fmt: skip
            smax = [float(np.abs(a.score - x.score).max(initial=0))
                    for a, x, c in zip(ref, found, counts, strict=True) if c]  # fmt: skip
            row["max_box_diff_px"] = max(dmax, default=0.0)
            row["max_score_diff"] = max(smax, default=0.0)
        out[label] = row
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("read", "detect"):
        p = sub.add_parser(name)
        p.add_argument("--half", default="2nd")
        p.add_argument("--kick", type=int, default=62699)
        p.add_argument("--out", type=Path)
        if name == "detect":
            p.add_argument("--batch", type=int, action="append", default=[])
            p.add_argument("--variant", action="append", default=[],
                           choices=["inference_eager", "inference_compiled"])  # fmt: skip
    v = sub.add_parser("verify-reads")
    v.add_argument("--out", type=Path)
    vc = sub.add_parser("verify-calls")
    vc.add_argument("report_run", type=Path, help="a report out_dir with set_pieces.csv")
    vc.add_argument("--out", type=Path)
    args = parser.parse_args()
    workspace = Path(os.environ.get("BFCV_WORKSPACE", Path.cwd())).resolve()
    if args.cmd == "read":
        result = read(workspace, args.half, args.kick)
    elif args.cmd == "verify-reads":
        result = verify_reads(workspace)
    elif args.cmd == "verify-calls":
        result = verify_calls(workspace, args.report_run)
    else:
        result = detect(workspace, args.half, args.kick, args.batch or [1, 5], args.variant)
    text = json.dumps(result, indent=1, default=str)
    print(text)
    if args.out is not None:
        args.out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
