"""Benchmark the pilot end to end (perf branch; not product code).

One benchmark run is a fresh directory under ``outputs/bench/`` with its own copies of the
pilot's two configs, their ``out_dir`` moved there, so nothing reads or writes the
production outputs and every application cache (the after-kick boxes) starts empty. Each
stage runs as its own ``bfcv run`` process, timed from before the process starts to
after it exits (``/usr/bin/time -l``: wall seconds, peak RSS, peak memory footprint).

    # the complete pilot: pre-labels, then the report on the analyst's checked labels
    uv run --group rfdetr python tools/bench_pilot.py full outputs/bench/ref_1
    uv run --group rfdetr python tools/bench_pilot.py full outputs/bench/fast_1 \\
        --set runtime.video_reader=seek --set runtime.tile_batch=5
    # the same, instrumented (stage times, decoded frames, forward calls); a separate run
    uv run --group rfdetr python tools/bench_pilot.py full outputs/bench/ref_p --profile
    # analytical parity of two runs (exit 1 on a difference)
    uv run python tools/bench_pilot.py compare outputs/bench/ref_1 outputs/bench/fast_1

``--set`` takes dotted keys under the review config's ``team_review`` section. The
analyst's checked labels (the review's ``clicks``) are read from where the production
config names them; they belong to the pre-labels, so ``compare`` also checks the bench
pre-labels against ``--reference-review`` (the production ones by default).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import yaml

REVIEW = "configs/setpiece_team_check_118578_club.yaml"
REPORT = "configs/setpiece_report_118578_club.yaml"
PRODUCTION_REVIEW_OUT = "outputs/setpiece_team_check_118578_club"


# ---------------------------------------------------------------------------- prepare


def _set(section: dict[str, Any], dotted: str) -> None:
    key, _, raw = dotted.partition("=")
    *parents, leaf = key.split(".")
    node = section
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(raw)


def prepare(run: Path, sets: Sequence[str], workspace: Path) -> tuple[Path, Path]:
    """The run's two configs, written under ``run/configs``; refuses a used directory."""
    if run.exists() and any(run.iterdir()):
        raise SystemExit(f"{run} is not empty: every benchmark run starts from nothing")
    (run / "configs").mkdir(parents=True, exist_ok=True)
    rel = run.resolve().relative_to(workspace)
    review = yaml.safe_load((workspace / REVIEW).read_text())
    review["team_review"]["out_dir"] = str(rel / "review")
    for s in sets:
        _set(review["team_review"], s)
    report = yaml.safe_load((workspace / REPORT).read_text())
    review_path = run / "configs" / Path(REVIEW).name
    report["pilot_report"]["review_config"] = str(rel / "configs" / Path(REVIEW).name)
    report["pilot_report"]["out_dir"] = str(rel / "report")
    report_path = run / "configs" / Path(REPORT).name
    review_path.write_text(yaml.safe_dump(review, sort_keys=False))
    report_path.write_text(yaml.safe_dump(report, sort_keys=False))
    return review_path, report_path


# ------------------------------------------------------------------------ run a stage


def _time_l(stderr: str) -> dict[str, float]:
    """Wall seconds and peak memory from macOS ``/usr/bin/time -l``."""
    out: dict[str, float] = {}
    if m := re.search(r"([\d.]+) real", stderr):
        out["wall_s"] = float(m.group(1))
    if m := re.search(r"(\d+)\s+maximum resident set size", stderr):
        out["peak_rss_mb"] = int(m.group(1)) / 2**20
    if m := re.search(r"(\d+)\s+peak memory footprint", stderr):
        out["peak_footprint_mb"] = int(m.group(1)) / 2**20
    return out


def run_stage(config: Path, run: Path, name: str, profile: bool) -> dict[str, Any]:
    """``bfcv run <config>`` in a fresh process; with ``profile`` instrumented in it."""
    if profile:
        cmd = [sys.executable, __file__, "_stage", str(config), str(run / f"{name}_profile.json")]
    else:
        cmd = [sys.executable, "-m", "bfcv.cli", "run", str(config)]
    timer = ["/usr/bin/time", "-l"] if platform.system() == "Darwin" else ["/usr/bin/time", "-v"]
    start = time.perf_counter()
    done = subprocess.run([*timer, *cmd], capture_output=True, text=True)
    wall = time.perf_counter() - start
    (run / f"{name}.log").write_text(done.stdout + "\n--- stderr ---\n" + done.stderr)
    if done.returncode != 0:
        raise SystemExit(f"{name} failed ({done.returncode}); see {run / f'{name}.log'}")
    return {"command": cmd, "wall_s_outer": wall, **_time_l(done.stderr)}


def environment() -> dict[str, Any]:
    import cv2
    import numpy
    import torch

    try:
        import rfdetr

        rf = getattr(rfdetr, "__version__", None)
        if rf is None:
            from importlib.metadata import version

            rf = version("rfdetr")
    except ImportError:
        rf = None
    mac = platform.system() == "Darwin"

    def sh(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip() if mac else ""

    chip = sh("sysctl", "-n", "machdep.cpu.brand_string")
    power = sh("pmset", "-g", "batt") + "\n" + sh("pmset", "-g", "custom")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip() != ""  # fmt: skip
    return {
        "commit": commit.strip(), "dirty": dirty, "chip": chip, "platform": platform.platform(),
        "python": platform.python_version(), "torch": torch.__version__,
        "mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available(),
        "opencv": cv2.__version__, "numpy": numpy.__version__, "rfdetr": rf,
        "power": power.splitlines()[:2],
    }  # fmt: skip


def input_identity(workspace: Path) -> dict[str, Any]:
    """Size and sha256 of the inputs the run reads (videos: size and the first and last
    MiB, the same fingerprint the product's cache keys use)."""
    from bfcv.team_review import TeamReviewConfig
    from bfcv.video import video_root

    review = TeamReviewConfig.from_dict(
        "setpiece_team_check_118578_club", yaml.safe_load((workspace / REVIEW).read_text())
    )
    root = video_root(workspace / ".env")
    out: dict[str, Any] = {}
    for h in review.halves:
        p = root / review.match_dir / h.video
        out[h.video] = _video_fingerprint(p)
    for rel in (review.clicks, review.kicks, REVIEW, REPORT):
        if rel is None:
            continue
        p = workspace / rel
        out[str(rel)] = _sha256(p)
    return out


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _video_fingerprint(path: Path) -> dict[str, Any]:
    import hashlib

    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        f.seek(max(0, size - (1 << 20)))
        h.update(f.read(1 << 20))
    return {"bytes": size, "head_tail_sha256": h.hexdigest()}


def full(run: Path, sets: Sequence[str], profile: bool, workspace: Path) -> dict[str, Any]:
    review_cfg, report_cfg = prepare(run, sets, workspace)
    card: dict[str, Any] = {
        "run": str(run), "sets": list(sets), "profile": profile,
        "environment": environment(), "inputs": input_identity(workspace),
        "timing": "each stage: from before its process starts to after it exits",
    }  # fmt: skip
    card["review"] = run_stage(review_cfg, run, "review", profile)
    card["report"] = run_stage(report_cfg, run, "report", profile)
    card["total_wall_s"] = card["review"]["wall_s_outer"] + card["report"]["wall_s_outer"]
    for name in ("review", "report"):
        p = run / f"{name}_profile.json"
        if p.is_file():
            card[name]["profile"] = json.loads(p.read_text())
    (run / "bench.json").write_text(json.dumps(card, indent=1, default=str))
    print(json.dumps({k: card[k] for k in ("run", "total_wall_s")}
                     | {s: {k: v for k, v in card[s].items() if k != "profile" and k != "command"}
                        for s in ("review", "report")}, indent=1))  # fmt: skip
    return card


def one_stage(run: Path, name: str, profile: bool, workspace: Path) -> dict[str, Any]:
    """One stage (``review`` or ``report``) on a prepared run; merged into ``bench.json``."""
    # report_warm: the report again over the after-kick cache its first run left
    config = run / "configs" / Path(REVIEW if name == "review" else REPORT).name
    path = run / "bench.json"
    card = json.loads(path.read_text()) if path.is_file() else {
        "run": str(run), "profile": profile, "environment": environment(),
        "inputs": input_identity(workspace),
        "timing": "each stage: from before its process starts to after it exits",
    }  # fmt: skip
    card[name] = run_stage(config, run, name, profile)
    if (p := run / f"{name}_profile.json").is_file():
        card[name]["profile"] = json.loads(p.read_text())
    if "review" in card and "report" in card:
        card["total_wall_s"] = card["review"]["wall_s_outer"] + card["report"]["wall_s_outer"]
    path.write_text(json.dumps(card, indent=1, default=str))
    print(json.dumps({k: v for k, v in card[name].items() if k not in ("profile", "command")}))
    return card


# ---------------------------------------------------------------- instrumented stage


class Profile:
    """Exclusive seconds and counts by name, filled by the wrappers below."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.info: dict[str, Any] = {}

    def add(self, name: str, seconds: float, n: int = 1) -> None:
        self.seconds[name] = self.seconds.get(name, 0.0) + seconds
        self.counts[name] = self.counts.get(name, 0) + n

    def count(self, name: str, n: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + n


def _wrap(prof: Profile, owner: Any, attr: str, name: str) -> None:
    fn = getattr(owner, attr)

    def timed(*a: Any, **k: Any) -> Any:
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            prof.add(name, time.perf_counter() - t)

    setattr(owner, attr, timed)


def instrument(prof: Profile) -> None:
    """Wrap the stages and the inner work of a ``bfcv run`` in this process."""
    import cv2

    from bfcv import player_detector, soccertrack, team_feature, tiling
    from bfcv.pilot import after_kick, prelabels, report

    # decoding: the seconds spent inside the frame generator, frames asked and decoded
    depth = [0]

    def timed_reader(original: Any, label: str) -> Any:
        def reader(path: Path, frames: Any, *rest: Any) -> Iterator[Any]:
            frames = list(frames)
            outer = depth[0] == 0
            if outer:
                prof.count("frames_requested", len(set(frames)))
                prof.count(f"reader_calls_{label}")
            gen = original(path, frames, *rest)
            while True:
                depth[0] += 1
                t = time.perf_counter()
                try:
                    item = next(gen)
                except StopIteration:
                    if outer:
                        prof.add("decode", time.perf_counter() - t, 0)
                    return
                finally:
                    depth[0] -= 1
                if outer:
                    prof.add("decode", time.perf_counter() - t)
                yield item

        return reader

    soccertrack.iter_frames = timed_reader(soccertrack.iter_frames, "sequential")
    try:
        from bfcv import frame_reader

        frame_reader.seek_frames = timed_reader(frame_reader.seek_frames, "seek")
    except ImportError:  # the baseline commit has no seek reader
        pass

    base = cv2.VideoCapture

    class CountingCapture:  # wraps, never subclasses: OpenCV's types are not safe to
        def __init__(self, *a: Any) -> None:  # subclass (heap corruption seen in tests)
            self._c = base(*a)

        def read(self, *a: Any) -> Any:
            prof.count("frames_decoded")
            return self._c.read(*a)

        def grab(self, *a: Any) -> Any:
            prof.count("frames_decoded")
            return self._c.grab(*a)

        def set(self, prop: int, value: float) -> Any:
            if prop == cv2.CAP_PROP_POS_FRAMES:
                prof.count("seeks")
            return self._c.set(prop, value)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._c, name)

    cv2.VideoCapture = CountingCapture

    # detection: per frame on tiles, per tile (or batch), and the model's forward calls
    _wrap(prof, tiling.TiledDetector, "detect", "detect_tiled")
    original_load = player_detector.load_rfdetr

    def load_rfdetr(path: Path, device: str, resolution: int | None) -> Any:
        t = time.perf_counter()
        model = original_load(path, device, resolution)
        prof.add("model_load", time.perf_counter() - t)
        prof.info["device_requested"] = device
        prof.info["resolution"] = int(model.model.resolution)

        def hook(_m: Any, inputs: Any, _out: Any) -> None:
            prof.info["device_effective"] = str(inputs[0].device)  # at the forward call
            prof.count("forward_calls")
            prof.count("forward_images", int(inputs[0].shape[0]))

        # the forward hook is copied with the module into an optimized snapshot
        model.model.model.register_forward_hook(hook)
        predictor = os.environ.get("BFCV_BENCH_PREDICTOR", "eager")
        prof.info["predictor"] = predictor
        if predictor == "inference_eager":  # an experiment, never a product setting
            t = time.perf_counter()
            model = model.inference(compile=False)
            prof.add("predictor_startup", time.perf_counter() - t)
        elif predictor != "eager":
            raise SystemExit(f"BFCV_BENCH_PREDICTOR: eager or inference_eager, not {predictor}")
        return model

    player_detector.load_rfdetr = load_rfdetr
    _wrap(prof, team_feature, "embed", "kit_embed")

    for mod, names in (
        (prelabels, ["review_arm", "drift_reference", "keeper_feature_model", "tiled_detector",
                     "track_windows", "fit_global_kmeans", "label_half", "half_set_pieces"]),
        (report, ["load_checked_review", "kick_rows", "after_kick_all", "write_clips",
                  "pilot_report_doc", "write_report_html", "print_report_pdf"]),
        (after_kick, ["detect_boxes", "review_arm", "pitch_tracks", "follow_set_piece"]),
    ):  # fmt: skip
        for n in names:
            _wrap(prof, mod, n, f"{mod.__name__.rsplit('.', 1)[-1]}.{n}")


def stage(config: str, out: Path) -> int:
    t0 = time.perf_counter()
    prof = Profile()
    instrument(prof)
    prof.add("imports_and_instrument", time.perf_counter() - t0)
    from bfcv import cli

    t = time.perf_counter()
    code = cli.main(["run", config])
    prof.add("cli_main", time.perf_counter() - t)
    if prof.counts.get("detect_tiled"):
        prof.info["tiles_per_frame"] = (
            prof.counts.get("forward_images", 0) / prof.counts["detect_tiled"]
        )
    out.write_text(json.dumps({"seconds": prof.seconds, "counts": prof.counts,
                               "info": prof.info, "exit": code}, indent=1))  # fmt: skip
    return code


# ------------------------------------------------------------------------------ compare


def _frame(df: Any) -> Any:
    return df.reset_index(drop=True)


def compare(a: Path, b: Path, reference_review: Path, box_tol_px: float,
            score_tol: float) -> list[str]:  # fmt: skip
    """Differences in analytical content between two runs (empty: parity).

    Exact: pre-labels, kick frames (JPEG bytes), the run card's set pieces, sides, the
    set-piece table, the after-kick curves, the report document, the stills, every clip's
    decoded frames. Within ``box_tol_px`` / ``score_tol`` (declared before looking): the
    after-kick boxes, an internal cache; their counts, classes, frames and order exactly.
    """
    import cv2
    import numpy as np
    import pandas as pd

    diffs: list[str] = []

    def same_df(x: Path, y: Path, what: str) -> None:
        if not x.is_file() or not y.is_file():
            diffs.append(f"{what}: missing {x if not x.is_file() else y}")
            return
        dx = pd.read_parquet(x) if x.suffix == ".parquet" else pd.read_csv(x)
        dy = pd.read_parquet(y) if y.suffix == ".parquet" else pd.read_csv(y)
        try:
            pd.testing.assert_frame_equal(_frame(dx), _frame(dy), check_exact=True)
        except AssertionError as e:
            diffs.append(f"{what}: {str(e).splitlines()[0:3]}")

    def same_bytes(x: Path, y: Path, what: str) -> None:
        if not x.is_file() or not y.is_file() or x.read_bytes() != y.read_bytes():
            diffs.append(f"{what}: bytes differ or missing")

    ra, rb = a / "review", b / "review"
    same_df(ra / "prelabels.parquet", rb / "prelabels.parquet", "prelabels")
    if reference_review.is_dir():
        same_df(reference_review / "prelabels.parquet", rb / "prelabels.parquet",
                f"prelabels vs {reference_review}")  # fmt: skip
    same_bytes(ra / "sides.json", rb / "sides.json", "sides.json")
    same_bytes(ra / "calibration_marks.csv", rb / "calibration_marks.csv", "calibration marks")
    fa = sorted(p.name for p in (ra / "frames").glob("*.jpg"))
    fb = sorted(p.name for p in (rb / "frames").glob("*.jpg"))
    if fa != fb:
        diffs.append(f"kick frames: {len(fa)} vs {len(fb)} files")
    for n in fa:
        same_bytes(ra / "frames" / n, rb / "frames" / n, f"kick frame {n}")
    ca, cb = (json.loads((r / "run.json").read_text()) for r in (ra, rb))
    for k in ("set_pieces", "sides", "calibration"):
        if ca.get(k) != cb.get(k):
            diffs.append(f"review run.json {k} differs")

    pa, pb = a / "report", b / "report"
    same_df(pa / "set_pieces.csv", pb / "set_pieces.csv", "set_pieces.csv")
    for p in sorted((pa / "after_kick").glob("*_curve.csv")):
        same_df(p, pb / "after_kick" / p.name, f"curve {p.name}")
    if {p.name for p in (pa / "after_kick").glob("*_curve.csv")} != {
        p.name for p in (pb / "after_kick").glob("*_curve.csv")
    }:
        diffs.append("after-kick curves: different sets of set pieces")
    boxes_a = {re.sub(r"_[0-9a-f]{16}\.parquet$", "", p.name): p
               for p in (pa / "after_kick").glob("*.parquet")}  # fmt: skip
    boxes_b = {re.sub(r"_[0-9a-f]{16}\.parquet$", "", p.name): p
               for p in (pb / "after_kick").glob("*.parquet")}  # fmt: skip
    if set(boxes_a) != set(boxes_b):
        diffs.append("after-kick boxes: different sets of set pieces")
    for k in sorted(set(boxes_a) & set(boxes_b)):
        x, y = pd.read_parquet(boxes_a[k]), pd.read_parquet(boxes_b[k])
        if len(x) != len(y) or list(x.columns) != list(y.columns):
            diffs.append(f"boxes {k}: {len(x)} vs {len(y)} rows")
            continue
        if (
            not (x["frame"].to_numpy() == y["frame"].to_numpy()).all()
            or not (x["class_id"].to_numpy() == y["class_id"].to_numpy()).all()
        ):
            diffs.append(f"boxes {k}: frames or classes or order differ")
            continue
        xy = ["x1_px", "y1_px", "x2_px", "y2_px"]
        dbox = float(np.abs(x[xy].to_numpy() - y[xy].to_numpy()).max()) if len(x) else 0.0
        dsc = float(np.abs(x["score"].to_numpy() - y["score"].to_numpy()).max()) if len(x) else 0
        if dbox > box_tol_px or dsc > score_tol:
            diffs.append(f"boxes {k}: max |d box| {dbox:.3g} px, |d score| {dsc:.3g}")
    da = json.loads((pa / "report_doc.json").read_text())
    db = json.loads((pb / "report_doc.json").read_text())
    if da != db:
        diffs.append("report_doc.json differs")
    for p in sorted((pa / "stills").glob("*.jpg")):
        same_bytes(p, pb / "stills" / p.name, f"still {p.name}")
    for p in sorted((pa / "clips").glob("*.mp4")):
        q = pb / "clips" / p.name
        ia, ib = cv2.VideoCapture(str(p)), cv2.VideoCapture(str(q))
        n = 0
        while True:
            oa, xa = ia.read()
            ob, xb = ib.read()
            if oa != ob:
                diffs.append(f"clip {p.name}: lengths differ at frame {n}")
                break
            if not oa:
                break
            if not np.array_equal(xa, xb):
                diffs.append(f"clip {p.name}: frame {n} differs")
                break
            n += 1
        ia.release()
        ib.release()
    ra_card = json.loads((pa / "run.json").read_text())
    rb_card = json.loads((pb / "run.json").read_text())
    for k in ("set_pieces", "skipped", "clips", "pages"):
        if ra_card.get(k) != rb_card.get(k):
            diffs.append(f"report run.json {k}: {ra_card.get(k)} vs {rb_card.get(k)}")
    return diffs


# --------------------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("full", help="pre-labels then report, each in a fresh process")
    f.add_argument("run", type=Path)
    f.add_argument("--set", action="append", default=[], dest="sets")
    f.add_argument("--profile", action="store_true")
    o = sub.add_parser("stage", help="one stage of a prepared run, in a fresh process")
    o.add_argument("run", type=Path)
    o.add_argument("name", choices=["review", "report", "report_warm"])
    o.add_argument("--profile", action="store_true")
    s = sub.add_parser("_stage")
    s.add_argument("config")
    s.add_argument("out", type=Path)
    c = sub.add_parser("compare", help="analytical parity of two runs")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.add_argument("--reference-review", type=Path, default=Path(PRODUCTION_REVIEW_OUT))
    # declared before any candidate was looked at (perf branch, 2026-12-02)
    c.add_argument("--box-tol-px", type=float, default=1e-3)
    c.add_argument("--score-tol", type=float, default=1e-5)
    args = parser.parse_args(argv)
    workspace = Path(os.environ.get("BFCV_WORKSPACE", Path.cwd())).resolve()
    if args.cmd == "full":
        full(args.run, args.sets, args.profile, workspace)
        return 0
    if args.cmd == "stage":
        one_stage(args.run, args.name, args.profile, workspace)
        return 0
    if args.cmd == "_stage":
        return stage(args.config, args.out)
    diffs = compare(args.a, args.b, args.reference_review, args.box_tol_px, args.score_tol)
    print("\n".join(diffs) if diffs else "parity: no analytical difference")
    return 1 if diffs else 0


if __name__ == "__main__":
    raise SystemExit(main())
