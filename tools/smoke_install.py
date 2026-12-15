"""Clean-install smoke test with real weights and real footage (release gate; not product
code). Local only: it needs the RF-DETR weights and the videos named in `.env`.

    uv run python tools/smoke_install.py [--keep] [--base DIR]

1. Builds the wheel from the checkout with its commit (`tools/build_wheel.py`).
2. Creates a fresh venv outside the repo and installs, without resolving anything, the
   locked core and `rfdetr` requirements (`uv export --frozen`, hashes checked), then the
   wheel. Dependency groups are not part of the wheel's metadata, so this is how a
   deployment gets the detector.
3. Checks the install: `bfcv` comes from the venv, not from `src/`; no research module is
   importable; `uv pip check` passes.
4. In an empty workspace (copies of `configs/`, `.env`, `weights/teams/` and the owner's
   check of the review),
   runs `bfcv run setpiece_team_check_118578_corners` (RF-DETR on real footage), `bfcv lines` and
   `bfcv run setpiece_report_118578_corners`.
5. Compares the pre-labels and the report's `set_pieces.csv` with the checkout's outputs,
   and checks that the report's `run.json` records the checkout's commit.

Writes `SMOKE.md` in the base directory and exits 1 if a step or a comparison fails.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
REVIEW = "setpiece_team_check_118578_corners"
PILOT = "setpiece_report_118578_corners"
CLICKS = Path("data/clicks") / f"{REVIEW}.json"
# The review's goalkeeper feature model: a workspace path from its config, sha256-pinned
# (RF-DETR comes from RFDETR_WEIGHTS_DIR in .env instead).
TEAM_WEIGHTS = Path("weights/teams")
RESEARCH = ("bfcv.research_cli", "bfcv.touch", "bfcv.lines", "bfcv.pipeline", "bfcv.calibration")
PRODUCT = ("bfcv.cli", "bfcv.pilot_runs", "bfcv.pilot.report", "bfcv.pilot.briefing",
           "bfcv.detection_rfdetr", "bfcv.tracking", "bfcv.render.report")  # fmt: skip


def sh(cmd: list[str], log: list[str], **kw: object) -> tuple[subprocess.CompletedProcess, float]:
    start = time.perf_counter()
    done = subprocess.run(cmd, capture_output=True, text=True, **kw)  # type: ignore[call-overload]
    took = time.perf_counter() - start
    log.append(f"$ {' '.join(map(str, cmd))}  ({took:.1f} s, exit {done.returncode})")
    tail = (done.stdout + done.stderr).strip().splitlines()[-6:]
    log += [f"    {line}" for line in tail]
    return done, took


def same_frame(a: pd.DataFrame, b: pd.DataFrame) -> str | None:
    """None if equal; else a short description of the first difference."""
    if list(a.columns) != list(b.columns):
        return f"columns differ: {sorted(set(a.columns) ^ set(b.columns))}"
    if len(a) != len(b):
        return f"rows differ: {len(a)} against {len(b)}"
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    for col in a.columns:
        if a[col].equals(b[col]):
            continue
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            diff = (a[col].astype(float) - b[col].astype(float)).abs().max()
            return f"{col}: max abs difference {diff:.6g}"
        return f"{col}: {int((a[col] != b[col]).sum())} rows differ"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, help="working directory (default: a new temp dir)")
    parser.add_argument("--keep", action="store_true", help="keep the venv and workspace")
    args = parser.parse_args(argv)
    base = (args.base or Path(tempfile.mkdtemp(prefix="bfcv-smoke-"))).resolve()
    base.mkdir(parents=True, exist_ok=True)
    venv, ws, dist = base / "venv", base / "workspace", base / "dist"
    log: list[str] = [f"# bfcv clean-install smoke test, {time.strftime('%Y-%m-%d %H:%M')}", ""]
    failures: list[str] = []
    uv = shutil.which("uv") or "uv"

    rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()  # fmt: skip
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                                capture_output=True, text=True).stdout.strip())  # fmt: skip
    log.append(f"Checkout `{rev[:12]}`{' (dirty)' if dirty else ''}; base `{base}`")
    log.append("")
    log.append("## Steps")

    def step(name: str, cmd: list[str], **kw: object) -> subprocess.CompletedProcess | None:
        log.append(f"\n{name}:")
        done, _ = sh(cmd, log, **kw)
        if done.returncode != 0:
            failures.append(name)
            return None
        return done

    # 1-2: wheel, locked requirements, fresh venv
    build = [sys.executable, str(REPO / "tools" / "build_wheel.py"), "--out-dir", str(dist)]
    if step("build wheel (with build info)", [*build, "--allow-dirty"]):
        (wheel,) = dist.glob("bfcv-*.whl")
        req = base / "requirements.txt"
        step("export locked requirements",
             [uv, "export", "--frozen", "--no-dev", "--group", "rfdetr", "--no-emit-project",
              "--format", "requirements.txt", "--quiet", "-o", str(req)], cwd=REPO)  # fmt: skip
        step("create venv", [uv, "venv", "--quiet", "--python", "3.11", str(venv)])
        py = venv / "bin" / "python"
        step("install locked requirements",
             [uv, "pip", "install", "--quiet", "--python", str(py), "--no-deps",
              "--require-hashes", "-r", str(req)])  # fmt: skip
        step("install wheel", [uv, "pip", "install", "--quiet", "--python", str(py), "--no-deps",
                               str(wheel)])  # fmt: skip
        step("dependency check", [uv, "pip", "check", "--python", str(py)])

        # 3: the install itself, from outside the repo
        probe = (
            "import importlib, importlib.util, sys, bfcv\n"
            f"assert {str(REPO / 'src')!r} not in bfcv.__file__, bfcv.__file__\n"
            f"for m in {PRODUCT!r}: importlib.import_module(m)\n"
            f"bad = [m for m in {RESEARCH!r} if importlib.util.find_spec(m) is not None]\n"
            "assert not bad, bad\n"
            "print('bfcv from', bfcv.__file__)\n"
        )
        step("install probe", [str(py), "-I", "-c", probe], cwd=base)

        # 4: real run in an empty workspace
        ws.mkdir(exist_ok=True)
        shutil.copytree(REPO / "configs", ws / "configs", dirs_exist_ok=True)
        shutil.copy2(REPO / ".env", ws / ".env")
        (ws / CLICKS).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / CLICKS, ws / CLICKS)
        shutil.copytree(REPO / TEAM_WEIGHTS, ws / TEAM_WEIGHTS, dirs_exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        env["BFCV_WORKSPACE"] = str(ws)
        bfcv = str(venv / "bin" / "bfcv")
        for name, cmd in [
            ("review (RF-DETR, real footage)", [bfcv, "run", REVIEW]),
            ("painted-line check", [bfcv, "lines", REVIEW]),
            ("pilot report", [bfcv, "run", PILOT]),
        ]:
            step(name, cmd, cwd=ws, env=env)

        # 5: parity with the checkout's outputs
        log.append("\n## Parity with the checkout's outputs")
        pairs = [
            (f"outputs/{REVIEW}/prelabels.parquet", pd.read_parquet),
            (f"outputs/{PILOT}/set_pieces.csv", pd.read_csv),
        ]
        for rel, read in pairs:
            ours, theirs = ws / rel, REPO / rel
            if not ours.is_file() or not theirs.is_file():
                failures.append(f"parity {rel}")
                log.append(f"- `{rel}`: missing ({'smoke' if not ours.is_file() else 'checkout'})")
                continue
            diff = same_frame(read(ours), read(theirs))
            log.append(f"- `{rel}`: {'identical' if diff is None else diff}")
            if diff is not None:
                failures.append(f"parity {rel}")
        run_json = ws / "outputs" / PILOT / "run.json"
        if run_json.is_file():
            run = json.loads(run_json.read_text())
            log.append(f"- report `run.json`: commit `{run.get('commit')}`, "
                       f"print check `{run.get('print_check')}`")  # fmt: skip
            if run.get("print_check") != "ok":
                failures.append("print check")
            if run.get("commit") != rev or run.get("dirty") != dirty:
                failures.append("run provenance")
                log.append(f"- provenance: expected commit `{rev}`, dirty {dirty}")

    log.append("\n## Result")
    log.append("ok" if not failures else f"FAILED: {', '.join(failures)}")
    report = "\n".join(log) + "\n"
    (base / "SMOKE.md").write_text(report)
    print(report)
    if not args.keep and not failures:
        shutil.rmtree(venv, ignore_errors=True)
    print(f"report: {base / 'SMOKE.md'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
