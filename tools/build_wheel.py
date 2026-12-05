"""Build the deployment wheel with the commit it comes from (not product code).

    uv run python tools/build_wheel.py [--out-dir dist] [--allow-dirty]

Runs `uv build --wheel`, then adds `bfcv/build_info.json` (commit, dirty) to the wheel and
its RECORD, so a run from an installed wheel records the commit in `run.json`
(`bfcv.workspace.code_revision`). Nothing is written to the source tree. Refuses a dirty
checkout unless `--allow-dirty`: a deployment from uncommitted code cannot be traced.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUILD_INFO = "bfcv/build_info.json"  # bfcv.workspace.BUILD_INFO inside the package


def git_state(repo: Path = REPO) -> tuple[str, bool]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))


def record_line(path: str, data: bytes) -> str:
    """A RECORD row: path, urlsafe base64 sha256 without padding, size (PEP 376/427)."""
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{path},sha256={digest},{len(data)}"


def add_build_info(wheel: Path, commit: str, dirty: bool) -> None:
    """Rewrite ``wheel`` with ``bfcv/build_info.json`` added and listed in RECORD.

    Raises:
        ValueError: if the wheel already holds build info or has no single RECORD.
    """
    data = (json.dumps({"commit": commit, "dirty": dirty}, indent=2) + "\n").encode()
    with zipfile.ZipFile(wheel) as src:
        names = src.namelist()
        if BUILD_INFO in names:
            raise ValueError(f"{wheel.name} already holds {BUILD_INFO}")
        records = [n for n in names if n.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            raise ValueError(f"{wheel.name}: expected one RECORD, found {records}")
        record = records[0]
        rows = src.read(record).decode().splitlines()
        rows.insert(len(rows) - 1 if rows and rows[-1].startswith(record) else len(rows),
                    record_line(BUILD_INFO, data))  # fmt: skip
        tmp = wheel.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
            for info in src.infolist():
                if info.filename == record:
                    continue
                out.writestr(info, src.read(info.filename))
            out.writestr(BUILD_INFO, data)
            out.writestr(record, "\n".join(rows) + "\n")
    tmp.replace(wheel)


def build(out_dir: Path, allow_dirty: bool = False, repo: Path = REPO) -> Path:
    """The wheel in ``out_dir``, with build info.

    Raises:
        RuntimeError: on a dirty checkout without ``allow_dirty``, or if the build fails.
    """
    commit, dirty = git_state(repo)
    if dirty and not allow_dirty:
        raise RuntimeError("the checkout has uncommitted changes; commit, or --allow-dirty")
    out_dir.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv") or "uv"
    staging = out_dir / ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    done = subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(staging), "--quiet", str(repo)],
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        raise RuntimeError(f"uv build failed:\n{done.stderr}")
    (wheel,) = staging.glob("bfcv-*.whl")
    add_build_info(wheel, commit, dirty)
    target = out_dir / wheel.name
    wheel.replace(target)
    shutil.rmtree(staging, ignore_errors=True)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", type=Path, default=REPO / "dist")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)
    try:
        wheel = build(args.out_dir, args.allow_dirty)
    except RuntimeError as e:
        print(f"build_wheel: {e}", file=sys.stderr)
        return 1
    commit, dirty = git_state()
    print(f"wrote {wheel} (commit {commit[:12]}{', dirty' if dirty else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
