"""Where a run reads its configs and inputs and writes its outputs.

Nothing is resolved relative to the source tree, so an installed wheel behaves like a
checkout. Every relative path in a config (``data/...``, ``outputs/...``) is joined to the
workspace root, and ``.env`` is read from it.

- ``BFCV_WORKSPACE``: the workspace root; the current directory when unset.
- ``BFCV_CONFIG_DIR``: where ``bfcv run <name>`` finds ``<name>.yaml``; ``<workspace>/configs``
  when unset. A config given as a path to a ``.yaml`` file is read from there instead.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping
from importlib import metadata, resources
from pathlib import Path

from bfcv.eval.results import Revision

WORKSPACE_ENV = "BFCV_WORKSPACE"
CONFIG_DIR_ENV = "BFCV_CONFIG_DIR"
CONFIG_SUFFIXES = (".yaml", ".yml")
# Written into the wheel by tools/build_wheel.py: the commit it was built from.
BUILD_INFO = "build_info.json"


def workspace_root(environ: Mapping[str, str] | None = None) -> Path:
    """The workspace root: ``BFCV_WORKSPACE``, else the current directory.

    Raises:
        RuntimeError: if ``BFCV_WORKSPACE`` names a directory that does not exist.
    """
    env = os.environ if environ is None else environ
    base = env.get(WORKSPACE_ENV)
    if not base:
        return Path.cwd().resolve()
    root = Path(base).expanduser()
    if not root.is_dir():
        raise RuntimeError(f"{WORKSPACE_ENV} is not a directory: {root}")
    return root.resolve()


def config_dir(root: Path, environ: Mapping[str, str] | None = None) -> Path:
    """``BFCV_CONFIG_DIR``, else ``<root>/configs``."""
    env = os.environ if environ is None else environ
    base = env.get(CONFIG_DIR_ENV)
    return Path(base).expanduser() if base else root / "configs"


def config_path(config: str, root: Path, environ: Mapping[str, str] | None = None) -> Path:
    """The YAML file of ``config``: a path when it ends in ``.yaml`` or ``.yml``, else
    ``<config_dir>/<config>.yaml``. The file need not exist."""
    if config.endswith(CONFIG_SUFFIXES):
        return Path(config).expanduser()
    return config_dir(root, environ) / f"{config}.yaml"


def build_revision() -> Revision | None:
    """The commit a wheel was built from (``bfcv/build_info.json``, which
    ``tools/build_wheel.py`` adds to the wheel); None in a checkout or a plain ``uv build``."""
    try:
        text = resources.files("bfcv").joinpath(BUILD_INFO).read_text(encoding="utf8")
    except OSError:
        return None
    info = json.loads(text)
    return Revision(commit=str(info["commit"]), dirty=bool(info["dirty"]))


def code_revision() -> Revision:
    """The code a run ran on: the commit a built wheel records (first, so a venv inside
    some other git checkout cannot lend its ``HEAD``), else the git ``HEAD`` of the checkout
    the package is imported from, else ``bfcv <version>``."""
    built = build_revision()
    if built is not None:
        return built
    here = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(here), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    try:
        return Revision(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.CalledProcessError):
        try:
            version = metadata.version("bfcv")
        except metadata.PackageNotFoundError:
            version = "unknown"
        return Revision(commit=f"bfcv {version}", dirty=False)
