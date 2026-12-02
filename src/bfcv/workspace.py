"""Where a run reads its configs and inputs and writes its outputs.

Nothing is resolved relative to the source tree, so an installed wheel behaves like a
checkout. Every relative path in a config (``data/...``, ``outputs/...``) is joined to the
workspace root, and ``.env`` is read from it.

- ``BFCV_WORKSPACE``: the workspace root; the current directory when unset.
- ``BFCV_CONFIG_DIR``: where ``bfcv run <name>`` finds ``<name>.yaml``; ``<workspace>/configs``
  when unset. A config given as a path to a ``.yaml`` file is read from there instead.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from importlib import metadata
from pathlib import Path

from bfcv.eval.results import Revision

WORKSPACE_ENV = "BFCV_WORKSPACE"
CONFIG_DIR_ENV = "BFCV_CONFIG_DIR"
CONFIG_SUFFIXES = (".yaml", ".yml")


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


def code_revision() -> Revision:
    """The code a run ran on: the git ``HEAD`` of the checkout the package is imported
    from, else (an installed wheel) ``bfcv <version>``."""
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
