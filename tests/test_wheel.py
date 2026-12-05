"""The built wheel is the product (audit 2026-12-02 C2): its modules are exactly the
product's import closure, lazy imports included, and it installs the `bfcv` command only.

Builds the wheel with `uv build`, which applies `[tool.uv.build-backend] source-exclude`
from pyproject.toml. Needs no research package, so it runs in the product CI job too.
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
from import_graph import PRODUCT_ROOTS, REPO, is_under, lazy_closure, module_file

# Non-Python files the product reads at run time (fonts, logo and their licences).
DATA_PREFIXES = ("bfcv/render/assets/",)


def product_closure() -> set[str]:
    """Every `bfcv` module the product roots reach, following lazy imports everywhere:
    a product run may take any of those paths, so each must be in the wheel."""
    return {m for m in lazy_closure(PRODUCT_ROOTS) if is_under(m, ("bfcv",)) and module_file(m)}


def wheel_module(path: str) -> str:
    """`bfcv/pilot/report.py` -> `bfcv.pilot.report`; `bfcv/pilot/__init__.py` -> `bfcv.pilot`."""
    parts = path.removesuffix(".py").split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> zipfile.ZipFile:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv not found")
    out = tmp_path_factory.mktemp("dist")
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(out), "--quiet", str(REPO)],
        check=True,
        capture_output=True,
        text=True,
    )
    (path,) = out.glob("bfcv-*.whl")
    return zipfile.ZipFile(path)


def _package_files(wheel: zipfile.ZipFile) -> list[str]:
    return [n for n in wheel.namelist() if n.startswith("bfcv/") and not n.endswith("/")]


def test_the_wheel_holds_exactly_the_product_modules(wheel: zipfile.ZipFile) -> None:
    shipped = {wheel_module(n) for n in _package_files(wheel) if n.endswith(".py")}
    expected = product_closure()
    missing, extra = sorted(expected - shipped), sorted(shipped - expected)
    assert not missing, f"product modules left out of the wheel (source-exclude): {missing}"
    assert not extra, f"modules outside the product shipped; add to source-exclude: {extra}"


def test_the_wheel_ships_no_stray_files(wheel: zipfile.ZipFile) -> None:
    files = _package_files(wheel)
    stray = [n for n in files if not n.endswith(".py") and not n.startswith(DATA_PREFIXES)]
    assert not stray, stray
    assert any(n.startswith(DATA_PREFIXES) for n in _package_files(wheel))


def test_the_wheel_installs_the_product_command_only(wheel: zipfile.ZipFile) -> None:
    (entry,) = [n for n in wheel.namelist() if n.endswith(".dist-info/entry_points.txt")]
    lines = [ln.strip() for ln in wheel.read(entry).decode().splitlines() if ln.strip()]
    assert lines == ["[console_scripts]", "bfcv = bfcv.cli:main"]


def test_the_research_cli_runs_from_the_source_tree() -> None:
    assert (REPO / "src" / "bfcv" / "research_cli.py").is_file()
    text = (REPO / "src" / "bfcv" / "research_cli.py").read_text(encoding="utf8")
    assert 'if __name__ == "__main__":' in text
    assert Path(module_file("bfcv.research_cli") or "").name == "research_cli.py"
