"""tools/build_wheel.py: the deployment wheel records the commit it was built from, and
`bfcv.workspace.code_revision` reads it before git."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

from bfcv import workspace
from bfcv.eval.results import Revision

TOOL = Path(__file__).resolve().parents[1] / "tools" / "build_wheel.py"
_spec = importlib.util.spec_from_file_location("build_wheel", TOOL)
assert _spec is not None and _spec.loader is not None
bw = importlib.util.module_from_spec(_spec)
sys.modules["build_wheel"] = bw
_spec.loader.exec_module(bw)


def _fake_wheel(path: Path) -> Path:
    record = "bfcv-0.1.0.dist-info/RECORD"
    init = b"x = 1\n"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("bfcv/__init__.py", init)
        z.writestr(record, f"{bw.record_line('bfcv/__init__.py', init)}\n{record},,\n")
    return path


def _record_ok(wheel: zipfile.ZipFile) -> None:
    """Every RECORD row but its own matches the file's sha256 and size."""
    (record,) = [n for n in wheel.namelist() if n.endswith(".dist-info/RECORD")]
    rows = list(csv.reader(io.StringIO(wheel.read(record).decode())))
    listed = {r[0] for r in rows}
    assert listed == set(wheel.namelist()) - {n for n in wheel.namelist() if n.endswith("/")}
    for path, digest, size in rows:
        if path == record:
            assert digest == size == ""
            continue
        data = wheel.read(path)
        want = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        assert digest == f"sha256={want}" and int(size) == len(data), path


def test_add_build_info_adds_the_file_and_its_record_row(tmp_path: Path) -> None:
    wheel = _fake_wheel(tmp_path / "bfcv-0.1.0-py3-none-any.whl")
    bw.add_build_info(wheel, "abc123", True)
    with zipfile.ZipFile(wheel) as z:
        assert json.loads(z.read(bw.BUILD_INFO)) == {"commit": "abc123", "dirty": True}
        _record_ok(z)
        rows = z.read("bfcv-0.1.0.dist-info/RECORD").decode().splitlines()
        assert rows[-1] == "bfcv-0.1.0.dist-info/RECORD,,"
    with pytest.raises(ValueError, match="already holds"):
        bw.add_build_info(wheel, "abc123", False)


def test_build_info_matches_the_package_constant() -> None:
    assert bw.BUILD_INFO == f"bfcv/{workspace.BUILD_INFO}"


def test_code_revision_prefers_the_build_info(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workspace, "build_revision", lambda: Revision("deadbeef", False))
    assert workspace.code_revision() == Revision("deadbeef", False)


def test_build_revision_reads_the_packaged_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workspace.resources, "files", lambda package: tmp_path)
    assert workspace.build_revision() is None  # a checkout: no file
    (tmp_path / workspace.BUILD_INFO).write_text('{"commit": "c0ffee", "dirty": true}')
    assert workspace.build_revision() == Revision("c0ffee", True)


def test_a_checkout_has_no_build_info() -> None:
    assert workspace.build_revision() is None


def test_the_real_wheel_records_head(tmp_path: Path) -> None:
    if shutil.which("uv") is None:
        pytest.skip("uv not found")
    wheel = bw.build(tmp_path, allow_dirty=True)
    commit, dirty = bw.git_state()
    with zipfile.ZipFile(wheel) as z:
        assert json.loads(z.read(bw.BUILD_INFO)) == {"commit": commit, "dirty": dirty}
        _record_ok(z)
    assert not (tmp_path / ".staging").exists()
