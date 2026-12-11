"""Check data/golden, data/references and data/labels against tests/golden/MANIFEST.sha256.

The manifest uses ``sha256sum`` / ``shasum -a 256`` output format, one
``<hex>  <path>`` line per file, paths relative to the repo root.
"""

import hashlib
import re
from pathlib import Path, PurePosixPath

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "tests" / "golden" / "MANIFEST.sha256"
ALLOWED_ROOTS = (
    PurePosixPath("data/golden"),
    PurePosixPath("data/references"),
    PurePosixPath("data/labels"),
)
_LINE = re.compile(r"^(?P<digest>[0-9a-f]{64}) [ *](?P<path>.+)$")


def parse_manifest(text: str) -> tuple[dict[str, str], list[str]]:
    """Return ({path: digest}, errors). Blank lines and ``#`` comments are ignored."""
    entries: dict[str, str] = {}
    errors: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE.match(line)
        if match is None:
            errors.append(f"line {lineno}: not '<sha256>  <path>': {line!r}")
            continue
        path = match["path"].removeprefix("./")
        posix = PurePosixPath(path)
        if posix.is_absolute() or ".." in posix.parts:
            errors.append(f"line {lineno}: path must be relative without '..': {path}")
        elif not any(posix.is_relative_to(root) for root in ALLOWED_ROOTS):
            errors.append(f"line {lineno}: path outside the allowed data folders: {path}")
        elif path in entries:
            errors.append(f"line {lineno}: duplicate entry: {path}")
        else:
            entries[path] = match["digest"]
    return entries, errors


def _load_manifest() -> tuple[dict[str, str], list[str]]:
    if not MANIFEST.is_file():
        return {}, [f"{MANIFEST.relative_to(REPO_ROOT)} is missing"]
    return parse_manifest(MANIFEST.read_text())


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


ENTRIES, ERRORS = _load_manifest()


@pytest.mark.golden
def test_manifest_is_valid() -> None:
    assert not ERRORS, "\n".join(ERRORS)
    assert ENTRIES, "manifest has no entries"


@pytest.mark.golden
@pytest.mark.parametrize(("path", "expected"), sorted(ENTRIES.items()), ids=sorted(ENTRIES))
def test_file_matches_manifest(path: str, expected: str) -> None:
    file = REPO_ROOT / path
    assert file.is_file(), f"{path} listed in manifest but missing"
    actual = _sha256(file)
    assert actual == expected, f"{path}: expected sha256 {expected}, got {actual}"


def test_parse_manifest_accepts_text_and_binary_mode() -> None:
    digest = "a" * 64
    entries, errors = parse_manifest(
        f"{digest}  data/golden/a.parquet\n\n# comment\n{digest} *./data/references/b.parquet\n"
    )
    assert errors == []
    assert entries == {"data/golden/a.parquet": digest, "data/references/b.parquet": digest}


@pytest.mark.parametrize(
    "line",
    [
        "not-a-digest  data/golden/a.parquet",
        f"{'a' * 64}  data/other/a.parquet",
        f"{'a' * 64}  data/golden/../../secret",
        f"{'a' * 64}  /data/golden/a.parquet",
    ],
)
def test_parse_manifest_rejects_bad_lines(line: str) -> None:
    entries, errors = parse_manifest(line)
    assert entries == {}
    assert len(errors) == 1


def test_parse_manifest_rejects_duplicates() -> None:
    line = f"{'a' * 64}  data/golden/a.parquet"
    _, errors = parse_manifest(f"{line}\n{line}")
    assert errors == ["line 2: duplicate entry: data/golden/a.parquet"]
