"""Footage and weights registry: what each source may be used for, and on what evidence.

Research-first use (``docs/decisions.md``, D3) replaces blanket bans with a record per
source. Two CSV files live in the workspace, never in git (they name sources and record
permissions):

- ``footage.csv``: one row per video source. ``local_path`` is a file or a folder relative
  to the directory its ``root`` names (``VIDEO_LOCAL_DIR`` for videos, ``SOCCERNET_LOCAL_DIR``
  for SoccerNet frame sequences); a video belongs to the ``VIDEO_LOCAL_DIR`` row whose
  ``local_path`` is its longest matching prefix.
- ``weights.csv``: one row per weight file, keyed by its SHA-256.

Permission values (``analysis``, ``training``, ``redistribution``):

- ``yes-written``: written permission or a licence that grants it (cite it in
  ``permission_evidence``).
- ``owner-research-decision``: the owner decided to use it for research; the legal basis
  is not verified.
- ``unknown``: nobody has checked.
- ``no``: not permitted.

Gates: a run refuses an unregistered video and one whose analysis permission is ``no``.
Training refuses data whose training permission is not ``yes-written`` or
``owner-research-decision``. A run never reads as commercially cleared: its status is
``research-only`` or, at best, ``unverified`` (``commercial_status``).

Every column is required (empty values are allowed where noted); an unknown column is an
error, so a typo cannot hide a permission.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path, PurePosixPath

REGISTRY_DIR = "data/registry"
FOOTAGE_FILE = "footage.csv"
WEIGHTS_FILE = "weights.csv"

PERMISSIONS = ("yes-written", "owner-research-decision", "unknown", "no")
TRAINING_OK = ("yes-written", "owner-research-decision")
# The environment variables a footage row's ``local_path`` may be relative to.
VIDEO_ROOT = "VIDEO_LOCAL_DIR"
ROOTS = (VIDEO_ROOT, "SOCCERNET_LOCAL_DIR")
CAMERA_TYPES = ("broadcast", "tactical", "fixed", "panoramic", "mixed", "unknown")
# What the weights' provenance allows: research only, or nothing known against a
# commercial use (still not a clearance).
WEIGHTS_STATUS = ("research-only", "unverified")
RESEARCH_ONLY = "research-only"
UNVERIFIED = "unverified"


class RegistryError(ValueError):
    """A registry file is malformed, or a source is missing or not permitted."""


@dataclass(frozen=True)
class FootageSource:
    """One video source and what it may be used for.

    Attributes:
        source_id: unique id, e.g. ``streams_npl_vic_HbeU2pQQuas``.
        root: the environment variable ``local_path`` is relative to (``ROOTS``).
        local_path: file or folder relative to ``root``, POSIX separators.
        source_url: where it came from (may be empty for own footage).
        rights_holder: who holds the rights, as far as known.
        competition: competition or dataset name.
        match_id: match identifier, or empty for a dataset folder.
        camera_type: one of ``CAMERA_TYPES``.
        acquisition_method: how it was obtained (e.g. ``yt-dlp by hand, 2026-11-16``).
        resolution: e.g. ``1920x1080``; may be empty.
        fps: nominal frame rate as text; may be empty.
        provenance: where the decision or licence is recorded.
        analysis: permission to run analysis on it.
        training: permission to train or fine-tune on it.
        redistribution: permission to publish it or frames of it.
        permission_evidence: the document, licence or decision the permissions rest on.
        split: dataset split (``dev``, ``val``, ``test``, ``holdout`` or empty).
        annotation_status: e.g. ``none``, ``possession-intervals``.
        dataset_version: version of the dataset or footage set; may be empty.
        notes: free text.
    """

    source_id: str
    root: str
    local_path: str
    source_url: str
    rights_holder: str
    competition: str
    match_id: str
    camera_type: str
    acquisition_method: str
    resolution: str
    fps: str
    provenance: str
    analysis: str
    training: str
    redistribution: str
    permission_evidence: str
    split: str
    annotation_status: str
    dataset_version: str
    notes: str


@dataclass(frozen=True)
class WeightsEntry:
    """One weight file and its lineage.

    Attributes:
        weights_id: unique id, e.g. ``rfdetr_m_a6_1120``.
        sha256: the file's SHA-256, lower-case hex.
        file_name: file name as pinned in configs (informational).
        architecture: e.g. ``RF-DETR Medium``.
        code_licence: licence of the model code.
        weights_licence: licence declared for the weights, or ``none declared``.
        training_data: data the weights were trained on, base checkpoints included.
        parent_id: ``weights_id`` of the start checkpoint, or empty.
        status: one of ``WEIGHTS_STATUS``.
        permission_evidence: where the reading is recorded.
        notes: free text.
    """

    weights_id: str
    sha256: str
    file_name: str
    architecture: str
    code_licence: str
    weights_licence: str
    training_data: str
    parent_id: str
    status: str
    permission_evidence: str
    notes: str


@dataclass(frozen=True)
class Registry:
    """Both registry files, loaded and checked."""

    footage: tuple[FootageSource, ...]
    weights: tuple[WeightsEntry, ...]


_FOOTAGE_REQUIRED = (
    "source_id",
    "root",
    "local_path",
    "camera_type",
    "analysis",
    "training",
    "redistribution",
    "permission_evidence",
)
_WEIGHTS_REQUIRED = ("weights_id", "sha256", "status", "permission_evidence")


def _read_rows(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise RegistryError(f"registry file not found: {path}")
    with path.open(newline="", encoding="utf8") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        missing = [c for c in columns if c not in header]
        unknown = [c for c in header if c not in columns]
        if missing or unknown:
            raise RegistryError(
                f"{path}: columns must be exactly {list(columns)}; "
                f"missing {missing}, unknown {unknown}"
            )
        return [{k: (v or "").strip() for k, v in row.items()} for row in reader]


def _check_choice(where: str, name: str, value: str, choices: Sequence[str]) -> None:
    if value not in choices:
        raise RegistryError(f"{where}: {name} {value!r} is not one of {list(choices)}")


def parse_footage(rows: Iterable[dict[str, str]], where: str = "footage") -> list[FootageSource]:
    """Footage rows checked: required values, permission and camera values, unique ids,
    relative paths without ``..``."""
    out: list[FootageSource] = []
    seen: set[str] = set()
    for i, row in enumerate(rows, start=2):
        at = f"{where} line {i}"
        for name in _FOOTAGE_REQUIRED:
            if not row[name]:
                raise RegistryError(f"{at}: {name} is empty")
        for name in ("analysis", "training", "redistribution"):
            _check_choice(at, name, row[name], PERMISSIONS)
        _check_choice(at, "camera_type", row["camera_type"], CAMERA_TYPES)
        _check_choice(at, "root", row["root"], ROOTS)
        local = PurePosixPath(row["local_path"])
        if local.is_absolute() or ".." in local.parts:
            raise RegistryError(f"{at}: local_path must be relative without '..': {local}")
        if row["source_id"] in seen:
            raise RegistryError(f"{at}: duplicate source_id {row['source_id']!r}")
        seen.add(row["source_id"])
        out.append(FootageSource(**row))
    return out


def parse_weights(rows: Iterable[dict[str, str]], where: str = "weights") -> list[WeightsEntry]:
    """Weights rows checked: required values, status, unique ids and hashes, hash format."""
    out: list[WeightsEntry] = []
    ids: set[str] = set()
    hashes: set[str] = set()
    for i, row in enumerate(rows, start=2):
        at = f"{where} line {i}"
        for name in _WEIGHTS_REQUIRED:
            if not row[name]:
                raise RegistryError(f"{at}: {name} is empty")
        _check_choice(at, "status", row["status"], WEIGHTS_STATUS)
        sha = row["sha256"]
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise RegistryError(f"{at}: sha256 must be 64 lower-case hex characters")
        if row["weights_id"] in ids or sha in hashes:
            raise RegistryError(f"{at}: duplicate weights_id or sha256")
        ids.add(row["weights_id"])
        hashes.add(sha)
        out.append(WeightsEntry(**row))
    return out


def footage_columns() -> list[str]:
    return [f.name for f in fields(FootageSource)]


def weights_columns() -> list[str]:
    return [f.name for f in fields(WeightsEntry)]


def load_registry(directory: Path) -> Registry:
    """Read and check ``footage.csv`` and ``weights.csv`` in ``directory``.

    Raises:
        RegistryError: if a file is missing or malformed.
    """
    footage_path = directory / FOOTAGE_FILE
    weights_path = directory / WEIGHTS_FILE
    footage = parse_footage(_read_rows(footage_path, footage_columns()), str(footage_path))
    weights = parse_weights(_read_rows(weights_path, weights_columns()), str(weights_path))
    return Registry(tuple(footage), tuple(weights))


def footage_for(
    path: Path, root_dir: Path, registry: Registry, root: str = VIDEO_ROOT
) -> FootageSource:
    """The registry row of ``path``: of the rows under ``root`` (an environment variable
    of ``ROOTS``, whose directory is ``root_dir``), the longest ``local_path`` that is the
    path relative to ``root_dir`` or one of its parents.

    Raises:
        RegistryError: if the path is outside ``root_dir`` or no row covers it.
    """
    _check_choice("footage_for", "root", root, ROOTS)
    try:
        rel = PurePosixPath(path.resolve().relative_to(root_dir.resolve()).as_posix())
    except ValueError as err:
        raise RegistryError(f"{path} is not under {root} {root_dir}") from err
    best: FootageSource | None = None
    for source in registry.footage:
        if source.root != root:
            continue
        local = PurePosixPath(source.local_path)
        if (rel == local or local in rel.parents) and (
            best is None or len(local.parts) > len(PurePosixPath(best.local_path).parts)
        ):
            best = source
    if best is None:
        raise RegistryError(
            f"{rel} has no row in the footage registry; add one with its permissions "
            f"before analysing it"
        )
    return best


def weights_for(sha256: str, registry: Registry) -> WeightsEntry:
    """The registry row of a weight file by its SHA-256.

    Raises:
        RegistryError: if no row has this hash.
    """
    for entry in registry.weights:
        if entry.sha256 == sha256.lower():
            return entry
    raise RegistryError(f"weights {sha256[:12]}... have no row in the weights registry")


def file_sha256(path: Path) -> str:
    """The SHA-256 of a file, lower-case hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pinned_weights(path: Path, sha256: str) -> Path:
    """``path`` if the file there has the pinned SHA-256. Never downloads anything.

    Raises:
        RegistryError: if the file is missing or has another hash.
    """
    if not path.is_file():
        raise RegistryError(f"weights not found at {path}; place the file by hand")
    if (got := file_sha256(path)) != sha256.lower():
        raise RegistryError(f"{path}: SHA-256 {got[:12]}..., pinned {sha256[:12]}...")
    return path


def require_analysis(source: FootageSource) -> None:
    """Raises ``RegistryError`` if the source may not be analysed."""
    if source.analysis == "no":
        raise RegistryError(f"{source.source_id}: analysis is not permitted")


def require_training(source: FootageSource) -> None:
    """Raises ``RegistryError`` unless training on the source is permitted."""
    if source.training not in TRAINING_OK:
        raise RegistryError(
            f"{source.source_id}: training permission is {source.training!r}; "
            f"training needs one of {list(TRAINING_OK)}"
        )


def commercial_status(footage: Sequence[FootageSource], weights: Sequence[WeightsEntry]) -> str:
    """``research-only`` if any input rests on a research-only basis, else
    ``unverified``. Never a clearance: that needs a legal reading, not a registry."""
    research = any(s.analysis != "yes-written" for s in footage) or any(
        w.status == RESEARCH_ONLY for w in weights
    )
    return RESEARCH_ONLY if research else UNVERIFIED


def provenance(
    footage: Sequence[FootageSource], weights: Sequence[WeightsEntry]
) -> dict[str, object]:
    """What a ``run.json`` records about the registry rows a run used."""
    return {
        "footage": [asdict(s) for s in footage],
        "weights": [asdict(w) for w in weights],
        "commercial_status": commercial_status(footage, weights),
    }
