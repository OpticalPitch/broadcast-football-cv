"""Trained touch models on disk (E1 task 3): the touch classifier and the attribution
ranker, fitted on all labelled clips and applied to clips without labels.

A model directory holds ``model.pkl`` (the fitted model, pickled) and ``card.json``
(what it was fitted on: config, commit, training clips, feature columns, the threshold
and the settings it must be applied with, the sha256 of ``model.pkl``). The pickle is
read only from a directory this code wrote and only after its checksum matches the
card; never load a model directory from elsewhere.

Weights fitted on the SoccerNet clips are research only (``docs/licensing.md``).
"""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

MODEL_FILE = "model.pkl"
CARD_FILE = "card.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_model(directory: Path, model: object, card: Mapping[str, Any]) -> None:
    """Write the model and its card; the card gets the model file's sha256.

    Raises:
        ValueError: if the card names a ``sha256`` of its own.
    """
    if "sha256" in card:
        raise ValueError("the card's sha256 is written by save_model")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MODEL_FILE
    with open(path, "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    full = {**card, "sha256": _sha256(path)}
    (directory / CARD_FILE).write_text(json.dumps(full, indent=2, sort_keys=True) + "\n")


def load_model(directory: Path, kind: str) -> tuple[Any, dict[str, Any]]:
    """The model and card of a directory written by ``save_model``.

    Args:
        directory: the model directory.
        kind: the ``kind`` the card must name, e.g. ``touch_classifier``.

    Raises:
        FileNotFoundError: if the model or the card is missing.
        ValueError: if the card names another kind or the checksum does not match.
    """
    card_path, path = directory / CARD_FILE, directory / MODEL_FILE
    for p in (card_path, path):
        if not p.is_file():
            raise FileNotFoundError(f"no trained model: {p}")
    card = json.loads(card_path.read_text())
    if card.get("kind") != kind:
        raise ValueError(f"{directory}: a {card.get('kind')!r} model, not {kind!r}")
    if _sha256(path) != card.get("sha256"):
        raise ValueError(f"{directory}: {MODEL_FILE} does not match the sha256 of its card")
    with open(path, "rb") as f:
        return pickle.load(f), card
