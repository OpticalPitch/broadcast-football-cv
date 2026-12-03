"""The pilot pipeline as library functions (audit 2026-12-02, Phase 1 part B).

A club's match from the analyst's kick times to the pilot report, in steps that take
configs and data and return data, so each can be tested without a video or a detector:

- ``models``: the detector on tiles and the learned kit feature, from pinned weights.
- ``camera``: video pixels to pitch metres (the review's calibration), its held-out mark
  check, its fingerprint and the set-piece drift check (W4).
- ``prelabels``: ``bfcv run`` of a ``team_review`` config, the pre-labels per set piece.
- ``evaluation``: ``bfcv eval`` of a ``team_review`` config against SoccerTrack v2 GSR.
- ``after_kick``: the seconds after each kick near the box, tracked and linked.
- ``report``: ``bfcv run`` of a ``pilot_report`` config, its table, clips and document.
- ``briefing``: ``bfcv run`` of a ``corner_briefing`` config, one opponent's corners over
  up to three matches from their completed reports.

``bfcv.pilot_runs`` is the command layer over these: it prints, turns ``PilotError`` into
exit code 1, and drives the analyst's windows. ``bfcv.cli`` parses the arguments and the
config. Product code: nothing here imports a research module
(``tests/test_import_firewall.py``).
"""

from __future__ import annotations

from collections.abc import Callable

# Progress lines for the analyst; the commands print them, tests may collect them.
Log = Callable[[str], None]


class PilotError(RuntimeError):
    """A run cannot go on: an input is missing, stale or refused. The message is for the
    analyst and says what to do; the commands print it and exit 1."""


def progress(line: str) -> None:
    """The default ``Log``: print and flush, so a long run shows where it is."""
    print(line, flush=True)
