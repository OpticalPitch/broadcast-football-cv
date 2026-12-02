"""Pitch dimensions in metres, shared by the product and the research line.

Kept apart from ``bfcv.calibration`` (research: TVCalib) so a product module can use them
without importing a research module.
"""

from __future__ import annotations

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
