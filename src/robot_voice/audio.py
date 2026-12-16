"""Type and sample-rate definitions for synthetic, in-memory audio arrays.

This export deliberately provides no file/device input or audio playback.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
Samples = np.ndarray
