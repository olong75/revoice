"""Declipping: detect and reconstruct clipped samples.

Hard clipping flattens waveform peaks at a saturation level. Clipped samples
are first detected as runs sitting at (or beyond) the observed peak, then the
missing peaks are reconstructed by cubic interpolation across each clipped
region using the reliable samples on either side.
"""

from __future__ import annotations

import numpy as np

from revoice.typing import Signal
from revoice.utils import as_float_signal


def detect_clipping(signal: Signal, *, threshold: float | None = None) -> np.ndarray:
    """Return a boolean mask of samples that look clipped.

    A sample is flagged when its magnitude is at or above ``threshold``. When
    ``threshold`` is None it defaults to just under the signal's peak, which
    matches hard clipping at full scale.
    """
    x = as_float_signal(signal)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak == 0.0:
        return np.zeros_like(x, dtype=bool)
    thr = threshold if threshold is not None else 0.999 * peak
    return np.abs(x) >= thr
