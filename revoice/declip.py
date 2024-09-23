"""Declipping: detect and reconstruct clipped samples.

Hard clipping flattens waveform peaks at a saturation level. Clipped samples
are first detected as runs sitting at (or beyond) the observed peak, then the
missing peaks are reconstructed by cubic interpolation across each clipped
region using the reliable samples on either side.
"""

from __future__ import annotations

import numpy as np

from revoice._typing import Signal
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


def _clipped_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) half-open index ranges of contiguous True runs."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def declip(signal: Signal, *, threshold: float | None = None) -> Signal:
    """Reconstruct clipped regions by cubic interpolation.

    Each run of clipped samples is replaced by a cubic polynomial fitted to a
    few reliable samples on each side, which restores the rounded peak shape
    that hard clipping removed. Regions touching the signal edges, where no
    context is available on one side, are left unchanged.

    Args:
        signal: Clipped mono waveform.
        threshold: Clip magnitude; auto-detected from the peak when omitted.

    Returns:
        The declipped waveform, same length as the input.
    """
    x = as_float_signal(signal).copy()
    mask = detect_clipping(x, threshold=threshold)
    if not mask.any():
        return x

    n = x.shape[0]
    for start, end in _clipped_runs(mask):
        left = start - 1
        right = end
        if left < 1 or right >= n - 1:
            continue  # not enough reliable context at the edges
        support_l = [left - 1, left]
        support_r = [right, right + 1]
        xs = np.array(support_l + support_r, dtype=np.float64)
        ys = x[xs.astype(int)]
        coeffs = np.polyfit(xs, ys, deg=3)
        idx = np.arange(start, end, dtype=np.float64)
        x[start:end] = np.polyval(coeffs, idx)
    return x
