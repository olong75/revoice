"""Low-level array helpers: framing, overlap-add, padding."""

from __future__ import annotations

import numpy as np

from revoice.typing import Signal


def as_float_signal(x: object) -> Signal:
    """Coerce input to a contiguous 1-D float64 array.

    Raises:
        ValueError: if the input is not one-dimensional.
    """
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"expected a mono 1-D signal, got shape {arr.shape}")
    return arr


def frame(signal: Signal, frame_length: int, hop: int) -> Signal:
    """Slice ``signal`` into overlapping frames.

    Returns an array shaped ``(n_frames, frame_length)``. The signal is not
    padded here; any trailing samples that do not fill a whole frame are
    dropped. Use :func:`pad_center` beforehand if you need edge coverage.
    """
    if frame_length <= 0 or hop <= 0:
        raise ValueError("frame_length and hop must be positive")
    n = signal.shape[0]
    if n < frame_length:
        return np.empty((0, frame_length), dtype=np.float64)
    n_frames = 1 + (n - frame_length) // hop
    idx = np.arange(frame_length)[None, :] + hop * np.arange(n_frames)[:, None]
    return signal[idx]
