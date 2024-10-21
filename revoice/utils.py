"""Low-level array helpers: framing, overlap-add, padding."""

from __future__ import annotations

import numpy as np

from revoice._typing import Signal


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


def pad_center(signal: Signal, pad: int) -> Signal:
    """Reflect-pad ``pad`` samples on both ends of ``signal``.

    Reflection avoids the spectral discontinuities that zero-padding would
    introduce at the very start and end of an utterance.
    """
    if pad < 0:
        raise ValueError("pad must be non-negative")
    # np.pad's reflect mode needs at least `pad` samples to reflect against.
    pad = min(pad, max(signal.shape[0] - 1, 0))
    if pad == 0:
        return signal.copy()
    return np.pad(signal, pad, mode="reflect")


def overlap_add(frames: Signal, hop: int, length: int, window: Signal) -> Signal:
    """Reconstruct a signal from windowed ``frames`` by overlap-add.

    The synthesis window is folded back in and the accumulated window power
    is divided out, so a matching analysis/synthesis window pair yields
    perfect reconstruction where the COLA sum is non-zero.
    """
    if frames.ndim != 2:
        raise ValueError("frames must be 2-D (n_frames, frame_length)")
    n_frames, frame_length = frames.shape
    out = np.zeros(length + frame_length, dtype=np.float64)
    norm = np.zeros(length + frame_length, dtype=np.float64)

    # Scatter every frame into the output in one vectorised pass. `offsets`
    # holds the absolute sample index of each (frame, tap) pair. np.add.at
    # does not broadcast the value array, so the window is broadcast by hand.
    starts = hop * np.arange(n_frames)
    offsets = starts[:, None] + np.arange(frame_length)[None, :]
    win_sq = np.broadcast_to(window**2, offsets.shape)
    np.add.at(out, offsets, frames * window)
    np.add.at(norm, offsets, win_sq)

    out = out[:length]
    norm = norm[:length]
    nonzero = norm > 1e-12
    out[nonzero] /= norm[nonzero]
    return out
