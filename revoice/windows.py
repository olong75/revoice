"""Analysis windows for STFT processing.

All windows are returned as float64 arrays. For overlap-add reconstruction
the pair (window, hop) must satisfy the constant-overlap-add (COLA)
condition; :func:`check_cola` verifies it numerically.
"""

from __future__ import annotations

import numpy as np

from revoice.typing import Signal

_WINDOWS = ("hann", "hamming", "cosine", "sqrt_hann")


def _sym_range(length: int) -> Signal:
    """Return ``n / (length - 1)`` for a symmetric window of ``length``."""
    if length == 1:
        return np.zeros(1, dtype=np.float64)
    return np.arange(length, dtype=np.float64) / (length - 1)


def hann(length: int) -> Signal:
    """Symmetric Hann window."""
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * _sym_range(length))


def hamming(length: int) -> Signal:
    """Symmetric Hamming window."""
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * _sym_range(length))


def cosine(length: int) -> Signal:
    """Cosine (sine) window."""
    return np.sin(np.pi * _sym_range(length))


def get_window(name: str, length: int) -> Signal:
    """Return a window of ``length`` samples by name."""
    if length <= 0:
        raise ValueError("window length must be positive")
    builders = {"hann": hann, "hamming": hamming, "cosine": cosine}
    if name in builders:
        return builders[name](length).astype(np.float64)
    raise ValueError(f"unknown window {name!r}; available: {_WINDOWS}")
