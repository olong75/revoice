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


def sqrt_hann(length: int) -> Signal:
    """Square-root Hann window.

    Applying it on both analysis and synthesis gives an effective Hann
    weighting, which is a common choice for spectral-gain processing.
    """
    return np.sqrt(hann(length))


def get_window(name: str, length: int) -> Signal:
    """Return a window of ``length`` samples by name."""
    if length <= 0:
        raise ValueError("window length must be positive")
    builders = {
        "hann": hann,
        "hamming": hamming,
        "cosine": cosine,
        "sqrt_hann": sqrt_hann,
    }
    if name in builders:
        return builders[name](length).astype(np.float64)
    raise ValueError(f"unknown window {name!r}; available: {_WINDOWS}")


def check_cola(window: Signal, hop: int, *, tol: float = 1e-6) -> bool:
    """Check the constant-overlap-add condition for ``window`` and ``hop``.

    The overlapped, hop-shifted copies of ``window`` must sum to a constant
    across a full period. Returns True when they do (within ``tol``).
    """
    if hop <= 0:
        raise ValueError("hop must be positive")
    n = window.shape[0]
    acc = np.zeros(n, dtype=np.float64)
    for start in range(0, n, hop):
        idx = (np.arange(n) + start) % n
        acc[idx] += window
    return bool(np.ptp(acc) <= tol * max(1.0, float(np.max(acc))))

