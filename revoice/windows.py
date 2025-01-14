"""Analysis windows for STFT processing.

Windows use the periodic (DFT-even) definition, ``w[n] = f(2*pi*n/N)`` for
``n`` in ``0..N-1``. This is the form that gives *exact* perfect
reconstruction under constant-overlap-add (COLA) for the usual hop sizes,
and is what STFT/OLA pipelines expect. :func:`check_cola` verifies the
condition numerically.
"""

from __future__ import annotations

import numpy as np

from revoice._typing import Signal

_WINDOWS = ("hann", "hamming", "cosine", "sqrt_hann")


def _periodic_phase(length: int) -> Signal:
    """Return ``2*pi*n/length`` for a periodic window of ``length`` samples."""
    return 2.0 * np.pi * np.arange(length, dtype=np.float64) / length


def hann(length: int) -> Signal:
    """Periodic Hann window."""
    return 0.5 - 0.5 * np.cos(_periodic_phase(length))


def hamming(length: int) -> Signal:
    """Periodic Hamming window."""
    return 0.54 - 0.46 * np.cos(_periodic_phase(length))


def cosine(length: int) -> Signal:
    """Periodic cosine (sine) window."""
    values = np.sin(np.pi * np.arange(length, dtype=np.float64) / length)
    return np.asarray(values, dtype=np.float64)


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

    The hop-shifted copies of ``window`` must sum to a constant. The sum is
    evaluated circularly over one window period, which is exact for the
    periodic windows above when ``hop`` divides the length. Returns True
    when the overlapped sum is constant within ``tol``.
    """
    if hop <= 0:
        raise ValueError("hop must be positive")
    n = window.shape[0]
    acc = np.zeros(n, dtype=np.float64)
    for start in range(0, n, hop):
        acc += np.roll(window, start)
    return bool(np.ptp(acc) <= tol * max(1.0, float(np.max(acc))))
