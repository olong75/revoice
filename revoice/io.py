"""Minimal WAV I/O with no third-party audio dependency.

Only PCM WAV files are supported. Samples are returned as float64 in
[-1, 1). This keeps the toolkit offline-first and dependency-light.
"""

from __future__ import annotations

from revoice.typing import Signal


def read_wav(path: str) -> tuple[Signal, int]:
    """Read a mono PCM WAV file.

    Returns:
        A tuple of (samples, sample_rate).
    """
    raise NotImplementedError


def write_wav(path: str, signal: Signal, sample_rate: int) -> None:
    """Write a mono signal to a 16-bit PCM WAV file."""
    raise NotImplementedError
