"""Degradation simulators for building reproducible test material.

These helpers take a clean signal and apply a controllable degradation:
additive noise at a target SNR, synthetic room reverberation, hard clipping,
and random packet loss. They are the inverse side of the restoration
methods and make it easy to assemble evaluation sets offline.
"""

from __future__ import annotations

import numpy as np

from revoice.typing import Signal
from revoice.utils import as_float_signal


def add_noise(
    signal: Signal,
    snr_db: float,
    *,
    rng: np.random.Generator | None = None,
    color: str = "white",
) -> Signal:
    """Add Gaussian noise scaled to a target SNR in dB.

    Args:
        signal: Clean mono waveform.
        snr_db: Desired signal-to-noise ratio in decibels.
        rng: Optional NumPy generator for reproducibility.
        color: ``"white"`` or ``"pink"`` noise spectrum.

    Returns:
        The noisy signal.
    """
    x = as_float_signal(signal)
    gen = rng or np.random.default_rng()
    noise = gen.standard_normal(x.shape[0])
    if color == "pink":
        noise = _pinkify(noise)
    elif color != "white":
        raise ValueError(f"unknown noise color {color!r}")
    sig_power = float(np.mean(x**2)) + 1e-12
    noise_power = float(np.mean(noise**2)) + 1e-12
    target = sig_power / (10.0 ** (snr_db / 10.0))
    noise *= np.sqrt(target / noise_power)
    return x + noise


def _pinkify(white: Signal) -> Signal:
    """Shape white noise toward a 1/f (pink) spectrum in the DFT domain."""
    spec = np.fft.rfft(white)
    freqs = np.arange(spec.shape[0])
    scale = np.ones_like(freqs, dtype=np.float64)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    return np.fft.irfft(spec * scale, n=white.shape[0])
