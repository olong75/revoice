"""Degradation simulators for building reproducible test material.

These helpers take a clean signal and apply a controllable degradation:
additive noise at a target SNR, synthetic room reverberation, hard clipping,
and random packet loss. They are the inverse side of the restoration
methods and make it easy to assemble evaluation sets offline.
"""

from __future__ import annotations

import numpy as np

from revoice._typing import Signal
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


def add_reverb(
    signal: Signal,
    *,
    rt60: float = 0.4,
    sample_rate: int = 16000,
    rng: np.random.Generator | None = None,
) -> Signal:
    """Convolve with a synthetic exponentially-decaying room response.

    ``rt60`` is the reverberation time (seconds) over which the tail decays
    by 60 dB. The impulse response is white noise under an exponential
    envelope, truncated at the point it becomes inaudible.
    """
    if rt60 <= 0:
        raise ValueError("rt60 must be positive")
    x = as_float_signal(signal)
    gen = rng or np.random.default_rng()
    length = int(rt60 * sample_rate)
    decay = np.exp(-6.9078 * np.arange(length) / max(length, 1))  # ln(1000)=6.9078
    ir = gen.standard_normal(length) * decay
    ir[0] = 1.0  # keep the direct path
    wet = np.convolve(x, ir)[: x.shape[0]]
    peak = float(np.max(np.abs(wet))) + 1e-12
    return wet / peak * float(np.max(np.abs(x)) + 1e-12)


def clip(signal: Signal, threshold: float) -> Signal:
    """Hard-clip a signal at +/- ``threshold``."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    return np.clip(as_float_signal(signal), -threshold, threshold)


def drop_packets(
    signal: Signal,
    *,
    packet_ms: float = 20.0,
    loss_rate: float = 0.1,
    sample_rate: int = 16000,
    rng: np.random.Generator | None = None,
) -> tuple[Signal, np.ndarray]:
    """Randomly zero out fixed-size packets to simulate network loss.

    Returns the corrupted signal and the boolean loss mask (True where a
    sample was dropped), which can be fed straight into
    :func:`revoice.plc.conceal`.
    """
    if not 0.0 <= loss_rate <= 1.0:
        raise ValueError("loss_rate must be in [0, 1]")
    x = as_float_signal(signal).copy()
    gen = rng or np.random.default_rng()
    packet = max(1, int(packet_ms * sample_rate / 1000.0))
    lost = np.zeros(x.shape[0], dtype=bool)
    for start in range(0, x.shape[0], packet):
        if gen.random() < loss_rate:
            lost[start : start + packet] = True
    x[lost] = 0.0
    return x, lost
