"""Objective quality and intelligibility metrics.

These are lightweight, dependency-free approximations meant for regression
testing and relative comparison, not calibrated replacements for the ITU
standards. They intentionally mirror the *shape* of well-known measures:

* :func:`snr` / :func:`segmental_snr` — signal-to-noise ratios in dB
* :func:`log_spectral_distance` — spectral envelope distortion
* :func:`stoi` — a short-time intelligibility proxy in [0, 1]
* :func:`pesq` — a perceptual-quality proxy roughly on the MOS-LQO scale
"""

from __future__ import annotations

import numpy as np

from revoice.typing import Signal
from revoice.utils import as_float_signal
from revoice.stft import StftConfig, stft


def _align(reference: Signal, degraded: Signal) -> tuple[Signal, Signal]:
    """Trim both signals to the common length and coerce to float."""
    ref = as_float_signal(reference)
    deg = as_float_signal(degraded)
    n = min(ref.shape[0], deg.shape[0])
    return ref[:n], deg[:n]


def snr(reference: Signal, degraded: Signal) -> float:
    """Global signal-to-noise ratio in dB.

    The reference is treated as the clean signal and ``reference - degraded``
    as the error.
    """
    ref, deg = _align(reference, degraded)
    noise = ref - deg
    denom = float(np.sum(noise**2)) + 1e-12
    return 10.0 * np.log10((float(np.sum(ref**2)) + 1e-12) / denom)


def segmental_snr(
    reference: Signal,
    degraded: Signal,
    *,
    frame_length: int = 256,
    hop: int = 128,
    floor_db: float = -10.0,
    ceil_db: float = 35.0,
) -> float:
    """Mean per-frame SNR in dB, clamped to a sensible range.

    Segmental SNR correlates better with perception than global SNR because
    it does not let a few high-energy frames dominate. Per-frame values are
    clamped to ``[floor_db, ceil_db]`` before averaging.
    """
    ref, deg = _align(reference, degraded)
    noise = ref - deg
    scores = []
    for start in range(0, max(len(ref) - frame_length + 1, 0), hop):
        seg_ref = ref[start : start + frame_length]
        seg_noise = noise[start : start + frame_length]
        ratio = (np.sum(seg_ref**2) + 1e-12) / (np.sum(seg_noise**2) + 1e-12)
        scores.append(np.clip(10.0 * np.log10(ratio), floor_db, ceil_db))
    return float(np.mean(scores)) if scores else ceil_db


def log_spectral_distance(
    reference: Signal,
    degraded: Signal,
    *,
    config: StftConfig | None = None,
) -> float:
    """Mean log-spectral distance (dB) between two signals.

    For each frame the RMS difference of the log-power spectra is taken, then
    averaged over frames. Lower is better; 0 means identical spectra.
    """
    cfg = config or StftConfig()
    ref, deg = _align(reference, degraded)
    ref_mag = np.abs(stft(ref, cfg))
    deg_mag = np.abs(stft(deg, cfg))
    n = min(ref_mag.shape[0], deg_mag.shape[0])
    if n == 0:
        return 0.0
    log_ref = 10.0 * np.log10(ref_mag[:n] ** 2 + 1e-12)
    log_deg = 10.0 * np.log10(deg_mag[:n] ** 2 + 1e-12)
    per_frame = np.sqrt(np.mean((log_ref - log_deg) ** 2, axis=1))
    return float(np.mean(per_frame))
