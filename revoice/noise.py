"""Noise power spectral density estimation.

Two estimators are provided: a simple percentile floor over the whole
utterance, and a recursive minimum tracker that adapts frame-by-frame for
non-stationary noise. Both operate on a magnitude spectrogram and return a
per-bin noise magnitude estimate.
"""

from __future__ import annotations

import numpy as np

from revoice._typing import Signal, Spectrogram


def percentile_noise(magnitude: Spectrogram, percentile: float = 10.0) -> Signal:
    """Estimate a stationary noise floor per frequency bin.

    Speech is sparse in time, so a low percentile of each bin's magnitude
    over time is dominated by the noise rather than the speech.
    """
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be in [0, 100]")
    if magnitude.ndim != 2:
        raise ValueError("magnitude must be a 2-D spectrogram")
    return np.asarray(np.percentile(magnitude, percentile, axis=0), dtype=np.float64)


def minimum_tracking(
    magnitude: Spectrogram,
    *,
    smoothing: float = 0.9,
    search_frames: int = 40,
) -> Spectrogram:
    """Track the noise floor per bin with a sliding minimum.

    The power is first smoothed with a first-order recursion, then the noise
    estimate follows the running minimum over a window of ``search_frames``.
    This adapts to slowly varying noise while ignoring speech bursts. Returns
    a spectrogram of the same shape as the input.
    """
    if not 0.0 <= smoothing < 1.0:
        raise ValueError("smoothing must be in [0, 1)")
    if search_frames < 1:
        raise ValueError("search_frames must be >= 1")

    power = magnitude**2
    n_frames, n_bins = power.shape
    smoothed = np.empty_like(power)
    prev = power[0] if n_frames else np.zeros(n_bins)
    for t in range(n_frames):
        prev = smoothing * prev + (1.0 - smoothing) * power[t]
        smoothed[t] = prev

    noise = np.empty_like(smoothed)
    for t in range(n_frames):
        lo = max(0, t - search_frames + 1)
        noise[t] = smoothed[lo : t + 1].min(axis=0)
    return np.sqrt(noise)
