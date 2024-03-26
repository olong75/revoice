"""Noise power spectral density estimation.

Two estimators are provided: a simple percentile floor over the whole
utterance, and a recursive minimum tracker that adapts frame-by-frame for
non-stationary noise. Both operate on a magnitude spectrogram and return a
per-bin noise magnitude estimate.
"""

from __future__ import annotations

import numpy as np

from revoice.typing import Signal, Spectrogram


def percentile_noise(magnitude: Spectrogram, percentile: float = 10.0) -> Signal:
    """Estimate a stationary noise floor per frequency bin.

    Speech is sparse in time, so a low percentile of each bin's magnitude
    over time is dominated by the noise rather than the speech.
    """
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be in [0, 100]")
    if magnitude.ndim != 2:
        raise ValueError("magnitude must be a 2-D spectrogram")
    return np.percentile(magnitude, percentile, axis=0)
