"""Single-channel dereverberation by spectral late-reverb suppression.

Reverberation adds a decaying tail to each time-frequency bin. A simple and
robust single-channel approach models the late-reverb power as an
exponentially weighted sum of past frame powers and subtracts it, much like
spectral subtraction but with a per-bin reverb estimate. This does not touch
the direct sound, only the smeared tail.
"""

from __future__ import annotations

import numpy as np

from revoice.stft import StftConfig, istft, magphase, stft
from revoice.typing import Signal, Spectrogram


def late_reverb_power(power: Spectrogram, decay: float, delay: int) -> Spectrogram:
    """Estimate the late-reverberation power spectrogram.

    Each frame's reverb estimate is a decayed copy of the frame ``delay``
    steps earlier, accumulated recursively. ``decay`` in (0, 1) sets the
    reverb tail strength.
    """
    if not 0.0 < decay < 1.0:
        raise ValueError("decay must be in (0, 1)")
    if delay < 1:
        raise ValueError("delay must be >= 1")

    est = np.zeros_like(power)
    for t in range(delay, power.shape[0]):
        est[t] = decay * (power[t - delay] + est[t - delay])
    return est
