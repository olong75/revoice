"""Single-channel dereverberation by spectral late-reverb suppression.

Reverberation adds a decaying tail to each time-frequency bin. A simple and
robust single-channel approach models the late-reverb power as an
exponentially weighted sum of past frame powers and subtracts it, much like
spectral subtraction but with a per-bin reverb estimate. This does not touch
the direct sound, only the smeared tail.
"""

from __future__ import annotations

import numpy as np

from revoice._typing import Signal, Spectrogram
from revoice.stft import StftConfig, istft, magphase, stft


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


def dereverb(
    signal: Signal,
    *,
    decay: float = 0.4,
    delay: int = 3,
    floor: float = 0.05,
    config: StftConfig | None = None,
) -> Signal:
    """Suppress late reverberation in a mono signal.

    A per-bin gain removes the estimated late-reverb power from the observed
    power. ``floor`` bounds the gain so the direct sound is preserved even in
    strongly reverberant frames. The noisy phase is kept.

    Args:
        signal: Reverberant mono waveform.
        decay: Reverb tail decay factor in (0, 1); larger removes more.
        delay: Frame delay before the late tail begins.
        floor: Minimum spectral gain.
        config: STFT parameters.

    Returns:
        The dereverberated waveform, same length as the input.
    """
    cfg = config or StftConfig()
    spec = stft(signal, cfg)
    if spec.shape[0] == 0:
        return signal.astype(np.float64).copy()
    mag, phase = magphase(spec)
    power = mag**2
    reverb = late_reverb_power(power, decay, delay)
    gain = 1.0 - reverb / np.maximum(power, 1e-12)
    gain = np.clip(gain, floor, 1.0)
    out_spec = (np.sqrt(gain) * mag) * np.exp(1j * phase)
    return istft(out_spec.astype(np.complex128), len(signal), cfg)
