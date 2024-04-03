"""Single-channel spectral denoising.

The classic family of short-time spectral attenuation methods is
implemented here: spectral subtraction and a Wiener-style gain. Both take a
noisy waveform, estimate a noise floor, and apply a real-valued gain to each
STFT bin before resynthesis. The noisy phase is kept unchanged, which is
standard for these magnitude-domain methods.
"""

from __future__ import annotations

import numpy as np

from revoice.noise import percentile_noise
from revoice.stft import StftConfig, istft, magphase, stft
from revoice.typing import Signal, Spectrogram


def spectral_subtraction_gain(
    mag: Spectrogram,
    noise_mag: Signal,
    *,
    oversubtraction: float = 1.5,
    floor: float = 0.02,
) -> Spectrogram:
    """Compute a spectral-subtraction gain mask.

    ``oversubtraction`` scales how aggressively the noise estimate is
    removed; ``floor`` keeps a small residual gain so musical noise is not
    replaced by hard spectral holes.
    """
    noise = oversubtraction * noise_mag[None, :]
    gain = 1.0 - noise / np.maximum(mag, 1e-12)
    return np.clip(gain, floor, 1.0)
