"""Single-channel spectral denoising.

The classic family of short-time spectral attenuation methods is
implemented here: spectral subtraction and a Wiener-style gain. Both take a
noisy waveform, estimate a noise floor, and apply a real-valued gain to each
STFT bin before resynthesis. The noisy phase is kept unchanged, which is
standard for these magnitude-domain methods.
"""

from __future__ import annotations

import numpy as np

from revoice._typing import Signal, Spectrogram
from revoice.noise import percentile_noise
from revoice.stft import StftConfig, istft, magphase, stft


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
    return np.asarray(np.clip(gain, floor, 1.0), dtype=np.float64)


def wiener_gain(
    mag: Spectrogram,
    noise_mag: Signal,
    *,
    floor: float = 0.02,
) -> Spectrogram:
    """Compute a Wiener gain from an a-posteriori SNR estimate.

    The gain is ``xi / (xi + 1)`` where ``xi`` is the estimated a-priori SNR,
    obtained here with a decision-directed style clamp of the noisy power to
    the noise power. ``floor`` bounds the gain from below.
    """
    noise_power = np.maximum(noise_mag[None, :] ** 2, 1e-12)
    snr_post = mag**2 / noise_power
    xi = np.maximum(snr_post - 1.0, 0.0)
    gain = xi / (xi + 1.0)
    return np.asarray(np.clip(gain, floor, 1.0), dtype=np.float64)


def denoise(
    signal: Signal,
    *,
    method: str = "wiener",
    config: StftConfig | None = None,
    noise_percentile: float = 10.0,
    oversubtraction: float = 1.5,
    floor: float = 0.02,
) -> Signal:
    """Denoise a noisy speech signal by short-time spectral attenuation.

    Args:
        signal: Noisy mono waveform.
        method: ``"wiener"`` or ``"spectral_subtraction"``.
        config: STFT parameters; a sensible default is used when omitted.
        noise_percentile: Percentile used to estimate the stationary floor.
        oversubtraction: Over-subtraction factor (spectral subtraction only).
        floor: Minimum spectral gain.

    Returns:
        The denoised waveform, same length as the input.
    """
    cfg = config or StftConfig()
    spec = stft(signal, cfg)
    if spec.shape[0] == 0:
        return signal.astype(np.float64).copy()
    mag, phase = magphase(spec)
    if not np.any(mag > 0.0):
        # Silent input: nothing to attenuate, and the gain would divide 0/0.
        return signal.astype(np.float64).copy()
    noise_mag = percentile_noise(mag, noise_percentile)

    if method == "wiener":
        gain = wiener_gain(mag, noise_mag, floor=floor)
    elif method == "spectral_subtraction":
        gain = spectral_subtraction_gain(
            mag, noise_mag, oversubtraction=oversubtraction, floor=floor
        )
    else:
        raise ValueError(f"unknown denoise method {method!r}")

    cleaned = (gain * mag) * np.exp(1j * phase)
    return istft(cleaned.astype(np.complex128), len(signal), cfg)
