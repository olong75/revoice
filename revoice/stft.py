"""Short-time Fourier transform and its inverse.

The transform is designed for perfect reconstruction under the standard
constant-overlap-add (COLA) condition when the analysis window and hop
satisfy it (see :mod:`revoice.windows`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from revoice._typing import Signal, Spectrum
from revoice.utils import frame, overlap_add, pad_center
from revoice.windows import get_window


@dataclass(frozen=True)
class StftConfig:
    """Parameters that define an STFT.

    Attributes:
        n_fft: FFT size (window length).
        hop: Hop size in samples between consecutive frames.
        window: Name of the analysis window.
    """

    n_fft: int = 512
    hop: int = 128
    window: str = "hann"

    def __post_init__(self) -> None:
        if self.n_fft <= 0 or self.hop <= 0:
            raise ValueError("n_fft and hop must be positive")
        if self.hop > self.n_fft:
            raise ValueError("hop must not exceed n_fft")


def stft(signal: Signal, config: StftConfig | None = None) -> Spectrum:
    """Compute the STFT of a mono signal.

    The signal is reflect-padded by half a window so the first and last
    samples sit at frame centres. Returns a complex array shaped
    ``(n_frames, n_fft // 2 + 1)``.
    """
    cfg = config or StftConfig()
    win = get_window(cfg.window, cfg.n_fft)
    if signal.shape[0] == 0:
        return np.empty((0, cfg.n_fft // 2 + 1), dtype=np.complex128)
    padded = pad_center(signal, cfg.n_fft // 2)
    frames = frame(padded, cfg.n_fft, cfg.hop)
    if frames.shape[0] == 0:
        return np.empty((0, cfg.n_fft // 2 + 1), dtype=np.complex128)
    return np.asarray(np.fft.rfft(frames * win, axis=1), dtype=np.complex128)


def istft(spectrum: Spectrum, length: int, config: StftConfig | None = None) -> Signal:
    """Invert an STFT back to the time domain.

    ``length`` is the number of output samples to return (before padding was
    added). The synthesis window matches the analysis window and the
    overlap-add normalisation divides out the accumulated window power.
    """
    cfg = config or StftConfig()
    win = get_window(cfg.window, cfg.n_fft)
    pad = cfg.n_fft // 2
    frames = np.fft.irfft(spectrum, n=cfg.n_fft, axis=1)
    padded_len = length + 2 * pad
    y = overlap_add(frames, cfg.hop, padded_len, win)
    return y[pad : pad + length]


def magphase(spectrum: Spectrum) -> tuple[Signal, Signal]:
    """Split a complex spectrum into magnitude and phase (radians)."""
    return np.abs(spectrum), np.angle(spectrum)


def from_magphase(magnitude: Signal, phase: Signal) -> Spectrum:
    """Recombine a magnitude and phase into a complex spectrum."""
    return np.asarray(magnitude * np.exp(1j * phase), dtype=np.complex128)
