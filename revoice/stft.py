"""Short-time Fourier transform and its inverse.

The transform is designed for perfect reconstruction under the standard
constant-overlap-add (COLA) condition when the analysis window and hop
satisfy it (see :mod:`revoice.windows`).
"""

from __future__ import annotations

from dataclasses import dataclass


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
