"""Shared type aliases used across revoice.

Audio is represented as 1-D float64 NumPy arrays in the range roughly
[-1, 1]. Spectra are complex 2-D arrays shaped ``(frames, bins)``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

# A mono waveform: 1-D float array.
Signal = npt.NDArray[np.float64]

# A short-time spectrum: 2-D complex array, (frames, freq_bins).
Spectrum = npt.NDArray[np.complex128]

# A real 2-D array, e.g. a magnitude or gain mask, (frames, freq_bins).
Spectrogram = npt.NDArray[np.float64]
