"""revoice — single-channel speech restoration toolkit.

The package bundles classic, offline-first DSP methods for cleaning up
degraded speech:

* denoising (spectral subtraction / Wiener gains)
* dereverberation (spectral late-reverb suppression)
* declipping (clipped-region reconstruction)
* packet-loss concealment (waveform-similarity overlap-add)

plus objective evaluation metrics and degradation simulators for building
reproducible test sets. The numeric core is NumPy; an optional PyTorch
backend can be enabled when installed.
"""

from __future__ import annotations

from revoice._version import __version__
from revoice.stft import StftConfig

__all__ = [
    "StftConfig",
    "__version__",
]
