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
from revoice.declip import declip
from revoice.denoise import denoise
from revoice.dereverb import dereverb
from revoice.metrics import evaluate
from revoice.pipeline import Pipeline, build_pipeline
from revoice.plc import conceal
from revoice.stft import StftConfig, istft, stft

__all__ = [
    "Pipeline",
    "StftConfig",
    "__version__",
    "build_pipeline",
    "conceal",
    "declip",
    "denoise",
    "dereverb",
    "evaluate",
    "istft",
    "stft",
]
