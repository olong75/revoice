"""Backend selection: NumPy by default, PyTorch when available.

The core algorithms are written against NumPy. When the optional torch
backend is installed and requested, real FFTs are routed through it, which
lets heavier workloads use a GPU. The rest of the codebase stays agnostic
to which backend is active by going through :func:`rfft` / :func:`irfft`.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from revoice._typing import Signal, Spectrum

_TORCH_AVAILABLE: bool | None = None

BackendName = Literal["numpy", "torch"]


def torch_available() -> bool:
    """Return True if PyTorch can be imported.

    The result is cached after the first call.
    """
    global _TORCH_AVAILABLE
    if _TORCH_AVAILABLE is None:
        try:
            import torch  # noqa: F401

            _TORCH_AVAILABLE = True
        except ImportError:
            _TORCH_AVAILABLE = False
    return _TORCH_AVAILABLE


def resolve_backend(name: BackendName = "numpy") -> BackendName:
    """Validate a backend name and fall back to numpy when torch is absent."""
    if name == "torch" and not torch_available():
        raise RuntimeError("torch backend requested but torch is not installed")
    if name not in ("numpy", "torch"):
        raise ValueError(f"unknown backend {name!r}")
    return name


def rfft(frames: Signal, n_fft: int, backend: BackendName = "numpy") -> Spectrum:
    """Real FFT of each row in ``frames`` using the chosen backend."""
    if resolve_backend(backend) == "torch":
        import torch

        spec = torch.fft.rfft(torch.from_numpy(np.ascontiguousarray(frames)), n=n_fft)
        return np.asarray(spec.numpy(), dtype=np.complex128)
    return np.asarray(np.fft.rfft(frames, n=n_fft, axis=-1), dtype=np.complex128)


def irfft(spectrum: Spectrum, n_fft: int, backend: BackendName = "numpy") -> Signal:
    """Inverse real FFT of each row using the chosen backend."""
    if resolve_backend(backend) == "torch":
        import torch

        out = torch.fft.irfft(torch.from_numpy(np.ascontiguousarray(spectrum)), n=n_fft)
        return np.asarray(out.numpy(), dtype=np.float64)
    return np.asarray(np.fft.irfft(spectrum, n=n_fft, axis=-1), dtype=np.float64)
