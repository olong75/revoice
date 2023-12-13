"""Backend selection: NumPy by default, PyTorch when available.

The core algorithms are written against NumPy. When the optional torch
backend is installed and requested, array creation and FFTs can be routed
through it, which lets heavier workloads run on a GPU. The selector keeps
the rest of the codebase agnostic to which one is active.
"""

from __future__ import annotations

_TORCH_AVAILABLE: bool | None = None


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
