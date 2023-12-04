"""Analysis windows for STFT processing."""

from __future__ import annotations

import numpy as np

from revoice.typing import Signal

_WINDOWS = ("hann",)


def get_window(name: str, length: int) -> Signal:
    """Return a window of ``length`` samples by name.

    Only ``hann`` is available for now; more are added later.
    """
    if length <= 0:
        raise ValueError("window length must be positive")
    if name == "hann":
        return np.hanning(length).astype(np.float64)
    raise ValueError(f"unknown window {name!r}; available: {_WINDOWS}")
