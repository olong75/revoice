"""Low-level array helpers: framing, overlap-add, padding."""

from __future__ import annotations

import numpy as np

from revoice.typing import Signal


def as_float_signal(x: object) -> Signal:
    """Coerce input to a contiguous 1-D float64 array.

    Raises:
        ValueError: if the input is not one-dimensional.
    """
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"expected a mono 1-D signal, got shape {arr.shape}")
    return arr
