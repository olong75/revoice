"""Packet-loss concealment (PLC).

When packets are dropped in a real-time voice stream, gaps of missing
samples appear. This module fills them from the surrounding audio. Two
strategies are combined: waveform-similarity overlap-add (WSOLA-style),
which copies the most similar past segment into the gap, and a short pitch
extrapolation for the very first part of a gap. A raised-cosine cross-fade
keeps the splices click-free.
"""

from __future__ import annotations

import numpy as np

from revoice.typing import Signal
from revoice.utils import as_float_signal


def _best_match_offset(history: Signal, template: Signal, min_lag: int, max_lag: int) -> int:
    """Find the lag whose past segment best matches ``template``.

    Normalised cross-correlation is maximised over ``[min_lag, max_lag]``.
    """
    best_lag = min_lag
    best_score = -np.inf
    t_norm = np.linalg.norm(template) + 1e-12
    for lag in range(min_lag, max_lag + 1):
        seg = history[-lag - len(template) : -lag] if lag else history[-len(template) :]
        if len(seg) != len(template):
            continue
        score = float(np.dot(seg, template) / (np.linalg.norm(seg) * t_norm + 1e-12))
        if score > best_score:
            best_score = score
            best_lag = lag
    return best_lag
