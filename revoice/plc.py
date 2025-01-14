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

from revoice._typing import Signal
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


def _crossfade(a: Signal, b: Signal) -> Signal:
    """Raised-cosine cross-fade from ``a`` into ``b`` (equal lengths)."""
    n = len(a)
    if n == 0:
        return a
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / max(n - 1, 1))
    return np.asarray(a * (1.0 - ramp) + b * ramp, dtype=np.float64)


def conceal(
    signal: Signal,
    lost: np.ndarray,
    *,
    sample_rate: int = 16000,
    min_pitch_hz: float = 70.0,
    max_pitch_hz: float = 400.0,
    fade: int = 32,
) -> Signal:
    """Fill lost samples using waveform-similarity extrapolation.

    Args:
        signal: Waveform with gaps (lost samples may hold any value).
        lost: Boolean mask, True where a sample was lost.
        sample_rate: Sample rate, used to map the pitch search to lags.
        min_pitch_hz: Lowest pitch considered when searching for a match.
        max_pitch_hz: Highest pitch considered.
        fade: Cross-fade length in samples at the trailing splice.

    Returns:
        The reconstructed waveform, same length as the input.
    """
    x = as_float_signal(signal).copy()
    lost = np.asarray(lost, dtype=bool)
    if lost.shape != x.shape:
        raise ValueError("lost mask must match the signal shape")

    min_lag = max(1, int(sample_rate / max_pitch_hz))
    max_lag = max(min_lag + 1, int(sample_rate / min_pitch_hz))

    runs = _mask_runs(lost)
    for start, end in runs:
        gap = end - start
        if start < max_lag + 1:
            continue  # not enough history to extrapolate from
        history = x[:start]
        template = history[-min_lag:]
        lag = _best_match_offset(history, template, min_lag, max_lag)
        # Tile the best-matching period across the gap.
        period = x[start - lag : start]
        if len(period) == 0:
            continue
        reps = int(np.ceil(gap / len(period)))
        filler = np.tile(period, reps)[:gap]
        # Cross-fade the tail of the filler into whatever follows the gap.
        if end + fade <= len(x) and fade > 0:
            tail = min(fade, gap)
            filler[-tail:] = _crossfade(filler[-tail:], x[end : end + tail])
        x[start:end] = filler
    return x


def _mask_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) half-open ranges of contiguous True runs."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs
