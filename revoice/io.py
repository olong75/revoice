"""Minimal WAV I/O with no third-party audio dependency.

Only PCM WAV files are supported. Samples are returned as float64 in
roughly [-1, 1]. This keeps the toolkit offline-first and light on
dependencies. Multi-channel files are down-mixed to mono on read.
"""

from __future__ import annotations

import wave

import numpy as np

from revoice._typing import Signal
from revoice.utils import as_float_signal

_DTYPES = {1: np.uint8, 2: np.int16, 4: np.int32}


def read_wav(path: str) -> tuple[Signal, int]:
    """Read a PCM WAV file into a mono float64 signal.

    Returns:
        A tuple of (samples, sample_rate). Channels are averaged to mono.
    """
    with wave.open(path, "rb") as wav:
        n_channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    if sample_width not in _DTYPES:
        raise ValueError(f"unsupported sample width: {sample_width} bytes")

    data = np.frombuffer(raw, dtype=_DTYPES[sample_width]).astype(np.float64)
    if sample_width == 1:  # 8-bit PCM is unsigned, centred at 128
        data = (data - 128.0) / 128.0
    else:
        data /= float(2 ** (8 * sample_width - 1))

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return as_float_signal(data), sample_rate


def write_wav(path: str, signal: Signal, sample_rate: int) -> None:
    """Write a mono signal to a 16-bit PCM WAV file.

    Samples are clipped to [-1, 1] before quantisation to avoid wrap-around
    on values that overshoot full scale.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    x = as_float_signal(signal)
    clipped = np.clip(x, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
