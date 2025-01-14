"""Objective quality and intelligibility metrics.

These are lightweight, dependency-free approximations meant for regression
testing and relative comparison, not calibrated replacements for the ITU
standards. They intentionally mirror the *shape* of well-known measures:

* :func:`snr` / :func:`segmental_snr` — signal-to-noise ratios in dB
* :func:`log_spectral_distance` — spectral envelope distortion
* :func:`stoi` — a short-time intelligibility proxy in [0, 1]
* :func:`pesq` — a perceptual-quality proxy roughly on the MOS-LQO scale
"""

from __future__ import annotations

import numpy as np

from revoice._typing import Signal
from revoice.stft import StftConfig, stft
from revoice.utils import as_float_signal


def _align(reference: Signal, degraded: Signal) -> tuple[Signal, Signal]:
    """Trim both signals to the common length and coerce to float."""
    ref = as_float_signal(reference)
    deg = as_float_signal(degraded)
    n = min(ref.shape[0], deg.shape[0])
    return ref[:n], deg[:n]


def snr(reference: Signal, degraded: Signal) -> float:
    """Global signal-to-noise ratio in dB.

    The reference is treated as the clean signal and ``reference - degraded``
    as the error.
    """
    ref, deg = _align(reference, degraded)
    noise = ref - deg
    denom = float(np.sum(noise**2)) + 1e-12
    return 10.0 * float(np.log10((float(np.sum(ref**2)) + 1e-12) / denom))


def segmental_snr(
    reference: Signal,
    degraded: Signal,
    *,
    frame_length: int = 256,
    hop: int = 128,
    floor_db: float = -10.0,
    ceil_db: float = 35.0,
) -> float:
    """Mean per-frame SNR in dB, clamped to a sensible range.

    Segmental SNR correlates better with perception than global SNR because
    it does not let a few high-energy frames dominate. Per-frame values are
    clamped to ``[floor_db, ceil_db]`` before averaging.
    """
    ref, deg = _align(reference, degraded)
    noise = ref - deg
    scores = []
    for start in range(0, max(len(ref) - frame_length + 1, 0), hop):
        seg_ref = ref[start : start + frame_length]
        seg_noise = noise[start : start + frame_length]
        ratio = (np.sum(seg_ref**2) + 1e-12) / (np.sum(seg_noise**2) + 1e-12)
        scores.append(np.clip(10.0 * np.log10(ratio), floor_db, ceil_db))
    return float(np.mean(scores)) if scores else ceil_db


def log_spectral_distance(
    reference: Signal,
    degraded: Signal,
    *,
    config: StftConfig | None = None,
) -> float:
    """Mean log-spectral distance (dB) between two signals.

    For each frame the RMS difference of the log-power spectra is taken, then
    averaged over frames. Lower is better; 0 means identical spectra.
    """
    cfg = config or StftConfig()
    ref, deg = _align(reference, degraded)
    ref_mag = np.abs(stft(ref, cfg))
    deg_mag = np.abs(stft(deg, cfg))
    n = min(ref_mag.shape[0], deg_mag.shape[0])
    if n == 0:
        return 0.0
    log_ref = 10.0 * np.log10(ref_mag[:n] ** 2 + 1e-12)
    log_deg = 10.0 * np.log10(deg_mag[:n] ** 2 + 1e-12)
    per_frame = np.sqrt(np.mean((log_ref - log_deg) ** 2, axis=1))
    return float(np.mean(per_frame))


def _third_octave_bands(n_bins: int, sample_rate: int, n_fft: int) -> list[np.ndarray]:
    """Group FFT bins into approximate one-third-octave bands.

    Returns a list of index arrays, one per band spanning ~150 Hz to Nyquist.
    """
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    centres = 150.0 * (2.0 ** (np.arange(15) / 3.0))
    bands = []
    for fc in centres:
        lo, hi = fc / (2.0 ** (1.0 / 6.0)), fc * (2.0 ** (1.0 / 6.0))
        if lo >= sample_rate / 2.0:
            break
        # Clamp the upper edge to Nyquist so the top band keeps its last bin
        # instead of dropping it to a floating-point rounding boundary.
        hi = min(hi, sample_rate / 2.0 + freqs[1] * 0.5)
        idx = np.where((freqs >= lo) & (freqs < hi))[0]
        if idx.size:
            bands.append(idx)
    return bands


def stoi(
    reference: Signal,
    degraded: Signal,
    *,
    sample_rate: int = 16000,
    config: StftConfig | None = None,
    frame_group: int = 30,
) -> float:
    """Short-time objective intelligibility proxy in [0, 1].

    Following the spirit of STOI, both signals are mapped to one-third-octave
    band energies, split into short temporal segments, and the clipped,
    normalised correlation of the band envelopes is averaged. Higher means
    more intelligible.
    """
    cfg = config or StftConfig()
    ref, deg = _align(reference, degraded)
    ref_spec = np.abs(stft(ref, cfg))
    deg_spec = np.abs(stft(deg, cfg))
    n = min(ref_spec.shape[0], deg_spec.shape[0])
    if n == 0:
        return 1.0
    bands = _third_octave_bands(ref_spec.shape[1], sample_rate, cfg.n_fft)

    def band_energy(spec: Signal) -> Signal:
        return np.stack([np.sqrt(spec[:n, b].sum(axis=1) + 1e-12) for b in bands], axis=1)

    ref_be, deg_be = band_energy(ref_spec), band_energy(deg_spec)
    scores = []
    for start in range(0, n, frame_group):
        r = ref_be[start : start + frame_group]
        d = deg_be[start : start + frame_group]
        if r.shape[0] < 2:
            continue
        for j in range(r.shape[1]):
            rj = r[:, j] - r[:, j].mean()
            dj = d[:, j] - d[:, j].mean()
            denom = np.linalg.norm(rj) * np.linalg.norm(dj) + 1e-12
            scores.append(float(np.dot(rj, dj) / denom))
    if not scores:
        return 1.0
    # Map correlation in [-1, 1] to an intelligibility score in [0, 1].
    return float(np.clip((np.mean(scores) + 1.0) / 2.0, 0.0, 1.0))


def pesq(
    reference: Signal,
    degraded: Signal,
    *,
    config: StftConfig | None = None,
) -> float:
    """Perceptual-quality proxy on a MOS-like scale (roughly 1.0-4.5).

    This is a compact stand-in for PESQ: it combines a loudness-compressed
    spectral disturbance with a symmetric asymmetry term, then maps the
    disturbance through a logistic to the familiar MOS-LQO range. It tracks
    quality *ordering* well but is not calibrated to ITU-T P.862.
    """
    cfg = config or StftConfig()
    ref, deg = _align(reference, degraded)
    ref_mag = np.abs(stft(ref, cfg))
    deg_mag = np.abs(stft(deg, cfg))
    n = min(ref_mag.shape[0], deg_mag.shape[0])
    if n == 0:
        return 4.5
    # Cube-root loudness compression approximates the perceptual power law.
    ref_loud = (ref_mag[:n] ** 2 + 1e-12) ** (1.0 / 3.0)
    deg_loud = (deg_mag[:n] ** 2 + 1e-12) ** (1.0 / 3.0)
    disturbance = np.abs(ref_loud - deg_loud)
    # Asymmetry: additive distortion is penalised more than attenuation.
    asym = np.where(deg_loud > ref_loud, 2.0, 1.0)
    frame_d = np.mean(disturbance * asym, axis=1)
    d = float(np.mean(frame_d))
    # Logistic mapping of disturbance to a MOS-like score.
    mos = 4.5 - 3.5 / (1.0 + np.exp(-2.0 * (d - 1.0)))
    return float(np.clip(mos, 1.0, 4.5))


def evaluate(
    reference: Signal,
    degraded: Signal,
    *,
    sample_rate: int = 16000,
    config: StftConfig | None = None,
) -> dict[str, float]:
    """Compute all metrics at once and return them as a dict.

    Keys: ``snr``, ``segmental_snr``, ``lsd``, ``stoi``, ``pesq``.
    """
    cfg = config or StftConfig()
    return {
        "snr": snr(reference, degraded),
        "segmental_snr": segmental_snr(reference, degraded),
        "lsd": log_spectral_distance(reference, degraded, config=cfg),
        "stoi": stoi(reference, degraded, sample_rate=sample_rate, config=cfg),
        "pesq": pesq(reference, degraded, config=cfg),
    }
