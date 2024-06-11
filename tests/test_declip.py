import numpy as np

from revoice.declip import declip, detect_clipping


def _clipped_sine(level: float = 0.6):
    t = np.arange(4000) / 16000.0
    clean = 0.9 * np.sin(2 * np.pi * 200 * t)
    clipped = np.clip(clean, -level, level)
    return clean, clipped


def test_detect_clipping_flags_peaks() -> None:
    _, clipped = _clipped_sine()
    mask = detect_clipping(clipped)
    assert mask.any()
    # Flagged samples all sit at the saturation level.
    assert np.all(np.abs(clipped[mask]) >= 0.6 - 1e-9)


def test_detect_clipping_silence() -> None:
    assert not detect_clipping(np.zeros(100)).any()


def test_declip_restores_peaks() -> None:
    clean, clipped = _clipped_sine()
    restored = declip(clipped)
    err_before = np.max(np.abs(clean - clipped))
    err_after = np.max(np.abs(clean - restored))
    # Interpolated peaks overshoot past the clip level toward the true peak.
    assert restored.max() > clipped.max()
    assert err_after < err_before


def test_declip_noop_when_unclipped() -> None:
    t = np.arange(500) / 16000.0
    x = 0.3 * np.sin(2 * np.pi * 100 * t)
    out = declip(x, threshold=0.9)
    assert np.allclose(x, out)
