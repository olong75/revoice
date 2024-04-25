import numpy as np

from revoice.denoise import denoise


def _snr(clean: np.ndarray, est: np.ndarray) -> float:
    n = min(len(clean), len(est))
    c, e = clean[:n], est[:n]
    noise = c - e
    return 10.0 * np.log10(np.sum(c**2) / (np.sum(noise**2) + 1e-12))


def _make_noisy(seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(24000) / 16000.0
    # Voiced-ish signal: a couple of harmonics gated by a slow envelope.
    env = 0.5 * (1 + np.sin(2 * np.pi * 1.5 * t))
    clean = env * (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 440 * t))
    clean *= 0.3
    noise = 0.05 * rng.standard_normal(clean.shape[0])
    return clean, clean + noise


def test_wiener_improves_snr() -> None:
    clean, noisy = _make_noisy()
    out = denoise(noisy, method="wiener")
    assert _snr(clean, out) > _snr(clean, noisy)


def test_spectral_subtraction_improves_snr() -> None:
    clean, noisy = _make_noisy(seed=3)
    out = denoise(noisy, method="spectral_subtraction", oversubtraction=2.0)
    assert _snr(clean, out) > _snr(clean, noisy)


def test_denoise_preserves_length() -> None:
    _, noisy = _make_noisy()
    out = denoise(noisy)
    assert out.shape == noisy.shape


def test_denoise_unknown_method() -> None:
    _, noisy = _make_noisy()
    try:
        denoise(noisy, method="magic")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
