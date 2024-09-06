import numpy as np

from revoice.metrics import (
    evaluate,
    log_spectral_distance,
    pesq,
    segmental_snr,
    snr,
    stoi,
)


def _signals(noise_level: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(16000) / 16000.0
    clean = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 440 * t)
    noisy = clean + noise_level * rng.standard_normal(clean.shape[0])
    return clean, noisy


def test_snr_identity_is_high() -> None:
    clean, _ = _signals(0.05)
    assert snr(clean, clean) > 100.0


def test_snr_decreases_with_noise() -> None:
    clean, low = _signals(0.02, seed=1)
    _, high = _signals(0.2, seed=1)
    assert snr(clean, low) > snr(clean, high)


def test_segmental_snr_bounds() -> None:
    clean, noisy = _signals(0.1)
    val = segmental_snr(clean, noisy)
    assert -10.0 <= val <= 35.0


def test_lsd_zero_for_identity() -> None:
    clean, _ = _signals(0.05)
    assert log_spectral_distance(clean, clean) < 1e-6


def test_stoi_identity_is_one() -> None:
    clean, _ = _signals(0.05)
    assert stoi(clean, clean) > 0.99


def test_stoi_drops_with_noise() -> None:
    clean, low = _signals(0.02, seed=2)
    _, high = _signals(0.5, seed=2)
    assert stoi(clean, low) > stoi(clean, high)


def test_pesq_identity_is_top() -> None:
    clean, _ = _signals(0.05)
    assert pesq(clean, clean) > 4.0


def test_pesq_orders_quality() -> None:
    clean, low = _signals(0.02, seed=3)
    _, high = _signals(0.4, seed=3)
    assert pesq(clean, low) > pesq(clean, high)


def test_evaluate_returns_all_keys() -> None:
    clean, noisy = _signals(0.1)
    result = evaluate(clean, noisy)
    assert set(result) == {"snr", "segmental_snr", "lsd", "stoi", "pesq"}
    assert all(isinstance(v, float) for v in result.values())


def test_metrics_align_different_lengths() -> None:
    clean, _ = _signals(0.05)
    # A shorter degraded signal should be aligned, not raise.
    val = snr(clean, clean[:8000])
    assert np.isfinite(val)


def test_pesq_within_scale() -> None:
    clean, noisy = _signals(0.3, seed=7)
    score = pesq(clean, noisy)
    assert 1.0 <= score <= 4.5


def test_stoi_within_unit_interval() -> None:
    clean, noisy = _signals(0.3, seed=8)
    val = stoi(clean, noisy)
    assert 0.0 <= val <= 1.0


def test_segmental_snr_identity_hits_ceiling() -> None:
    clean, _ = _signals(0.05)
    # An identical signal has infinite per-frame SNR, clamped to the ceiling.
    assert segmental_snr(clean, clean) == 35.0
