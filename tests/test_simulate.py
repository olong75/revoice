import numpy as np

from revoice.simulate import add_noise, add_reverb, clip, drop_packets


def _clean(seed: int = 0):
    t = np.arange(16000) / 16000.0
    return 0.5 * np.sin(2 * np.pi * 220 * t)


def test_add_noise_hits_target_snr() -> None:
    x = _clean()
    rng = np.random.default_rng(0)
    noisy = add_noise(x, snr_db=10.0, rng=rng)
    measured = 10 * np.log10(np.mean(x**2) / np.mean((noisy - x) ** 2))
    assert abs(measured - 10.0) < 1.0


def test_add_noise_pink_color() -> None:
    x = _clean()
    out = add_noise(x, 5.0, rng=np.random.default_rng(1), color="pink")
    assert out.shape == x.shape


def test_add_noise_bad_color() -> None:
    try:
        add_noise(_clean(), 5.0, color="green")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_reverb_adds_tail_energy() -> None:
    x = _clean()
    wet = add_reverb(x, rt60=0.5, rng=np.random.default_rng(2))
    assert wet.shape == x.shape
    # Smearing spreads energy, lowering short-time correlation with the source.
    assert not np.allclose(wet, x)


def test_clip_bounds() -> None:
    x = _clean()
    out = clip(x, 0.2)
    assert out.max() <= 0.2 and out.min() >= -0.2


def test_drop_packets_mask() -> None:
    x = _clean()
    corrupted, lost = drop_packets(
        x, packet_ms=20.0, loss_rate=0.5, rng=np.random.default_rng(3)
    )
    assert lost.shape == x.shape
    assert lost.any()
    assert np.all(corrupted[lost] == 0.0)


def test_drop_packets_validates_rate() -> None:
    try:
        drop_packets(_clean(), loss_rate=1.5)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
