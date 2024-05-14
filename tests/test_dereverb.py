import numpy as np

from revoice.dereverb import dereverb, late_reverb_power


def _reverberant(seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 24000
    t = np.arange(n) / 16000.0
    env = (np.sin(2 * np.pi * 2.0 * t) > 0.0).astype(float)
    clean = 0.3 * env * np.sin(2 * np.pi * 300 * t)
    # Exponentially decaying room impulse response.
    ir = np.zeros(2400)
    ir[0] = 1.0
    taps = rng.standard_normal(2400) * np.exp(-np.arange(2400) / 400.0)
    ir[1:] = 0.5 * taps[1:]
    reverberant = np.convolve(clean, ir)[:n]
    return clean, reverberant


def _reverb_energy(clean, x):
    # Tail energy left after the direct component is removed by scaling.
    n = min(len(clean), len(x))
    c, y = clean[:n], x[:n]
    scale = np.dot(c, y) / (np.dot(c, c) + 1e-12)
    residual = y - scale * c
    return float(np.sum(residual**2))


def test_late_reverb_power_causal() -> None:
    power = np.ones((10, 4))
    est = late_reverb_power(power, decay=0.5, delay=2)
    # First `delay` frames have no past to draw from.
    assert np.all(est[:2] == 0.0)
    assert np.all(est[2:] > 0.0)


def test_late_reverb_power_validation() -> None:
    power = np.ones((5, 3))
    for kwargs in ({"decay": 0.0, "delay": 1}, {"decay": 0.5, "delay": 0}):
        try:
            late_reverb_power(power, **kwargs)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected ValueError")


def test_dereverb_reduces_tail() -> None:
    clean, reverberant = _reverberant()
    out = dereverb(reverberant, decay=0.5, delay=3)
    assert _reverb_energy(clean, out) < _reverb_energy(clean, reverberant)


def test_dereverb_preserves_length() -> None:
    _, reverberant = _reverberant()
    assert dereverb(reverberant).shape == reverberant.shape
