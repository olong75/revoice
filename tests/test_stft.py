import numpy as np

from revoice.stft import StftConfig, from_magphase, istft, magphase, stft


def test_stft_shape() -> None:
    x = np.zeros(4000)
    cfg = StftConfig(n_fft=512, hop=128)
    spec = stft(x, cfg)
    assert spec.shape[1] == 512 // 2 + 1
    assert spec.dtype == np.complex128


def test_perfect_reconstruction() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(8000)
    cfg = StftConfig(n_fft=512, hop=128, window="hann")
    y = istft(stft(x, cfg), len(x), cfg)
    assert y.shape == x.shape
    assert np.allclose(x, y, atol=1e-6)


def test_reconstruction_sqrt_hann() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal(6000)
    cfg = StftConfig(n_fft=256, hop=64, window="sqrt_hann")
    y = istft(stft(x, cfg), len(x), cfg)
    assert np.allclose(x, y, atol=1e-6)


def test_magphase_roundtrip() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal(3000)
    spec = stft(x)
    mag, phase = magphase(spec)
    assert np.allclose(spec, from_magphase(mag, phase))


def test_invalid_config() -> None:
    for kwargs in ({"n_fft": 0}, {"hop": 0}, {"n_fft": 128, "hop": 256}):
        try:
            StftConfig(**kwargs)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"expected ValueError for {kwargs}")
