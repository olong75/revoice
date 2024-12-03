import numpy as np
import pytest

from revoice.backend import irfft, resolve_backend, rfft, torch_available


def test_resolve_numpy() -> None:
    assert resolve_backend("numpy") == "numpy"


def test_resolve_torch_matches_availability() -> None:
    if torch_available():
        assert resolve_backend("torch") == "torch"
    else:
        with pytest.raises(RuntimeError):
            resolve_backend("torch")


def test_irfft_requested_without_torch() -> None:
    if torch_available():
        pytest.skip("torch is installed; fallback path not exercised")
    with pytest.raises(RuntimeError):
        irfft(np.zeros((1, 5), dtype=np.complex128), 8, backend="torch")


def test_resolve_unknown() -> None:
    with pytest.raises(ValueError):
        resolve_backend("jax")  # type: ignore[arg-type]


def test_numpy_rfft_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    frames = rng.standard_normal((4, 256))
    spec = rfft(frames, 256, backend="numpy")
    assert np.allclose(spec, np.fft.rfft(frames, n=256, axis=-1))


def test_rfft_irfft_roundtrip_numpy() -> None:
    rng = np.random.default_rng(1)
    frames = rng.standard_normal((3, 128))
    spec = rfft(frames, 128)
    back = irfft(spec, 128)
    assert np.allclose(frames, back, atol=1e-9)


def test_torch_requested_without_torch() -> None:
    if torch_available():
        pytest.skip("torch is installed; fallback path not exercised")
    with pytest.raises(RuntimeError):
        rfft(np.zeros((1, 8)), 8, backend="torch")


@pytest.mark.skipif(not torch_available(), reason="torch backend not installed")
def test_backend_parity_with_torch() -> None:
    rng = np.random.default_rng(2)
    frames = rng.standard_normal((2, 64))
    np_spec = rfft(frames, 64, backend="numpy")
    torch_spec = rfft(frames, 64, backend="torch")
    assert np.allclose(np_spec, torch_spec, atol=1e-6)
