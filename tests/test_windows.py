import numpy as np

from revoice.windows import check_cola, cosine, get_window, hamming, hann, sqrt_hann


def test_hann_starts_at_zero() -> None:
    w = hann(64)
    assert w[0] == 0.0


def test_windows_are_symmetric() -> None:
    # Periodic windows satisfy w[n] == w[N - n]; that is, dropping the first
    # sample leaves a mirror-symmetric array.
    for builder in (hann, hamming, cosine, sqrt_hann):
        w = builder(64)
        assert np.allclose(w[1:], w[1:][::-1])


def test_hamming_peak_near_one() -> None:
    w = hamming(101)
    assert 0.99 <= w.max() <= 1.0


def test_get_window_unknown_raises() -> None:
    try:
        get_window("blackman", 16)
    except ValueError as exc:
        assert "blackman" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_cola_holds_for_hann_half_overlap() -> None:
    w = hann(64)
    assert check_cola(w, 32)


def test_cola_fails_for_bad_hop() -> None:
    w = hann(64)
    assert not check_cola(w, 40)
