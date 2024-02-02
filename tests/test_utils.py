import numpy as np

from revoice.utils import as_float_signal, frame, overlap_add, pad_center
from revoice.windows import hann


def test_as_float_signal_rejects_2d() -> None:
    try:
        as_float_signal(np.zeros((2, 2)))
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_frame_shapes() -> None:
    x = np.arange(20, dtype=np.float64)
    f = frame(x, frame_length=8, hop=4)
    assert f.shape == (4, 8)
    assert np.array_equal(f[0], x[:8])
    assert np.array_equal(f[1], x[4:12])


def test_frame_short_signal_is_empty() -> None:
    x = np.arange(3, dtype=np.float64)
    assert frame(x, frame_length=8, hop=4).shape == (0, 8)


def test_overlap_add_reconstructs() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2048)
    n_fft, hop = 256, 64
    w = hann(n_fft)
    frames = frame(x, n_fft, hop) * w
    y = overlap_add(frames, hop, len(x), w)
    # Compare the interior, away from partial-window edges.
    assert np.allclose(x[n_fft:-n_fft], y[n_fft:-n_fft], atol=1e-6)


def test_pad_center_reflects() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    p = pad_center(x, 2)
    assert p[0] == 3.0 and p[1] == 2.0
    assert p[-1] == 2.0 and p[-2] == 3.0
