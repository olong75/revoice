import numpy as np

from revoice.noise import minimum_tracking, percentile_noise


def _speech_like(n: int, seed: int = 0) -> np.ndarray:
    t = np.arange(n) / 16000.0
    rng = np.random.default_rng(seed)
    # Bursty tone to imitate sparse speech activity.
    env = (np.sin(2 * np.pi * 2.0 * t) > 0.3).astype(float)
    return env * np.sin(2 * np.pi * 300.0 * t) + 0.01 * rng.standard_normal(n)


def test_percentile_noise_shape() -> None:
    mag = np.abs(np.random.default_rng(0).standard_normal((50, 33)))
    noise = percentile_noise(mag, 10.0)
    assert noise.shape == (33,)


def test_percentile_noise_rejects_bad_percentile() -> None:
    mag = np.ones((4, 4))
    for p in (-1.0, 101.0):
        try:
            percentile_noise(mag, p)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected ValueError")


def test_minimum_tracking_tracks_floor() -> None:
    # Constant noise floor of 0.5 with occasional loud speech frames that do
    # not start at frame 0 (so the running-min window can settle first).
    mag = 0.5 + np.zeros((80, 20))
    mag[5::10] += 5.0
    noise = minimum_tracking(mag, smoothing=0.8, search_frames=20)
    assert noise.shape == mag.shape
    # Once the search window has filled, the tracked floor sits far below the
    # speech peaks (5.5) even if heavy smoothing keeps it above the true 0.5.
    assert noise[30:].max() < 2.0
    assert noise[30:].min() > 0.0


def test_minimum_tracking_validates_args() -> None:
    mag = np.ones((5, 5))
    for kwargs in ({"smoothing": 1.0}, {"search_frames": 0}):
        try:
            minimum_tracking(mag, **kwargs)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected ValueError")
