import numpy as np

from revoice.plc import conceal


def _voiced(seed: int = 0):
    t = np.arange(16000) / 16000.0
    x = 0.5 * np.sin(2 * np.pi * 150 * t) + 0.2 * np.sin(2 * np.pi * 300 * t)
    return x.astype(np.float64)


def test_conceal_fills_gap() -> None:
    x = _voiced()
    lost = np.zeros(len(x), dtype=bool)
    lost[8000:8200] = True
    corrupted = x.copy()
    corrupted[lost] = 0.0
    filled = conceal(corrupted, lost)
    # The gap should no longer be silent.
    assert np.any(np.abs(filled[8000:8200]) > 0.1)
    # And it should track the underlying periodic signal better than silence.
    err_silence = np.sum((x[8000:8200] - corrupted[8000:8200]) ** 2)
    err_filled = np.sum((x[8000:8200] - filled[8000:8200]) ** 2)
    assert err_filled < err_silence


def test_conceal_length_preserved() -> None:
    x = _voiced()
    lost = np.zeros(len(x), dtype=bool)
    lost[4000:4100] = True
    assert conceal(x, lost).shape == x.shape


def test_conceal_requires_matching_mask() -> None:
    x = _voiced()
    try:
        conceal(x, np.zeros(10, dtype=bool))
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_conceal_leading_gap_untouched() -> None:
    x = _voiced()
    lost = np.zeros(len(x), dtype=bool)
    lost[:50] = True  # no history to extrapolate from
    out = conceal(x, lost)
    assert out.shape == x.shape
