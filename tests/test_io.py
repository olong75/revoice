import numpy as np

from revoice.io import read_wav, write_wav


def test_wav_roundtrip(tmp_path) -> None:
    t = np.arange(1600) / 16000.0
    x = 0.8 * np.sin(2.0 * np.pi * 220.0 * t)
    sr = 16000
    path = str(tmp_path / "tone.wav")
    write_wav(path, x, sr)
    y, sr_read = read_wav(path)
    assert sr_read == sr
    assert y.shape == x.shape
    # 16-bit quantisation error is bounded by one LSB.
    assert np.max(np.abs(x - y)) < 1.5 / 32767.0


def test_write_clips_out_of_range(tmp_path) -> None:
    x = np.array([2.0, -2.0, 0.0])
    path = str(tmp_path / "clip.wav")
    write_wav(path, x, 8000)
    y, _ = read_wav(path)
    assert y.max() <= 1.0 and y.min() >= -1.0


def test_bad_sample_rate(tmp_path) -> None:
    try:
        write_wav(str(tmp_path / "x.wav"), np.zeros(4), 0)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
