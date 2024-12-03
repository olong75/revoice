import wave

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


def test_read_8bit_and_stereo(tmp_path) -> None:
    # Write an 8-bit stereo file by hand and check it downmixes to mono.
    path = str(tmp_path / "s.wav")
    left = np.full(100, 200, dtype=np.uint8)
    right = np.full(100, 56, dtype=np.uint8)
    interleaved = np.empty(200, dtype=np.uint8)
    interleaved[0::2] = left
    interleaved[1::2] = right
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(interleaved.tobytes())
    signal, sr = read_wav(path)
    assert sr == 8000
    assert signal.shape == (100,)
    # (200-128)/128 and (56-128)/128 average to ~0.
    assert abs(float(signal.mean())) < 1e-9


def test_unsupported_sample_width(tmp_path) -> None:
    path = str(tmp_path / "w.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)  # 24-bit is not supported
        w.setframerate(16000)
        w.writeframes(b"\x00\x00\x00")
    try:
        read_wav(path)
    except ValueError as exc:
        assert "sample width" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
