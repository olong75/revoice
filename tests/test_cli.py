import json

import numpy as np

from revoice.cli import main
from revoice.io import write_wav


def _write_tone(path: str, freq: float = 220.0, seed: int | None = None) -> None:
    t = np.arange(8000) / 16000.0
    x = 0.4 * np.sin(2 * np.pi * freq * t)
    if seed is not None:
        x = x + 0.05 * np.random.default_rng(seed).standard_normal(x.shape[0])
    write_wav(path, x, 16000)


def test_cli_denoise_writes_output(tmp_path, capsys) -> None:
    src = tmp_path / "in.wav"
    dst = tmp_path / "out.wav"
    _write_tone(str(src), seed=1)
    rc = main(["denoise", str(src), str(dst), "--method", "wiener"])
    assert rc == 0
    assert dst.exists()


def test_cli_declip_writes_output(tmp_path) -> None:
    src = tmp_path / "in.wav"
    dst = tmp_path / "out.wav"
    _write_tone(str(src))
    assert main(["declip", str(src), str(dst)]) == 0
    assert dst.exists()


def test_cli_evaluate_prints_json(tmp_path, capsys) -> None:
    ref = tmp_path / "ref.wav"
    deg = tmp_path / "deg.wav"
    _write_tone(str(ref))
    _write_tone(str(deg), seed=2)
    rc = main(["evaluate", str(ref), str(deg)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "pesq" in payload and "stoi" in payload
