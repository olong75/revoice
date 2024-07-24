"""Denoise a synthetic noisy speech-like signal and report the improvement.

Run with::

    python examples/denoise_demo.py
"""

from __future__ import annotations

import argparse

import numpy as np

from revoice import denoise
from revoice.io import write_wav
from revoice.metrics import evaluate
from revoice.simulate import add_noise

SAMPLE_RATE = 16000


def make_clean(seconds: float = 2.0) -> np.ndarray:
    """A couple of harmonics gated by a slow envelope: a stand-in for voice."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    env = 0.5 * (1.0 + np.sin(2 * np.pi * 1.5 * t))
    return 0.3 * env * (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 440 * t))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snr", type=float, default=5.0, help="input SNR in dB")
    parser.add_argument("--save", help="optional path to write the denoised WAV")
    args = parser.parse_args()

    clean = make_clean()
    noisy = add_noise(clean, args.snr, rng=np.random.default_rng(0))
    restored = denoise(noisy, method="wiener")

    before = evaluate(clean, noisy, sample_rate=SAMPLE_RATE)
    after = evaluate(clean, restored, sample_rate=SAMPLE_RATE)
    print(f"input SNR target: {args.snr:.1f} dB")
    print(f"  before: SNR={before['snr']:.2f}  STOI={before['stoi']:.3f}")
    print(f"  after : SNR={after['snr']:.2f}  STOI={after['stoi']:.3f}")

    if args.save:
        write_wav(args.save, restored, SAMPLE_RATE)
        print(f"wrote {args.save}")


if __name__ == "__main__":
    main()
