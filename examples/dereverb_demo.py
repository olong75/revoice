"""Dereverberate a synthetic reverberant signal and report the improvement.

Run with::

    python examples/dereverb_demo.py
"""

from __future__ import annotations

import argparse

import numpy as np

from revoice import dereverb
from revoice.io import write_wav
from revoice.metrics import log_spectral_distance
from revoice.simulate import add_reverb

SAMPLE_RATE = 16000


def make_clean(seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    env = (np.sin(2 * np.pi * 2.0 * t) > 0.0).astype(float)
    return 0.3 * env * np.sin(2 * np.pi * 300 * t)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rt60", type=float, default=0.5, help="reverb time (s)")
    parser.add_argument("--save", help="optional path to write the output WAV")
    args = parser.parse_args()

    clean = make_clean()
    wet = add_reverb(clean, rt60=args.rt60, rng=np.random.default_rng(0))
    dry = dereverb(wet, decay=0.5, delay=3)

    lsd_before = log_spectral_distance(clean, wet)
    lsd_after = log_spectral_distance(clean, dry)
    print(f"RT60: {args.rt60:.2f} s")
    print(f"  log-spectral distance before: {lsd_before:.2f} dB")
    print(f"  log-spectral distance after : {lsd_after:.2f} dB")

    if args.save:
        write_wav(args.save, dry, SAMPLE_RATE)
        print(f"wrote {args.save}")


if __name__ == "__main__":
    main()
