"""Declip a hard-clipped tone and report peak restoration.

Run with::

    python examples/declip_demo.py
"""

from __future__ import annotations

import argparse

import numpy as np

from revoice import declip
from revoice.io import write_wav
from revoice.simulate import clip

SAMPLE_RATE = 16000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=float, default=0.5, help="clip threshold")
    parser.add_argument("--save", help="optional path to write the output WAV")
    args = parser.parse_args()

    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    clean = 0.9 * np.sin(2 * np.pi * 200 * t)
    clipped = clip(clean, args.level)
    restored = declip(clipped)

    err_before = float(np.max(np.abs(clean - clipped)))
    err_after = float(np.max(np.abs(clean - restored)))
    print(f"clip level: {args.level:.2f}")
    print(f"  peak error before: {err_before:.3f}")
    print(f"  peak error after : {err_after:.3f}")
    print(f"  restored peak    : {restored.max():.3f} (clipped at {clipped.max():.3f})")

    if args.save:
        write_wav(args.save, restored, SAMPLE_RATE)
        print(f"wrote {args.save}")


if __name__ == "__main__":
    main()
