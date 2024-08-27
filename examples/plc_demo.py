"""Conceal dropped packets in a voiced signal and report the improvement.

Run with::

    python examples/plc_demo.py
"""

from __future__ import annotations

import argparse

import numpy as np

from revoice import conceal
from revoice.io import write_wav
from revoice.simulate import drop_packets

SAMPLE_RATE = 16000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss", type=float, default=0.1, help="packet loss rate")
    parser.add_argument("--save", help="optional path to write the output WAV")
    args = parser.parse_args()

    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    clean = 0.4 * np.sin(2 * np.pi * 150 * t) + 0.2 * np.sin(2 * np.pi * 300 * t)
    corrupted, lost = drop_packets(
        clean, loss_rate=args.loss, rng=np.random.default_rng(0)
    )
    filled = conceal(corrupted, lost)

    def gap_error(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean((clean[lost] - x[lost]) ** 2)))

    print(f"packet loss rate: {args.loss:.2f}  ({lost.mean() * 100:.1f}% samples lost)")
    print(f"  RMS error in gaps before: {gap_error(corrupted):.4f}")
    print(f"  RMS error in gaps after : {gap_error(filled):.4f}")

    if args.save:
        write_wav(args.save, filled, SAMPLE_RATE)
        print(f"wrote {args.save}")


if __name__ == "__main__":
    main()
