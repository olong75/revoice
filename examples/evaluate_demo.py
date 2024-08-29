"""Compare degradations against the clean reference across all metrics.

Builds one clean signal, applies each degradation in turn, and prints the
full metric panel so you can see how the numbers move.

Run with::

    python examples/evaluate_demo.py
"""

from __future__ import annotations

import numpy as np

from revoice.metrics import evaluate
from revoice.simulate import add_noise, add_reverb, clip, drop_packets

SAMPLE_RATE = 16000


def make_clean(seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    env = 0.5 * (1.0 + np.sin(2 * np.pi * 1.5 * t))
    return 0.3 * env * (np.sin(2 * np.pi * 220 * t) + 0.5 * np.sin(2 * np.pi * 440 * t))


def main() -> None:
    rng = np.random.default_rng(0)
    clean = make_clean()

    cases = {
        "noise@10dB": add_noise(clean, 10.0, rng=rng),
        "reverb@0.4s": add_reverb(clean, rt60=0.4, rng=rng),
        "clip@0.3": clip(clean, 0.3),
        "loss@10%": drop_packets(clean, loss_rate=0.1, rng=rng)[0],
    }

    header = f"{'case':<14}{'SNR':>8}{'segSNR':>8}{'LSD':>8}{'STOI':>8}{'PESQ':>8}"
    print(header)
    print("-" * len(header))
    for name, degraded in cases.items():
        m = evaluate(clean, degraded, sample_rate=SAMPLE_RATE)
        print(
            f"{name:<14}{m['snr']:>8.2f}{m['segmental_snr']:>8.2f}"
            f"{m['lsd']:>8.2f}{m['stoi']:>8.3f}{m['pesq']:>8.2f}"
        )


if __name__ == "__main__":
    main()
