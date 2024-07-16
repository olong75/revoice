"""Command-line interface for revoice.

Examples::

    revoice denoise noisy.wav clean.wav --method wiener
    revoice dereverb wet.wav dry.wav
    revoice declip clipped.wav fixed.wav
    revoice evaluate reference.wav processed.wav

Each subcommand reads a WAV file, applies one restoration method (or an
evaluation), and writes a WAV file or prints metrics.
"""

from __future__ import annotations

import argparse
import json

from revoice import __version__
from revoice.declip import declip
from revoice.denoise import denoise
from revoice.dereverb import dereverb
from revoice.io import read_wav, write_wav
from revoice.metrics import evaluate


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="revoice",
        description="Single-channel speech restoration toolkit.",
    )
    parser.add_argument("--version", action="version", version=f"revoice {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dn = sub.add_parser("denoise", help="spectral denoising")
    p_dn.add_argument("input")
    p_dn.add_argument("output")
    p_dn.add_argument(
        "--method",
        default="wiener",
        choices=["wiener", "spectral_subtraction"],
    )

    p_dr = sub.add_parser("dereverb", help="late-reverb suppression")
    p_dr.add_argument("input")
    p_dr.add_argument("output")
    p_dr.add_argument("--decay", type=float, default=0.4)

    p_dc = sub.add_parser("declip", help="declip saturated peaks")
    p_dc.add_argument("input")
    p_dc.add_argument("output")

    p_ev = sub.add_parser("evaluate", help="objective metrics")
    p_ev.add_argument("reference")
    p_ev.add_argument("degraded")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        ref, _ = read_wav(args.reference)
        deg, sr = read_wav(args.degraded)
        scores = evaluate(ref, deg, sample_rate=sr)
        print(json.dumps(scores, indent=2))
        return 0

    signal, sr = read_wav(args.input)
    if args.command == "denoise":
        out = denoise(signal, method=args.method)
    elif args.command == "dereverb":
        out = dereverb(signal, decay=args.decay)
    elif args.command == "declip":
        out = declip(signal)
    else:  # pragma: no cover - argparse enforces valid commands
        parser.error(f"unknown command {args.command!r}")
    write_wav(args.output, out, sr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
