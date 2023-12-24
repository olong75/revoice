"""Command-line interface for revoice.

Usage will look like::

    revoice denoise input.wav output.wav
    revoice evaluate clean.wav processed.wav

The subcommands are wired up incrementally; for now the parser only knows
how to report the version.
"""

from __future__ import annotations

import argparse

from revoice import __version__


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="revoice",
        description="Single-channel speech restoration toolkit.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"revoice {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
