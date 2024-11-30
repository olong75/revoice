# Changelog

All notable changes to this project are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows semantic versioning.

## [Unreleased]

## [0.1.0]

Initial release.

### Added
- STFT/ISTFT core with periodic windows and exact overlap-add reconstruction.
- Spectral denoising (spectral subtraction and Wiener gains) with
  percentile-based noise estimation.
- Minimal PCM WAV I/O with no third-party audio dependency.
- Objective metrics: SNR and segmental SNR.
- NumPy backend with an optional PyTorch dispatch for FFTs.
- Command-line entry point.

[Unreleased]: https://github.com/olong75/revoice/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/olong75/revoice/releases/tag/v0.1.0
