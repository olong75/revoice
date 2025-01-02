# Changelog

All notable changes to this project are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows semantic versioning.

## [Unreleased]

## [0.3.0]

### Added
- Packet-loss concealment (`conceal`) via waveform-similarity extrapolation.
- STOI- and PESQ-style perceptual metric proxies and an `evaluate`
  aggregator.
- Composable `Pipeline` / `build_pipeline` for chaining restoration stages.
- CLI subcommands: `denoise`, `dereverb`, `declip`, `evaluate`.
- Runnable examples for every method under `examples/`.

### Changed
- Overlap-add reconstruction vectorised for a noticeable speedup on long
  signals.

## [0.2.0]

### Added
- Dereverberation (`dereverb`) by spectral late-reverb suppression.
- Declipping (`declip`) with cubic reconstruction of clipped regions.
- Degradation simulators (`add_noise`, `add_reverb`, `clip`, `drop_packets`).
- Log-spectral-distance metric and recursive minimum noise tracking.

### Changed
- Windows switched to the periodic definition for exact overlap-add.
- `typing` module renamed to `_typing` to avoid shadowing the stdlib.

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

[Unreleased]: https://github.com/olong75/revoice/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/olong75/revoice/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/olong75/revoice/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/olong75/revoice/releases/tag/v0.1.0
