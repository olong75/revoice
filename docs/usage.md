# Usage guide

This guide walks through the common tasks. All examples assume 16 kHz mono
audio; pass your own `sample_rate` where it matters.

## Loading and saving audio

`revoice` ships a tiny PCM WAV reader/writer so it has no hard audio
dependency:

```python
from revoice.io import read_wav, write_wav

signal, sr = read_wav("input.wav")   # float64 mono, any channel count in
write_wav("output.wav", signal, sr)  # 16-bit PCM out
```

Multi-channel files are averaged to mono on read.

## Denoising

```python
from revoice import denoise

# Wiener gains (default) or classic spectral subtraction.
clean = denoise(noisy, method="wiener")
clean = denoise(noisy, method="spectral_subtraction", oversubtraction=2.0)
```

The noise floor is estimated from a low percentile of each frequency bin, so
no separate noise sample is required. Raise `noise_percentile` if speech is
very sparse, lower it if the noise is loud and stationary.

## Dereverberation

```python
from revoice import dereverb

dry = dereverb(wet, decay=0.4, delay=3)
```

`decay` controls how much of the modelled late tail is removed; `delay` is
how many frames after the direct sound the tail is assumed to begin.

## Declipping

```python
from revoice import declip

restored = declip(clipped)               # auto-detects the clip level
restored = declip(clipped, threshold=0.9)
```

Each run of clipped samples is replaced by a cubic fit to the reliable
samples on either side, restoring the rounded peak.

## Packet-loss concealment

```python
from revoice import conceal
from revoice.simulate import drop_packets

corrupted, lost = drop_packets(signal, loss_rate=0.1)
filled = conceal(corrupted, lost, sample_rate=16000)
```

`lost` is a boolean mask marking dropped samples; it is exactly what
`drop_packets` returns, so the two compose directly.

## Chaining stages

```python
from revoice import build_pipeline

pipe = build_pipeline(["declip", "denoise", "dereverb"])
out = pipe.run(signal)
```

## Evaluating

```python
from revoice import evaluate

scores = evaluate(reference, processed, sample_rate=16000)
# {'snr', 'segmental_snr', 'lsd', 'stoi', 'pesq'}
```

Higher is better for `snr`, `segmental_snr`, `stoi` and `pesq`; lower is
better for `lsd`.
