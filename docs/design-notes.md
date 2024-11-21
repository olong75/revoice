# Design notes

Some of the reasoning behind the choices in the code, for anyone extending
it.

## Why periodic windows

The windows in `revoice.windows` use the periodic (DFT-even) definition,
`w[n] = f(2*pi*n/N)`, not the symmetric one. Only the periodic form gives
*exact* constant-overlap-add for the usual hop sizes, so `stft` followed by
`istft` reconstructs the input to floating-point precision. The symmetric
form (what you would use for FIR filter design) leaves a small ripple. The
`check_cola` helper exists precisely so this property is testable rather
than assumed.

## Magnitude-domain processing

Denoising and dereverberation operate on the STFT **magnitude** and reuse
the noisy **phase** on resynthesis. This is the standard short-time spectral
attenuation approach. Phase estimation would buy a little quality at a large
complexity cost, and for offline restoration the magnitude methods are a
strong, predictable baseline.

The spectral floor (`floor` parameter) is important: driving gains to zero
produces "musical noise", isolated tonal artefacts where the noise happens
to peek above the floor. Keeping a small residual gain trades a touch of
residual noise for a much more natural result.

## Noise estimation without a noise sample

`percentile_noise` exploits the fact that speech is sparse in time: within
any frequency bin, a low temporal percentile of the magnitude is dominated
by noise, not speech. This avoids needing a labelled noise-only segment. For
non-stationary noise, `minimum_tracking` follows a smoothed running minimum
instead.

## Declipping as interpolation

Clipping destroys the samples above the saturation level but leaves their
neighbours intact. Fitting a cubic to two reliable samples on each side of a
clipped run reconstructs a plausible rounded peak. This is cheap and works
well for short clips; very long clipped runs (many milliseconds) exceed what
local interpolation can recover and are left mostly as-is.

## PLC by self-similarity

Voiced speech is quasi-periodic, so the best predictor of a lost segment is
usually a recent segment one pitch period earlier. `conceal` searches a
lag range corresponding to plausible pitches, tiles the best-matching
period across the gap, and cross-fades the splice to avoid clicks.

## The metric proxies

`stoi` and `pesq` are intentionally small. They reproduce the *structure* of
the reference measures — one-third-octave band envelopes and short-time
correlation for STOI, loudness-compressed spectral disturbance with an
asymmetry term for PESQ — mapped onto the familiar ranges. They are meant
for relative comparison and regression testing, and the README says so
plainly so nobody mistakes them for calibrated implementations.
