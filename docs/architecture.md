# Architecture

`revoice` is a small library organised around one data model and a handful
of independent restoration modules that share it.

## Data model

Everything speaks NumPy `float64`:

- A **signal** is a 1-D array, mono, roughly in `[-1, 1]`.
- A **spectrum** is a 2-D complex array shaped `(frames, bins)`.
- A **spectrogram** / gain mask is a 2-D real array of the same shape.

These aliases live in `revoice._typing` and keep the signatures honest
without pulling in a heavier array-typing dependency.

## Layers

```
          +-------------------+
          |       cli         |   argparse front-end
          +-------------------+
                    |
   +--------+--------+--------+---------+
   |        |        |        |         |
 denoise dereverb  declip    plc     metrics     <- restoration + evaluation
   |        |        |        |         |
   +--------+---+----+--------+----+----+
               |                  |
             stft               windows           <- time-frequency core
               |                  |
             utils  <-------------+                <- framing / overlap-add
               |
            backend                                <- numpy | torch dispatch
```

- **utils** provides framing, reflect padding and the overlap-add
  reconstruction that everything else builds on.
- **windows** supplies periodic analysis windows and a COLA check so
  reconstruction is exact.
- **stft** wraps `utils` + `windows` into a forward/inverse transform with a
  small `StftConfig` value object.
- The four restoration modules (**denoise**, **dereverb**, **declip**,
  **plc**) are mutually independent; each takes a signal and returns a
  signal, so they compose freely through `pipeline.Pipeline`.
- **metrics** and **simulate** are the evaluation half: one measures, the
  other manufactures controlled degradations.

## Backend dispatch

`backend` decides whether FFTs run through NumPy or, when installed and
requested, PyTorch. The rest of the codebase never imports torch directly,
so the optional dependency stays optional.

## Design goals

1. **Offline and reproducible** — no downloads, no network, seeded RNGs.
2. **Composable** — stages are plain `Signal -> Signal` callables.
3. **Honest defaults** — parameters that work on 16 kHz speech out of the box.
