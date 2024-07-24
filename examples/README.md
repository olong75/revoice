# Examples

Small, self-contained scripts that show each restoration method end to end.
They synthesise their own audio, so no data files are needed and everything
runs offline.

Run any of them with plain Python (only `numpy` and `revoice` are required):

```bash
python examples/denoise_demo.py
python examples/dereverb_demo.py
python examples/declip_demo.py
python examples/plc_demo.py
python examples/evaluate_demo.py
```

Each script prints before/after objective scores so you can see the effect
of the method. Pass `--save out.wav` where supported to write the processed
audio to disk.
