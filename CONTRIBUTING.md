# Contributing

Thanks for taking the time to help improve `revoice`. This is a small,
focused project, so the process is light.

## Getting set up

```bash
git clone https://github.com/olong75/revoice
cd revoice
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,torch]"
```

The `torch` extra is optional — the test suite skips the torch-specific
checks when it is not installed.

## Before you open a pull request

Run the same checks CI runs:

```bash
ruff check .
ruff format --check .
mypy
pytest -q
```

All four should be clean. If you add a feature, add a test for it in the
matching `tests/test_*.py` file; if you fix a bug, add a test that would
have caught it.

## Style

- Keep functions small and typed. Public functions get a docstring.
- Comments explain *why*, not *what*.
- New restoration methods should keep the `Signal -> Signal` shape so they
  compose in a `Pipeline`.
- Prefer NumPy over adding a dependency. The torch backend is the only
  optional heavy dependency, and it stays optional.

## Scope

`revoice` is single-channel and offline-first. Multi-microphone or
real-time-streaming features are interesting but out of scope for the core;
open an issue to discuss before investing in a large change.

## Commit messages

No strict format is enforced. A short imperative summary is plenty;
conventional-commit prefixes (`feat:`, `fix:`) are welcome but optional.
