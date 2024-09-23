"""Composable restoration pipeline.

A :class:`Pipeline` chains restoration stages so a signal can flow through,
say, declipping then denoising then dereverberation in one call. Stages are
plain callables ``Signal -> Signal``; named factory helpers wire up the
built-in methods with their common options.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from revoice.declip import declip
from revoice.denoise import denoise
from revoice.dereverb import dereverb
from revoice._typing import Signal

Stage = Callable[[Signal], Signal]

_BUILDERS: dict[str, Callable[..., Stage]] = {
    "denoise": lambda **kw: lambda s: denoise(s, **kw),
    "dereverb": lambda **kw: lambda s: dereverb(s, **kw),
    "declip": lambda **kw: lambda s: declip(s, **kw),
}


@dataclass
class Pipeline:
    """An ordered sequence of restoration stages."""

    stages: list[Stage] = field(default_factory=list)

    def add(self, stage: Stage) -> Pipeline:
        """Append a stage callable and return self for chaining."""
        self.stages.append(stage)
        return self

    def add_named(self, name: str, **kwargs: object) -> Pipeline:
        """Append a built-in stage by name (``denoise``/``dereverb``/``declip``)."""
        if name not in _BUILDERS:
            raise ValueError(f"unknown stage {name!r}; available: {sorted(_BUILDERS)}")
        self.stages.append(_BUILDERS[name](**kwargs))
        return self

    def run(self, signal: Signal) -> Signal:
        """Apply every stage in order and return the result."""
        out = signal
        for stage in self.stages:
            out = stage(out)
        return out

    __call__ = run


def build_pipeline(names: list[str]) -> Pipeline:
    """Construct a pipeline from a list of built-in stage names."""
    pipe = Pipeline()
    for name in names:
        pipe.add_named(name)
    return pipe
