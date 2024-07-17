import numpy as np

from revoice.pipeline import Pipeline, build_pipeline


def _noisy():
    rng = np.random.default_rng(0)
    t = np.arange(16000) / 16000.0
    clean = 0.3 * np.sin(2 * np.pi * 220 * t)
    return clean + 0.05 * rng.standard_normal(clean.shape[0])


def test_pipeline_runs_stages_in_order() -> None:
    calls = []

    def stage_a(x):
        calls.append("a")
        return x

    def stage_b(x):
        calls.append("b")
        return x

    pipe = Pipeline().add(stage_a).add(stage_b)
    pipe.run(np.zeros(10))
    assert calls == ["a", "b"]


def test_pipeline_callable_alias() -> None:
    pipe = Pipeline().add(lambda x: x * 2.0)
    out = pipe(np.ones(4))
    assert np.allclose(out, 2.0)


def test_build_pipeline_named() -> None:
    pipe = build_pipeline(["declip", "denoise"])
    out = pipe.run(_noisy())
    assert out.shape == (16000,)


def test_pipeline_unknown_stage() -> None:
    try:
        Pipeline().add_named("magic")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
