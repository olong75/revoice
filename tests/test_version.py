from revoice import __version__


def test_version_is_a_string() -> None:
    assert isinstance(__version__, str)


def test_version_has_three_parts() -> None:
    parts = __version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)
