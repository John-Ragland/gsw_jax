from __future__ import annotations

import importlib.metadata

import gsw_jax as m


def test_version() -> None:
    assert importlib.metadata.version("gsw_jax") == m.__version__
