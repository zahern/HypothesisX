"""Shared fixtures for P0 numerical tests."""

import pytest

from tests.p0_adapters import MNLAdapter


@pytest.fixture
def mnl_adapter():
    return MNLAdapter(backend="numpy")


@pytest.fixture
def mnl_jax_adapter():
    pytest.importorskip("jax")
    import jax

    jax.config.update("jax_enable_x64", True)
    return MNLAdapter(backend="jax")
