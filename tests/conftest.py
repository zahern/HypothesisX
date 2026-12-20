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


@pytest.fixture(scope="session")
def jax_x64():
    """JAX with float64 enabled, shared by the reference baseline tests."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    assert jnp.asarray(1.0).dtype == jnp.float64
    return jax, jnp
