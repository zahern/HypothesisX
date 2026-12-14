"""An unsupported backend must be reported, never assumed.

A request for JAX without JAX, or for an engine name that does not exist, must
not look like a normal run.
"""
import numpy as np
import pytest

from SearchLibrium import MixedLogit, MultinomialLogit, _choice_model


def test_a_missing_jax_backend_is_reported_not_silent(monkeypatch):
    monkeypatch.setattr(_choice_model, "JAX_AVAILABLE", False)
    monkeypatch.setattr(_choice_model, "_JAX_MISSING_WARNED", False)

    with pytest.warns(ImportWarning, match="JAX was requested"):
        use_jax, backend = _choice_model.resolve_jax_backend(True)

    assert use_jax is False
    assert backend is np


def test_a_model_without_a_numba_port_keeps_the_scipy_path():
    from SearchLibrium.numba_engine import (effective_engine, engine_supported,
                                            make_minimiser_for)

    mnl = MultinomialLogit()
    mnl.engine = "cupy"                     # no such backend exists
    assert effective_engine(mnl) == "cupy"
    # The dispatcher must not claim a port the model does not have.
    assert engine_supported(mnl) is None
    assert make_minimiser_for(mnl) is None
    # The families that do have one still resolve.
    assert engine_supported(MixedLogit()) == "mxl"
