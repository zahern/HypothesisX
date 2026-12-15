"""The covariance report must not depend on the execution engine.

Each test fits one data set twice, once per engine, and compares the reported
matrix, the standard errors and the point estimate.  The engine is switched
with ``numba_engine.set_default_engine`` rather than an explicit ``_jax=...``,
so the NumPy side goes through the path ``SL_ENGINE=numba`` uses.
"""

import numpy as np
import pytest

from SearchLibrium import MultinomialLogit, MultinomialProbit
from SearchLibrium.numba_engine import set_default_engine


@pytest.fixture
def engine_default():
    """Switch the process-wide default engine, then clear the override."""
    yield set_default_engine
    set_default_engine(None)


def _mnl_data(n=300, j=3, seed=17):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, j, 2))
    avail = np.ones((n, j))
    avail[np.arange(0, n, 3), 2] = 0.0
    utility = X @ np.array([1.0, -0.5])
    chosen = np.argmax(np.where(avail > 0, utility + rng.gumbel(size=(n, j)),
                                -np.inf), axis=1)
    y = np.eye(j)[chosen]
    return X, y, avail


def _fit_mnl(X, y, avail, l2_penalty=0.0):
    n, j, k = X.shape
    model = MultinomialLogit()
    model.setup(X=X.reshape(-1, k), y=y.ravel(), varnames=["x1", "x2"],
                alts=np.tile(np.arange(j), n), ids=np.repeat(np.arange(n), j),
                avail=avail.ravel(), isvars=[], transvars=[],
                fit_intercept=False, l1_penalty=0.0, l2_penalty=l2_penalty,
                ftol=1e-11, gtol=1e-8)
    model.fit()
    return model


def _probit_data(n=300, j=3, seed=23):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.5, 4.0, size=(n, j, 2))
    probe = MultinomialProbit()
    probe.setup(X=X.reshape(-1, 2), y=np.zeros(n * j), varnames=["a1", "a2"],
                alts=np.arange(j), isvars=[], ids=np.repeat(np.arange(n), j))
    probs = np.asarray(probe.compute_probabilities(np.array([0.9, -0.6]),
                                                   probe.X, probe.avail),
                       dtype=float)
    chosen = np.array([rng.choice(j, p=row) for row in probs])
    y = np.eye(j)[chosen]
    return X, y


def _fit_probit(X, y):
    n, j, k = X.shape
    model = MultinomialProbit()
    model.setup(X=X.reshape(-1, k), y=y.ravel(), varnames=["a1", "a2"],
                alts=np.arange(j), isvars=[], ids=np.repeat(np.arange(n), j),
                maxiter=2000, l1_penalty=0.0, l2_penalty=0.0)
    model.fit()
    return model


def _check_report(model, status):
    assert model.covariance_status == status
    assert model.covariance_message == ""
    assert model.Hinv is not None
    # Real inference, not the all-zero singularity fallback.
    assert np.all(np.isfinite(model.stderr)) and np.all(model.stderr > 0.0)


def test_mnl_covariance_is_the_same_matrix_on_both_engines(engine_default):
    """``SL_ENGINE=numba`` must report the JAX engine's observed information."""
    pytest.importorskip("jax")
    X, y, avail = _mnl_data()

    engine_default("numba")
    on_numpy = _fit_mnl(X, y, avail)
    assert on_numpy._jax is False
    _check_report(on_numpy, "observed")

    engine_default("jax")
    on_jax = _fit_mnl(X, y, avail)
    assert on_jax._jax is True
    _check_report(on_jax, "observed")

    np.testing.assert_allclose(on_numpy.coeff_est, on_jax.coeff_est,
                               rtol=0, atol=1e-6,
                               err_msg="engines disagree on the estimate")
    assert on_numpy.loglik == pytest.approx(on_jax.loglik, abs=1e-8)

    # Both matrices are the observed information at the same estimate; the
    # NumPy one only adds a finite-difference step.
    np.testing.assert_allclose(on_numpy.Hinv, on_jax.Hinv, rtol=1e-4,
                               atol=1e-12,
                               err_msg="engines disagree on the information")
    np.testing.assert_allclose(on_numpy.stderr, on_jax.stderr, rtol=1e-4)


def test_mnl_covariance_with_a_penalty_is_the_same_on_both_engines(engine_default):
    """The ridge penalty must stay out of the covariance on both engines."""
    pytest.importorskip("jax")
    X, y, avail = _mnl_data()

    engine_default("numba")
    on_numpy = _fit_mnl(X, y, avail, l2_penalty=0.5)
    _check_report(on_numpy, "observed")

    engine_default("jax")
    on_jax = _fit_mnl(X, y, avail, l2_penalty=0.5)
    _check_report(on_jax, "observed")

    np.testing.assert_allclose(on_numpy.coeff_est, on_jax.coeff_est,
                               rtol=0, atol=1e-6)
    np.testing.assert_allclose(on_numpy.Hinv, on_jax.Hinv, rtol=1e-4,
                               atol=1e-12)


def test_probit_covariance_is_the_same_matrix_on_both_engines(engine_default):
    """The probit reports its BHHH covariance on either engine."""
    pytest.importorskip("jax")
    X, y = _probit_data()

    engine_default("numba")
    on_numpy = _fit_probit(X, y)
    assert on_numpy._jax is False
    _check_report(on_numpy, "opg")

    engine_default("jax")
    on_jax = _fit_probit(X, y)
    assert on_jax._jax is True
    _check_report(on_jax, "opg")

    np.testing.assert_allclose(on_numpy.coeff_est, on_jax.coeff_est,
                               rtol=0, atol=1e-6)
    np.testing.assert_allclose(on_numpy.Hinv, on_jax.Hinv, rtol=1e-4,
                               atol=1e-12)
    np.testing.assert_allclose(on_numpy.stderr, on_jax.stderr, rtol=1e-4)
