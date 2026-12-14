"""The covariance report must not depend on the execution engine.

Issue #27 asks for evidence that the NumPy/numba engine and the JAX engine run
the same estimator.  The covariance is part of that estimate: on the JAX engine
``optimize`` builds the observed information with ``jax.hessian``, while the
engine-forced NumPy path has no autodiff and builds the same matrix from
central differences of the model's analytic score.

Each test fits one data set twice, once per engine, and compares the reported
matrix, the standard errors and the point estimate.  The engine is switched
with ``numba_engine.set_default_engine`` rather than an explicit ``_jax=...``,
so the NumPy side goes through the path ``SL_ENGINE=numba`` uses, and an
explicit ``_jax=False`` keeps its documented score-outer-product covariance.
"""

import numpy as np
import pytest

from SearchLibrium import MultinomialLogit, MultinomialProbit
from SearchLibrium.numba_engine import set_default_engine


@pytest.fixture
def engine_default():
    """Switch the process-wide default engine, then clear the override."""
    def _use(name):
        set_default_engine(name)

    yield _use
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


def _fit_mnl(X, y, avail):
    n, j, k = X.shape
    model = MultinomialLogit()
    model.setup(X=X.reshape(-1, k), y=y.ravel(), varnames=["x1", "x2"],
                alts=np.tile(np.arange(j), n), ids=np.repeat(np.arange(n), j),
                avail=avail.ravel(), isvars=[], transvars=[],
                fit_intercept=False, l1_penalty=0.0, l2_penalty=0.0,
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


def test_mnl_covariance_is_the_same_matrix_on_both_engines(engine_default):
    """``SL_ENGINE=numba`` must report the JAX engine's observed information.

    A NumPy path that fell back to the score outer product (``opg``) would
    report a different matrix from the JAX engine's ``jax.hessian`` one, which
    is the parity this test pins.
    """
    pytest.importorskip("jax")
    X, y, avail = _mnl_data()

    engine_default("numba")
    on_numpy = _fit_mnl(X, y, avail)
    assert on_numpy._jax is False
    assert on_numpy._numpy_path_is_engine_forced()
    assert on_numpy.covariance_status == "observed"
    assert on_numpy.covariance_message == ""
    assert on_numpy.Hinv is not None

    engine_default("jax")
    on_jax = _fit_mnl(X, y, avail)
    assert on_jax._jax is True
    assert on_jax.covariance_status == "observed"
    assert on_jax.covariance_message == ""
    assert on_jax.Hinv is not None

    # Real inference on both sides, not the all-zero singularity fallback.
    assert np.all(np.isfinite(on_numpy.stderr)) and np.all(on_numpy.stderr > 0.0)
    assert np.all(np.isfinite(on_jax.stderr)) and np.all(on_jax.stderr > 0.0)

    np.testing.assert_allclose(on_numpy.coeff_est, on_jax.coeff_est,
                               rtol=0, atol=1e-6,
                               err_msg="engines disagree on the estimate")
    assert on_numpy.loglik == pytest.approx(on_jax.loglik, abs=1e-8)

    # Both matrices are the observed information at the same estimate; the
    # NumPy one only adds a finite-difference step.
    np.testing.assert_allclose(on_numpy.Hinv, on_jax.Hinv, rtol=1e-4,
                               atol=1e-12,
                               err_msg="engines disagree on the information")
    np.testing.assert_allclose(on_numpy.cov_params(), on_jax.cov_params(),
                               rtol=1e-4, atol=1e-12)
    np.testing.assert_allclose(on_numpy.stderr, on_jax.stderr, rtol=1e-4)
    np.testing.assert_allclose(on_numpy.zvalues, on_jax.zvalues, rtol=1e-4)


def test_probit_covariance_is_the_same_matrix_on_both_engines(engine_default):
    """The probit reports its BHHH covariance on either engine.

    Before the fix this attribute was never set on the NumPy path, so callers
    could not tell how the covariance was built.
    """
    pytest.importorskip("jax")
    X, y = _probit_data()

    engine_default("numba")
    on_numpy = _fit_probit(X, y)
    assert on_numpy._jax is False
    assert on_numpy.covariance_status == "opg"
    assert on_numpy.covariance_message == ""
    assert on_numpy.Hinv is not None
    assert np.all(np.isfinite(on_numpy.stderr)) and np.all(on_numpy.stderr > 0.0)

    engine_default("jax")
    on_jax = _fit_probit(X, y)
    assert on_jax._jax is True
    assert on_jax.covariance_status == "opg"
    assert on_jax.covariance_message == ""
    assert on_jax.Hinv is not None
    assert np.all(np.isfinite(on_jax.stderr)) and np.all(on_jax.stderr > 0.0)

    np.testing.assert_allclose(on_numpy.coeff_est, on_jax.coeff_est,
                               rtol=0, atol=1e-6)
    np.testing.assert_allclose(on_numpy.Hinv, on_jax.Hinv, rtol=1e-4,
                               atol=1e-12)
    np.testing.assert_allclose(on_numpy.stderr, on_jax.stderr, rtol=1e-4)
