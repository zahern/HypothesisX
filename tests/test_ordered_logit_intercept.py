"""OrderedLogitLong must count the intercept in its parameter vector."""
import numpy as np

from SearchLibrium.ordered_logit import OrderedLogitLong


def test_intercept_parameter_layout_and_fit():
    rng = np.random.default_rng(0)
    n, j = 40, 3
    x = rng.normal(size=(n * j, 1))
    latent = rng.normal(size=n) + rng.logistic(size=n)
    category = np.digitize(latent, [-1.0, 1.0])
    y = np.zeros((n, j))
    y[np.arange(n), category] = 1

    model = OrderedLogitLong(
        _jax=False, X=x, y=y, ids=np.repeat(np.arange(n), j),
        varnames=["x"], J=j, fit_intercept=True)
    assert model.K == 2                 # intercept + one slope
    assert model.nparams == 2 + (j - 1)
    assert len(model.labels) == model.nparams

    model.fit(method="BFGS")
    assert model.converged
    assert np.isfinite(model.loglik)
