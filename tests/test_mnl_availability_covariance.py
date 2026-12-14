"""Masked MNL numerical checks against an independent SciPy likelihood.

Float64 gradients use central differences (step 1e-5, atol 2e-6);
fit comparisons allow 2e-4 for optimizer stopping differences.
"""
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import logsumexp

from SearchLibrium.multinomial_logit import MultinomialLogit

jax.config.update("jax_enable_x64", True)


def _data(pattern, weighted=False):
    rng = np.random.default_rng(42)
    n, j = 400, 3
    X = rng.normal(size=(n, j, 2))
    avail = np.ones((n, j))
    if pattern == "alternating":
        avail[np.arange(n), np.arange(n) % j] = 0
    elif pattern == "mixed":
        avail[np.arange(0, n, 2), 2] = 0
        avail[np.arange(1, n, 4), 0] = 0
        avail[::7] = [1, 0, 0]
    utility = X @ np.array([-0.8, 0.6])
    chosen = np.argmax(np.where(avail, utility + rng.gumbel(size=(n, j)), -np.inf), axis=1)
    y = np.eye(j)[chosen]
    weights = np.repeat(rng.uniform(0.5, 1.5, n)[:, None], j, axis=1) if weighted else None
    return X, y, avail, weights


def _model(X, y, avail, weights=None, engine=True, **kwargs):
    n, j, k = X.shape
    model = MultinomialLogit(_jax=engine)
    model.setup(X=X.reshape(-1, k), y=y.ravel(), varnames=["x1", "x2"],
                alts=np.tile(np.arange(j), n), ids=np.repeat(np.arange(n), j),
                avail=avail.ravel(), weights=None if weights is None else weights.ravel(),
                isvars=[], transvars=[], fit_intercept=False,
                l1_penalty=0, l2_penalty=0, ftol=1e-11, gtol=1e-8, **kwargs)
    return model


def _reference(b, X, y, avail, weights):
    u = X @ b
    logp = u - logsumexp(np.where(avail, u, -np.inf), axis=1)[:, None]
    p = np.where(avail, np.exp(logp), 0)
    w = np.ones(len(y)) if weights is None else weights[:, 0]
    value = -np.sum(w * np.sum(y * logp, axis=1))
    grad = np.einsum("n,nj,njk->k", w, p - y, X)
    centered = X - np.einsum("nj,njk->nk", p, X)[:, None, :]
    hess = np.einsum("n,nj,njk,njl->kl", w, p, centered, centered)
    return value, grad, hess, p


@pytest.mark.parametrize("pattern", ["all", "alternating", "mixed"])
@pytest.mark.parametrize("weighted", [False, True])
def test_masked_mnl_against_scipy(pattern, weighted):
    X, y, avail, weights = _data(pattern, weighted)
    model = _model(X, y, avail, weights)
    b = np.array([0.3, -0.2])
    args = (jnp.asarray(model.X), jnp.asarray(model.y), jnp.asarray(model.avail),
            jnp.asarray(model.fxidx), jnp.asarray(model.fxtransidx), model.Kf, model.Kftrans,
            None if weights is None else jnp.asarray(model.weights))
    objective = lambda beta: MultinomialLogit._jax_mnl_negloglik(beta, *args)
    value, grad = jax.value_and_grad(objective)(jnp.asarray(b))
    ref, ref_grad, _, _ = _reference(b, X, y, avail, weights)
    finite_grad = np.array([(float(objective(b + np.eye(2)[i] * 1e-5))
                             - float(objective(b - np.eye(2)[i] * 1e-5))) / 2e-5
                            for i in range(2)])
    np.testing.assert_allclose(value, ref, atol=1e-9)
    np.testing.assert_allclose(grad, ref_grad, atol=1e-9)
    np.testing.assert_allclose(grad, finite_grad, atol=2e-6)

    reference = minimize(lambda beta: _reference(beta, X, y, avail, weights)[:2],
                         np.zeros(2), jac=True, method="BFGS", tol=1e-10)
    model.fit()
    ll, _, hess, probabilities = _reference(model.coeff_est, X, y, avail, weights)
    np.testing.assert_allclose(model.coeff_est, reference.x, atol=2e-4)
    np.testing.assert_allclose(model.loglik, -ll, atol=1e-8)
    np.testing.assert_allclose(model.Hinv, np.linalg.inv(hess), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(model.stderr, np.sqrt(np.diag(np.linalg.inv(hess))), rtol=1e-8)
    np.testing.assert_allclose(model.cov_params(), model.Hinv)
    np.testing.assert_allclose(model.ind_pred_prob, probabilities, atol=1e-12)
    assert np.all(model.ind_pred_prob[avail == 0] == 0)
    np.testing.assert_allclose(model.ind_pred_prob.sum(axis=1), 1, atol=1e-12)
    assert model.covariance_status == "observed"
    assert model.bic == pytest.approx(2 * ll + 2 * np.log(len(y)))


def test_fallback_and_covariance_failure_leave_fit_and_bic_unchanged(monkeypatch, caplog):
    X, y, avail, _ = _data("mixed")
    normal = _model(X, y, avail)
    normal.fit()
    monkeypatch.setattr(jax, "hessian", lambda *args: (_ for _ in ()).throw(ValueError("forced")))
    fallback = _model(X, y, avail)
    fallback.fit()
    assert fallback.covariance_status == "finite_difference"
    np.testing.assert_allclose(fallback.Hinv, normal.Hinv, rtol=1e-7, atol=1e-9)
    assert fallback.bic == pytest.approx(normal.bic)

    X[:, :, 1] = X[:, :, 0]
    singular = _model(X, y, avail)
    with caplog.at_level(logging.WARNING):
        singular.fit()
    assert singular.covariance_status == "failed"
    assert singular.converged
    assert "covariance estimation failed" in caplog.text
    assert singular.Hinv is None
    assert singular.bic == pytest.approx(-2 * singular.loglik + 2 * np.log(len(y)))
    assert np.all(singular.pvalues == 1)


def test_an_optimiser_stop_and_a_covariance_failure_are_reported_separately():
    X, y, avail, _ = _data("mixed")

    # (1) The optimiser stops at once.  The likelihood is valid and the
    # information is not singular, so only ``converged`` may say "failed".
    stopped = _model(X, y, avail, maxiter=1)
    stopped.fit()
    assert not stopped.converged
    assert np.isfinite(stopped.loglik)
    assert stopped.covariance_status in ("observed", "finite_difference")
    assert stopped.Hinv is not None

    # (2) A converged fit whose information is singular.  The likelihood is
    # still finite, so only ``covariance_status`` may say "failed".
    collinear = X.copy()
    collinear[:, :, 1] = collinear[:, :, 0]
    singular = _model(collinear, y, avail)
    singular.fit()
    assert singular.converged
    assert np.isfinite(singular.loglik)
    assert singular.covariance_status == "failed"
    assert singular.Hinv is None


def test_return_hess_false_skips_covariance(monkeypatch):
    X, y, avail, _ = _data("alternating")
    monkeypatch.setattr(jax, "hessian", lambda *args: pytest.fail("Hessian should not be requested"))
    model = _model(X, y, avail, return_hess=False)
    model.fit()
    assert model.covariance_status == "not_requested"
    assert model.Hinv is None
    with pytest.raises(ValueError, match="no covariance"):
        model.cov_params()


def test_invalid_availability_is_rejected():
    X, y, avail, _ = _data("all")
    avail[0] = 0
    with pytest.raises(ValueError, match="Availability"):
        _model(X, y, avail)


def test_scipy_opg_is_evaluated_at_the_solution():
    X, y, avail, _ = _data("alternating")
    model = _model(X, y, avail, engine=False)
    model.fit()
    _, _, _, p = _reference(model.coeff_est, X, y, avail, None)
    scores = np.einsum("nj,njk->nk", y - p, X)
    np.testing.assert_allclose(model.Hinv, np.linalg.inv(scores.T @ scores), rtol=1e-10)
    assert model.covariance_status == "opg"
    assert model.bic == pytest.approx(-2 * model.loglik + 2 * np.log(len(y)))


def test_large_unavailable_utility_does_not_zero_available_probabilities():
    X, y, avail, _ = _data("all")
    avail[0, 0] = 0
    y[0] = [0, 1, 0]
    X[0, 0] = [1e6, 0]
    model = _model(X, y, avail)
    probs = model.compute_probabilities(np.array([1., 0.]), model.X, model.avail)
    assert probs[0, 0] == 0
    assert probs[0].sum() == pytest.approx(1)


def test_lbfgs_and_design_override():
    X, y, avail, _ = _data("mixed")
    model = _model(X, y, avail, method="L-BFGS-B")
    fit_X = model.X * 2
    model.fit(X=fit_X)
    ll, _, _, p = _reference(model.coeff_est, X * 2, y, avail, None)
    assert model.covariance_status == "opg"
    np.testing.assert_allclose(model.ind_pred_prob, p, atol=1e-12)
    assert model.loglik == pytest.approx(-ll)
    assert np.isfinite(model.cov_params()).all().all()


def test_optimizer_fallback_does_not_reenter_jax(monkeypatch):
    import scipy.optimize

    X, y, avail, _ = _data("mixed")
    model = _model(X, y, avail)
    monkeypatch.setattr(scipy.optimize, "minimize",
                        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("forced")))
    model.fit()
    assert model.converged
    assert model.covariance_status == "opg"
    assert model._jax


def test_covariance_is_invariant_to_units():
    X, y, avail, _ = _data("alternating")
    base = _model(X, y, avail)
    base.fit()
    X[:, :, 1] *= 1e-6
    scaled = _model(X, y, avail, init_coeff=base.coeff_est * [1, 1e6])
    scaled.fit()
    assert scaled.covariance_status == "observed"
    transform = np.diag([1, 1e-6])
    np.testing.assert_allclose(transform @ scaled.Hinv @ transform, base.Hinv, rtol=1e-5)
    assert scaled.loglik == pytest.approx(base.loglik, abs=1e-8)


def test_boxcox_gradient_and_hessian_at_zero():
    rng = np.random.default_rng(10)
    X = jnp.asarray(np.exp(rng.uniform(-25, -10, size=(20, 3, 1))))
    y = jnp.asarray(np.eye(3)[np.arange(20) % 3])
    avail = jnp.ones((20, 3))
    fn = lambda b: MultinomialLogit._jax_mnl_negloglik(
        b, X, y, avail, jnp.array([False]), jnp.array([True]), 0, 1)
    b = jnp.array([0.1, 0.0])
    grad = np.asarray(jax.grad(fn)(b))
    finite_grad = np.array([(float(fn(b + jnp.eye(2)[i] * 1e-6))
                             - float(fn(b - jnp.eye(2)[i] * 1e-6))) / 2e-6
                            for i in range(2)])
    np.testing.assert_allclose(grad, finite_grad, rtol=1e-6, atol=1e-6)
    assert np.all(np.isfinite(jax.hessian(fn)(b)))
