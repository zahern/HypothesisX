"""Numerical validation: does each estimator recover what generated the data?

Issue #3 asks for tests that check statistical correctness rather than mere
successful execution.  These cover the parts that are cheap enough for every
CI run:

* parameter recovery for Mixed Logit (coefficient mean and heterogeneity) and
  for Random Regret (attribute weights),
* probability invariants (finite, non-negative, sum to one, unavailable
  alternatives excluded),
* agreement between the JAX objective/gradient and finite differences, plus
  agreement between the JAX and NumPy objectives on the same parameters,
* probability invariants and parameter recovery for the probit, exploded
  logit, multinomial-logit, latent-class and logistic-regression wrappers,
* equivalent row ordering for Multinomial Logit and Mixed Logit,
* covariance and inference for Multinomial Logit, Multinomial Probit, Mixed
  Logit, ExplodedLogit and Random Regret: positive finite standard errors,
  z-values/p-values recomputed from them, and agreement with an independent
  information matrix (observed, OPG/BHHH, or finite differences),
* and prediction on new cases: ``predict_setup`` for Multinomial Logit,
  ``predict_proba`` for Logistic Regression, and predicted shares for
  Mixed Logit.

``MultinomialProbit`` overrides ``optimize`` so that ``fit`` minimises its own
pairwise likelihood, which makes its recovery test meaningful.  The mixed
exploded logit is covered by recovery, zero-heterogeneity and
gradient/finite-difference tests.

Tolerances are deliberately loose enough to survive simulation error across
platforms, but tight enough that a wrong sign, a dropped heterogeneity term or
a probability kernel normalised over the wrong set would fail.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from SearchLibrium import (ExplodedLogit, LatentClassMixedLogit,
                           LogisticRegression, MixedLogit, MixedLogitGSE,
                           MixedExplodedLogit, MixedRandomRegret,
                           MultinomialLogit, MultinomialProbit)
from SearchLibrium.rrm import RandomRegret
from tests.test_nested_and_gse_fits import (
    BACKENDS, BETA, CROSS_ALPHA, CROSS_MU, TIGHT, cross_data, cross_model,
    cross_probs, finite_difference, loglik, masked)

# ---------------------------------------------------------------------------
# Mixed Logit
# ---------------------------------------------------------------------------
# Data-generating process:  U_ij = (mu + sd * z_i) * cost_ij + 0.5 * x1_ij + e
# with e ~ Gumbel, so the random coefficient on cost is normal(mu, sd) --
# negative, because cost enters utility with a minus sign -- and the fixed
# coefficient on x1 is 0.5.  Two periods per person make the panel likelihood
# (not the pooled one) the thing under test.
MXL_MU = -1.0
MXL_SD = 0.6
MXL_BETA_X1 = 0.5


def _mxl_panel(n_people=300, periods=2, j=3, seed=11):
    rng = np.random.default_rng(seed)
    n_sit = n_people * periods
    rows = n_sit * j
    cost = rng.uniform(0.5, 5.0, size=rows)
    x1 = rng.normal(size=rows)
    panels = np.repeat(np.arange(n_people), periods * j)

    beta_i = MXL_MU + MXL_SD * rng.standard_normal(n_people)
    V = beta_i[panels] * cost + MXL_BETA_X1 * x1 + rng.gumbel(size=rows)
    chosen = V.reshape(n_sit, j).argmax(axis=1)
    y = np.zeros(rows, dtype=int)
    y[np.arange(n_sit) * j + chosen] = 1
    return np.column_stack([x1, cost]), y, np.tile(["a", "b", "c"], n_sit), panels


def _fitted_mxl(n_draws=200, maxiter=500):
    X, y, alts, panels = _mxl_panel()
    model = MixedLogit()
    model.setup(X=X, y=y, varnames=["x1", "cost"], alts=alts, isvars=[],
                randvars={"cost": "n"}, panels=panels, ids=panels,
                n_draws=n_draws, maxiter=maxiter)
    model.fit()
    return model


def _mxl_coef(model, name):
    names = [str(n) for n in model.coeff_names]
    assert name in names, f"missing coefficient {name}; have {names}"
    return float(np.asarray(model.coeff_est, dtype=float)[names.index(name)])


@pytest.fixture(scope="module")
def fitted_mxl():
    return _fitted_mxl()


def test_mixed_logit_recovers_coefficient_mean_and_heterogeneity(fitted_mxl):
    """The simulated MLE must recover the mean and SD it simulated from."""
    model = fitted_mxl
    assert model.converged, model.loglik

    b_cost = _mxl_coef(model, "cost")
    sd_cost = _mxl_coef(model, "sd.cost")

    # A dropped heterogeneity term would pin sd near zero, and a sign error in
    # the cost term would land far from +1.0.
    assert abs(b_cost - MXL_MU) < 0.30, f"cost mean {b_cost} vs {MXL_MU}"
    assert 0.25 < sd_cost < 0.95, f"cost sd {sd_cost} vs {MXL_SD}"
    assert abs(_mxl_coef(model, "x1") - MXL_BETA_X1) < 0.20

    # Inference must be real: finite, and not the all-zero singularity fallback.
    stderr = np.asarray(model.stderr, dtype=float)
    assert np.all(np.isfinite(stderr))
    assert np.all(stderr > 0.0)
    assert np.isfinite(model.loglik) and np.isfinite(model.bic)


def test_mixed_logit_predicted_probabilities_are_valid(fitted_mxl):
    """Predicted shares are a probability vector, not just finite numbers."""
    pred = np.asarray(fitted_mxl.pred_prob, dtype=float)
    assert pred.shape == (3,)
    assert np.all(np.isfinite(pred))
    assert np.all(pred >= 0.0)
    assert pred.sum() == pytest.approx(1.0, abs=1e-8)


def test_mixed_logit_standard_errors_follow_the_simulated_objective():
    """Reported standard errors must be the inverse information at the MLE.

    ``post_process`` has several silent fallbacks (zeros, or a scipy
    ``hess_inv`` that may be a different matrix), so recompute the Hessian
    from the gradient of the same simulated objective the optimiser drove and
    compare.  The sample is deliberately small: this is about the covariance,
    not about coefficient recovery, which is covered above.
    """
    X, y, alts, panels = _mxl_panel(n_people=100)
    model = MixedLogit()
    model.setup(X=X, y=y, varnames=["x1", "cost"], alts=alts, isvars=[],
                randvars={"cost": "n"}, panels=panels, ids=panels,
                n_draws=64, maxiter=300)
    model.fit()

    assert model.converged, model.loglik
    est = np.asarray(model.coeff_est, dtype=float)
    se = np.asarray(model.stderr, dtype=float)
    assert se.shape == est.shape
    assert np.all(np.isfinite(se))
    assert np.all(se > 0.0)
    np.testing.assert_allclose(np.asarray(model.zvalues, dtype=float),
                               est / se, rtol=1e-8)
    pvals = np.asarray(model.pvalues, dtype=float)
    assert np.all((pvals >= 0.0) & (pvals <= 1.0))

    eps = 1e-4
    hess = np.empty((est.size, est.size))
    for i in range(est.size):
        step = np.zeros_like(est)
        step[i] = eps
        _, up = model._get_loglik_gradient(est + step)
        _, dn = model._get_loglik_gradient(est - step)
        hess[i] = (np.asarray(up, dtype=float)
                   - np.asarray(dn, dtype=float)) / (2.0 * eps)
    hess = (hess + hess.T) / 2.0
    assert np.all(np.linalg.eigvalsh(hess) > 0.0), (
        "negative log-likelihood Hessian is not positive definite at the MLE")
    se_ref = np.sqrt(np.diag(np.linalg.inv(hess)))
    np.testing.assert_allclose(se, se_ref, rtol=0.02)


# ---------------------------------------------------------------------------
# Multinomial logit
# ---------------------------------------------------------------------------
MNL_TRUE_BETA = np.array([1.0, -0.5])


def _mnl_data(n=1200, j=3, seed=5):
    """Choices drawn from a softmax with a known beta."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, j, MNL_TRUE_BETA.size))
    V = X @ MNL_TRUE_BETA
    V -= V.max(axis=1, keepdims=True)
    p = np.exp(V)
    p /= p.sum(axis=1, keepdims=True)
    chosen = np.array([rng.choice(j, p=row) for row in p])
    y = np.zeros((n, j))
    y[np.arange(n), chosen] = 1.0
    return X, y


@pytest.fixture(scope="module")
def fitted_mnl():
    X, y = _mnl_data()
    n, j, k = X.shape
    model = MultinomialLogit()
    model.setup(X=X.reshape(-1, k), y=y.reshape(-1), varnames=["a1", "a2"],
                alts=np.arange(j), isvars=[], ids=np.repeat(np.arange(n), j),
                l1_penalty=0.0, l2_penalty=0.0)
    model.fit()
    return model


def test_multinomial_logit_recovers_coefficients(fitted_mnl):
    """The workhorse estimator must recover the softmax betas it simulated from.

    Penalties are off so the target is the plain MLE.  A probability kernel
    normalised over the wrong set, or a sign error in the utility, moves the
    estimate well outside the tolerance.
    """
    est = np.asarray(fitted_mnl.coeff_est, dtype=float)
    np.testing.assert_allclose(est, MNL_TRUE_BETA, atol=0.15)


def test_multinomial_logit_reports_usable_covariance_and_inference(fitted_mnl):
    """STABLE promises real inference, not just a converged point estimate.

    The covariance must be the information matrix inverse (symmetric,
    positive definite, diagonal equal to the reported squared standard
    errors), the z/p columns must follow from those standard errors, an
    independently computed OPG covariance must agree, and the estimates must
    lie within three of their own standard errors of the truth.
    """
    model = fitted_mnl
    est = np.asarray(model.coeff_est, dtype=float)
    se = np.asarray(model.stderr, dtype=float)

    assert se.shape == est.shape
    assert np.all(np.isfinite(se))
    # The singularity fallback reports zeros; that must not pass as inference.
    assert np.all(se > 0.0)
    assert model.covariance_status == "observed"

    cov = np.asarray(model.cov_params(), dtype=float)
    assert cov.shape == (est.size, est.size)
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(cov) > 0.0)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), se, rtol=1e-10)

    z = np.asarray(model.zvalues, dtype=float)
    p = np.asarray(model.pvalues, dtype=float)
    np.testing.assert_allclose(z, est / se, rtol=1e-8)
    assert np.all(np.isfinite(z))
    assert np.all((p >= 0.0) & (p <= 1.0))
    assert np.all(p < 0.05), f"these effects are strong; p = {p}"

    # Independent score-outer-product covariance: a wrong information matrix
    # (wrong sign, wrong scores, a dropped term) shows up as a ratio far from 1.
    prob = np.asarray(model.compute_probabilities(est, model.X, model.avail),
                      dtype=float)
    scores = np.einsum("nj,njk->nk", np.asarray(model.y, dtype=float) - prob,
                       np.asarray(model.X, dtype=float))
    opg_se = np.sqrt(np.diag(np.linalg.inv(scores.T @ scores)))
    ratio = se / opg_se
    assert np.all(np.isfinite(ratio))
    assert np.all((ratio > 0.7) & (ratio < 1.4)), f"se ratio {ratio}"

    assert np.all(np.abs(est - MNL_TRUE_BETA) < 3.0 * se)


def test_multinomial_logit_probabilities_are_valid_and_respect_availability(
        fitted_mnl):
    """The softmax kernel is a probability vector over the available set.

    Recovery would still pass if ``compute_probabilities`` normalised over the
    wrong set, so check the invariant directly: rows sum to one, a masked
    alternative receives exactly zero, and the logsum returned alongside the
    probabilities is the log of the same sum.  An inverted utility would also
    return a valid vector, so the chosen alternatives are pinned too.
    """
    model = fitted_mnl
    est = np.asarray(model.coeff_est, dtype=float)
    X = np.asarray(model.X, dtype=float)
    probs, logsums = model.compute_probabilities(
        est, X, model.avail, return_logsum=True)
    n, j = probs.shape

    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)

    V = np.asarray(model._mnl_utility(est, X), dtype=float)
    np.testing.assert_allclose(logsums, np.log(np.exp(V).sum(axis=1)),
                               rtol=1e-9, atol=1e-9)

    y = np.asarray(model.y, dtype=float).reshape(n, j)
    chosen = y.argmax(axis=1)
    assert probs[np.arange(n), chosen].mean() > probs.mean()

    avail = np.ones((n, j))
    avail[:20, 1] = 0.0
    masked, masked_logsums = model.compute_probabilities(
        est, X, avail, return_logsum=True)
    assert np.all(masked[:20, 1] == 0.0)
    assert np.all(masked[:20, [0, 2]] > 0.0)
    np.testing.assert_allclose(masked.sum(axis=1), 1.0, atol=1e-12)
    V_masked = np.where(avail > 0, V, -np.inf)
    np.testing.assert_allclose(
        masked_logsums, np.log(np.exp(V_masked).sum(axis=1)),
        rtol=1e-9, atol=1e-9)


def _check_gradient_against_finite_differences(model, point, eps=1e-6):
    """Central-difference check of ``-loglik`` against its analytic gradient."""
    def objective(beta):
        return float(model.get_loglik_and_gradient(
            np.asarray(beta, dtype=float), model.X, model.y, model.weights,
            model.avail)[0])

    _, grad = model.get_loglik_and_gradient(
        np.asarray(point, dtype=float), model.X, model.y, model.weights,
        model.avail)[:2]
    grad = np.asarray(grad, dtype=float)
    assert np.all(np.isfinite(grad))

    fd = np.empty_like(grad)
    for k in range(grad.size):
        up = np.asarray(point, dtype=float).copy()
        dn = up.copy()
        up[k] += eps
        dn[k] -= eps
        fd[k] = (objective(up) - objective(dn)) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-6)


def test_multinomial_logit_gradient_matches_finite_differences(fitted_mnl):
    """The analytic score must be the derivative of the likelihood it minimises.

    ``fit`` hands this gradient to the optimiser, so an error in it shows up
    as a slow or failed fit rather than a wrong answer.  Penalties are off in
    the fixture, and the second point is away from the MLE so a sign error or
    a dropped term cannot cancel out.
    """
    model = fitted_mnl
    assert model.return_grad
    est = np.asarray(model.coeff_est, dtype=float)
    for point in (est, np.array([0.5, -0.25])):
        _check_gradient_against_finite_differences(model, point)


def test_multinomial_logit_is_invariant_to_equivalent_row_order():
    """Reordering cases, or reversing alternatives with their labels, changes nothing.

    The long format pairs each row's covariates, choice and label by position.
    Permuting whole choice situations, or reversing the alternatives inside
    every situation while moving their labels with them, describes the same
    data. The likelihood, score and probabilities (in label order) must agree
    to round-off; a positional mismatch would swap choices between
    alternatives and show up immediately.
    """
    X, y = _mnl_data(n=120, seed=19)
    n, j, k = X.shape
    alts = np.tile(np.arange(j), n)
    ids = np.repeat(np.arange(n), j)
    beta = np.array([0.6, -0.3])

    def build(X_long, y_long, alts_long, ids_long):
        model = MultinomialLogit()
        model.setup(
            X=X_long, y=y_long, varnames=["a1", "a2"], alts=alts_long,
            isvars=[], ids=ids_long, l1_penalty=0.0, l2_penalty=0.0)
        return model

    def evaluate(model):
        ll, grad = model.get_loglik_and_gradient(
            beta, model.X, model.y, model.weights, model.avail)[:2]
        probs = model.compute_probabilities(beta, model.X, model.avail)
        return (float(ll), np.asarray(grad, dtype=float),
                np.asarray(probs, dtype=float))

    base = build(X.reshape(-1, k), y.reshape(-1), alts, ids)
    ll_base, grad_base, probs_base = evaluate(base)
    assert np.isfinite(ll_base)

    order = np.random.default_rng(23).permutation(n)
    case_order = build(
        X[order].reshape(-1, k), y[order].reshape(-1), alts,
        np.repeat(np.arange(n), j))
    assert not np.array_equal(base.X, case_order.X)
    ll_case, grad_case, probs_case = evaluate(case_order)
    assert ll_case == pytest.approx(ll_base, abs=1e-12)
    np.testing.assert_allclose(grad_case, grad_base, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs_case, probs_base[order], rtol=0, atol=1e-12)

    alt_order = build(
        X[:, ::-1, :].reshape(-1, k), y[:, ::-1].reshape(-1),
        alts.reshape(n, j)[:, ::-1].reshape(-1), ids)
    assert not np.array_equal(base.X, alt_order.X)
    np.testing.assert_array_equal(np.asarray(alt_order.alts),
                                  np.arange(j)[::-1])
    ll_alt, grad_alt, probs_alt = evaluate(alt_order)
    assert ll_alt == pytest.approx(ll_base, abs=1e-12)
    np.testing.assert_allclose(grad_alt, grad_base, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs_alt[:, ::-1], probs_base,
                               rtol=0, atol=1e-12)


def test_multinomial_logit_predicts_new_cases_without_disturbing_the_fit(
        fitted_mnl):
    """``predict_setup`` must score new data with the fitted coefficients.

    It rebuilds the design matrices on the model, so this also pins the
    promise that the fitted estimates, log-likelihood and standard errors
    survive the call: a helper that quietly refitted would change them.
    """
    model = fitted_mnl
    est = np.asarray(model.coeff_est, dtype=float)
    loglik = float(model.loglik)
    stderr = np.asarray(model.stderr, dtype=float)
    # predict_setup rebuilds the design on the model; keep the fitted arrays so
    # this test cannot change the module-scoped fixture for the others.
    state = dict(model.__dict__)

    X_new, _ = _mnl_data(n=150, seed=77)
    n_new, j, k = X_new.shape
    ids = np.repeat(np.arange(n_new), j)
    alts = np.tile(np.arange(j), n_new)
    y_dummy = np.zeros(n_new * j)

    probs, logsums = model.predict_setup(
        X_new.reshape(-1, k), ["a1", "a2"], est, avail_new=None, isvars=[],
        ids=ids, transvars=[], alts=alts, y=y_dummy, J=j, base_alt=None,
        fit_intercept=False)

    assert probs.shape == (n_new, j)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    ref, ref_logsums = model.compute_probabilities(
        est, X_new, np.ones((n_new, j)), return_logsum=True)
    np.testing.assert_allclose(probs, ref, atol=1e-12)
    np.testing.assert_allclose(logsums, ref_logsums, atol=1e-12)

    avail = np.ones((n_new, j))
    avail[:10, 2] = 0.0
    masked, _ = model.predict_setup(
        X_new.reshape(-1, k), ["a1", "a2"], est, avail_new=avail, isvars=[],
        ids=ids, transvars=[], alts=alts, y=y_dummy, J=j, base_alt=None,
        fit_intercept=False)
    assert np.all(masked[:10, 2] == 0.0)
    np.testing.assert_allclose(masked.sum(axis=1), 1.0, atol=1e-12)

    np.testing.assert_allclose(np.asarray(model.coeff_est, dtype=float), est)
    assert float(model.loglik) == loglik
    np.testing.assert_allclose(np.asarray(model.stderr, dtype=float), stderr)

    model.__dict__.clear()
    model.__dict__.update(state)


# ---------------------------------------------------------------------------
# Random Regret
# ---------------------------------------------------------------------------
RRM_TRUE_BETA = np.array([0.8, 0.4])


def _rrm_model(n=400, j=3, seed=3):
    """Synthetic RRM data drawn from the model's own regret kernel.

    ``setup_long`` expects a 0/1 chosen-indicator in the ``choice`` column
    (one row per alternative), not the chosen alternative's id.
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.5, 4.0, size=(n, j, RRM_TRUE_BETA.size))
    df = pd.DataFrame({
        "id": np.repeat(np.arange(n), j),
        "alt": np.tile(np.arange(1, j + 1), n),
        "choice": np.zeros(n * j, dtype=int),
        "a1": X[:, :, 0].reshape(-1),
        "a2": X[:, :, 1].reshape(-1),
    })
    probe = RandomRegret()
    probe.setup_long(df=df)
    probs = probe.compute_probability(RRM_TRUE_BETA)
    chosen = np.array([rng.choice(j, p=row) for row in probs])

    df["choice"] = np.zeros(n * j, dtype=int)
    df.loc[np.arange(n) * j + chosen, "choice"] = 1

    model = RandomRegret()
    model.setup_long(df=df)
    return model, X, chosen


@pytest.fixture(scope="module")
def fitted_rrm():
    model, _, _ = _rrm_model()
    model.fit()
    return model


def test_random_regret_recovers_attribute_weights(fitted_rrm):
    """RRM must recover the weights of the regret function, sign included."""
    est = np.asarray(fitted_rrm.coeff_est, dtype=float)
    assert est.shape == RRM_TRUE_BETA.shape
    assert np.all(np.isfinite(est))
    # A sign flip (regret built from the wrong pairwise difference) or a
    # collapsed estimate would miss these bounds.
    np.testing.assert_allclose(est, RRM_TRUE_BETA, atol=0.30)


def test_random_regret_probabilities_are_valid_and_respect_availability():
    """Rows sum to one, and masked alternatives receive exactly zero."""
    model, X, _ = _rrm_model(n=120)
    probs = model.compute_probability(RRM_TRUE_BETA)
    n, j = probs.shape
    assert probs.shape == (n, j)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)

    avail = np.ones((n, j))
    avail[:10, 1] = 0.0
    masked = model.compute_probability(RRM_TRUE_BETA, avail=avail)
    assert np.all(masked[:10, 1] == 0.0)
    assert np.all(masked[:10, [0, 2]] > 0.0)
    np.testing.assert_allclose(masked.sum(axis=1), 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Derivatives: automatic differentiation vs finite differences
# ---------------------------------------------------------------------------
def test_jax_gradient_matches_finite_differences_mixed_logit():
    """The JAX MI objective/gradient must agree with each other and with NumPy.

    ``coupled_solver._build_jax_objective`` is the same closure the coupled
    optimiser drives, so this covers the production JAX likelihood path.
    """
    pytest.importorskip("jax")
    from SearchLibrium.coupled_solver import _build_jax_objective

    X, y, alts, panels = _mxl_panel(n_people=150)
    model = MixedLogit()
    model.setup(X=X, y=y, varnames=["x1", "cost"], alts=alts, isvars=[],
                randvars={"cost": "n"}, panels=panels, ids=panels,
                n_draws=64, maxiter=50)
    model.draws, model.drawstrans = model.generate_draws(
        model.N, model.n_draws, model.halton)

    objective, note = _build_jax_objective(model, None)
    assert objective is not None, f"JAX objective unavailable: {note}"

    # Off the optimum, where both sides are non-trivial.
    params = np.array([0.30, 0.90, 0.40])
    value, grad = objective(params)
    assert np.isfinite(value)
    assert np.all(np.isfinite(grad))

    # Same objective as the NumPy likelihood.
    np_value = float(model._get_loglik_gradient(params)[0])
    assert value == pytest.approx(np_value, abs=1e-6)

    # Central differences of the JAX objective itself.
    eps = 1e-5
    fd = np.empty_like(params)
    for k in range(params.size):
        up = params.copy()
        dn = params.copy()
        up[k] += eps
        dn[k] -= eps
        fd[k] = (objective(up)[0] - objective(dn)[0]) / (2 * eps)
    np.testing.assert_allclose(grad, fd, rtol=0, atol=1e-4)


def test_jax_gradient_matches_finite_differences_random_regret():
    """RRM's JAX kernel must reproduce the NumPy likelihood and its gradient."""
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp

    model, _, _ = _rrm_model(n=150)
    X_jax = jnp.asarray(np.asarray(model.X, dtype=float))
    y_jax = jnp.asarray(np.asarray(model.y, dtype=int).ravel())
    beta = jnp.asarray(np.asarray(RRM_TRUE_BETA, dtype=float))

    jax_nll = float(RandomRegret._jax_rrm_negloglik(beta, X_jax, y_jax))
    np_nll = float(model.get_neg_loglike(np.asarray(beta)))
    assert jax_nll == pytest.approx(np_nll, abs=1e-6)

    grad = np.asarray(jax.grad(
        lambda b: RandomRegret._jax_rrm_negloglik(b, X_jax, y_jax))(beta),
        dtype=float)
    assert np.all(np.isfinite(grad))

    eps = 1e-5
    fd = np.empty_like(grad)
    base = np.asarray(beta)
    for k in range(base.size):
        up = base.copy()
        dn = base.copy()
        up[k] += eps
        dn[k] -= eps
        fd[k] = (float(RandomRegret._jax_rrm_negloglik(jnp.asarray(up), X_jax, y_jax))
                 - float(RandomRegret._jax_rrm_negloglik(jnp.asarray(dn), X_jax, y_jax))) / (2 * eps)
    np.testing.assert_allclose(grad, fd, rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------
# Mixed Random Regret
# ---------------------------------------------------------------------------
MRRM_TRUE_B1 = 0.8
MRRM_TRUE_MU2 = -0.5
MRRM_TRUE_SD2 = 0.4
MRRM_TRUE = np.array([MRRM_TRUE_B1, MRRM_TRUE_MU2, MRRM_TRUE_SD2])
MRRM_TRUE_THETA = np.array([MRRM_TRUE_B1, MRRM_TRUE_MU2, np.log(MRRM_TRUE_SD2)])
# Fixed before the fit: 400 situations and 128 draws must recover the two means
# and the standard deviation within these absolute tolerances.
MRRM_RECOVERY_ATOL = np.array([0.15, 0.15, 0.25])


def _mrrm_model(n=400, j=3, seed=2024, avail=None, n_draws=128):
    """Build Mixed RRM and simulate choices on its own fixed draws."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.2, 3.0, size=(n, j, 2))
    X[:, 0, :] = 0.0
    y0 = np.eye(j)[rng.integers(0, j, size=n)].ravel()
    model = MixedRandomRegret()
    model.setup(
        X=X.reshape(n * j, 2), y=y0, varnames=["x1", "x2"],
        alts=np.tile(np.arange(j), n), ids=np.repeat(np.arange(n), j),
        avail=None if avail is None else np.asarray(avail).ravel(),
        isvars=[], transvars=[], randvars={"x2": "n"},
        maxiter=2000, reg_penalty=0.0, sd_penalty=0.0,
    )
    model.n_draws = int(n_draws)
    probs = model._sim_probs_numpy(MRRM_TRUE_THETA)
    cum = np.cumsum(probs, axis=1)
    chosen = (rng.random((n, 1)) > cum).sum(axis=1).clip(0, j - 1)
    model.y = chosen
    return model


@pytest.fixture(scope="module")
def fitted_mrrm():
    model = _mrrm_model()
    model.fit(n_draws=128)
    return model


def test_mixed_random_regret_recovers_coefficients_and_heterogeneity(
        fitted_mrrm):
    """Means and heterogeneity recover the known truth within fixed bounds."""
    model = fitted_mrrm
    assert model.converged, model.loglik
    assert [str(n) for n in model.coeff_names] == ["x1", "x2", "sd.x2"]
    est = np.asarray(model.coeff_est, dtype=float)
    se = np.asarray(model.stderr, dtype=float)
    assert np.all(np.isfinite(est))
    assert np.all(np.isfinite(se)) and np.all(se > 0.0)
    assert np.all(np.abs(est - MRRM_TRUE) < MRRM_RECOVERY_ATOL), (
        est, MRRM_TRUE, MRRM_RECOVERY_ATOL)
    assert est[2] > 0.0
    assert np.isfinite(model.loglik)


def test_mixed_random_regret_probabilities_are_valid_and_respect_availability(
        fitted_mrrm):
    """Probabilities are finite, normalized, and zero off the menu."""
    model = fitted_mrrm
    probs = np.asarray(model.predict_proba(), dtype=float)
    assert probs.shape == (400, 3)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)

    avail = np.ones((400, 3))
    avail[:10, 1] = 0.0
    masked = np.asarray(model.predict_proba(avail=avail), dtype=float)
    assert masked.shape == probs.shape
    assert np.all(np.isfinite(masked))
    assert np.all(masked >= 0.0)
    assert np.all(masked[:10, 1] == 0.0)
    assert np.all(masked[:10, [0, 2]] > 0.0)
    np.testing.assert_allclose(masked.sum(axis=1), 1.0, atol=1e-12)
    # Passing a mask must not overwrite the fitted model's cached probabilities.
    np.testing.assert_allclose(model.predict_proba(), probs, rtol=0, atol=1e-12)


def test_jax_gradient_matches_finite_differences_mixed_random_regret(
        jax_x64):
    """The JAX Mixed RRM gradient agrees with the NumPy likelihood."""
    jax, jnp = jax_x64
    model = _mrrm_model(n=80, seed=7, n_draws=16)
    eta, uni = model._halton_draws(model.n_draws)
    theta = np.array([0.4, -0.2, 0.1])
    value_np = model._neg_ll_numpy(theta, eta=eta, uni=uni)
    assert np.isfinite(value_np)

    eps = 1e-6
    grad_fd = np.empty_like(theta)
    for k in range(theta.size):
        step = np.zeros_like(theta)
        step[k] = eps
        grad_fd[k] = (model._neg_ll_numpy(theta + step, eta=eta, uni=uni)
                      - model._neg_ll_numpy(theta - step, eta=eta, uni=uni)) / (2.0 * eps)
    assert np.all(np.isfinite(grad_fd)) and np.all(np.abs(grad_fd) > 1e-8)

    D = model.X[:, None, :, :] - model.X[:, :, None, :]
    fn = lambda th: MixedRandomRegret._jax_mrrm_negloglik(
        th, jnp.asarray(D), jnp.asarray(np.asarray(model.y, dtype=np.int32)),
        jnp.asarray(eta), jnp.asarray(uni),
        jnp.asarray(model.fixed_idx, dtype=jnp.int32),
        jnp.asarray(model.rand_idx, dtype=jnp.int32),
        jnp.asarray(np.asarray(model.dist_ids, dtype=jnp.int32)),
        None, reg_pen=0.0, sd_pen=0.0)
    value_jax, grad_jax = jax.value_and_grad(fn)(jnp.asarray(theta))
    assert np.asarray(value_jax).dtype == np.float64
    assert float(value_jax) == pytest.approx(value_np, rel=0, abs=1e-10)
    np.testing.assert_allclose(np.asarray(grad_jax), grad_fd,
                               rtol=1e-5, atol=1e-5)


def test_mixed_random_regret_standard_errors_match_an_independent_hessian(
        fitted_mrrm):
    """A real fit stores Hinv and reports covariance from the right Hessian."""
    model = fitted_mrrm
    names = [str(n) for n in model.coeff_names]
    assert getattr(model, "Hinv", None) is not None
    cov_frame = model.cov_params()
    assert list(cov_frame.index) == names
    assert list(cov_frame.columns) == names
    cov = cov_frame.to_numpy(dtype=float)
    se = np.asarray(model.stderr, dtype=float)
    est = np.asarray(model.coeff_est, dtype=float)
    assert cov.shape == (est.size, est.size)
    assert np.all(np.isfinite(cov))
    assert np.all(se > 0.0)
    assert np.all(np.linalg.eigvalsh(cov) > 0.0)
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), se, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(model.zvalues, dtype=float),
                               est / se, rtol=1e-8)
    pvals = np.asarray(model.pvalues, dtype=float)
    assert np.all((pvals >= 0.0) & (pvals <= 1.0))

    # Independent central-difference Hessian of the NumPy negative
    # log-likelihood on the theta scale, then the same sd delta transform.
    theta = np.asarray(model.beta, dtype=float)

    def negloglik(th):
        return float(model._neg_ll_numpy(th))

    eps = 1e-4
    k = theta.size

    def grad(th):
        g = np.empty(k)
        for m in range(k):
            step = np.zeros(k)
            step[m] = eps
            g[m] = (negloglik(th + step) - negloglik(th - step)) / (2.0 * eps)
        return g

    hess = np.empty((k, k))
    for i in range(k):
        step = np.zeros(k)
        step[i] = eps
        hess[i] = (grad(theta + step) - grad(theta - step)) / (2.0 * eps)
    hess = (hess + hess.T) / 2.0
    assert np.all(np.linalg.eigvalsh(hess) > 0.0)

    cov_theta = np.linalg.inv(hess)
    jac = np.ones(k)
    jac[-1] = np.exp(theta[-1])
    cov_ref = jac[:, None] * cov_theta * jac[None, :]
    np.testing.assert_allclose(cov, cov_ref, rtol=0.03, atol=1e-12)
    np.testing.assert_allclose(se, np.sqrt(np.diag(cov_ref)), rtol=0.02)


# ---------------------------------------------------------------------------
# Multinomial probit (pairwise-normal approximation)
# ---------------------------------------------------------------------------
# Choices are drawn from the model's own pairwise kernel
#   P(j) ∝ ∏_{k≠j} Φ((V_j - V_k) / √2),
# which is what the likelihood maximises, so the maximum-likelihood estimate
# must sit near the parameters that generated the sample.
PROBIT_TRUE_BETA = np.array([0.9, -0.6])


def _probit_data(n=500, j=3, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.5, 4.0, size=(n, j, PROBIT_TRUE_BETA.size))

    probe = MultinomialProbit()
    probe.setup(X=X.reshape(-1, PROBIT_TRUE_BETA.size), y=np.zeros(n * j),
                varnames=["a1", "a2"], alts=np.arange(j), isvars=[],
                ids=np.repeat(np.arange(n), j))
    probs = np.asarray(
        probe.compute_probabilities(PROBIT_TRUE_BETA, probe.X, probe.avail),
        dtype=float)
    chosen = np.array([rng.choice(j, p=row) for row in probs])

    y = np.zeros((n, j))
    y[np.arange(n), chosen] = 1.0
    return X, y


def _probit_model(X, y, **setup_kw):
    n, j, k = X.shape
    model = MultinomialProbit()
    model.setup(X=X.reshape(-1, k), y=y.reshape(-1), varnames=["a1", "a2"],
                alts=np.arange(j), isvars=[], ids=np.repeat(np.arange(n), j),
                **setup_kw)
    return model


def test_probit_probabilities_are_valid_and_respect_availability():
    """The probit kernel returns a probability vector, with zeros off the menu.

    The pairwise product is only normalised inside ``compute_probabilities``,
    so a kernel that skipped normalisation, or that built the difference with
    the wrong sign, would fail here.
    """
    X, y = _probit_data(n=200)
    model = _probit_model(X, y)
    probs = np.asarray(model.compute_probabilities(PROBIT_TRUE_BETA, model.X,
                                                   model.avail), dtype=float)
    n, j = probs.shape
    assert probs.shape == (n, j)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)

    avail = np.ones((n, j))
    avail[:25, 1] = 0.0
    masked = np.asarray(model.compute_probabilities(PROBIT_TRUE_BETA, model.X,
                                                    avail), dtype=float)
    assert np.all(masked[:25, 1] == 0.0)
    assert np.all(masked[:25, [0, 2]] > 0.0)
    np.testing.assert_allclose(masked.sum(axis=1), 1.0, atol=1e-10)


def test_probit_score_matches_finite_differences():
    """The analytic pairwise score must be the derivative of the likelihood.

    Penalties stay at their defaults, so this also covers the penalty
    derivative the fit minimises: a score missing ``l1*sign(b) + l2*b`` would
    differ from finite differences by exactly that term.
    """
    X, y = _probit_data(n=500)
    model = _probit_model(X, y)

    def objective(beta):
        return float(model.get_loglik_and_gradient(
            np.asarray(beta, dtype=float), model.X, model.y, None, model.avail)[0])

    for point in (PROBIT_TRUE_BETA, np.array([0.4, -0.2])):
        value, grad = model.get_loglik_and_gradient(
            point, model.X, model.y, None, model.avail)[:2]
        assert np.isfinite(value)
        grad = np.asarray(grad, dtype=float)
        assert np.all(np.isfinite(grad))

        eps = 1e-6
        fd = np.empty_like(grad)
        for k in range(grad.size):
            up = point.copy()
            dn = point.copy()
            up[k] += eps
            dn[k] -= eps
            fd[k] = (objective(up) - objective(dn)) / (2 * eps)
        np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-5,
                                   err_msg=f"score mismatch at {point}")


@pytest.fixture(scope="module")
def fitted_probit():
    """Plain MLE fit: penalties off, so the target is the generating betas."""
    X, y = _probit_data(n=800)
    model = _probit_model(X, y, maxiter=2000, l1_penalty=0.0, l2_penalty=0.0)
    model.fit()
    return model


def test_probit_recovers_coefficients(fitted_probit):
    """The MLE must recover the generating pairwise-probit betas.

    Penalties are switched off so the target is the plain MLE; the parent
    model's default L1/L2 terms shrink the estimate and would blur the
    comparison with the generating parameters.
    """
    est = np.asarray(fitted_probit.coeff_est, dtype=float)
    np.testing.assert_allclose(est, PROBIT_TRUE_BETA, atol=0.25)


def test_probit_reports_usable_covariance_and_inference(fitted_probit):
    """Probit standard errors come from the BHHH inverse; check that they do.

    The reported standard errors must be positive and finite, the covariance
    symmetric positive definite with matching diagonal, z/p derived from them,
    and close to an independent observed information built by finite
    differences of the analytic score (so a covariance from the wrong matrix,
    e.g. the MNL softmax one, fails here).
    """
    model = fitted_probit
    est = np.asarray(model.coeff_est, dtype=float)
    se = np.asarray(model.stderr, dtype=float)

    assert se.shape == est.shape
    assert np.all(np.isfinite(se))
    assert np.all(se > 0.0)
    assert model.covariance_status == "opg"
    assert model.covariance_message == ""

    cov = np.asarray(model.cov_params(), dtype=float)
    assert cov.shape == (est.size, est.size)
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(cov) > 0.0)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), se, rtol=1e-10)

    z = np.asarray(model.zvalues, dtype=float)
    p = np.asarray(model.pvalues, dtype=float)
    np.testing.assert_allclose(z, est / se, rtol=1e-8)
    assert np.all(np.isfinite(z))
    assert np.all((p >= 0.0) & (p <= 1.0))
    assert np.all(p < 0.05), f"these effects are strong; p = {p}"

    def score(beta):
        return np.asarray(model.get_loglik_and_gradient(
            np.asarray(beta, dtype=float), model.X, model.y, None,
            model.avail)[1], dtype=float)

    eps = 1e-5
    hess = np.empty((est.size, est.size))
    for i in range(est.size):
        step = np.zeros_like(est)
        step[i] = eps
        hess[i] = (score(est + step) - score(est - step)) / (2 * eps)
    independent = np.sqrt(np.diag(np.linalg.inv(hess)))

    ratio = se / independent
    assert np.all(np.isfinite(ratio))
    assert np.all((ratio > 0.7) & (ratio < 1.4)), f"se ratio {ratio}"

    assert np.all(np.abs(est - PROBIT_TRUE_BETA) < 3.0 * se)


def test_probit_reports_covariance_status_on_the_model(fitted_probit):
    """``fit`` promises a covariance report on the model, not only the result.

    The optimiser result is internal; callers read ``model.covariance_status``.
    A healthy fit must say ``opg`` with no message, and a singular score outer
    product must flip the model to ``failed`` with an explanation instead of
    leaving the attribute unset, which reads as "no covariance information"
    rather than "the covariance is unusable".
    """
    assert fitted_probit.covariance_status == "opg"
    assert fitted_probit.covariance_message == ""
    assert fitted_probit.Hinv is not None

    X, y = _probit_data(n=400)
    X = X.copy()
    X[:, :, 1] = X[:, :, 0]          # collinear attribute -> singular scores
    singular = _probit_model(X, y, maxiter=2000, l1_penalty=0.0,
                             l2_penalty=0.0)
    singular.fit()

    assert singular.covariance_status == "failed"
    assert "singular" in singular.covariance_message.lower()
    assert singular.Hinv is None


# ---------------------------------------------------------------------------
# Exploded logit (rank-ordered logit)
# ---------------------------------------------------------------------------
EXPLODED_TRUE_BETA = np.array([1.0, -0.5])


def _ranking_data(n=800, j=3, seed=3):
    """Full rankings drawn from a rank-ordered logit with a known beta."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.2, 3.0, size=(n, j, EXPLODED_TRUE_BETA.size))
    ranks = np.zeros((n, j), dtype=int)
    for i in range(n):
        remaining = list(range(j))
        V = X[i] @ EXPLODED_TRUE_BETA
        for r in range(j - 1):
            e = np.exp(V[remaining] - V[remaining].max())
            pick = rng.choice(len(remaining), p=e / e.sum())
            ranks[i, remaining[pick]] = r + 1
            remaining.pop(pick)
        ranks[i, remaining[0]] = j
    return X, ranks


def _exploded_model(X, ranks):
    """NumPy backend: the JAX path is correct but an order of magnitude slower."""
    n, j, k = X.shape
    return ExplodedLogit(
        X=X.reshape(-1, k), y=np.zeros(n * j), ids=np.repeat(np.arange(n), j),
        ranks=ranks.reshape(-1), alt_var=np.tile(np.arange(j), n),
        varnames=["a1", "a2"], _jax=False)


@pytest.fixture(scope="module")
def fitted_exploded():
    X, ranks = _ranking_data()
    model = _exploded_model(X, ranks)
    model.fit()
    return model


def test_exploded_logit_expands_rankings_with_their_own_attributes():
    """Every exploded row must carry the attributes of *its* alternative.

    The available set shrinks after each rank, so indexing the design matrix by
    position in that set hands rank-2+ alternatives somebody else's attributes;
    a model fitted that way is biased even though the code runs.
    """
    n, j, _ = 40, 3, 2
    X, ranks = _ranking_data(n=n, j=j)
    model = _exploded_model(X, ranks)

    # Each ranking explodes into J + (J-1) + ... + 1 choice situations.
    assert model.n_exploded == n * (j * (j + 1) // 2)

    for row in model.exploded:
        np.testing.assert_allclose(
            np.asarray(row["X"], dtype=float), X[int(row["uid"])][int(row["alt"])],
            err_msg=f"uid {row['uid']} rank {row['rank']} alt {row['alt']} "
                    "carries another alternative's attributes")

    # Exactly one chosen alternative per (individual, rank).
    chosen = np.zeros((n, j + 1))
    for row in model.exploded:
        chosen[int(row["uid"]), int(row["rank"])] += int(row["chosen"])
    assert np.all(chosen[:, 1:] == 1.0)


def test_exploded_logit_recovers_coefficients(fitted_exploded):
    """The rank-ordered logit MLE must recover the ranking's true betas."""
    model = fitted_exploded
    est = np.asarray(model.params, dtype=float)
    assert est.shape == EXPLODED_TRUE_BETA.shape
    assert np.all(np.isfinite(est))
    assert np.isfinite(model.loglik)
    # A wrong available-set construction (the attributes bug above, or removing
    # the chosen alternative from the wrong set) moves both signs and sizes.
    np.testing.assert_allclose(est, EXPLODED_TRUE_BETA, atol=0.15)

    stderr = np.asarray(model.stderr, dtype=float)
    assert np.all(np.isfinite(stderr))
    assert np.all(stderr > 0.0)


def test_exploded_logit_gradient_matches_finite_differences():
    """The analytic rank-ordered gradient must agree with a numeric one.

    ``fit`` hands this gradient to BFGS, so an error in it shows up as a slow
    or failed fit rather than a wrong answer; a central difference of the
    log-likelihood catches it directly.
    """
    X, ranks = _ranking_data(n=120)
    model = _exploded_model(X, ranks)

    for beta in (np.array([0.8, -0.35]), np.array([-0.4, 0.9])):
        analytic = np.asarray(model._grad(beta), dtype=float)
        eps = 1e-6
        numeric = np.empty_like(beta)
        for i in range(beta.size):
            step = np.zeros_like(beta)
            step[i] = eps
            numeric[i] = ((model._loglik(beta + step) - model._loglik(beta - step))
                          / (2.0 * eps))
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)


def test_exploded_logit_conditional_probabilities_are_valid():
    """Conditional probabilities from the exploded construction are proper distributions.

    ``ExplodedLogit`` has no public probability API, but its rank-ordered
    likelihood is the product of conditional logits over each shrinking
    choice set. Rebuild those probabilities directly from the exploded design
    at a fixed beta and check that every group is finite, non-negative and
    sums to one; then tie them back to ``_loglik`` and ``_grad``. This checks
    the probability invariant independently of any fitted optimum.
    """
    X, ranks = _ranking_data(n=80)
    model = _exploded_model(X, ranks)
    beta = np.array([0.8, -0.35])
    total_ll = 0.0
    total_grad = np.zeros_like(beta)

    for uid in np.unique(model.exploded_ids):
        ranks_uid = np.unique(model.exploded_ranks[model.exploded_ids == uid])
        for rank in ranks_uid:
            mask = (model.exploded_ids == uid) & (model.exploded_ranks == rank)
            V = model.exploded_X[mask] @ beta
            shifted = np.exp(V - V.max())
            probs = shifted / shifted.sum()
            assert np.all(np.isfinite(probs))
            assert np.all(probs >= 0.0)
            assert probs.sum() == pytest.approx(1.0, abs=1e-12)
            chosen = np.flatnonzero(model.exploded_y[mask] == 1)
            assert chosen.size == 1
            total_ll += float(np.log(probs[chosen[0]]))
            total_grad += np.sum(
                (model.exploded_y[mask] - probs)[:, None]
                * model.exploded_X[mask], axis=0)

    # ``_loglik`` adds 1e-10 inside each log, so allow that known bias;
    # the gradient is unaffected and is checked much more tightly.
    assert model._loglik(beta) == pytest.approx(total_ll, abs=1e-5)
    np.testing.assert_allclose(model._grad(beta), total_grad,
                               rtol=1e-7, atol=1e-10)


def test_exploded_logit_standard_errors_match_an_independent_hessian(
        fitted_exploded):
    """Reported inference must follow from the observed information at the MLE.

    ``_compute_se`` inverts a forward difference of the analytic gradient; this
    recomputes the Hessian by central differences at a different step, so
    agreement means the standard errors are not an artefact of one step choice.
    """
    model = fitted_exploded
    est = np.asarray(model.params, dtype=float)
    stderr = np.asarray(model.stderr, dtype=float)

    assert np.all(np.isfinite(stderr))
    assert np.all(stderr > 0.0)
    np.testing.assert_allclose(np.asarray(model.zvalues, dtype=float), est / stderr)
    np.testing.assert_allclose(
        np.asarray(model.pvalues, dtype=float),
        2.0 * (1.0 - stats.norm.cdf(np.abs(est / stderr))))

    eps = 1e-5
    hess = np.empty((est.size, est.size))
    for i in range(est.size):
        step = np.zeros_like(est)
        step[i] = eps
        hess[i] = (np.asarray(model._grad(est + step), dtype=float)
                   - np.asarray(model._grad(est - step), dtype=float)) / (2.0 * eps)
    hess = (hess + hess.T) / 2.0
    assert np.all(np.linalg.eigvalsh(hess) < 0.0), (
        "log-likelihood Hessian is not negative definite at the MLE")
    stderr_ref = np.sqrt(np.diag(np.linalg.inv(-hess)))
    np.testing.assert_allclose(stderr, stderr_ref, rtol=0.05)


def _mixed_exploded_model(X, ranks, n_draws=100, **kwargs):
    n, j, k = X.shape
    return MixedExplodedLogit(
        X=X.reshape(-1, k), y=np.zeros(n * j), ids=np.repeat(np.arange(n), j),
        ranks=ranks.reshape(-1), alt_var=np.tile(np.arange(j), n),
        randvars={"a1": "n"}, varnames=["a1", "a2"], n_draws=n_draws,
        **kwargs)


def test_mixed_exploded_logit_recovers_coefficients():
    """Mixing in a random coefficient must still recover the rank-order betas.

    The data have no true heterogeneity, so the mean coefficients must stay on
    the exploded logit's estimates; a likelihood that integrates each rank
    separately, or counts a random attribute twice, shifts them.
    """
    X, ranks = _ranking_data(n=600)
    model = _mixed_exploded_model(X, ranks, n_draws=100, reg_penalty=0.0,
                                  l1_penalty=0.0, sd_penalty=0.0)
    model.fit()

    assert model.converged
    est = np.asarray(model.params, dtype=float)
    np.testing.assert_allclose(est[:2], EXPLODED_TRUE_BETA, atol=0.30)
    assert np.isfinite(model.loglik)
    assert model.covariance_status in ("observed", "finite_difference")
    assert np.all(np.isfinite(model.stderr))


def test_mixed_exploded_logit_with_zero_heterogeneity_matches_exploded_logit():
    """With a zero Cholesky factor the mixture collapses to the fixed model.

    Every draw then gives the same coefficients, so the simulated
    log-likelihood must equal the exploded logit log-likelihood at its MLE
    exactly.  This pins the ranking product, the draw averaging and the
    exploded-choice construction against the already-validated model, without
    relying on a fit to converge.
    """
    X, ranks = _ranking_data(n=200)
    fixed = _exploded_model(X, ranks)
    fixed.fit()
    mixed = _mixed_exploded_model(X, ranks, n_draws=64)

    assert mixed.n_exploded == fixed.n_exploded
    np.testing.assert_allclose(mixed.exploded_X, fixed.exploded_X)

    theta = np.concatenate([np.asarray(fixed.params, dtype=float),
                            np.zeros(mixed.Kchol)])
    # 1e-6 rather than exact: ExplodedLogit adds 1e-10 inside its log, which
    # biases its log-likelihood by ~1e-7 here; everything else must agree.
    assert mixed._loglik(theta) == pytest.approx(float(fixed.loglik), abs=1e-6)


def test_mixed_exploded_logit_is_invariant_to_an_intercept_shift():
    """The log-softmax stabiliser must not be seeded at zero.

    Adding a constant to the intercept shifts every utility in a choice
    situation by the same amount, which cannot change the rank-ordered
    probabilities.  A group maximum seeded at zero instead of -inf breaks that:
    once all utilities are negative the seed wins, exp() underflows and the
    likelihood collapses to -inf.
    """
    X, ranks = _ranking_data(n=60)
    mixed = _mixed_exploded_model(X, ranks, n_draws=32, fit_intercept=True)

    # intercept, a1, a2, then one Cholesky entry (some heterogeneity).
    theta = np.zeros(mixed.nparams)
    theta[1:3] = [1.0, -0.5]
    theta[mixed.K] = 0.5

    shifted = theta.copy()
    shifted[0] = -1000.0

    base = mixed._loglik(theta)
    assert np.isfinite(base)
    assert mixed._loglik(shifted) == pytest.approx(base, abs=1e-9)


def test_mixed_exploded_logit_gradient_matches_finite_differences():
    """The JAX gradient of the simulated rank-ordered objective matches a numeric one.

    Penalties are disabled so ``_grad`` is the derivative of the unpenalised
    ``_loglik``. The central difference uses a step of 1e-6 at two off-optimum
    points, including non-zero heterogeneity, so a wrong derivative of the
    draw average or Cholesky transform cannot hide. ``atol=1e-5`` is far
    below the score's magnitude but above finite-difference round-off.
    """
    X, ranks = _ranking_data(n=30, seed=11)
    model = _mixed_exploded_model(
        X, ranks, n_draws=16, reg_penalty=0.0, l1_penalty=0.0, sd_penalty=0.0)
    for theta in (np.array([0.3, -0.2, 0.4]), np.array([-0.5, 0.8, -0.15])):
        analytic = np.asarray(model._grad(theta), dtype=float)
        assert np.all(np.isfinite(analytic))
        assert np.isfinite(model._loglik(theta))
        eps = 1e-6
        numeric = np.empty_like(analytic)
        for i in range(theta.size):
            step = np.zeros_like(theta)
            step[i] = eps
            numeric[i] = (model._loglik(theta + step)
                          - model._loglik(theta - step)) / (2.0 * eps)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Logistic regression (binary logit)
# ---------------------------------------------------------------------------
# eta = 0.4 + 1.2 x1 - 0.7 x2 on the event alternative, so the coefficients are
# log-odds effects and nothing is absorbed by the base alternative.
LOGIT_TRUE_BETA = np.array([1.2, -0.7, 0.4])


def _logit_data(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    eta = LOGIT_TRUE_BETA[2] + LOGIT_TRUE_BETA[0] * X[:, 0] + LOGIT_TRUE_BETA[1] * X[:, 1]
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(int)
    return np.column_stack([X, np.ones(n)]), y


@pytest.fixture(scope="module")
def fitted_logit():
    X, y = _logit_data()
    model = LogisticRegression()
    model.fit(X, y, varnames=["x1", "x2", "const"])
    return model


def test_logistic_regression_recovers_log_odds(fitted_logit):
    """Coefficients, not just predictions, must match the log-odds that generated y."""
    model = fitted_logit
    assert model.converged, model.loglik

    coef = np.asarray(model.coef_, dtype=float)
    assert coef.shape == (1, 3)
    assert np.all(np.isfinite(coef))
    # A dropped term, a sign flip, or coefficients left on the reference
    # alternative would all land outside these bounds.
    np.testing.assert_allclose(coef.ravel(), LOGIT_TRUE_BETA, atol=0.25)

    stderr = np.asarray(model.stderr, dtype=float)
    assert stderr.shape == (3,)
    assert np.all(np.isfinite(stderr))
    assert np.all(stderr > 0.0)
    assert np.all(np.isfinite(np.asarray(model.t_values, dtype=float)))
    assert np.isfinite(model.loglik) and np.isfinite(model.bic)


def test_logistic_regression_probabilities_are_valid(fitted_logit):
    """``predict_proba`` is a two-alternative probability vector, and ``predict``
    is its 0.5 threshold — the sklearn contract the wrapper advertises."""
    model = fitted_logit
    X, _ = _logit_data(n=200, seed=99)
    probs = np.asarray(model.predict_proba(X), dtype=float)

    assert probs.shape == (200, 2)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-10)

    labels = np.asarray(model.predict(X), dtype=int)
    np.testing.assert_array_equal(labels, (probs[:, 1] >= 0.5).astype(int))


def test_logistic_regression_gradient_matches_finite_differences(fitted_logit):
    """The wrapper must inherit a correct MNL score for the binary design.

    ``LogisticRegression`` is a two-alternative ``MultinomialLogit``, so this
    exercises the same gradient on a design whose columns are expanded into
    per-alternative fields; a mis-specified expansion would show up here and
    not in the three-alternative test.
    """
    model = fitted_logit
    assert model.return_grad
    est = np.asarray(model.coeff_est, dtype=float)
    for point in (est, np.array([0.3, -0.1, 0.2])):
        _check_gradient_against_finite_differences(model, point)


def test_logistic_regression_covariance_matches_the_opg_information(
        fitted_logit):
    """Reported standard errors must match the textbook logistic information.

    The wrapper inherits the MNL observed-information path, so an independent
    score-outer-product matrix built from ``(y - p) x`` is a real cross-check:
    a covariance taken from the expanded two-alternative design would not
    agree with this one.
    """
    model = fitted_logit
    X, y = _logit_data()
    p = np.asarray(model.predict_proba(X), dtype=float)[:, 1]
    scores = (y - p)[:, None] * X
    opg_se = np.sqrt(np.diag(np.linalg.inv(scores.T @ scores)))

    se = np.asarray(model.stderr, dtype=float).ravel()
    assert se.shape == opg_se.shape
    assert np.all(np.isfinite(se))
    assert np.all(se > 0.0)
    ratio = se / opg_se
    assert np.all((ratio > 0.7) & (ratio < 1.4)), f"se ratio {ratio}"


# ---------------------------------------------------------------------------
# Random Regret inference
# ---------------------------------------------------------------------------
def test_random_regret_standard_errors_are_usable(fitted_rrm):
    """RRM must report inference that is finite, positive and calibrated.

    ``compute_stderr`` inverts a finite-difference Hessian and silently falls
    back to zeros when the inverse has no positive diagonal entries, so a
    blank inference column is a real failure mode worth pinning down.
    """
    model = fitted_rrm
    stderr = np.asarray(model.stderr, dtype=float)
    est = np.asarray(model.coeff_est, dtype=float)

    assert stderr.shape == est.shape
    assert np.all(np.isfinite(stderr))
    assert np.all(stderr > 0.0)

    z = np.asarray(model.zvalues, dtype=float)
    assert np.all(np.isfinite(z))
    np.testing.assert_allclose(z, est / stderr, rtol=1e-8)

    pvalues = np.asarray(model.pvalues, dtype=float)
    assert np.all((pvalues >= 0.0) & (pvalues <= 1.0))

    # The 95% interval is built from the same standard errors and must bracket
    # the point estimate it belongs to.
    assert np.all(np.asarray(model.signif_lb, dtype=float) < est)
    assert np.all(est < np.asarray(model.signif_ub, dtype=float))

    # Usable inference, not merely non-zero output: the estimates lie within a
    # few standard errors of the parameters that generated the sample.
    assert np.all(np.abs(est - RRM_TRUE_BETA) < 3.0 * stderr)


def test_random_regret_standard_errors_match_an_independent_hessian(fitted_rrm):
    """The reported standard errors must come from the right information matrix.

    Recomputed from the NumPy negative log-likelihood by central differences,
    independently of the model's own ``get_hessian`` (which differentiates the
    gradient instead), so a wrong step size or a pinv of the wrong matrix shows
    up as a disagreement rather than a plausible-looking number.
    """
    model = fitted_rrm
    beta = np.asarray(model.beta, dtype=float)

    def negloglik(b):
        return float(model.get_neg_loglike(np.asarray(b, dtype=float)))

    eps = 1e-5
    k = beta.size
    hess = np.zeros((k, k))
    for i in range(k):
        up = beta.copy()
        dn = beta.copy()
        up[i] += eps
        dn[i] -= eps
        g_up = np.array([(negloglik(up + eps * e) - negloglik(up - eps * e)) / (2 * eps)
                         for e in np.eye(k)])
        g_dn = np.array([(negloglik(dn + eps * e) - negloglik(dn - eps * e)) / (2 * eps)
                         for e in np.eye(k)])
        hess[i, :] = (g_up - g_dn) / (2 * eps)

    independent = np.sqrt(np.diag(np.linalg.inv(hess)))
    reported = np.asarray(model.stderr, dtype=float)
    # Both estimate the same asymptotic covariance; they differ only by the
    # finite-difference step, so the ratio must stay near one.
    ratio = reported / independent
    assert np.all(np.isfinite(ratio))
    assert np.all((ratio > 0.5) & (ratio < 2.0)), f"se ratio {ratio}"


# ---------------------------------------------------------------------------
# Latent-class mixed logit
# ---------------------------------------------------------------------------
LATENT_CLASS_TRUE_BETA = np.array([[-1.2, 0.4], [-0.2, 1.1]])


def test_latent_class_mixed_logit_recovers_class_coefficients():
    """Both classes' coefficients and their shares are recovered up to label order.

    Two well-separated classes with a strong membership covariate make the
    model identified. Class labels can swap between runs, so match the
    estimate to the truth under both permutations before checking; the data
    seed and fit ``random_state`` are fixed and the NumPy engine keeps the fit
    deterministic.
    """
    rng = np.random.default_rng(17)
    n, j = 1200, 3
    z = rng.normal(size=n)
    p1 = 1.0 / (1.0 + np.exp(-(0.4 + 1.8 * z)))
    cls = (rng.random(n) < p1).astype(int)
    X, y, ids, alts = [], [], [], []
    for i in range(n):
        x = rng.normal(size=(j, 2))
        V = x @ LATENT_CLASS_TRUE_BETA[cls[i]]
        pr = np.exp(V - V.max())
        pr /= pr.sum()
        chosen = int(rng.choice(j, p=pr))
        for a in range(j):
            X.append([x[a, 0], x[a, 1], z[i]])
            y.append(int(a == chosen))
            ids.append(i)
            alts.append(a + 1)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    ids = np.asarray(ids)
    alts = np.asarray(alts)
    true_share = np.array([1.0 - np.mean(cls), np.mean(cls)])

    model = LatentClassMixedLogit(
        n_classes=2, maxiter=100, class_maxiter=80, random_state=0,
        n_init=4, smart_init=True, membership_intercept=True,
        membership_standardize=False, engine="numpy", l2_penalty=0.0)
    model.setup(
        X=X, y=y, varnames=["x1", "x2", "z"], ids=ids, alts=alts,
        class_params_spec=[["x1", "x2"], ["x1", "x2"]],
        membership_vars=["z"])
    model.fit()

    assert model.converged
    assert np.isfinite(model.loglik)
    betas = np.asarray(model.class_betas, dtype=float)
    assert betas.shape == LATENT_CLASS_TRUE_BETA.shape
    permutations = np.array([[0, 1], [1, 0]])
    errors = np.max(
        np.abs(betas[permutations] - LATENT_CLASS_TRUE_BETA), axis=(1, 2))
    best = permutations[int(np.argmin(errors))]
    np.testing.assert_allclose(
        betas[best], LATENT_CLASS_TRUE_BETA, atol=0.30)
    shares = np.asarray(model.class_probs, dtype=float)
    np.testing.assert_allclose(shares[best], true_share, atol=0.10)


def _hessian_from_scalar(func, point, eps=1e-4):
    """Central-difference Hessian of a scalar function."""
    point = np.asarray(point, dtype=float)
    size = point.size
    steps = np.array(
        [eps * max(1.0, abs(float(value))) for value in point], dtype=float)
    base = float(func(point))
    hess = np.zeros((size, size), dtype=float)
    for i in range(size):
        step = np.zeros(size, dtype=float)
        step[i] = steps[i]
        hess[i, i] = (
            float(func(point + step)) - 2.0 * base + float(func(point - step))
        ) / (steps[i] ** 2)
    for i in range(size):
        for j in range(i + 1, size):
            ei = np.zeros(size, dtype=float)
            ej = np.zeros(size, dtype=float)
            ei[i] = steps[i]
            ej[j] = steps[j]
            value = (
                float(func(point + ei + ej))
                - float(func(point + ei - ej))
                - float(func(point - ei + ej))
                + float(func(point - ei - ej))
            ) / (4.0 * steps[i] * steps[j])
            hess[i, j] = hess[j, i] = value
    return (hess + hess.T) / 2.0


# ---------------------------------------------------------------------------
# Gradient Score Enhanced mixed logit (MixedLogitGSE)
# ---------------------------------------------------------------------------
GSE_TRUE_FIXED = np.array([0.5, -0.3])
GSE_TRUE_RAND_MEAN = -1.0
GSE_TRUE_GAMMA = 0.6
GSE_TRUE_SD = 0.5
GSE_N, GSE_P, GSE_J = 400, 2, 4


def _gse_probabilities(model, fixed, rand_mean, gamma, sd,
                       gamma_w=0.0, avail=None):
    """Independent probability formula for a one-random-coefficient GSE."""
    X = np.asarray(model.X, dtype=float)
    draws = np.asarray(model.draws, dtype=float)
    gs = np.asarray(model.gradient_scores, dtype=float)
    fixed = np.asarray(fixed, dtype=float)
    br_mean = (float(rand_mean) + float(gamma) * gs[:, 0])
    if gamma_w and model.gamma_draws is not None:
        br_mean = (br_mean + float(gamma_w) * model.gamma_draws[:, 0]
                   * gs[:, 0])
    br = br_mean[:, None, None] + float(sd) * draws[:, 0, :][:, None, :]
    Xf = X[:, :, :, model.fxidx]
    Xr = X[:, :, :, model.rvidx]
    V = (np.einsum("npjk,k->npj", Xf, fixed)[:, :, :, None]
         + np.einsum("npjk,nkr->npjr", Xr, br))
    if avail is not None:
        av = np.asarray(avail, dtype=float)
        V = np.where(av[:, :, :, None] > 0, V, -np.inf)
    vmax = np.max(V, axis=2, keepdims=True)
    safe_max = np.where(np.isfinite(vmax), vmax, 0.0)
    eV = np.where(np.isfinite(V),
                  np.exp(np.clip(V - safe_max, -700.0, 700.0)), 0.0)
    denom = eV.sum(axis=2, keepdims=True)
    return np.divide(eV, denom, out=np.zeros_like(eV), where=denom > 0)


@pytest.fixture(scope="module")
def fitted_mixed_logit_gse():
    rng = np.random.default_rng(17)
    n, p, j, k = GSE_N, GSE_P, GSE_J, 3
    X = rng.normal(size=(n, p, j, k))
    g_raw = rng.normal(size=n)
    g = (g_raw - g_raw.mean()) / g_raw.std()
    eta = rng.normal(size=n)
    b_cost = (GSE_TRUE_RAND_MEAN + GSE_TRUE_GAMMA * g
              + GSE_TRUE_SD * eta)
    V = (GSE_TRUE_FIXED[0] * X[:, :, :, 0]
         + GSE_TRUE_FIXED[1] * X[:, :, :, 1]
         + b_cost[:, None, None] * X[:, :, :, 2])
    eV = np.exp(V - V.max(axis=2, keepdims=True))
    probs = eV / eV.sum(axis=2, keepdims=True)
    choices = (rng.random((n, p, 1)) > np.cumsum(probs, axis=2)).sum(axis=2)
    choices = np.minimum(choices, j - 1)
    y = np.zeros((n, p, j, 1), dtype=float)
    for i in range(n):
        for t in range(p):
            y[i, t, choices[i, t], 0] = 1.0
    ids = np.repeat(np.arange(n), p * j)
    alts = np.tile(np.arange(j), n * p)
    model = MixedLogitGSE(_jax=False)
    model.setup(
        X=X.reshape(n * p * j, k), y=y.reshape(-1),
        varnames=["x1", "x2", "cost"], alts=alts, isvars=[],
        randvars={"cost": "n"}, panels=ids, base_alt=0, n_draws=64,
        gradient_scores=g.reshape(-1, 1), random_gamma=False,
        maxiter=500, reg_penalty=0.0, sd_penalty=0.0, l1_penalty=0.0)
    model.fit()
    return model


def test_mixed_logit_gse_recovers_means_and_gradient_loading(
        fitted_mixed_logit_gse):
    model = fitted_mixed_logit_gse
    assert model.converged
    assert np.isfinite(model.loglik)
    names = [str(nm) for nm in model.coeff_names]
    est = np.asarray(model.coeff_est, dtype=float)
    assert est.size == 5 and len(names) == est.size
    idx = {nm: i for i, nm in enumerate(names)}
    assert "gamma_cost" in idx
    np.testing.assert_allclose(
        est[:2], GSE_TRUE_FIXED, atol=0.25)
    assert abs(est[idx["cost"]] - GSE_TRUE_RAND_MEAN) < 0.25
    assert abs(est[idx["gamma_cost"]] - GSE_TRUE_GAMMA) < 0.25
    assert abs(est[idx["sd.cost"]] - GSE_TRUE_SD) < 0.30
    assert abs(est[idx["gamma_cost"]]) > 0.10
    assert model.Kgrad == 1 and model.Kgrad_w == 0
    assert np.allclose(model.gradient_scores.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(model.gradient_scores.std(axis=0), 1.0, atol=1e-12)


def test_mixed_logit_gse_probabilities_are_valid_and_respect_availability(
        fitted_mixed_logit_gse):
    model = fitted_mixed_logit_gse
    est = np.asarray(model.coeff_est, dtype=float)
    probs = np.asarray(model.compute_probabilities(
        est, model.X, model.panel_info, model.draws, model.drawstrans,
        None, model.var_list, model.chol_mat), dtype=float)
    assert probs.shape == (GSE_N, GSE_P, GSE_J, model.n_draws)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=2), 1.0, atol=1e-12)
    expected = _gse_probabilities(
        model, est[:2], est[2], est[3], est[4])
    np.testing.assert_allclose(probs, expected, rtol=0.0, atol=1e-10)
    assert model.choice_pred_prob.shape == (GSE_N, GSE_P, GSE_J)
    np.testing.assert_allclose(model.choice_pred_prob.sum(axis=2), 1.0,
                               atol=1e-12)
    np.testing.assert_allclose(model.ind_pred_prob.sum(axis=1), 1.0,
                               atol=1e-12)
    assert model.pred_prob.shape == (GSE_J,)
    np.testing.assert_allclose(model.pred_prob.sum(), 1.0, atol=1e-10)

    avail = np.ones((GSE_N, GSE_P, GSE_J), dtype=float)
    avail[:50, :, 1] = 0.0
    masked = np.asarray(model.compute_probabilities(
        est, model.X, model.panel_info, model.draws, model.drawstrans,
        avail, model.var_list, model.chol_mat), dtype=float)
    expected_masked = _gse_probabilities(
        model, est[:2], est[2], est[3], est[4], avail=avail)
    assert np.all(masked[:50, :, 1, :] == 0.0)
    assert np.all(np.isfinite(masked)) and np.all(masked >= 0.0)
    np.testing.assert_allclose(masked, expected_masked, rtol=0.0,
                               atol=1e-10)
    np.testing.assert_allclose(masked.sum(axis=2), 1.0, atol=1e-12)


def test_mixed_logit_gse_standard_errors_match_an_independent_hessian(
        fitted_mixed_logit_gse):
    model = fitted_mixed_logit_gse
    est = np.asarray(model.coeff_est, dtype=float)
    se = np.asarray(model.stderr, dtype=float)
    assert model.covariance_status == "observed"
    assert se.shape == est.shape
    assert np.all(np.isfinite(se)) and np.all(se > 0.0)
    cov = np.asarray(model.cov_params(), dtype=float)
    assert cov.shape == (est.size, est.size)
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(cov) > 0.0)
    np.testing.assert_allclose(np.sqrt(np.diag(cov)), se, rtol=1e-10)
    np.testing.assert_allclose(
        np.asarray(model.zvalues, dtype=float), est / se, rtol=1e-8)
    pvals = np.asarray(model.pvalues, dtype=float)
    assert np.all((pvals >= 0.0) & (pvals <= 1.0))

    y = np.asarray(model.y, dtype=float).reshape(
        model.N, model.P, model.J)
    valid = np.asarray(model.panel_info, dtype=float) > 0.0

    def independent_nll(vector):
        vector = np.asarray(vector, dtype=float)
        probs = _gse_probabilities(
            model, vector[:2], vector[2], vector[3], vector[4])
        picked = np.sum(y[:, :, :, None] * probs, axis=2)
        picked = np.where(valid[:, :, None], picked, 1.0)
        picked = np.clip(picked, 1e-300, None)
        panel_p = np.clip(np.prod(picked, axis=1), 1e-300, None)
        sim_p = np.clip(np.mean(panel_p, axis=1), 1e-300, None)
        return -float(np.sum(np.log(sim_p)))

    info = _hessian_from_scalar(independent_nll, est, eps=1e-4)
    assert np.all(np.linalg.eigvalsh(info) > 0.0)
    cov_ref = np.linalg.inv(info)
    np.testing.assert_allclose(cov, cov_ref, rtol=0.02, atol=1e-8)
    np.testing.assert_allclose(
        se, np.sqrt(np.diag(cov_ref)), rtol=0.02, atol=1e-10)


def test_mixed_logit_gse_random_gamma_probability_formula():
    rng = np.random.default_rng(23)
    n, j, k = 120, 3, 3
    X = rng.normal(size=(n, 1, j, k))
    g = rng.normal(size=(n, 1))
    model = MixedLogitGSE(_jax=False)
    model.setup(
        X=X.reshape(n * j, k), y=np.tile(np.eye(j)[0], n),
        varnames=["x1", "x2", "cost"], alts=np.tile(np.arange(j), n),
        isvars=[], randvars={"cost": "n"}, base_alt=0, n_draws=16,
        gradient_scores=g, random_gamma=True, mnl_init=False,
        reg_penalty=0.0, sd_penalty=0.0, l1_penalty=0.0)
    assert model.Kgrad == 1 and model.Kgrad_w == 1
    model.gamma_draws = model._make_gamma_draws()
    assert model.gamma_draws is not None
    assert model.gamma_draws.shape == (n, 1)
    model.draws, model.drawstrans = model.generate_draws(
        model.N, model.n_draws, model.halton)
    fixed = np.array([0.4, -0.2])
    rand_mean, gamma, gamma_w, sd = -0.9, 0.5, 0.3, 0.4
    betas = np.array([fixed[0], fixed[1], rand_mean, gamma, gamma_w, sd])
    model.var_list = model._split_gse_betas(betas)
    model.chol_mat = model.construct_chol_mat(
        model.var_list["chol"], model.var_list["Br_w"], np.array([]))
    probs = model.compute_probabilities(
        betas, model.X, model.panel_info, model.draws, model.drawstrans,
        None, model.var_list, model.chol_mat)
    expected = _gse_probabilities(
        model, fixed, rand_mean, gamma, sd, gamma_w=gamma_w)
    np.testing.assert_allclose(probs, expected, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(probs.sum(axis=2), 1.0, atol=1e-12)


def _gse_validation_panel(seed, n, p, j):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p, j, 3))
    g_raw = rng.normal(size=n)
    g = (g_raw - g_raw.mean()) / g_raw.std()
    eta = rng.normal(size=n)
    gamma_draws = rng.standard_normal((n, 1))
    beta_cost = (-1.0 + (0.55 + 0.4 * gamma_draws[:, 0]) * g
                 + 0.45 * eta)
    V = (0.4 * X[:, :, :, 0] - 0.25 * X[:, :, :, 1]
         + beta_cost[:, None, None] * X[:, :, :, 2])
    choices = (V + rng.gumbel(size=V.shape)).argmax(axis=2)
    y = np.eye(j)[choices][..., None]
    return X, y, g.reshape(-1, 1), gamma_draws


@pytest.mark.parametrize("random_gamma", [False, True])
def test_mixed_logit_gse_gradient_matches_finite_differences(
        random_gamma):
    X, y, g, gamma_draws = _gse_validation_panel(seed=29, n=90, p=2, j=3)
    n, p, j, k = X.shape
    model = MixedLogitGSE(_jax=False)
    model.setup(
        X=X.reshape(n * p * j, k), y=y.reshape(-1),
        varnames=["x1", "x2", "cost"],
        alts=np.tile(np.arange(j), n * p), isvars=[],
        panels=np.repeat(np.arange(n), p * j),
        randvars={"cost": "n"}, base_alt=0, n_draws=16,
        gradient_scores=g, random_gamma=random_gamma, mnl_init=False,
        maxiter=10, reg_penalty=0.0, sd_penalty=0.0, l1_penalty=0.0)
    model.draws, model.drawstrans = model.generate_draws(
        model.N, model.n_draws, model.halton)
    if random_gamma:
        model.gamma_draws = gamma_draws
        point = np.array([0.35, -0.20, -1.10, 0.45, 0.30, 0.60])
    else:
        point = np.array([0.35, -0.20, -1.10, 0.45, 0.60])

    _, grad = model._get_loglik_gradient(point)
    grad = np.asarray(grad, dtype=float)
    assert np.all(np.isfinite(grad))
    assert grad.size == point.size

    def objective(beta):
        return float(model._get_loglik_gradient(
            np.asarray(beta, dtype=float))[0])

    eps = 1e-6
    fd = np.empty_like(grad)
    for idx in range(grad.size):
        up = point.copy()
        dn = point.copy()
        up[idx] += eps
        dn[idx] -= eps
        fd[idx] = (objective(up) - objective(dn)) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-6)


def test_mixed_logit_gse_random_gamma_recovers_loadings_and_tau():
    n, p, j = 500, 2, 4
    X, y, g, gamma_draws = _gse_validation_panel(
        seed=31, n=n, p=p, j=j)
    model = MixedLogitGSE(_jax=False)
    model.setup(
        X=X.reshape(n * p * j, 3), y=y.reshape(-1),
        varnames=["x1", "x2", "cost"],
        alts=np.tile(np.arange(j), n * p), isvars=[],
        panels=np.repeat(np.arange(n), p * j),
        randvars={"cost": "n"}, base_alt=0, n_draws=64,
        gradient_scores=g, random_gamma=True, mnl_init=False,
        maxiter=500, reg_penalty=0.0, sd_penalty=0.0, l1_penalty=0.0)
    model.gamma_draws = gamma_draws
    model.fit()

    assert model.Kgrad == 1 and model.Kgrad_w == 1
    assert model.converged
    assert np.isfinite(model.loglik)
    names = [str(nm) for nm in model.coeff_names]
    est = np.asarray(model.coeff_est, dtype=float)
    assert est.size == 6 and len(names) == est.size
    idx = {nm: i for i, nm in enumerate(names)}
    assert "gamma_cost" in idx and "tau_cost" in idx
    np.testing.assert_allclose(est[:2], [0.4, -0.25], atol=0.25)
    assert abs(est[idx["cost"]] + 1.0) < 0.30
    assert abs(est[idx["gamma_cost"]] - 0.55) < 0.30
    assert abs(est[idx["tau_cost"]] - 0.40) < 0.35
    assert abs(est[idx["sd.cost"]] - 0.45) < 0.35
    se = np.asarray(model.stderr, dtype=float)
    assert np.all(np.isfinite(se)) and np.all(se > 0.0)

    # JAX uses the same random-gamma draws and likelihood.
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    nll_np = float(model._get_loglik_gradient(est)[0])
    nll_jax = float(model._jax_mxl_negloglik(
        jnp.asarray(est), jnp.asarray(model.X), jnp.asarray(model.y),
        jnp.asarray(model.panel_info), jnp.asarray(model.draws),
        model.fxidx, model.rvidx, model.Kf, model.Kr, model.Kchol,
        model.Kbw, model.rvdist, model.correlationLength,
        **model._jax_negloglik_extra_kwargs()))
    np.testing.assert_allclose(nll_jax, nll_np, rtol=1e-6, atol=1e-6)


def test_mixed_logit_gse_fit_creates_random_gamma_draws():
    n, p, j = 40, 1, 3
    X, y, g, _ = _gse_validation_panel(seed=37, n=n, p=p, j=j)
    model = MixedLogitGSE(_jax=False)
    model.setup(
        X=X.reshape(n * p * j, 3), y=y.reshape(-1),
        varnames=["x1", "x2", "cost"],
        alts=np.tile(np.arange(j), n * p), isvars=[],
        panels=np.repeat(np.arange(n), p * j),
        randvars={"cost": "n"}, base_alt=0, n_draws=8,
        gradient_scores=g, random_gamma=True, mnl_init=False,
        maxiter=5, reg_penalty=0.0, sd_penalty=0.0, l1_penalty=0.0)
    assert model.Kgrad_w == 1
    assert model.gamma_draws is None
    model.fit()
    assert model.gamma_draws is not None
    assert model.gamma_draws.shape == (n, 1)
    assert np.all(np.isfinite(model.gamma_draws))


# ---------------------------------------------------------------------------
# Cross-Nested Logit
# ---------------------------------------------------------------------------
# ``cross_probs`` is the textbook formula written with plain powers and sums;
# it shares no code with the model.
@pytest.mark.parametrize("use_avail", [False, True])
def test_cross_nested_logit_probabilities_match_the_gev_formula(use_avail):
    X, y = cross_data(50)
    avail = masked(y) if use_avail else None
    model = cross_model(X, y)
    P = model.compute_probabilities(
        np.r_[BETA, CROSS_MU, CROSS_ALPHA], X, avail)
    np.testing.assert_allclose(
        P, cross_probs(X @ BETA, CROSS_MU, CROSS_ALPHA, avail), atol=1e-12)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("use_avail", [False, True])
def test_cross_nested_logit_gradient_matches_finite_differences(use_avail):
    X, y = cross_data(80)
    avail = masked(y) if use_avail else None
    w = np.random.default_rng(1).uniform(0.5, 2.0, 80)
    model = cross_model(X, y, weights=np.repeat(w, 4),
                        avail=None if avail is None else avail.ravel())
    at = np.r_[0.4, -0.2, 1.7, 2.2, 0.35]

    def nll(b):
        P = cross_probs(X @ b[:2], b[2:4], b[4], avail)
        return -float(np.sum(w * np.log(np.sum(P * y, axis=1))))

    value, grad = model.get_loglik_and_gradient(
        at, model.X, model.y, model.weights, model.avail)[:2]
    assert value == pytest.approx(nll(at), abs=1e-8)
    np.testing.assert_allclose(grad, finite_difference(nll, at), atol=1e-5)


@BACKENDS
def test_cross_nested_logit_recovers_parameters(backend):
    X, y = cross_data(5000)
    model = cross_model(X, y, backend, **TIGHT)
    model.fit()

    est = np.asarray(model.coeff_est)
    truth = np.r_[BETA, CROSS_MU, CROSS_ALPHA]
    se = np.asarray(model.stderr)
    assert model.converged
    assert list(model.coeff_names) == [
        "x1", "x2", "lambda_road", "lambda_mass", "alpha"]
    assert np.all(np.isfinite(se)) and np.all(se > 0)
    assert np.all(np.abs(est - truth) < 3.5 * se), (est, se)
    np.testing.assert_allclose(est, truth, atol=0.5)
    assert model.loglik == pytest.approx(
        loglik(cross_probs(X @ est[:2], est[2:4], est[4]), y), abs=1e-6)
    assert model.loglik >= loglik(
        cross_probs(X @ BETA, CROSS_MU, CROSS_ALPHA), y)


def test_cross_nested_logit_standard_errors_match_an_independent_hessian():
    X, y = cross_data(2000)
    model = cross_model(X, y, **TIGHT)
    model.fit()
    est = np.asarray(model.coeff_est)

    def nll(b):
        return -loglik(cross_probs(X @ b[:2], b[2:4], b[4]), y)

    H = np.array([finite_difference(
        lambda b: finite_difference(nll, b, 1e-4)[i], est, 1e-4)
        for i in range(5)])
    np.testing.assert_allclose(
        model.stderr, np.sqrt(np.diag(np.linalg.inv(H))), rtol=0.01)
    assert model.covariance_status == "observed"
