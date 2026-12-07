"""Numerical validation: does each estimator recover what generated the data?

Issue #3 asks for tests that check statistical correctness rather than mere
successful execution.  These cover the parts that are cheap enough for every
CI run:

* parameter recovery for Mixed Logit (coefficient mean and heterogeneity) and
  for Random Regret (attribute weights),
* probability invariants (finite, non-negative, sum to one, unavailable
  alternatives excluded),
* agreement between the JAX objective/gradient and finite differences, plus
  agreement between the JAX and NumPy objectives on the same parameters.

Tolerances are deliberately loose enough to survive simulation error across
platforms, but tight enough that a wrong sign, a dropped heterogeneity term or
a probability kernel normalised over the wrong set would fail.
"""

import numpy as np
import pandas as pd
import pytest

from SearchLibrium import MixedLogit
from SearchLibrium.rrm import RandomRegret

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
