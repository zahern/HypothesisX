"""Stage 6 of issue #32: reproducibility, parity and scenario direction.

These checks use the Stage 2 to Stage 5 code unchanged: the same-seed run,
the NumPy and JAX likelihood on identical draws, including the Stage 3
ordinal branch, and one scenario that raises each fixed rate.
"""
import numpy as np
import pandas as pd
import pytest
from dataclasses import replace

from SearchLibrium.hybrid_choice import latent_layout, latent_measurement
from SearchLibrium.maas_dynamics import DynamicsRates, simulate
from SearchLibrium.maas_hybrid import MaaSData
from SearchLibrium.maas_recovery import (align_signs, fit_measurement,
                                         measurement_problem, recovery_summary)
from SearchLibrium.maas_scenarios import RATE_RESPONSE, rate_sensitivity
from SearchLibrium.maas_search import (MaaSProblem, _central_gradient, _draws,
                                       compare_families)


def _problem(n=40, seed=0):
    """A small problem with every item chosen at least once."""
    rng = np.random.default_rng(seed)
    n_items = 3
    items = (rng.random((n, n_items)) < 0.4).astype(float)
    items[:2, :] = 1.0
    cov = rng.normal(size=(n, 2))
    return MaaSProblem(
        data=MaaSData(
            items=items,
            item_price=np.tile(np.array([20.0, 60.0, 100.0]), (n, 1)),
            item_x=np.zeros((n, n_items, 0)),
            price=rng.uniform(5.0, 120.0, n),
            cov=cov,
            purchase=(rng.random(n) < 0.5).astype(float),
            payg=(rng.random(n) < 0.5).astype(float),
            interest=rng.integers(0, 5, n).astype(float),
        ),
        indicators=rng.integers(0, 5, (n, 2)).astype(float),
        structural=cov,
        indicator_names=("ind1", "ind2"),
        structural_names=("z1", "z2"),
        n_categories=5,
    )


def test_the_same_seed_repeats_a_comparison():
    problem = _problem()
    first = compare_families(problem, share=0.3, seed=0, n_draws=2,
                             maxiter=2, gradient="numeric")
    again = compare_families(problem, share=0.3, seed=0, n_draws=2,
                             maxiter=2, gradient="numeric")

    pd.testing.assert_frame_equal(first, again)


def test_draws_repeat_from_a_seed_and_change_with_it():
    first = _draws(4, seed=0)
    np.testing.assert_array_equal(first, _draws(4, seed=0))
    assert not np.array_equal(first, _draws(4, seed=1))
    # Antithetic pairs: each draw has its mirror, so the mean is zero.
    np.testing.assert_allclose(first.sum(), 0.0, atol=1e-12)


def _ordinal_blocks():
    """Identical draw, indicator and covariate blocks for both engines."""
    rng = np.random.default_rng(3)
    n, draws = 30, 4
    ind = rng.integers(0, 5, (n, 2)).astype(float)
    Z = rng.normal(size=(n, 2))
    zeta = rng.normal(size=(draws, 1))
    spec = {"eta": {"indicators": ["i1", "i2"], "structural": ["z1", "z2"],
                    "ordinal": {"i1": 5, "i2": 5}, "distr": "logit"}}
    names, x0, bounds = [], [], []

    def push(name, value, bound=(None, None)):
        names.append(name)
        x0.append(value)
        bounds.append(bound)
        return len(names) - 1

    lvs = latent_layout(spec, ind, ["i1", "i2"], ["z1", "z2"], push)
    params = np.asarray(x0, dtype=float)
    params[lvs[0]["gamma"]] = [0.4, -0.3]
    params[lvs[0]["lambda"]] = [0.9, -0.6]
    return params, {"ind": ind, "Z": Z, "zeta": zeta}, {"lvs": lvs}


def test_jax_matches_numpy_on_the_ordinal_measurement_branch():
    """Stage 3 parity: same indicators, same covariates, same draws."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    params, blocks, layout = _ordinal_blocks()
    meas_np, eta_np = latent_measurement(params, blocks, layout, np)
    meas_jax, eta_jax = latent_measurement(params, blocks, layout, jnp)

    assert meas_np.shape == (blocks["ind"].shape[0], blocks["zeta"].shape[0])
    np.testing.assert_allclose(np.asarray(meas_jax), meas_np, rtol=0,
                               atol=1e-10)
    np.testing.assert_allclose(np.asarray(eta_jax[0]), eta_np[0])

    def total_numpy(point):
        return float(np.sum(latent_measurement(point, blocks, layout, np)[0]))

    traced = jax.grad(
        lambda point: jnp.sum(latent_measurement(point, blocks, layout,
                                                 jnp)[0]))
    analytic = np.asarray(traced(jnp.asarray(params)), dtype=float)
    numeric = _central_gradient(total_numpy, params)

    # The ordinal branch is linear in the loadings and its thresholds enter
    # through the same kernel, so the slope is not flat anywhere.
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-5)
    assert np.max(np.abs(analytic)) > 1e-2


def test_every_fixed_rate_has_a_documented_response():
    assert set(RATE_RESPONSE) == set(DynamicsRates.__dataclass_fields__)


def test_sensitivity_follows_the_equations_on_both_sides_of_the_reference():
    # A bundle above and below the quality reference: the gap measures must
    # keep their sign when the raw state changes direction.
    above = rate_sensitivity(price=80.0, addons=1.0)
    below = rate_sensitivity(price=10.0, addons=1.0)

    assert (above["change"] != 0.0).all()
    assert (below["change"] != 0.0).all()
    assert above["follows"].all(), above.loc[~above["follows"]]
    assert below["follows"].all(), below.loc[~below["follows"]]
    # Below the reference, a bigger rho_q lowers mean quality: that is why
    # the table follows the gap, not the state.
    quality = simulate(DynamicsRates(), 4, price=10.0).final["quality"]
    slower = simulate(replace(DynamicsRates(), rho_q=0.3), 4,
                      price=10.0).final["quality"]
    assert np.mean(quality) < np.mean(slower)


def test_a_better_bundle_at_one_price_moves_every_state_up():
    """More add-ons raise the quality target without raising the price."""
    plain = simulate(DynamicsRates(), 3, price=80.0, addons=0).final
    richer = simulate(DynamicsRates(), 3, price=80.0, addons=3).final

    for name in ("quality", "attitude", "subscription", "usage"):
        assert np.mean(richer[name]) > np.mean(plain[name])


def test_a_higher_price_lowers_the_subscription_state():
    """The documented price effect of ``nu_price``: it can outweigh quality."""
    cheap = simulate(DynamicsRates(), 3, price=20.0).final
    dear = simulate(DynamicsRates(), 3, price=300.0).final

    assert np.mean(dear["quality"]) > np.mean(cheap["quality"])
    assert np.mean(dear["subscription"]) < np.mean(cheap["subscription"])


def _recovery(n_latents, n=1200, starts=4):
    """Generate one known parameter set and refit it from every start."""
    problem = measurement_problem(n=n, n_latents=n_latents, seed=0)
    fit = fit_measurement(problem, starts=starts, n_draws=400, seed=0)
    return problem, fit, recovery_summary(fit, problem)


def test_recovery_returns_one_latent_parameters_and_scores():
    """A 1-latent block is refitted from four starts and comes back."""
    problem, fit, summary = _recovery(1)

    assert int(fit["converged"].sum()) == len(fit)
    # The starts are different, so one point for all of them means one mode.
    assert fit["loglik"].max() - fit["loglik"].min() < 1e-2
    assert summary["max_error"] < 0.15, summary["max_error"]
    # The estimate explains the data at least as well as the truth does.
    assert summary["best_loglik"] >= summary["truth_loglik"] - 1e-6
    # The posterior scores carry information that the prior mean does not.
    assert summary["posterior_corr"][0] > 0.6
    assert summary["posterior_rmse"][0] < 0.85 * summary["prior_rmse"][0]


def test_recovery_returns_two_latent_parameters_and_scores():
    """Two latent variables, 26 parameters, refitted from four starts."""
    problem, fit, summary = _recovery(2)

    assert int(fit["converged"].sum()) == len(fit)
    assert fit["loglik"].max() - fit["loglik"].min() < 1e-2
    assert summary["max_error"] < 0.25, summary["max_error"]
    assert summary["best_loglik"] >= summary["truth_loglik"] - 1e-6
    assert (summary["posterior_corr"] > 0.55).all(), summary["posterior_corr"]
    assert (summary["posterior_rmse"]
            < 0.85 * summary["prior_rmse"]).all()


def test_a_mirror_fit_is_aligned_to_the_truth():
    """The normal prior leaves the sign of a loading free, and we align it."""
    problem = measurement_problem(n=200, n_latents=1, seed=0)
    lv = problem.layout[0]
    mirrored = problem.params.copy()
    mirrored[lv["gamma"]] *= -1.0
    mirrored[lv["lambda"]] *= -1.0

    aligned, flipped = align_signs(mirrored, problem)

    assert flipped == [True]
    np.testing.assert_allclose(aligned, problem.params)
