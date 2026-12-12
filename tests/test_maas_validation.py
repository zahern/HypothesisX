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
from SearchLibrium.maas_dynamics import (STATE_NAMES, DynamicsRates,
                                        quality_target, simulate, transition)
from SearchLibrium.maas_hybrid import ADOPTION_FEE, MaaSData, state_path_draws
from SearchLibrium.maas_recovery import (align_signs, fit_measurement,
                                         measurement_problem, recovery_summary)
from SearchLibrium.maas_scenarios import RATE_RESPONSE, rate_sensitivity
from SearchLibrium.maas_search import (FAMILY_SPECS, MaaSProblem,
                                       _central_gradient, _draws, _layout,
                                       _objective, compare_families,
                                       fit_family)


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


def _jacobian(rates, point, target, price):
    """Central-difference Jacobian of one step in attitude, quality, usage."""
    def step(values):
        moved = transition(rates, attitude=values[0], quality=values[1],
                           usage=values[2], subscription=0.0, price=price,
                           target=target)
        return np.array([moved.attitude[0], moved.quality[0],
                         moved.usage[0]])

    jac = np.empty((3, 3))
    for k in range(3):
        plus = np.array(point, dtype=float)
        minus = np.array(point, dtype=float)
        plus[k] += 1e-5
        minus[k] -= 1e-5
        jac[:, k] = (step(plus) - step(minus)) / 2e-5
    return jac


def test_a_long_path_stays_bounded_and_settles():
    """5000 periods of a plain and an extreme bundle, every state in bound."""
    rates = DynamicsRates()
    target = float(quality_target(75.0, 1, rates)[0])
    path = simulate(rates, 5000, price=75.0, addons=1)
    states = path.states

    assert states.shape == (5001, 1, len(STATE_NAMES))
    assert np.all(np.isfinite(states))
    assert float(states[..., :3].min()) >= 0.0
    assert float(states[..., :3].max()) <= 1.0
    assert float(states[..., 3].min()) >= 0.0
    assert float(states[..., 3].max()) <= rates.usage_max
    # The path settled: the last period moves nothing, and quality reached
    # its target instead of drifting past it.
    assert float(np.max(np.abs(states[-1] - states[-2]))) < 1e-9
    assert abs(float(path.quality[-1, 0]) - target) < 1e-9
    assert 0.02 < float(path.subscription_prob.min())
    assert float(path.subscription_prob.max()) < 0.98
    assert not bool(path.clipped.any())

    # The extreme case saturates quality and the price term drives adoption
    # to zero; the states still hold their bounds and stay finite.
    dear = simulate(rates, 5000, price=1e6, addons=9)
    assert np.all(np.isfinite(dear.states))
    assert abs(float(dear.quality[-1, 0]) - 1.0) < 1e-9
    assert abs(float(dear.attitude[-1, 0]) - 0.5 - 0.5 * rates.kappa_a
               / rates.rho_a) < 1e-9
    assert float(dear.subscription_prob.max()) < 1e-100


def test_the_feedback_loop_has_no_growing_mode():
    """The linearised loop has radius below one, so a shock cannot grow."""
    rates = DynamicsRates()
    target = 0.57
    jac = _jacobian(rates, (0.5, target, 0.2), target, 75.0)
    radius = float(np.max(np.abs(np.linalg.eigvals(jac))))

    assert np.all(np.isfinite(jac))
    assert radius < 1.0
    # Every admissible rate puts 1 - rho on the diagonal and the feedback only
    # enters off it, so no mode outlives the slowest stock.
    assert radius <= 1.0 - min(rates.rho_a, rates.rho_q, rates.rho_u) + 1e-6

    # A shock decays without a sign flip: the loop settles, it does not ring.
    path = simulate(rates, 60, price=75.0, addons=1, attitude=0.8)
    deviation = np.abs(path.attitude[:, 0] - path.attitude[-1, 0])
    assert (np.diff(deviation[1:]) <= 1e-12).all()
    assert float(deviation[-1]) < 1e-6


def test_the_likelihood_gradient_stays_finite_over_a_long_horizon():
    """A 50-period path enters the full kernel with a finite gradient."""
    problem = _problem()
    spec = FAMILY_SPECS["full"]
    layout, names, x0, bounds = _layout(problem, spec)
    point = x0.copy()
    # The state enters a utility only through a loading, and every loading
    # starts at zero, so a zero point would make the horizon invisible.
    for block in ("item_delta", "adoption_delta", "interest_delta"):
        point[layout[block]] = 0.1
    draw = _draws(4, seed=0)
    short = state_path_draws(DynamicsRates(), 2, price=problem.data.price,
                             n_draws=draw.shape[0], seed=0)
    long = state_path_draws(DynamicsRates(), 50, price=problem.data.price,
                            n_draws=draw.shape[0], seed=0)
    longer = state_path_draws(DynamicsRates(), 100, price=problem.data.price,
                              n_draws=draw.shape[0], seed=0)

    for path in (short, long, longer):
        assert np.all(np.isfinite(path))
        assert float(path[..., 3].max()) <= DynamicsRates().usage_max

    def total(params, state=long):
        return _objective(params, problem, layout, spec, state, draw, None)

    value = total(point)
    assert np.isfinite(value)
    # The subscription state is drawn, so the end state moves a little with
    # the horizon.  The value moves by well under a percent, and it does move:
    # the states carry a non-zero loading, so a longer path is not ignored.
    assert abs(total(point, longer) - value) < 1e-2 * abs(value)
    assert abs(total(point, short) - value) > 1e-6 * abs(value)
    grad = _central_gradient(total, point)
    assert np.all(np.isfinite(grad))
    assert float(np.max(np.abs(grad))) > 1e-6


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=float)))


def _cross_package_sample(n=1200, seed=0):
    """A sample drawn from known D5, D6 and F8 coefficients.

    The static family has one parameter block per answer equation, so its
    joint fit must return the same estimates as three separate fits.
    """
    rng = np.random.default_rng(seed)
    cov = rng.normal(size=(n, 2))
    price = rng.uniform(5.0, 120.0, n)
    pi5, cost5 = np.array([0.6, -0.4]), -0.012
    pi6, cost6 = np.array([-0.3, 0.5]), 0.08
    pi8, cuts = np.array([0.35, 0.25]), np.array([-1.1, 0.2, 1.4])

    purchase = rng.random(n) < _sigmoid(cov @ pi5 + cost5 * price)
    # The D6 fee is the same for every respondent, so ``cost6`` enters as an
    # intercept: the two engines must agree on ``cost6 * ADOPTION_FEE``.
    payg = rng.random(n) < _sigmoid(cov @ pi6 + cost6 * ADOPTION_FEE)
    interest = np.searchsorted(cuts, cov @ pi8 + rng.logistic(size=n))
    items = (rng.random((n, 2)) < np.array([0.6, 0.4])).astype(float)
    return MaaSProblem(
        data=MaaSData(
            items=items,
            item_price=np.tile(np.array([40.0, 80.0]), (n, 1)),
            item_x=np.zeros((n, 2, 0)),
            price=price,
            cov=cov,
            purchase=purchase.astype(float),
            payg=payg.astype(float),
            interest=interest.astype(float),
        ),
        indicators=rng.integers(0, 5, (n, 2)).astype(float),
        structural=cov,
        indicator_names=("ind1", "ind2"),
        structural_names=("z1", "z2"),
        n_categories=5,
    )


def test_the_static_family_matches_statsmodels_on_the_three_equations():
    """D5 and D6 are logits and F8 an ordered logit, refit in statsmodels."""
    statsmodels = pytest.importorskip("statsmodels.api", reason="needs statsmodels")
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    problem = _cross_package_sample()
    data = problem.data
    fit = fit_family(problem, "static", n_draws=4, maxiter=1000)
    names = list(fit.names)

    def ours(name):
        return float(fit.params[names.index(name)])

    # D5 has no free intercept in the family: the index is slopes and price.
    d5 = statsmodels.Logit(data.purchase, np.column_stack([data.cov,
                                                           data.price]))
    d5 = d5.fit(disp=0, method="newton", maxiter=200)
    d6 = statsmodels.Logit(data.payg, np.column_stack([np.ones(data.n),
                                                      data.cov]))
    d6 = d6.fit(disp=0, method="newton", maxiter=200)
    f8 = OrderedModel(data.interest, data.cov, distr="logit").fit(
        disp=0, method="bfgs", maxiter=200)

    # Two independent optimisers, so the estimates agree to the tolerance of
    # the flatter directions, not to machine precision.
    tol = 5e-4
    np.testing.assert_allclose(
        [ours("pi5_0"), ours("pi5_1"), ours("cost5")], d5.params,
        rtol=0, atol=tol)
    np.testing.assert_allclose(
        [ours("pi6_0"), ours("pi6_1")], d6.params[1:], rtol=0, atol=tol)
    np.testing.assert_allclose(ours("cost6") * ADOPTION_FEE, d6.params[0],
                               rtol=0, atol=tol)
    np.testing.assert_allclose(
        [ours("f8_0"), ours("f8_1")], f8.params[:2], rtol=0, atol=tol)
    # statsmodels keeps the first cut free and the later gaps in log form;
    # the family keeps every gap, so compare the cut points themselves.
    package_cuts = f8.model.transform_threshold_params(f8.params)[1:-1]
    our_cuts = np.cumsum([ours("mu_%d" % k) for k in (1, 2, 3)])
    np.testing.assert_allclose(our_cuts, package_cuts, rtol=0, atol=tol)

    # The three blocks are separate, so our joint value is the item block plus
    # the three package fits: nothing is lost by fitting them together.
    alpha = np.array([ours("item_alpha_%d" % i) for i in range(data.n_items)])
    p = _sigmoid(alpha)[None, :]
    bundle = float(np.sum(data.items * np.log(p)
                          + (1.0 - data.items) * np.log(1.0 - p)))
    total = bundle + d5.llf + d6.llf + f8.llf
    assert fit.loglik == pytest.approx(total, rel=1e-7), (fit.loglik, total)
