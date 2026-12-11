"""Stage 5 of issue #32: the four candidate families on one dataset.

The fixtures are synthetic.  One test reads a small survey-shaped frame, the
others generate data from the model the families fit, so a recovery check has
a known answer.
"""
import math

import numpy as np
import pandas as pd
import pytest

from SearchLibrium.maas_hybrid import MaaSData
from SearchLibrium.maas_dynamics import DynamicsRates
from SearchLibrium.maas_hybrid import state_path_draws
import SearchLibrium.maas_search as maas_search
from SearchLibrium.maas_search import (F6_PUBLIC, FAMILIES, FAMILY_SPECS,
                                       MaaSProblem, _central_gradient, _draws,
                                       _drop_items,
                                       _jax_objective, _layout, _objective,
                                       _projected_gradient_norm, build_problem,
                                       compare_families, fit_family,
                                       score_family, split_respondents)

_PRICES = {1: 40.0, 2: 50.0, 10: 80.0, 14: 0.0, 45: None}
_LABELS = {1: "30 days - $40", 2: "30 days - $50", 10: "80 credit - $80",
           14: "0 days - $0", 45: "Peer matching"}


def _survey(n=60, seed=0):
    """A small frame with the QUT23501 columns the search reads."""
    rng = np.random.default_rng(seed)
    codes = pd.DataFrame(index=pd.RangeIndex(n))
    for k in range(1, 10):
        codes["D2x%d" % k] = " "
    for row in range(n):
        picks = rng.choice(list(_PRICES), size=int(rng.integers(1, 4)),
                           replace=False)
        for k, code in enumerate(picks, start=1):
            codes.loc[row, "D2x%d" % k] = str(code)
    codes["D3"] = 2
    for k in range(1, 10):
        codes["D4x%d" % k] = " "
    codes["D5"] = rng.choice([1, 2], n)
    codes["D6"] = rng.choice([1, 2], n)
    codes["F8"] = rng.integers(1, 6, n)
    codes["S2_NEW"] = rng.integers(18, 80, n)
    codes["A4_1"] = rng.integers(0, 2, n)
    for i in range(1, 6):
        codes["F6_Public_%d" % i] = rng.integers(1, 6, n)

    labels = codes[["D2x%d" % k for k in range(1, 10)]].copy()
    for k in range(1, 10):
        column = "D2x%d" % k
        labels[column] = labels[column].map(
            lambda value: _LABELS[int(value)] if str(value).strip() else " ")
    return codes, labels


def _problem(n=200, seed=0, gamma=-0.02):
    """Data generated from the static model, with a known price effect."""
    rng = np.random.default_rng(seed)
    prices = np.array([20.0, 40.0, 60.0, 80.0, 100.0])
    alpha = np.array([0.8, 0.4, 0.0, -0.4, -0.8])
    age = rng.standard_normal(n)
    employed = (rng.random(n) < 0.5).astype(float)
    cov = np.column_stack([age, employed])

    p = 1.0 / (1.0 + np.exp(-(alpha[None, :] + gamma * prices[None, :])))
    items = (rng.random((n, prices.size)) < p).astype(float)
    price = rng.uniform(20.0, 120.0, n)
    purchase = (rng.random(n) < 1.0 / (1.0 + np.exp(
        -(0.3 * age - 0.02 * price)))).astype(float)
    payg = (rng.random(n) < 1.0 / (1.0 + np.exp(
        -(0.2 * age - 0.1 * 10.0)))).astype(float)

    data = MaaSData(
        items=items,
        item_price=np.tile(prices, (n, 1)),
        item_x=np.zeros((n, prices.size, 0)),
        price=price,
        cov=cov,
        purchase=purchase,
        payg=payg,
        interest=rng.integers(0, 5, n),
    )
    eta = 0.5 * age + rng.standard_normal(n)
    tau = np.array([-1.5, -0.5, 0.5, 1.5])
    indicators = np.column_stack([
        np.digitize(eta + rng.logistic(size=n), tau).astype(float)
        for _ in range(5)
    ])
    return MaaSProblem(
        data=data,
        indicators=indicators,
        structural=cov,
        indicator_names=F6_PUBLIC,
        structural_names=("S2_NEW", "A4_1"),
        n_categories=5,
    )


# --- data assembly -----------------------------------------------------
def test_build_problem_reads_the_survey_columns():
    codes, labels = _survey(n=60)
    problem = build_problem(codes, labels)
    data = problem.data

    assert data.n == 60
    assert data.n_items == len(_PRICES)
    # one stated price per item, and no price for the add-on
    np.testing.assert_allclose(
        data.item_price[0], [40.0, 50.0, 80.0, 0.0, 0.0])
    # D5 and D6: 1 = yes, 2 = no
    np.testing.assert_array_equal(data.purchase, (codes["D5"] == 1).to_numpy())
    np.testing.assert_array_equal(data.payg, (codes["D6"] == 1).to_numpy())
    # F8 and the safety items are recoded so a higher value is more positive
    np.testing.assert_array_equal(data.interest, 5 - codes["F8"].to_numpy())
    np.testing.assert_array_equal(
        problem.indicators[:, 0], 5 - codes["F6_Public_1"].to_numpy())
    # the age covariate is centred and scaled
    assert problem.structural[:, 0].mean() == pytest.approx(0.0, abs=1e-12)
    assert problem.structural[:, 0].std() == pytest.approx(1.0, abs=1e-12)
    assert problem.indicator_names == F6_PUBLIC
    assert problem.n_categories == 5


def test_problem_rejects_codes_outside_the_scale():
    problem = _problem(n=20)
    with pytest.raises(ValueError, match=r"coded 0\.\.4"):
        MaaSProblem(data=problem.data, indicators=problem.indicators + 1,
                    structural=problem.structural,
                    indicator_names=problem.indicator_names,
                    structural_names=problem.structural_names,
                    n_categories=5)


def test_split_respondents_is_disjoint_and_reproducible():
    train, test = split_respondents(50, share=0.3, seed=1)
    again = split_respondents(50, share=0.3, seed=1)
    other = split_respondents(50, share=0.3, seed=2)

    assert len(train) == 35 and len(test) == 15
    assert set(train).isdisjoint(test)
    assert sorted(np.concatenate([train, test]).tolist()) == list(range(50))
    np.testing.assert_array_equal(train, again[0])
    assert not np.array_equal(train, other[0])


# --- the four families -------------------------------------------------
def test_family_layouts_switch_the_blocks_on():
    problem = _problem(n=60)
    static = fit_family(problem, "static", n_draws=4, maxiter=1,
                        gradient="numeric")
    dynamic = fit_family(problem, "dynamic", n_draws=4, maxiter=1,
                         gradient="numeric")
    latent = fit_family(problem, "latent", n_draws=4, maxiter=1,
                        gradient="numeric")
    full = fit_family(problem, "full", n_draws=4, maxiter=1,
                      gradient="numeric")

    # 5 items x 4 states, 2 adoption items x 4 states, and 4 for F8
    assert dynamic.n_params == static.n_params + 5 * 4 + 2 * 4 + 4
    # 2 structural, 5 loadings, 5 x 4 thresholds, 5 item betas, 2 + 1 adoption
    assert latent.n_params == static.n_params + 2 + 5 + 20 + 5 + 3
    assert full.n_params == latent.n_params + 5 * 4 + 2 * 4 + 4

    assert any(n.startswith("beta_item_") for n in latent.names)
    assert not any(n.startswith("delta_item_") for n in latent.names)
    assert any(n.startswith("delta_item_") for n in dynamic.names)
    assert not any(n.startswith("beta_item_") for n in dynamic.names)
    assert any(n.startswith("tau_safety_") for n in latent.names)


def test_static_fit_recovers_the_item_shares_and_the_price_effect():
    problem = _problem(n=400)
    fit = fit_family(problem, "static", n_draws=8, maxiter=200)
    names = list(fit.names)

    # The item intercept is the only item term, so it must match the share.
    alpha = np.array([fit.params[names.index("item_alpha_%d" % i)]
                      for i in range(problem.data.n_items)])
    np.testing.assert_allclose(1.0 / (1.0 + np.exp(-alpha)),
                               problem.data.items.mean(axis=0), atol=0.03)
    # The bundle price varies across respondents, so D5 identifies it.
    cost5 = float(fit.params[names.index("cost5")])
    assert -0.05 < cost5 < -0.005
    assert np.isfinite(fit.loglik) and np.isfinite(fit.choice_loglik)


def test_latent_family_adds_the_measurement_density():
    problem = _problem(n=80)
    static = fit_family(problem, "static", n_draws=4, maxiter=1,
                        gradient="numeric")
    latent = fit_family(problem, "latent", n_draws=4, maxiter=1,
                        gradient="numeric")

    # five ordinal indicators per respondent, so the joint value is much lower
    assert latent.loglik < static.loglik - 100.0
    # the choice part stays on the same scale as the static family
    assert latent.choice_loglik < 0.0


def test_score_is_the_mean_log_density():
    problem = _problem(n=80)
    fit = fit_family(problem, "static", n_draws=4, maxiter=2,
                     gradient="numeric")

    score = score_family(fit, problem, n_draws=4)
    assert score == pytest.approx(fit.choice_loglik / problem.data.n)


def test_compare_families_reports_all_four():
    problem = _problem(n=120)
    table = compare_families(problem, share=0.3, seed=1, n_draws=4, maxiter=3,
                             gradient="numeric")

    assert list(table["family"]) == list(FAMILIES)
    assert list(table.columns) == ["family", "n_params", "train_joint",
                                   "train_choice", "test_score", "converged",
                                   "iterations", "gradient", "gradient_norm"]
    assert set(table["gradient"]) == {"numeric"}
    assert np.isfinite(table["gradient_norm"]).all()
    assert np.isfinite(table["test_score"]).all()
    assert (table["test_score"] < 0.0).all()
    assert (table["n_params"] > 0).all()


def test_numeric_gradient_is_recorded():
    problem = _problem(n=40)
    fit = fit_family(problem, "static", n_draws=4, maxiter=1,
                     gradient="numeric")
    assert fit.gradient == "numeric"
    assert np.isfinite(fit.gradient_norm)


def test_drop_items_removes_the_column_on_both_sides():
    problem = _problem(n=60)
    keep = np.ones(problem.data.n_items, dtype=bool)
    keep[1] = False
    reduced = _drop_items(problem, keep)

    assert reduced.data.n_items == problem.data.n_items - 1
    assert reduced.data.items.shape == (60, problem.data.n_items - 1)
    np.testing.assert_array_equal(reduced.data.items,
                                  problem.data.items[:, keep])
    assert reduced.data.item_x.shape[1] == problem.data.n_items - 1
    assert reduced.indicators is problem.indicators

    fit = fit_family(reduced, "static", n_draws=4, maxiter=2,
                     gradient="numeric")
    # one intercept per kept item, plus the 12 non-item static parameters
    assert fit.n_params == problem.data.n_items - 1 + 12
    assert np.isfinite(score_family(fit, reduced, n_draws=4))


def test_compare_drops_an_item_that_no_training_respondent_chose(
        monkeypatch):
    base = _problem(n=60)
    # Only respondent 0 chose item 1, and the split puts respondent 0 in test.
    items = base.data.items.copy()
    items[:, 1] = 0.0
    items[0, 1] = 1.0
    problem = MaaSProblem(
        data=MaaSData(items=items, item_price=base.data.item_price,
                      item_x=base.data.item_x, price=base.data.price,
                      cov=base.data.cov, purchase=base.data.purchase,
                      payg=base.data.payg, interest=base.data.interest),
        indicators=base.indicators,
        structural=base.structural,
        indicator_names=base.indicator_names,
        structural_names=base.structural_names,
        n_categories=base.n_categories,
    )
    monkeypatch.setattr(maas_search, "split_respondents",
                        lambda n, **kw: (np.arange(1, n), np.array([0])))
    lines = []
    table = compare_families(problem, n_draws=2, maxiter=1,
                             gradient="numeric", log=lines.append)

    # 4 items, not 5: the item no training respondent chose has no estimate.
    static = table.loc[table["family"] == "static", "n_params"].iloc[0]
    assert int(static) == 4 + 2 * 2 + 2 + 2 + 4
    assert any(line.startswith("dropped 1 item") for line in lines)


def test_fit_stops_on_the_gradient_and_records_its_norm():
    """Convergence means the projected gradient is small, not a small step."""
    problem = _problem(n=200)
    fit = fit_family(problem, "static", n_draws=8, maxiter=1000)

    assert np.isfinite(fit.gradient_norm)
    assert fit.gradient_tol == pytest.approx(1e-6 * problem.data.n)
    # The recorded norm is a fit statistic either way, but convergence must
    # follow the gradient and not only the optimiser status.
    if fit.converged:
        assert fit.gradient_norm <= fit.gradient_tol


def test_central_gradient_matches_the_analytic_slope():
    def fun(x):
        return float(np.sum(np.asarray(x) ** 3))

    point = np.array([0.5, -1.5, 2.0])
    expected = 3.0 * point ** 2
    np.testing.assert_allclose(_central_gradient(fun, point), expected,
                               rtol=1e-7)


def test_projected_gradient_norm_ignores_blocked_components():
    bounds = [(None, None), (0.0, None), (None, 1.0)]
    params = np.array([0.5, 0.0, 1.0])

    # A component that points out of the feasible set cannot be reduced.
    outward = np.array([0.2, 2.0, -3.0])
    assert _projected_gradient_norm(params, outward, bounds) == pytest.approx(
        0.2)
    # A component that points back into the set counts.
    inward = np.array([0.2, -2.0, -3.0])
    assert _projected_gradient_norm(params, inward, bounds) == pytest.approx(
        2.0)
    # A gradient of the wrong size is not a usable statistic.
    assert math.isnan(_projected_gradient_norm(params, np.ones(2), bounds))


def test_jax_value_and_gradient_match_the_numpy_path():
    pytest.importorskip("jax")
    problem = _problem(n=60)
    spec = FAMILY_SPECS["full"]
    layout, _, x0, _ = _layout(problem, spec)
    zeta = _draws(8, 0)
    state = state_path_draws(DynamicsRates(), 2, price=problem.data.price,
                             n_draws=zeta.shape[0], seed=0)
    value, gradient = _jax_objective(problem, layout, spec, state, zeta, None)

    expected = _objective(x0, problem, layout, spec, state, zeta, None)
    assert value(x0) == pytest.approx(expected, rel=1e-9)

    g = gradient(x0)
    eps = 1e-6
    g_fd = np.empty_like(g)
    for i in range(g.size):
        step = np.zeros_like(g)
        step[i] = eps
        plus = _objective(x0 + step, problem, layout, spec, state, zeta, None)
        minus = _objective(x0 - step, problem, layout, spec, state, zeta, None)
        g_fd[i] = (plus - minus) / (2.0 * eps)
    np.testing.assert_allclose(g, g_fd, rtol=1e-4, atol=1e-4)


def test_fit_uses_the_jax_gradient():
    pytest.importorskip("jax")
    problem = _problem(n=80)
    fit = fit_family(problem, "static", n_draws=4, maxiter=5, gradient="jax")
    assert fit.gradient == "jax"
    assert np.isfinite(fit.loglik)


def test_jax_value_and_gradient_match_numpy_at_the_fitted_optimum():
    """Away from the start values the two paths must still agree."""
    pytest.importorskip("jax")
    problem = _problem(n=120)
    fit = fit_family(problem, "full", n_draws=8, maxiter=250, gradient="jax")
    assert fit.gradient == "jax"

    zeta = _draws(8, 0)
    state = state_path_draws(DynamicsRates(), 2, price=problem.data.price,
                             n_draws=zeta.shape[0], seed=0)
    value, gradient = _jax_objective(problem, fit.layout, fit.spec, state,
                                     zeta, None)

    def numpy_value(point):
        return _objective(point, problem, fit.layout, fit.spec, state, zeta,
                          None)

    assert value(fit.params) == pytest.approx(numpy_value(fit.params),
                                              rel=1e-9)

    # The gradient is flat at the optimum, so also check a nearby point.
    point = fit.params + 0.05 * np.random.default_rng(7).standard_normal(
        fit.params.size)
    assert value(point) == pytest.approx(numpy_value(point), rel=1e-9)

    analytic = gradient(point)
    eps = 1e-6
    numeric = np.empty_like(analytic)
    for i in range(analytic.size):
        step = np.zeros_like(analytic)
        step[i] = eps
        numeric[i] = (numpy_value(point + step)
                      - numpy_value(point - step)) / (2.0 * eps)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-4)
    # The check means something only where the likelihood still slopes.
    assert np.max(np.abs(analytic)) > 1e-3


def test_unknown_family_is_rejected():
    problem = _problem(n=20)
    with pytest.raises(ValueError, match="unknown family"):
        fit_family(problem, "nope", n_draws=4, maxiter=1)
