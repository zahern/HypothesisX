"""Stage 5 of issue #32: the four candidate families on one dataset.

The fixtures are synthetic.  One test reads a small survey-shaped frame, the
others generate data from the model the families fit, so a recovery check has
a known answer.
"""
import numpy as np
import pandas as pd
import pytest

from SearchLibrium.maas_hybrid import MaaSData
from SearchLibrium.maas_dynamics import DynamicsRates
from SearchLibrium.maas_hybrid import state_path_draws
from SearchLibrium.maas_search import (F6_PUBLIC, FAMILIES, FAMILY_SPECS,
                                       MaaSProblem, _draws, _jax_objective,
                                       _layout, _objective, build_problem,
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
                                   "iterations", "gradient"]
    assert set(table["gradient"]) == {"numeric"}
    assert np.isfinite(table["test_score"]).all()
    assert (table["test_score"] < 0.0).all()
    assert (table["n_params"] > 0).all()


def test_numeric_gradient_is_recorded():
    problem = _problem(n=40)
    fit = fit_family(problem, "static", n_draws=4, maxiter=1,
                     gradient="numeric")
    assert fit.gradient == "numeric"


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


def test_unknown_family_is_rejected():
    problem = _problem(n=20)
    with pytest.raises(ValueError, match="unknown family"):
        fit_family(problem, "nope", n_draws=4, maxiter=1)
