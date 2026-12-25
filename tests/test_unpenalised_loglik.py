"""The reported log-likelihood leaves out the penalties used while fitting.

A shrinkage penalty steers the optimiser, and a deduction per insignificant
coefficient steers the search.  Neither is part of the likelihood of the data,
so a reported log-likelihood that contains them cannot be compared with another
model or with another package.  Each expected value here is rebuilt from choice
probabilities, never from the model's own objective.
"""
import numpy as np
import pytest
from scipy.special import logsumexp

from SearchLibrium import MixedLogit
from SearchLibrium._choice_model import ranking_measures
from SearchLibrium.latent_class import LatentClassMixedLogit
from SearchLibrium.logistic_regression import LogisticRegression
from SearchLibrium.mixed_logit import MixedLogit as LegacyMixedLogit
from SearchLibrium.mixed_nested import MixedNested
from SearchLibrium.MixedLogitGSE import MixedLogitGSE
from SearchLibrium.mixedrrm import MixedRandomRegret
from SearchLibrium.multinomial_logit import MultinomialLogit
from SearchLibrium.multinomial_nested import (CrossNestedLogit,
                                             MultiLayerNestedLogit, NestedLogit)
from SearchLibrium.multinomial_probit import MultinomialProbit
from SearchLibrium.ordered_logit import ExplodedLogit

PEOPLE, TRIPS, ALTS = 60, 3, 3
ROWS = PEOPLE * TRIPS * ALTS
NAMES = ["time", "cost", "noise"]


def _data():
    rng = np.random.default_rng(4)
    n = PEOPLE * TRIPS
    X = rng.normal(size=(n, ALTS, 3))
    taste = np.repeat(rng.normal(1.0, 1.0, PEOPLE), TRIPS)[:, None]
    utility = X[..., 0] * taste - 0.8 * X[..., 1] + rng.gumbel(size=(n, ALTS))
    y = (utility.argmax(1)[:, None] == np.arange(ALTS)).astype(int)
    return X.reshape(-1, 3), y.ravel()


IDS = np.repeat(np.arange(PEOPLE * TRIPS), ALTS)
PANELS = np.repeat(np.arange(PEOPLE), TRIPS * ALTS)
ALT = np.tile(np.arange(ALTS), PEOPLE * TRIPS)


# ---------------------------------------------------------------------------
# mixed logit: every fitting route applies its own set of penalties
# ---------------------------------------------------------------------------
def _mixed(cls=MixedLogit, engine=None, correlated=False, **options):
    X, y = _data()
    model = cls()
    if engine is not None:
        model.engine = engine
    if engine == "jax":
        model._jax = True
    options = {"n_draws": 100, "maxiter": 300, **options}
    model.setup(X=X, y=y, varnames=NAMES, alts=ALT, isvars=[],
                randvars={"time": "n", "cost": "n"} if correlated else {"time": "n"},
                correlated_vars=["time", "cost"] if correlated else None,
                panels=PANELS, **options)
    model.save_prob_full = True
    model.fit()
    return model


def _panel_likelihood(model, probabilities):
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(model.y, float).reshape(p.shape[:3])
    chosen = (y[..., None] * p).sum(axis=2)
    chosen = np.where(np.asarray(model.panel_info)[:, :, None] > 0, chosen, 1.0)
    return float(np.log(chosen.prod(axis=1).mean(axis=1)).sum())


MIXED = {
    "numba": dict(reg_penalty=0.5),
    "numba_sd": dict(reg_penalty=0.5, sd_penalty=0.7),
    "numba_lasso": dict(reg_penalty=0.5, l1_penalty=0.1),
    "numba_correlated": dict(correlated=True, reg_penalty=0.5, sd_penalty=0.7),
    "scipy": dict(reg_penalty=0.5, l1_penalty=0.1,
                  avail=np.r_[0, np.ones(ROWS - 1)]),
    "jax": dict(engine="jax", reg_penalty=0.5),
    "jax_sd_and_lasso": dict(engine="jax", reg_penalty=0.5, sd_penalty=0.7,
                             l1_penalty=0.1),
    "jax_correlated": dict(engine="jax", correlated=True, reg_penalty=0.5,
                           sd_penalty=0.7),
    "people_in_batches": dict(reg_penalty=0.5, person_batch_size=20),
}


@pytest.mark.parametrize("route", MIXED)
def test_mixed_logit(route):
    options = dict(MIXED[route])
    if route == "scipy":
        # Hide an alternative nobody chose, so the numba kernel declines.
        _, y = _data()
        options["avail"] = np.ones(ROWS)
        options["avail"][np.flatnonzero(y == 0)[0]] = 0
    model = _mixed(**options)
    assert model.loglik == pytest.approx(
        _panel_likelihood(model, model.prob_full), abs=1e-3)
    assert model.shrinkage_penalty > 0.1


def test_mixed_logit_masked_kernel(monkeypatch):
    monkeypatch.setenv("SL_JAX_MASK", "1")
    for correlated in (False, True):
        model = _mixed(engine="jax", correlated=correlated, reg_penalty=0.5,
                       sd_penalty=0.7)
        assert model.loglik == pytest.approx(
            _panel_likelihood(model, model.prob_full), abs=1e-3)
        assert model.shrinkage_penalty > 0.1


def test_legacy_mixed_logit():
    model = _mixed(LegacyMixedLogit, l2_penalty=0.5, l1_penalty=0.1, maxiter=60)
    p = model.compute_probabilities(
        model.coeff_est, model.X, model.panel_info, model.draws,
        model.drawstrans, model.avail, model.var_list, model.chol_mat)
    assert model.loglik == pytest.approx(_panel_likelihood(model, p), abs=1e-3)


@pytest.mark.parametrize("backend", [None, False], ids=["default", "numpy"])
@pytest.mark.parametrize("scores", ["none", "fixed", "random"])
def test_gse_mixed_logit(backend, scores):
    X, y = _data()
    model = MixedLogitGSE(_jax=backend)
    extra = {} if scores == "none" else dict(
        gradient_scores=np.random.default_rng(1).normal(size=(PEOPLE, 1)),
        random_gamma=scores == "random")
    model.setup(X=X, y=y, varnames=NAMES, alts=ALT, isvars=[],
                randvars={"time": "n"}, panels=PANELS, n_draws=50, maxiter=100,
                reg_penalty=0.5, sd_penalty=0.7, l1_penalty=0.1, **extra)
    model.save_prob_full = True
    model.fit()
    assert model.loglik == pytest.approx(
        _panel_likelihood(model, model.prob_full), abs=1e-3)
    assert model.shrinkage_penalty > 0.1


@pytest.mark.parametrize("cls,nests", [
    (MultiLayerNestedLogit, {"a": {"alternatives": [0, 1]},
                             "b": {"alternatives": [2]}}),
    (CrossNestedLogit, {"a": {"alternatives": [0, 1]},
                        "b": {"alternatives": [1, 2]}}),
], ids=["multi_layer", "cross_nested"])
def test_structured_nested_logits(cls, nests):
    """These two take no shrinkage and charge nothing for weak terms."""
    X, y = _data()
    fits = []
    for charge in (0.0, 5.0):
        model = cls()
        model.setup(X=X, y=y, varnames=NAMES, alts=ALT, ids=IDS, nests=nests)
        model.pval_penalty = charge
        model.fit()
        fits.append(model)
    free, charged = fits
    assert np.any(charged.pvalues > 0.05)
    assert charged.loglik == pytest.approx(free.loglik, abs=1e-6)
    assert charged.loglik == pytest.approx(
        _case_likelihood(charged), abs=1e-6)


def test_mixed_nested_has_nothing_to_take_out():
    X, y = _data()
    model = MixedNested(_jax=False)
    model.setup(X=X, y=y, varnames=NAMES, alts=ALT, ids=IDS,
                nests={"a": [0, 1], "b": [2]}, randvars={"time": "n"},
                panels=PANELS, fit_intercept=False, n_draws=24, maxiter=60,
                reg_penalty=0.5)
    model.fit()
    p = model._simulated_probabilities(model.coeff_est)
    assert model.loglik == pytest.approx(_panel_likelihood(model, p), abs=1e-3)


# ---------------------------------------------------------------------------
# models without random coefficients
# ---------------------------------------------------------------------------
def _case_likelihood(model):
    p = np.asarray(model.choice_pred_prob, dtype=float)
    return float(np.log((np.asarray(model.y).reshape(p.shape) * p).sum(axis=1)).sum())


def _plain(cls, jax=False, **options):
    X, y = _data()
    model = cls(_jax=jax) if cls in (MultinomialLogit, NestedLogit,
                                     MultinomialProbit) else cls()
    model._jax = jax
    model.setup(X=X, y=y, varnames=NAMES, alts=ALT, isvars=[], ids=IDS,
                fit_intercept=False, **options)
    model.fit()
    return model


PENALTY = dict(l2_penalty=2.0, l1_penalty=0.5)
PLAIN = {
    "mnl_numpy": (MultinomialLogit, False, PENALTY),
    "mnl_jax": (MultinomialLogit, True, PENALTY),
    "probit_numpy": (MultinomialProbit, False, PENALTY),
    "probit_jax": (MultinomialProbit, True, PENALTY),
    "nested": (NestedLogit, False, dict(
        PENALTY, nests={"a": [0, 1], "b": [2]}, lambdas={"a": 0.8, "b": 1.0})),
}


@pytest.mark.parametrize("name", PLAIN)
def test_models_without_random_coefficients(name):
    cls, jax, options = PLAIN[name]
    model = _plain(cls, jax, **options)
    assert model.loglik == pytest.approx(_case_likelihood(model), abs=1e-3)
    if name.startswith(("mnl", "probit")):
        assert model.shrinkage_penalty > 0.5


def test_logistic_regression():
    X, y = _data()
    model = LogisticRegression()
    model.fit(X, y, varnames=NAMES, l2_penalty=2.0, l1_penalty=0.5)
    assert model.loglik == pytest.approx(_case_likelihood(model), abs=1e-3)
    assert model.shrinkage_penalty > 0.5


def test_exploded_logit():
    X, y = _data()
    ranks = np.zeros(ROWS, dtype=int)
    for case in range(PEOPLE * TRIPS):
        rows = np.arange(case * ALTS, (case + 1) * ALTS)
        ranks[rows[y[rows] == 0]] = [1, 2]

    def fit(ridge, lasso):
        model = ExplodedLogit(X=X, y=ranks, ids=IDS, ranks=ranks, alt_var=ALT,
                              varnames=NAMES, _jax=False)
        model.reg_penalty, model.l1_penalty = ridge, lasso
        return model.fit()

    model, free = fit(1.0, 0.5), fit(0.0, 0.0)
    assert np.linalg.norm(model.params) < np.linalg.norm(free.params)
    assert model.loglik == pytest.approx(free._loglik(model.params), abs=1e-6)
    assert model.shrinkage_penalty > 0.5


def test_mixed_regret_stays_unpenalised():
    X, y = _data()
    model = MixedRandomRegret()
    model.setup(X=X, y=y, varnames=NAMES, alts=ALT, ids=IDS,
                randvars={"time": "n"}, reg_penalty=0.5)
    model.fit(n_draws=50)
    assert model.loglik == pytest.approx(-model._neg_ll_numpy(model.beta), abs=1e-6)


# ---------------------------------------------------------------------------
# latent class
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fitter", ["fit", "fit_direct"])
@pytest.mark.parametrize("member", [None, ["income"]])
def test_latent_class(fitter, member):
    X, y = _data()
    income = np.repeat(np.random.default_rng(1).normal(size=PEOPLE), TRIPS * ALTS)
    X = np.column_stack([X, income])
    names = NAMES + ["income"]
    model = LatentClassMixedLogit(n_classes=2, l2_penalty=0.5, l1_penalty=0.1,
                                  maxiter=60)
    model.setup(X=X, y=y, varnames=names, ids=IDS, alts=ALT, panels=PANELS,
                class_params_spec=[NAMES, NAMES], membership_vars=member)
    getattr(model, fitter)()

    betas = [np.asarray(b, float).ravel() for b in model.class_betas]
    cases = X[:, :3].reshape(-1, ALTS, 3)
    pick = y.reshape(-1, ALTS).argmax(1)
    log_choice = np.empty((PEOPLE, 2))
    for c, beta in enumerate(betas):
        v = cases @ beta
        logp = v[np.arange(len(v)), pick] - logsumexp(v, axis=1)
        log_choice[:, c] = logp.reshape(PEOPLE, TRIPS).sum(axis=1)
    if member is None:
        prior = np.broadcast_to(model.class_probs, (PEOPLE, 2))
    else:
        prior = model._compute_membership_priors(model.class_gammas)
    expected = logsumexp(log_choice + np.log(prior), axis=1).sum()
    assert model.loglik == pytest.approx(expected, abs=1e-3)
    assert model.shrinkage_penalty > 0.1
    k = model.num_params
    assert model.aic == pytest.approx(2 * k - 2 * model.loglik)
    assert model.bic == pytest.approx(np.log(model.sample_size) * k - 2 * model.loglik)


# ---------------------------------------------------------------------------
# what the rest of the package reads
# ---------------------------------------------------------------------------
def test_aic_and_bic_follow_from_the_reported_loglik():
    model = _mixed(reg_penalty=0.5)
    k, n = len(model.coeff_est), PEOPLE * TRIPS
    assert model.aic == pytest.approx(2 * k - 2 * model.loglik)
    assert model.bic == pytest.approx(np.log(n) * k - 2 * model.loglik)


def test_search_still_ranks_on_the_penalised_fit():
    """Shrinkage plus 5 per insignificant coefficient, as before."""
    model = _mixed(reg_penalty=0.5)
    insignificant = int(np.sum(np.asarray(model.pvalues) > 0.05))
    assert insignificant >= 1, "the noise column should not be significant"
    assert model.selection_penalty == pytest.approx(5.0 * insignificant)
    cost = model.shrinkage_penalty + model.selection_penalty
    aic, bic, loglik = ranking_measures(model)
    assert loglik == pytest.approx(model.loglik - cost)
    assert aic == pytest.approx(model.aic + 2 * cost)
    assert bic == pytest.approx(model.bic + 2 * cost)


def test_estimates_are_still_shrunk():
    shrunk, free = _mixed(reg_penalty=0.5), _mixed(reg_penalty=0.0)
    assert np.linalg.norm(shrunk.coeff_est) < np.linalg.norm(free.coeff_est)
    assert free.shrinkage_penalty == pytest.approx(0.0, abs=1e-6)
    assert shrunk.loglik < free.loglik


def test_summary_says_that_the_estimates_are_shrunk(capsys):
    _mixed(reg_penalty=0.5).summarise()
    assert "shrinkage penalty" in capsys.readouterr().out
    _mixed(reg_penalty=0.0).summarise()
    assert "shrinkage penalty" not in capsys.readouterr().out
