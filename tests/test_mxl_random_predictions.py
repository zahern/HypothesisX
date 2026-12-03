"""Prediction/integration consistency for random-parameter models.

A mixed logit does not predict with the mean coefficient.  It integrates the
choice probability over the mixing distribution:

    P(y | x) = E_{beta ~ F}[P(y | x, beta)]

For one-sided distributions that expectation is not ``P(y | E[beta])``: a
log-normal mean is a latent normal mean, a folded normal has E[|beta|] > 0
even when its latent mean is zero, and a uniform mean is the midpoint of its
support.  These tests pin the three places where the distribution used for
prediction can drift from the distribution used for estimation:

* the NumPy prediction path (``Halton.Draws.apply_distribution``),
* the JAX likelihood path, and
* a maxiter=0 / ``loglik_at`` score of supplied coefficients, which must
  repeat ``fit``'s ln -> nln sign alignment.
"""
import os

os.environ.setdefault("SL_QUIET", "1")
os.environ.setdefault("JAX_ENABLE_X64", "True")

import numpy as np
import pandas as pd
import pytest

from SearchLibrium._choice_model import DiscreteChoiceModel
from SearchLibrium.Halton import Draws
from SearchLibrium.MixedLogit import MixedLogit
from SearchLibrium.delphos import SpecEnvironment
from SearchLibrium.multinomial_logit import MultinomialLogit
from SearchLibrium.predict import DestinationPredictor
from SearchLibrium.spec_grammar import Term


# ---------------------------------------------------------------------------
# data: one-sided / wide random coefficients actually identified
# ---------------------------------------------------------------------------
def _lognormal_data(n_obs=120, seed=7):
    """Cost sensitivity is log-normally distributed and negative."""
    rng = np.random.default_rng(seed)
    alts = ["a", "b", "c"]
    rows = []
    for obs in range(n_obs):
        time = rng.uniform(1, 10, size=3)
        cost = rng.uniform(0.5, 5, size=3)
        beta_cost = -np.exp(rng.normal(np.log(0.8), 0.5))
        utility = -1.0 * time + beta_cost * cost
        chosen = int(np.argmax(utility + rng.gumbel(size=3)))
        for j, alt in enumerate(alts):
            rows.append(dict(id=obs, alt=alt, choice=int(j == chosen),
                             time=time[j], cost=cost[j]))
    return pd.DataFrame(rows)


def _quality_data(n_obs=120, seed=11):
    """Quality has a positive, heterogeneous coefficient."""
    rng = np.random.default_rng(seed)
    alts = ["a", "b", "c"]
    rows = []
    for obs in range(n_obs):
        time = rng.uniform(1, 10, size=3)
        cost = rng.uniform(0.5, 5, size=3)
        quality = rng.normal(0, 1, size=3)
        beta_quality = abs(rng.normal(1.5, 1.0))
        utility = -1.0 * time - 0.8 * cost + beta_quality * quality
        chosen = int(np.argmax(utility + rng.gumbel(size=3)))
        for j, alt in enumerate(alts):
            rows.append(dict(id=obs, alt=alt, choice=int(j == chosen),
                             time=time[j], cost=cost[j], quality=quality[j]))
    return pd.DataFrame(rows)


def _env(df, attributes):
    return SpecEnvironment(
        df,
        attributes=attributes,
        alternatives=["a", "b", "c"],
        base_alt="c",
        id_col="id",
        alt_col="alt",
        choice_col="choice",
        model="mxl",
        n_draws=32,
        maxiter=150,
        seed=3,
        pval_penalty=0.0,
    )


# ---------------------------------------------------------------------------
# 1. scoring supplied coefficients must reproduce the fit
# ---------------------------------------------------------------------------
def test_loglik_at_keeps_negative_lognormal_aligned():
    env = _env(_lognormal_data(), ["time", "cost"])
    state = [Term("time"), Term("cost", distribution="ln")]
    est = env.estimate(state)

    assert est.error is None
    assert est.coefficients["cost"] < 0.0
    assert abs(est.coefficients["sd.cost"]) > 1e-3, (
        "this test only exercises the ln/nln swap when the width is free"
    )

    scored = env.loglik_at(state, est.coefficients)
    assert scored["ll"] == pytest.approx(est.loglik, rel=1e-9, abs=1e-7)


@pytest.mark.parametrize("distribution", ["tn", "u"])
def test_loglik_at_integrates_folded_and_uniform_coefficients(distribution):
    env = _env(_quality_data(), ["time", "cost", "quality"])
    state = [Term("time"), Term("cost"),
             Term("quality", distribution=distribution)]
    est = env.estimate(state)

    assert est.error is None
    assert abs(est.coefficients["sd.quality"]) > 1e-3, (
        "this test only exercises the mixing width when it is non-zero"
    )

    scored = env.loglik_at(state, est.coefficients)
    assert scored["ll"] == pytest.approx(est.loglik, rel=1e-9, abs=1e-7)


# ---------------------------------------------------------------------------
# 2. the NumPy prediction transform is the one the JAX/numba fit used
# ---------------------------------------------------------------------------
def test_folded_normal_transform_is_folded_not_censored():
    """``tn`` maps both tails to the positive axis; it is not max(z, 0)."""
    latent = np.array([[-2.0, -0.5, 0.5, 2.0]])[:, None, :]
    transformed = Draws(k=1, rvdist=["tn"]).apply_distribution(
        latent.copy(), ["tn"])
    assert np.allclose(transformed, np.abs(latent))


def _jax_nll(beta, X, y, panel_info, draws, rvdist):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    return float(MixedLogit._jax_mxl_negloglik(
        jnp.asarray(beta),
        jnp.asarray(X),
        jnp.asarray(y),
        jnp.asarray(panel_info),
        jnp.asarray(draws),
        jnp.asarray([], dtype=bool),
        jnp.asarray([True], dtype=bool),
        0, 1, 0, 1, [rvdist], 0,
    ))


def test_jax_uniform_mean_is_mu_not_mu_minus_sd_over_two():
    """Uniform draws are already in [-1, 1] from generate_draws()."""
    rng = np.random.default_rng(0)
    draws = rng.uniform(-1.0, 1.0, size=(1, 1, 64))
    X = np.zeros((1, 1, 2, 1))
    X[0, 0, 1, 0] = 1.0                 # utility difference for alt 1
    y = np.zeros((1, 1, 2))
    y[0, 0, 1] = 1.0                    # chose alt 1
    panel_info = np.ones((1, 1))
    mu, sd = 0.4, 0.8
    # MixedLogit's Br_w segment is the standard deviation itself (bounded
    # positive), not a log-standard-deviation.
    beta = np.array([mu, sd])

    beta_draws = mu + sd * draws[0, 0]  # U[mu - sd, mu + sd]
    p_chosen = 1.0 / (1.0 + np.exp(-beta_draws))
    expected = -np.log(p_chosen.mean())

    got = _jax_nll(beta, X, y, panel_info, draws, "u")
    assert got == pytest.approx(expected, rel=1e-10, abs=1e-10)


def test_jax_folded_normal_integrates_both_tails():
    rng = np.random.default_rng(1)
    draws = rng.normal(size=(1, 1, 64))
    X = np.zeros((1, 1, 2, 1))
    X[0, 0, 1, 0] = 1.0
    y = np.zeros((1, 1, 2))
    y[0, 0, 1] = 1.0
    panel_info = np.ones((1, 1))
    mu, sd = -0.3, 0.9
    beta = np.array([mu, sd])

    beta_draws = np.abs(mu + sd * draws[0, 0])
    p_chosen = 1.0 / (1.0 + np.exp(-beta_draws))
    expected = -np.log(p_chosen.mean())

    got = _jax_nll(beta, X, y, panel_info, draws, "tn")
    assert got == pytest.approx(expected, rel=1e-10, abs=1e-10)


# ---------------------------------------------------------------------------
# 3. maxiter=0 / warm-start refits repeat the fit-time ln/nln alignment
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "distribution, expected",
    [("ln", "nln"), ("nln", "ln")],
)
def test_explicit_start_aligns_one_sided_distribution(distribution, expected):
    rng = np.random.default_rng(2)
    n, j = 30, 3
    X = rng.uniform(0.5, 5.0, size=(n * j, 1))
    y = np.zeros(n * j)
    y[np.arange(n) * j + rng.integers(j, size=n)] = 1.0
    ids = np.repeat(np.arange(n), j)
    alts = np.tile(np.arange(j), n)

    # ln expects a positive coefficient, nln a negative one; give the
    # opposite sign to force the swap.
    random_mean = 0.7 if distribution == "nln" else -0.7
    start = np.array([random_mean, 0.5])

    model = MixedLogit()
    model.setup(
        X=X, y=y, varnames=["cost"], alts=alts, ids=ids, isvars=[],
        transvars=[], randvars={"cost": distribution}, panels=None,
        fit_intercept=False, init_coeff=start, maxiter=0, n_draws=16,
        reg_penalty=0.0, sd_penalty=0.0, l1_penalty=0.0,
    )
    model.fit()

    assert [d for d in model.rvdist if d is not False] == [expected]
    assert model.draws_generator.rvdist == [expected]


# ---------------------------------------------------------------------------
# 4. the high-level prediction helper must not reuse in-sample draws
# ---------------------------------------------------------------------------
def test_oos_metrics_averages_random_coefficients_not_plug_in_mean():
    train = _quality_data(n_obs=90, seed=17)
    test = _quality_data(n_obs=90, seed=18)
    model = MixedLogit()
    model.setup(
        X=train[["time", "cost", "quality"]].to_numpy(float),
        y=train["choice"].to_numpy(float),
        varnames=["time", "cost", "quality"],
        alts=train["alt"].to_numpy(), ids=train["id"].to_numpy(),
        isvars=[], transvars=[], randvars={"quality": "tn"}, panels=None,
        fit_intercept=False, n_draws=16, maxiter=100, draw_seed=5,
        l1_penalty=0.0, reg_penalty=0.0, sd_penalty=0.0,
    )
    model.fit()
    assert abs(model.coeff_est[-1]) > 1e-3  # sd.quality

    integrated = model.oos_metrics(test, id_col="id")
    mean_plugin = DiscreteChoiceModel.oos_metrics(
        model, test, id_col="id")

    assert np.isfinite(integrated["test_mae"])
    assert integrated["n_obs"] == test["id"].nunique()
    # A folded-normal coefficient with a non-zero width is not the same as
    # plugging its mean into one logit.
    assert any(abs(integrated["predicted_share"][a]
                   - mean_plugin["predicted_share"][a]) > 1e-4
               for a in integrated["predicted_share"])


def test_destination_predictor_logsums_are_not_none_for_ind_pred_prob():
    df = _quality_data(n_obs=40, seed=21)[["id", "alt", "choice", "time",
                                            "cost", "quality"]]
    names = ["time", "cost", "quality"]
    model = MultinomialLogit()
    model.setup(X=df[names].to_numpy(float), y=df["choice"].to_numpy(float),
                varnames=names, alts=df["alt"].to_numpy(),
                ids=df["id"].to_numpy(), isvars=[], transvars=[],
                fit_intercept=False, maxiter=100)
    model.fit()

    frame = df.rename(columns={"id": "trip_id", "alt": "dest_code",
                               "choice": "chosen"})
    predictor = DestinationPredictor(model, frame, names)
    logsums = predictor.compute_logsums()
    assert logsums is not None
    assert np.asarray(logsums).shape == (frame["trip_id"].nunique(),)


def test_destination_predictor_rejects_in_sample_random_parameter_frame():
    class _Fitted:
        # Five panels in-sample, but the supplied frame has seven trips.
        ind_pred_prob = np.full((5, 3), 1.0 / 3.0)

        def compute_probabilities(self, betas, X, avail):
            raise AssertionError("the in-sample branch should not fall through")

    rows = []
    for trip in range(7):
        for dest in range(3):
            rows.append(dict(trip_id=trip, dest_code=dest, chosen=int(dest == 0),
                             x=float(dest)))
    frame = pd.DataFrame(rows)

    predictor = DestinationPredictor(_Fitted(), frame, ["x"])
    with pytest.raises(ValueError, match="in-sample predictions"):
        predictor.compute_probabilities()
