"""Cross-implementation benchmark of the hybrid choice (ICLV) likelihood.

Apollo and Biogeme estimate the same integrated choice and latent variable
model as :class:`SearchLibrium.hybrid_choice.HybridChoiceModel`::

    structural:  eta = z' gamma + zeta,   zeta ~ N(0, 1)
    measurement: an ordinal item follows an ordered probit (or logit),
                 a continuous item follows N(alpha + lambda * eta, sigma^2)
    utility:     U_ij = x_ij' theta + beta_ij * eta + e_ij

The implementations differ only in how they normalise the latent scale.
Apollo and Biogeme anchor a loading (they fix one measurement coefficient and
one measurement scale); this estimator fixes ``Var(zeta) = 1`` and leaves every
loading and scale free.  Both are the same model, so a fixed parameter vector
must give the same likelihood.

These tests pin the kernel to Biogeme 3.3's expression library and to an exact
Gauss-Hermite integral of the same likelihood, so a change to the structural
term, the ordered-probability rule, the choice kernel or the draw average
cannot pass unnoticed.  Biogeme is optional (``pip install
'SearchLibrium[biogeme]'``): without it the parity tests skip and the
quadrature and normalisation tests still run.  The CI job for this file
installs Biogeme and fails on a skip, so the comparison cannot stop running
without anyone noticing.
"""
import math

import numpy as np
import pandas as pd
import pytest

from SearchLibrium.hybrid_choice import (HybridChoiceModel, _hybrid_components,
                                         _hybrid_negloglik)

N_CASES, N_ALTS = 40, 2

#: The parameter vector every test evaluates: eta = 0.4 z + zeta, the ordinal
#: item follows N(1.2 eta, 1) cut at (-0.8, 0.9), and V = -0.7 cost + 0.9 eta
#: enters the non-base alternative "b".
TRUTH = {"gamma_att_z": 0.4, "lambda_att_lik": 1.2, "tau_att_lik_1": -0.8,
         "tau_att_lik_2": 1.7, "beta_att_b": 0.9, "B_cost": -0.7, "ASC_b": 0.0}


def _data(seed=11):
    """Choice data with one ordinal indicator: cost, an ordered item, z."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(N_CASES)
    eta = 0.4 * z + rng.standard_normal(N_CASES)
    lik = np.digitize(1.2 * eta + rng.standard_normal(N_CASES),
                      (-0.8, 0.9)).astype(float)

    cost = rng.uniform(0.5, 5.0, size=(N_CASES, N_ALTS))
    V = -0.7 * cost + 0.9 * eta[:, None]
    chosen = (V + rng.gumbel(size=(N_CASES, N_ALTS))).argmax(axis=1)
    return {"z": z, "eta": eta, "lik": lik, "cost": cost, "chosen": chosen}


def _long_y(chosen):
    """One-hot chosen indicator in long format."""
    return np.eye(N_ALTS)[chosen].ravel()


def _model(data=None, ordinal=True, **overrides):
    """The benchmark hybrid model, with a fixed draw seed.

    ``ordinal`` picks the indicator: the three-category item ``lik`` or the
    continuous item ``item``.
    """
    data = _data() if data is None else data
    item = "lik" if ordinal else "item"
    spec = {"indicators": [item], "structural": ["z"]}
    if ordinal:
        spec.update(ordinal={item: 3}, distr="probit")

    model = HybridChoiceModel(_jax=False)
    kwargs = dict(
        X=data["cost"].reshape(-1, 1), varnames=["cost"], y=_long_y(data["chosen"]),
        alts=np.tile(["a", "b"], N_CASES), ids=np.repeat(np.arange(N_CASES), N_ALTS),
        latent_spec={"att": spec}, choice_lvs=["att"],
        case_ids=np.arange(N_CASES), case_frame={"z": data["z"], item: data[item]},
        fit_intercept=True, n_draws=8, draw_seed=0,
    )
    kwargs.update(overrides)
    model.setup(**kwargs)
    return model


def _vector(model, values):
    """The parameter vector named by ``values``, zero elsewhere."""
    names = [str(n) for n in model.coeff_names]
    x = np.zeros(len(names))
    for name, value in values.items():
        x[names.index(name)] = value
    return x


def _params(model, scale=1.0):
    """The fixed parameter vector, optionally rescaled by ``scale``.

    ``eta -> c * eta`` keeps ``lambda * eta`` and ``beta * eta`` unchanged
    when ``lambda`` and ``beta`` are divided by ``c`` and ``gamma`` is
    multiplied by ``c`` (the structural disturbance scales with ``eta``).
    The thresholds and the intercepts stay put.
    """
    values = dict(TRUTH)
    if scale != 1.0:
        for name, value in values.items():
            if name.startswith("gamma_"):
                values[name] = value * scale
            elif name.startswith(("beta_", "lambda_")):
                values[name] = value / scale
    return _vector(model, values)


def _ours(model, x):
    """Full-information log-likelihood at ``x``, on the model's own draws."""
    return -float(_hybrid_negloglik(x, model._blocks, model._layout, np))


# ----------------------------------------------------------------------
# Biogeme 3.3 evaluates the same likelihood
# ----------------------------------------------------------------------
def _biogeme_total(model, data, base_shift=0.0):
    """Total log-likelihood of the benchmark model, computed by Biogeme.

    The latent draws go into the database as columns, so both implementations
    average over exactly the same draws.  ``base_shift`` adds ``k * eta`` to
    both alternatives, which is what a loading on the base alternative does:
    only the difference between the loadings enters the logit, so the
    likelihood must not move.  This package normalises that loading to zero.
    """
    bdb = pytest.importorskip("biogeme.database")
    bex = pytest.importorskip("biogeme.expressions")
    bmodels = pytest.importorskip("biogeme.models")
    calculator = pytest.importorskip("biogeme.jax_calculator")

    zeta = model._blocks["zeta"]
    draws = zeta.shape[0]
    tau_1 = TRUTH["tau_att_lik_1"]
    tau_2 = tau_1 + TRUTH["tau_att_lik_2"]

    columns = {"cost_a": data["cost"][:, 0], "cost_b": data["cost"][:, 1],
               "choice": data["chosen"].astype(float), "lik": data["lik"]}
    for r in range(draws):
        columns["eta_%d" % r] = TRUTH["gamma_att_z"] * data["z"] + zeta[r, 0]
    database = bdb.Database("hybrid_benchmark", pd.DataFrame(columns))

    betas = {"B_cost": TRUTH["B_cost"], "ASC_b": TRUTH["ASC_b"],
             "beta_att_b": TRUTH["beta_att_b"],
             "lambda_att_lik": TRUTH["lambda_att_lik"],
             "tau_1": tau_1, "tau_2": tau_2}
    bc = bex.Beta("B_cost", betas["B_cost"], None, None, 0)
    asc_b = bex.Beta("ASC_b", betas["ASC_b"], None, None, 0)
    beta_b = bex.Beta("beta_att_b", betas["beta_att_b"], None, None, 0)
    lam = bex.Beta("lambda_att_lik", betas["lambda_att_lik"], None, None, 0)
    tau_expr = [bex.Beta("tau_1", tau_1, None, None, 0),
                bex.Beta("tau_2", tau_2, None, None, 0)]
    choice = bex.Variable("choice")
    item = bex.Variable("lik")
    cost_a = bex.Variable("cost_a")
    cost_b = bex.Variable("cost_b")

    per_draw = []
    for r in range(draws):
        eta_r = bex.Variable("eta_%d" % r)
        load_a = bex.Numeric(base_shift) * eta_r
        load_b = bex.Numeric(TRUTH["beta_att_b"] + base_shift) * eta_r
        V = {0: bc * cost_a + load_a, 1: bc * cost_b + asc_b + load_b}
        p_choice = bmodels.logit(V, {0: 1, 1: 1}, choice)
        probs = bmodels.ordered_probit_from_thresholds(
            lam * eta_r, 1.0, [0, 1, 2], tau_expr)
        p_item = sum((item == k) * probs[k] for k in (0, 1, 2))
        per_draw.append(p_choice * p_item)

    mean_over_draws = bex.MultipleSum(dict(enumerate(per_draw))) / float(draws)
    rows = calculator.get_value_c(bex.log(mean_over_draws), numerically_safe=True,
                                  use_jit=False, database=database, betas=betas,
                                  number_of_draws=1)
    return float(np.sum(np.asarray(rows, dtype=float)))


def test_joint_likelihood_matches_biogeme():
    """The full-information likelihood equals Biogeme's, draw by draw."""
    data = _data()
    model = _model(data)
    ours = _ours(model, _params(model))
    theirs = _biogeme_total(model, data)

    assert ours == pytest.approx(theirs, abs=1e-9)
    # Only the loading *difference* matters, so Apollo's habit of estimating a
    # loading on the base alternative as well gives the same likelihood.  This
    # package fixes that loading at zero.
    for shift in (0.7, -1.3):
        assert _biogeme_total(model, data, base_shift=shift) == pytest.approx(
            theirs, abs=1e-9)


def test_gaussian_measurement_matches_biogeme_normal_density():
    """A continuous indicator uses Biogeme's normal density, scaled by sigma."""
    bdb = pytest.importorskip("biogeme.database")
    bex = pytest.importorskip("biogeme.expressions")
    dist = pytest.importorskip("biogeme.distributions")
    calculator = pytest.importorskip("biogeme.jax_calculator")

    data = _data()
    data["item"] = (1.0 + 1.1 * data["eta"]
                    + 0.7 * np.random.default_rng(5).standard_normal(N_CASES))
    model = _model(data, ordinal=False, n_draws=6)
    theta = {"gamma_att_z": 0.4, "alpha_att_item": 1.0, "lambda_att_item": 1.1,
             "sigma_att_item": math.log(0.7)}
    x = _vector(model, theta)

    # the item is the only indicator, so the whole sum belongs to it
    log_meas, _ = _hybrid_components(x, model._blocks, model._layout, np)
    ours = float(log_meas.sum())

    zeta = model._blocks["zeta"]
    columns = {"item": data["item"]}
    for r in range(zeta.shape[0]):
        columns["eta_%d" % r] = theta["gamma_att_z"] * data["z"] + zeta[r, 0]
    database = bdb.Database("hybrid_gaussian", pd.DataFrame(columns))
    alpha = bex.Beta("alpha_att_item", theta["alpha_att_item"], None, None, 0)
    lam = bex.Beta("lambda_att_item", theta["lambda_att_item"], None, None, 0)
    log_sigma = bex.Beta("sigma_att_item", theta["sigma_att_item"], None, None, 0)
    theirs = 0.0
    for r in range(zeta.shape[0]):
        mu = alpha + lam * bex.Variable("eta_%d" % r)
        density = dist.normal_logpdf(bex.Variable("item"), mu, bex.exp(log_sigma))
        rows = calculator.get_value_c(density, numerically_safe=True, use_jit=False,
                                      database=database, betas=theta,
                                      number_of_draws=1)
        theirs += float(np.sum(np.asarray(rows, dtype=float)))

    assert ours == pytest.approx(theirs, abs=1e-9)


# ----------------------------------------------------------------------
# the simulation targets the exact integral
# ----------------------------------------------------------------------
def _exact_loglik(data, nodes=160):
    """Integrate the latent variable out exactly with Gauss-Hermite nodes."""
    from scipy.special import ndtr

    tau = (TRUTH["tau_att_lik_1"], TRUTH["tau_att_lik_1"] + TRUTH["tau_att_lik_2"])
    grid, weights = np.polynomial.hermite.hermgauss(nodes)
    weights = weights / math.sqrt(math.pi)            # E[f(zeta)], zeta ~ N(0, 1)
    zeta = math.sqrt(2.0) * grid

    total = 0.0
    for i in range(N_CASES):
        eta = TRUTH["gamma_att_z"] * data["z"][i] + zeta
        v_a = np.full(nodes, TRUTH["B_cost"] * data["cost"][i, 0])
        v_b = (TRUTH["B_cost"] * data["cost"][i, 1] + TRUTH["ASC_b"]
               + TRUTH["beta_att_b"] * eta)
        e_a, e_b = np.exp(v_a), np.exp(v_b)
        p_chosen = e_a if data["chosen"][i] == 0 else e_b
        p_choice = p_chosen / (e_a + e_b)
        predictor = TRUTH["lambda_att_lik"] * eta
        cuts = ndtr(np.array(tau)[None, :] - predictor[:, None])
        p_item = np.column_stack([cuts[:, 0], cuts[:, 1] - cuts[:, 0],
                                  1.0 - cuts[:, 1]])[:, int(data["lik"][i])]
        total += math.log(float(np.sum(weights * p_choice * p_item)))
    return total


@pytest.mark.slow
def test_simulated_likelihood_matches_the_exact_integral():
    """The draw average converges on the exact integrated likelihood."""
    data = _data()
    exact = _exact_loglik(data)

    dense = _model(data, n_draws=1024)
    assert _ours(dense, _params(dense)) == pytest.approx(exact, abs=0.05)

    # A handful of draws is a coarser answer, and the gap must show: the test
    # would pass trivially if the draws were ignored.
    coarse = _model(data, n_draws=4)
    assert abs(_ours(coarse, _params(coarse)) - exact) > 1e-3


def test_scale_normalisation_leaves_the_likelihood_unchanged():
    """Var(zeta) = 1 anchors the scale, exactly as a fixed loading does."""
    model = _model()
    base = _ours(model, _params(model))
    for scale in (0.5, 2.5):
        blocks = dict(model._blocks)
        blocks["zeta"] = model._blocks["zeta"] * scale
        rescaled = -float(_hybrid_negloglik(_params(model, scale), blocks,
                                            model._layout, np))
        assert rescaled == pytest.approx(base, abs=1e-9)

    # The latent draws are still the standard normal of the seed, paired with
    # their mirror image: the scale lives in the loadings, not in the draws.
    zeta = model._blocks["zeta"]
    half = zeta.shape[0] // 2
    np.testing.assert_allclose(zeta[half:], -zeta[:half])
    np.testing.assert_allclose(
        zeta[:half], np.random.default_rng(0).standard_normal((half, zeta.shape[1])))
