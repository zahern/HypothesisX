"""Hybrid choice (ICLV) estimator: structural equations inside the choice model."""
import numpy as np
import pytest

from SearchLibrium.hybrid_choice import (HybridChoiceModel, _hybrid_components,
                                         ordinal_probabilities)


def _iclv_data(n=500, j=3, seed=7):
    """Synthetic ICLV data with a known structural equation.

    eta = 0.5 * z + zeta,  zeta ~ N(0, 1)
    I1 = 1.0 + 1.0 * eta + 0.6 * e
    I2 = -0.5 + 0.8 * eta + 0.6 * e
    U_ij = -0.8 * cost_ij + beta_j * eta_i + ASC_j + gumbel
    with beta = (bike 0.0, bus 0.6, car 1.2) relative to the base alt
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    eta = 0.5 * z + rng.standard_normal(n)
    i1 = 1.0 + 1.0 * eta + 0.6 * rng.standard_normal(n)
    i2 = -0.5 + 0.8 * eta + 0.6 * rng.standard_normal(n)

    # rows are car, bus, bike; the kernel sorts alternatives as bike (base),
    # bus, car -- so give bike 0.0, bus 0.6 and car 1.2 relative to the base.
    alts = np.array(["car", "bus", "bike"])
    cost = rng.uniform(0.5, 5.0, size=(n, j))
    asc = np.array([0.0, -0.4, -0.9])
    lv_loadings = np.array([1.2, 0.6, 0.0])
    V = -0.8 * cost + lv_loadings[None, :] * eta[:, None] + asc[None, :]
    V = V + rng.gumbel(size=(n, j))
    chosen = V.argmax(axis=1)

    ids = np.repeat(np.arange(n), j)
    alt_rows = np.tile(alts, n)
    y = np.zeros(n * j)
    y[np.arange(n) * j + chosen] = 1.0
    X = cost.reshape(-1, 1)

    case_frame = {"z": z, "i1": i1, "i2": i2}
    return X, y, ids, alt_rows, case_frame, {"eta": eta, "z": z}


def _configured(_jax=None, **overrides):
    X, y, ids, alts, case_frame, truth = _iclv_data()
    model = HybridChoiceModel(_jax=_jax)
    kwargs = dict(
        X=X, y=y, varnames=["cost"], alts=alts, ids=ids,
        latent_spec={"att": {"indicators": ["i1", "i2"], "structural": ["z"]}},
        choice_lvs=["att"],
        case_ids=np.unique(ids), case_frame=case_frame,
        fit_intercept=True, n_draws=48, draw_seed=0, maxiter=400,
        ftol=1e-9, gtol=1e-6,
    )
    kwargs.update(overrides)
    model.setup(**kwargs)
    return model, truth


def _fit(_jax=None, **overrides):
    model, truth = _configured(_jax, **overrides)
    model.fit()
    return model, truth


def _coef(model, name):
    names = [str(n) for n in model.coeff_names]
    return float(np.asarray(model.coeff_est)[names.index(name)])


def test_hybrid_choice_recovers_structural_and_measurement_equations():
    model, _ = _fit(_jax=False)

    assert model.converged
    assert np.isfinite(model.loglik) and np.isfinite(model.bic)
    assert np.asarray(model.pred_prob).shape == (3,)
    assert np.isclose(np.sum(model.pred_prob), 1.0, atol=1e-6)

    names = [str(n) for n in model.coeff_names]
    for expected in ("gamma_att_z", "alpha_att_i1",
                     "alpha_att_i2", "lambda_att_i1", "lambda_att_i2",
                     "sigma_att_i1", "sigma_att_i2", "beta_att_car",
                     "beta_att_bus", "B_cost"):
        assert expected in names, f"missing coefficient {expected}"

    # structural equation: eta = 0.5 z + zeta
    assert abs(_coef(model, "gamma_att_z") - 0.5) < 0.25
    # measurement loadings: 1.0 and 0.8
    assert abs(_coef(model, "lambda_att_i1") - 1.0) < 0.35
    assert abs(_coef(model, "lambda_att_i2") - 0.8) < 0.35
    # measurement error sd: 0.6
    assert abs(np.exp(_coef(model, "sigma_att_i1")) - 0.6) < 0.20
    # latent variable in utility, relative to the base (bike) alternative
    assert abs(_coef(model, "beta_att_car") - 1.2) < 0.55
    assert abs(_coef(model, "beta_att_bus") - 0.6) < 0.55
    assert abs(_coef(model, "B_cost") + 0.8) < 0.30
    # standard errors are real numbers, not the singularity fallback
    assert np.all(np.isfinite(model.stderr))
    assert np.any(np.abs(model.stderr) > 1e-6)


def test_hybrid_choice_reports_posterior_latent_scores():
    model, truth = _fit(_jax=False, maxiter=120)
    scores = model.latent_scores["att"]
    assert scores.shape == (500,)
    assert np.isfinite(scores).all()
    # structural equation should track the true latent variable
    assert np.corrcoef(scores, truth["z"])[0, 1] > 0.4


def test_jax_path_matches_numpy_likelihood_and_gradient():
    pytest.importorskip("jax")
    model, _ = _fit(_jax=False, maxiter=80)
    x = np.asarray(model._x_fit, dtype=float)

    jmodel, _ = _configured(_jax=True)
    f_np = model._numpy_objective()
    f_jax, grad_jax, _ = jmodel._jax_objective()

    np.testing.assert_allclose(f_jax(x), f_np(x), rtol=0, atol=1e-6)

    g = np.asarray(grad_jax(x), dtype=float)
    eps = 1e-6
    g_fd = np.empty_like(g)
    for i in range(g.size):
        step = np.zeros_like(g)
        step[i] = eps
        g_fd[i] = (f_np(x + step) - f_np(x - step)) / (2 * eps)
    np.testing.assert_allclose(g, g_fd, rtol=1e-4, atol=1e-4)


def test_hybrid_choice_requires_indicator_and_choice_lv():
    X, y, ids, alts, case_frame, _ = _iclv_data(n=60)
    base = dict(X=X, y=y, varnames=["cost"], alts=alts, ids=ids,
                case_ids=np.unique(ids), case_frame=case_frame,
                fit_intercept=True)
    for spec, lvs in (
        ({"att": {"indicators": [], "structural": ["z"]}}, ["att"]),
        ({"att": {"indicators": ["i1"], "structural": []}}, []),
        ({"att": {"indicators": ["i1"], "structural": []}}, ["nope"]),
    ):
        try:
            HybridChoiceModel(_jax=False).setup(
                latent_spec=spec, choice_lvs=lvs, **base)
        except ValueError:
            continue
        raise AssertionError("invalid hybrid specification should raise")


# --- Stage 3: identified ordinal latent measurement -------------------
def _ordinal_fixture(n=300, seed=11):
    """Binary choice plus one 3-category ordered-logit indicator.

    eta = 0.4 * z + zeta,  zeta ~ N(0, 1)
    lik = k  iff  tau[k-1] < 1.2 * eta + logistic <= tau[k],  tau = (-0.8, 0.9)
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    eta = 0.4 * z + rng.standard_normal(n)
    lam, tau = 1.2, np.array([-0.8, 0.9])
    lik = np.digitize(lam * eta + rng.logistic(size=n), tau).astype(float)

    j = 2
    alts = np.array(["a", "b"])
    cost = rng.uniform(0.5, 5.0, size=(n, j))
    V = -0.7 * cost + 0.9 * eta[:, None]
    chosen = (V + rng.gumbel(size=(n, j))).argmax(axis=1)
    ids = np.repeat(np.arange(n), j)
    y = np.zeros(n * j)
    y[np.arange(n) * j + chosen] = 1.0
    frame = {"z": z, "lik": lik}
    return (cost.reshape(-1, 1), y, ids, np.tile(alts, n), frame,
            {"eta": eta, "tau": tau, "lam": lam})


def _ordinal_model(**overrides):
    X, y, ids, alts, frame, truth = _ordinal_fixture()
    model = HybridChoiceModel(_jax=False)
    kwargs = dict(
        X=X, y=y, varnames=["cost"], alts=alts, ids=ids,
        latent_spec={"att": {"indicators": ["lik"], "structural": ["z"],
                             "ordinal": {"lik": 3}}},
        choice_lvs=["att"], case_ids=np.unique(ids), case_frame=frame,
        fit_intercept=True, n_draws=8, draw_seed=0, maxiter=60,
    )
    kwargs.update(overrides)
    model.setup(**kwargs)
    return model, truth


def test_ordinal_probabilities_match_hand_calculation():
    """Three categories at known parameters, by hand."""
    # tau = (-1, 1) with a standard-logistic error:
    # p0 = 1/(1+e), p1 = (1 - 1/(1+e)) - 1/(1+e) = 1 - 2/(1+e), p2 = p0
    e = 1.0 / (1.0 + np.exp(1.0))
    p = ordinal_probabilities(0.0, [-1.0, 1.0], "logit")
    np.testing.assert_allclose(p, [e, 1.0 - 2.0 * e, e], rtol=0, atol=1e-12)
    assert np.isclose(p.sum(), 1.0, atol=1e-12)

    # eta = 1.5 shifts both cuts down by 1.5
    e25 = 1.0 / (1.0 + np.exp(2.5))
    e05 = 1.0 / (1.0 + np.exp(0.5))
    p = ordinal_probabilities(1.5, [-1.0, 1.0], "logit")
    np.testing.assert_allclose(
        p, [e25, e05 - e25, 1.0 - e05], rtol=0, atol=1e-12)

    # probit link: Phi(-1), Phi(1) - Phi(-1), 1 - Phi(1)
    from scipy.stats import norm
    pq = ordinal_probabilities(0.0, [-1.0, 1.0], "probit")
    np.testing.assert_allclose(
        pq, [norm.cdf(-1.0), norm.cdf(1.0) - norm.cdf(-1.0),
             norm.cdf(-1.0)], rtol=0, atol=1e-12)


def test_ordinal_measurement_branch_matches_hand_loglik():
    model, truth = _ordinal_model()
    names = [str(n) for n in model.coeff_names]
    x = np.zeros(len(names))
    x[names.index("gamma_att_z")] = 0.4
    x[names.index("lambda_att_lik")] = 1.2
    x[names.index("tau_att_lik_1")] = -0.8   # level of tau_1
    x[names.index("tau_att_lik_2")] = 1.7    # gap -> tau_2 = 0.9
    x[names.index("B_cost")] = -0.7
    for k, name in enumerate(names):
        if name.startswith("beta_att_"):
            x[k] = 0.9

    log_meas, _ = _hybrid_components(x, model._blocks, model._layout, np)

    eta = (0.4 * model._blocks["Z"][:, 0][:, None]
           + model._blocks["zeta"][None, :, 0])
    p = ordinal_probabilities(1.2 * eta, truth["tau"], "logit")
    obs = model._blocks["ind"][:, 0].astype(int)
    picked = np.take_along_axis(p, obs[:, None, None], axis=2)[:, :, 0]
    np.testing.assert_allclose(log_meas, np.log(picked), rtol=0, atol=1e-12)


def test_ordinal_measurement_is_identified():
    model, _ = _ordinal_model()
    names = [str(n) for n in model.coeff_names]
    assert "lambda_att_lik" in names
    assert "tau_att_lik_1" in names and "tau_att_lik_2" in names
    # tau carries the item location, so the item has no free intercept, and
    # the error scale is one, so lambda is identified against Var(zeta) = 1
    assert not any(n.startswith("alpha_att_lik") for n in names)
    assert not any(n.startswith("sigma_att_") for n in names)
    # zeta is drawn standard normal: one draw per latent variable
    assert model._blocks["zeta"].shape == (8, 1)


def test_hybrid_choice_mixes_gaussian_and_ordinal_indicators():
    X, y, ids, alts, frame, _ = _ordinal_fixture()
    frame = dict(frame)
    frame["gauss"] = np.random.default_rng(0).standard_normal(len(frame["z"]))
    model = HybridChoiceModel(_jax=False)
    model.setup(
        X=X, y=y, varnames=["cost"], alts=alts, ids=ids,
        latent_spec={"att": {"indicators": ["lik", "gauss"],
                             "structural": ["z"], "ordinal": {"lik": 3}}},
        choice_lvs=["att"], case_ids=np.unique(ids), case_frame=frame,
        fit_intercept=True, n_draws=8, draw_seed=0)
    names = [str(n) for n in model.coeff_names]
    assert "alpha_att_gauss" in names and "sigma_att_gauss" in names
    assert not any(n.startswith("alpha_att_lik") for n in names)
    log_meas, _ = _hybrid_components(np.asarray(model._x0, dtype=float),
                                     model._blocks, model._layout, np)
    assert np.isfinite(log_meas).all()


def test_ordered_logit_shares_the_threshold_rule():
    from SearchLibrium.ordered_logit import (OrderedLogit,
                                             thresholds_from_increments)

    np.testing.assert_allclose(thresholds_from_increments([-0.8, 1.7]),
                               [-0.8, 0.9])
    # a negative gap is clipped at zero, so the thresholds never cross
    np.testing.assert_allclose(thresholds_from_increments([0.5, -2.0, 1.0]),
                               [0.5, 0.5, 1.5])

    X = np.column_stack([np.ones(20), np.linspace(-1.0, 1.0, 20)])
    orl = OrderedLogit(X=X, y=np.zeros(20, dtype=int), J=3, distr="logit",
                       varnames=["a", "b"])
    np.testing.assert_allclose(orl.get_thresholds(np.array([0.3, 0.2, -0.8, 1.7])),
                               [-0.8, 0.9])


def test_ordinal_indicator_must_be_coded_from_zero():
    X, y, ids, alts, frame, _ = _ordinal_fixture()
    frame = dict(frame)
    frame["lik"] = frame["lik"] + 1.0          # 1-based Likert coding
    with pytest.raises(ValueError, match=r"0\.\.2"):
        _ordinal_model(X=X, y=y, ids=ids, alts=alts, case_frame=frame,
                       case_ids=np.unique(ids))


def test_ordinal_spec_rejects_bad_entries():
    with pytest.raises(ValueError, match="not in its indicator list"):
        _ordinal_model(latent_spec={"att": {"indicators": ["lik"],
                                             "structural": ["z"],
                                             "ordinal": {"other": 3}}})
    with pytest.raises(ValueError, match="at least 2 categories"):
        _ordinal_model(latent_spec={"att": {"indicators": ["lik"],
                                             "structural": ["z"],
                                             "ordinal": {"lik": 1}}})


def test_ordinal_measurement_fits_ordered_thresholds():
    model, _ = _ordinal_model(maxiter=200, n_draws=16)
    model.fit()
    tau1 = _coef(model, "tau_att_lik_1")
    tau2 = tau1 + _coef(model, "tau_att_lik_2")
    assert tau2 > tau1
    assert _coef(model, "lambda_att_lik") > 0.3
    assert np.isfinite(model.loglik) and np.isfinite(model.joint_loglik)
    assert np.isfinite(np.asarray(model.latent_scores["att"])).all()
