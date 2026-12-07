"""Hybrid choice (ICLV) estimator: structural equations inside the choice model."""
import numpy as np
import pytest

from SearchLibrium.hybrid_choice import HybridChoiceModel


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
