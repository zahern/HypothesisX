"""Correlated random coefficients on an individual-specific variable.

A base-name random key expands into one design column per non-base
alternative (``alone.bike``, ``alone.micro``). ``correlated_vars=['alone']``
must mark every expanded column as correlated; otherwise the Cholesky block
size and the coefficient layout disagree and the first objective evaluation
raises ``IndexError``.
"""

import os

os.environ.setdefault("SL_QUIET", "1")

import numpy as np
import pytest
from scipy.optimize import check_grad

from SearchLibrium import MixedLogit

ALTS = ["walk", "bike", "micro"]


def _data(n=400, seed=11):
    rng = np.random.default_rng(seed)
    alone = rng.integers(0, 2, n).astype(float)
    male = rng.integers(0, 2, n).astype(float)
    u_bike = -0.5 + 0.8 * alone - 0.3 * male + rng.gumbel(size=n)
    u_micro = -0.8 - 1.0 * alone + 0.5 * male + rng.gumbel(size=n)
    u_walk = rng.gumbel(size=n)
    choice = np.argmax(np.column_stack([u_walk, u_bike, u_micro]), axis=1)
    X = np.column_stack([np.repeat(alone, 3), np.repeat(male, 3)])
    y = np.zeros(n * 3, dtype=int)
    y[np.arange(n) * 3 + choice] = 1
    return X, y, np.tile(ALTS, n), np.repeat(np.arange(n), 3)


def _fit(correlated_vars, n_draws=64, maxiter=40):
    X, y, alts, ids = _data()
    m = MixedLogit()
    m.setup(X=X, y=y, varnames=["alone", "male"], alts=alts,
            isvars=["alone", "male"], randvars={"alone": "n"},
            panels=ids, base_alt="walk", correlated_vars=correlated_vars,
            n_draws=n_draws, maxiter=maxiter, mnl_init=True,
            reg_penalty=0.0, l1_penalty=0.0, sd_penalty=0.0)
    m.fit()
    return m


def test_base_name_correlated_random_isvar_fits():
    m = _fit(["alone"])

    # Both expanded columns are random and both belong to the correlation set.
    assert (m.Kr, m.Kchol, m.Kbw, m.correlationLength) == (2, 3, 0, 2)
    assert m.rv_corr_local == [0, 1]
    assert m.rv_indep_local == []
    assert [str(n) for n in m.Xnames] == [
        "male.bike", "male.micro",
        "alone.bike", "alone.micro",
        "chol.alone.bike.alone.bike",
        "chol.alone.micro.alone.bike",
        "chol.alone.micro.alone.micro",
    ]
    assert not any(str(n).startswith("sd.") for n in m.Xnames)

    # The fit completes with one coefficient per name and a finite objective.
    assert len(m.coeff_names) == len(m.coeff_est) == 7
    assert np.all(np.isfinite(m.coeff_est))
    assert np.isfinite(m.loglik)


def test_correlated_chol_gradient_matches_objective():
    """The position-based Cholesky layout must match the analytic gradient."""
    X, y, alts, ids = _data(n=120)
    m = MixedLogit()
    m.setup(X=X, y=y, varnames=["alone", "male"], alts=alts,
            isvars=["alone", "male"], randvars={"alone": "n"},
            panels=ids, base_alt="walk", correlated_vars=["alone"],
            n_draws=64, mnl_init=False, maxiter=5,
            reg_penalty=0.0, l1_penalty=0.0, sd_penalty=0.0)
    m.draws, m.drawstrans = m.generate_draws(m.N, m.n_draws, m.halton)
    betas = np.array([0.25, -0.35, 0.15, -0.10, 0.55, -0.20, 0.40])

    def f(b):
        return float(m._get_loglik_gradient(np.asarray(b, dtype=float))[0])

    def g(b):
        return np.asarray(m._get_loglik_gradient(np.asarray(b, dtype=float))[1],
                          dtype=float)

    assert check_grad(f, g, betas) < 1e-4

    analytic = g(betas)
    eps = 1e-6
    for i in range(len(betas)):
        step = np.zeros_like(betas)
        step[i] = eps
        central = (f(betas + step) - f(betas - step)) / (2 * eps)
        assert analytic[i] == pytest.approx(central, abs=1e-4)


def test_single_alternative_correlated_key_sets_up_and_fits():
    # Non-prefix column: the correlated entry is index 1, not index 0, so an
    # engine that assumes "correlated first" estimates a different model.
    m = _fit(["alone.micro"])

    assert (m.Kr, m.Kchol, m.Kbw, m.correlationLength) == (2, 1, 1, 1)
    assert m.rv_corr_local == [1]
    assert m.rv_indep_local == [0]
    names = [str(n) for n in m.Xnames]
    assert "chol.alone.micro.alone.micro" in names
    assert "sd.alone.bike" in names
    assert len(m.coeff_names) == len(m.coeff_est) == 6
    assert np.all(np.isfinite(m.coeff_est))
    assert np.isfinite(m.loglik)


def test_correlated_vars_true_correlates_all_randoms():
    m = _fit(True, n_draws=32, maxiter=20)
    assert (m.Kr, m.Kchol, m.Kbw, m.correlationLength) == (2, 3, 0, 2)
    assert m.rv_corr_local == [0, 1]
    assert m.rv_indep_local == []
    assert np.isfinite(m.loglik)


def _setup(correlated_vars, jax_backend=None, n=120, n_draws=32, dist="n"):
    X, y, alts, ids = _data(n=n)
    m = MixedLogit(_jax=jax_backend)
    m.setup(X=X, y=y, varnames=["alone", "male"], alts=alts,
            isvars=["alone", "male"], randvars={"alone": dist},
            panels=ids, base_alt="walk", correlated_vars=correlated_vars,
            n_draws=n_draws, mnl_init=False, maxiter=5,
            reg_penalty=0.0, l1_penalty=0.0, sd_penalty=0.0)
    m.draws, m.drawstrans = m.generate_draws(m.N, m.n_draws, m.halton)
    return m


def test_partial_correlation_jax_matches_numpy():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    m_np = _setup(["alone.micro"], jax_backend=False)
    m_jax = _setup(["alone.micro"], jax_backend=True)
    assert np.allclose(m_np.draws, np.asarray(m_jax.draws))

    # [Bf | Br_b | chol | Br_w] with the correlated column at index 1.
    betas = np.array([0.25, -0.35, 0.15, -0.10, 0.55, 0.40])
    y_np = np.asarray(m_np.y)
    if y_np.ndim > 3:
        y_np = y_np[..., 0]
    ll_np = float(m_np._get_loglik_gradient(betas)[0])
    ll_jax = float(m_np._jax_mxl_negloglik(
        jnp.asarray(betas), jnp.asarray(m_np.X), jnp.asarray(y_np),
        jnp.asarray(m_np.panel_info), jnp.asarray(m_np.draws),
        m_np.fxidx, m_np.rvidx, m_np.Kf, m_np.Kr, m_np.Kchol, m_np.Kbw,
        m_np.rvdist, m_np.correlationLength,
        **m_np._jax_negloglik_extra_kwargs()))
    assert ll_jax == pytest.approx(ll_np, rel=1e-6, abs=1e-6)


def _objective_betas(m):
    """Deterministic beta vector for a model's [Bf | Br_b | chol | Br_w] layout."""
    betas = np.zeros(m.Kf + m.Kr + m.Kchol + m.Kbw)
    betas[:2] = [0.25, -0.35]
    betas[2:4] = [0.15, -0.10]
    pos = 4
    if m.Kchol:
        betas[pos:pos + m.Kchol] = [0.55, 0.20, 0.40][:m.Kchol]
        pos += m.Kchol
    if m.Kbw:
        betas[pos:pos + m.Kbw] = 0.40
    return betas


def _jax_objective(m, betas):
    import jax.numpy as jnp

    y_np = np.asarray(m.y)
    if y_np.ndim > 3:
        y_np = y_np[..., 0]
    return float(m._jax_mxl_negloglik(
        jnp.asarray(betas), jnp.asarray(m.X), jnp.asarray(y_np),
        jnp.asarray(m.panel_info), jnp.asarray(m.draws),
        m.fxidx, m.rvidx, m.Kf, m.Kr, m.Kchol, m.Kbw,
        m.rvdist, m.correlationLength,
        **m._jax_negloglik_extra_kwargs()))


@pytest.mark.parametrize("correlated", [None, ["alone"], ["alone.micro"], True])
def test_uniform_draws_jax_matches_numpy(correlated):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)

    m_np = _setup(correlated, jax_backend=False, dist="u")
    m_jax = _setup(correlated, jax_backend=True, dist="u")
    assert np.allclose(m_np.draws, np.asarray(m_jax.draws))

    betas = _objective_betas(m_np)
    ll_np = float(m_np._get_loglik_gradient(betas)[0])
    assert _jax_objective(m_np, betas) == pytest.approx(ll_np, rel=1e-6, abs=1e-6)


def _continuous_data(n_people=400, periods=4, seed=21):
    """Balanced panel with alternative-varying continuous covariates.

    True person-level coefficients are b1 = 0.8 + 1.0*u1 and
    b2 = -0.6 + 0.6*u1 + 0.9*u2 with u1, u2 ~ U(-1, 1); the Cholesky
    off-diagonal (0.6) and correlation (~0.55) are well identified.
    """
    rng = np.random.default_rng(seed)
    j = len(ALTS)
    n_sit = n_people * periods
    x1 = rng.normal(size=(n_sit, j))
    x2 = rng.normal(size=(n_sit, j))
    u1 = rng.uniform(-1, 1, n_people)
    u2 = rng.uniform(-1, 1, n_people)
    b1 = np.repeat(0.8 + 1.0 * u1, periods)
    b2 = np.repeat(-0.6 + 0.6 * u1 + 0.9 * u2, periods)
    utility = b1[:, None] * x1 + b2[:, None] * x2 + rng.gumbel(size=(n_sit, j))
    choice = np.argmax(utility, axis=1)
    X = np.column_stack([x1.ravel(), x2.ravel()])
    y = np.zeros(n_sit * j, dtype=int)
    y[np.arange(n_sit) * j + choice] = 1
    ids = np.repeat(np.arange(n_sit), j)
    panels = np.repeat(np.arange(n_people), periods * j)
    return X, y, np.tile(ALTS, n_sit), ids, panels


def test_correlated_uniform_fit_parity(monkeypatch):
    """Both starts reach one likelihood on NumPy and JAX."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)

    X, y, alts, ids, panels = _continuous_data()
    starts = [np.array([0.5, -0.4, 0.8, 0.1, 0.6]),
              np.array([-0.2, 0.3, 0.3, -0.2, 0.4])]
    assert not np.allclose(starts[0], starts[1])
    jax_results = []
    original = MixedLogit.optimize_jax

    def spy(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        jax_results.append(result)
        return result

    monkeypatch.setattr(MixedLogit, "optimize_jax", spy)

    def fit(engine, start):
        m = MixedLogit(_jax=(engine == "jax"))
        m.setup(X=X, y=y, varnames=["x1", "x2"], alts=alts,
                randvars={"x1": "u", "x2": "u"}, ids=ids, panels=panels,
                base_alt="walk", correlated_vars=True,
                n_draws=64, halton=True, draw_seed=123, mnl_init=False,
                init_coeff=start, maxiter=100, method="slsqp",
                reg_penalty=0.0, l1_penalty=0.0, sd_penalty=0.0,
                return_hess=(engine == "scipy"), engine=engine)
        m.fit()
        return m

    fits = [(start, fit("scipy", start), fit("jax", start))
            for start in starts]

    # One JAX optimizer result per start; a None result would make fit()
    # silently fall back to SciPy.
    assert len(jax_results) == len(starts)
    likelihoods = []
    for (start, m_np, m_jax), jax_result in zip(fits, jax_results):
        assert jax_result is not None
        assert np.allclose(np.asarray(jax_result.x),
                           np.asarray(m_jax.coeff_est),
                           rtol=1e-8, atol=1e-8)
        assert m_np.converged and m_jax.converged
        assert np.allclose(np.asarray(m_np.init_coeff), start)
        assert np.allclose(np.asarray(m_jax.init_coeff), start)
        assert (m_np.N, m_np.P) == (400, 4)
        assert m_np.panel_info.shape == (400, 4)
        assert (m_np.Kr, m_np.Kchol, m_np.Kbw) == (2, 3, 0)

        # coeff_est = [mean1, mean2, L11, L21, L22]. The panel DGP identifies
        # the off-diagonal: positive and >2 SE from zero, with a fitted
        # correlation strictly inside the unit interval.
        c = np.asarray(m_np.coeff_est)
        assert float(c[3]) > 2.0 * float(m_np.stderr[3])
        chol = np.array([[c[2], 0.0], [c[3], c[4]]])
        cov = chol @ chol.T
        corr = float(cov[1, 0] / np.sqrt(cov[0, 0] * cov[1, 1]))
        assert 0.3 < corr < 0.8

        assert np.array_equal(m_np.draws, np.asarray(m_jax.draws))
        assert m_np.loglik == pytest.approx(m_jax.loglik,
                                            rel=1e-8, abs=1e-8)
        assert np.allclose(m_np.coeff_est, np.asarray(m_jax.coeff_est),
                           rtol=1e-6, atol=1e-6)
        likelihoods += [m_np.loglik, m_jax.loglik]

    assert max(likelihoods) - min(likelihoods) < 1e-6


def test_masked_uniform_jax_matches_numpy():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    m = _setup(None, jax_backend=False, dist="u")
    betas = _objective_betas(m)
    ll_np = float(m._get_loglik_gradient(betas)[0])
    y_np = np.asarray(m.y)
    if y_np.ndim > 3:
        y_np = y_np[..., 0]

    # Pad to a larger (KF, KR) so masking is exercised, as in the dedicated
    # masked-equivalence suite.
    KF, KR = m.Kf + 2, m.Kr + 2
    X_np = np.asarray(m.X)
    N, P, J, _ = X_np.shape
    fx = np.where(np.asarray(m.fxidx, dtype=bool))[0]
    rv = np.where(np.asarray(m.rvidx, dtype=bool))[0]
    X_pad = np.zeros((N, P, J, KF + KR))
    X_pad[:, :, :, :m.Kf] = X_np[:, :, :, fx]
    X_pad[:, :, :, KF:KF + m.Kr] = X_np[:, :, :, rv]
    draws = np.asarray(m.draws)
    draws_pad = np.zeros((N, KR, draws.shape[2]))
    draws_pad[:, :m.Kr, :] = draws
    mask_f = np.zeros(KF); mask_f[:m.Kf] = 1.0
    mask_r = np.zeros(KR); mask_r[:m.Kr] = 1.0
    codes = np.zeros(KR); codes[:m.Kr] = 4.0      # 'u'
    bpad = np.zeros(KF + 2 * KR)
    bpad[:m.Kf] = betas[:m.Kf]
    bpad[KF:KF + m.Kr] = betas[m.Kf:m.Kf + m.Kr]
    bpad[KF + KR:KF + KR + m.Kr] = betas[m.Kf + m.Kr:]

    ll_masked = float(m._jax_mxl_negloglik_masked(
        jnp.asarray(bpad), jnp.asarray(X_pad), jnp.asarray(y_np),
        jnp.asarray(m.panel_info), jnp.asarray(draws_pad),
        jnp.asarray(mask_f), jnp.asarray(mask_r), jnp.asarray(codes),
        KF, KR))
    assert ll_masked == pytest.approx(ll_np, rel=1e-6, abs=1e-6)


def test_gse_uniform_jax_matches_numpy():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from SearchLibrium.MixedLogitGSE import MixedLogitGSE

    X, y, alts, ids = _data(n=120)
    m = MixedLogitGSE()
    m.setup(X=X, y=y, varnames=["alone", "male"], alts=alts,
            isvars=["alone", "male"], randvars={"alone": "u"},
            panels=ids, base_alt="walk", correlated_vars=None,
            n_draws=32, mnl_init=False, maxiter=5,
            reg_penalty=0.0, l1_penalty=0.0, sd_penalty=0.0)
    m.draws, m.drawstrans = m.generate_draws(m.N, m.n_draws, m.halton)
    betas = _objective_betas(m)
    ll_np = float(m._get_loglik_gradient(betas)[0])
    y_np = np.asarray(m.y)
    if y_np.ndim > 3:
        y_np = y_np[..., 0]
    ll_gse = float(m._jax_mxl_negloglik(
        jnp.asarray(betas), jnp.asarray(m.X), jnp.asarray(y_np),
        jnp.asarray(m.panel_info), jnp.asarray(m.draws),
        m.fxidx, m.rvidx, m.Kf, m.Kr, m.Kchol, m.Kbw,
        m.rvdist, m.correlationLength,
        **m._jax_negloglik_extra_kwargs()))
    assert ll_gse == pytest.approx(ll_np, rel=1e-6, abs=1e-6)


def test_gse_jax_gradient_matches_finite_differences(jax_x64):
    """GSE gradient-latent and random-gamma terms get correct gradients."""
    jax, jnp = jax_x64
    from SearchLibrium.MixedLogitGSE import MixedLogitGSE

    X, y, alts, ids = _data(n=60)
    m = MixedLogitGSE()
    m.setup(X=X, y=y, varnames=["alone", "male"], alts=alts,
            isvars=["alone", "male"], randvars={"alone": "u"},
            panels=ids, base_alt="walk", correlated_vars=None,
            n_draws=16, mnl_init=False, maxiter=5,
            reg_penalty=0.0, l1_penalty=0.0, sd_penalty=0.0)
    m.draws, m.drawstrans = m.generate_draws(m.N, m.n_draws, m.halton)
    m.Kgrad = m.Kr
    m.Kgrad_w = m.Kr
    rng = np.random.default_rng(1)
    m.gradient_scores = rng.normal(size=(m.N, m.Kgrad))
    m.gamma_draws = rng.normal(size=(m.N, m.Kgrad_w))
    y_np = np.asarray(m.y)
    if y_np.ndim > 3:
        y_np = y_np[..., 0]
    npar = m.Kf + m.Kr + m.Kgrad + m.Kgrad_w + m.Kchol + m.Kbw
    theta = np.linspace(0.1, 0.5, npar)
    X_jax = jnp.asarray(m.X)
    y_jax = jnp.asarray(y_np)
    panel_jax = jnp.asarray(m.panel_info)
    draws_jax = jnp.asarray(m.draws)
    kwargs = m._jax_negloglik_extra_kwargs()

    def f(betas):
        return m._jax_mxl_negloglik(
            betas, X_jax, y_jax, panel_jax, draws_jax,
            m.fxidx, m.rvidx, m.Kf, m.Kr, m.Kchol, m.Kbw,
            m.rvdist, m.correlationLength, **kwargs)

    value, grad = jax.value_and_grad(f)(jnp.asarray(theta))
    assert np.isfinite(float(value))
    grad = np.asarray(grad, dtype=float)
    assert np.all(np.isfinite(grad))
    assert np.all(np.abs(grad) > 1e-8)
    eps = 1e-6
    numeric = np.empty_like(grad)
    for i in range(grad.size):
        step = np.zeros_like(theta)
        step[i] = eps
        numeric[i] = (float(f(jnp.asarray(theta + step)))
                      - float(f(jnp.asarray(theta - step)))) / (2.0 * eps)
    np.testing.assert_allclose(grad, numeric, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dist", ["n", "u"])
def test_partial_correlation_jax_scan_matches_numpy(dist):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    m = _setup(["alone.micro"], jax_backend=False, dist=dist)
    betas = _objective_betas(m)
    y_np = np.asarray(m.y)
    if y_np.ndim > 3:
        y_np = y_np[..., 0]
    ll_np = float(m._get_loglik_gradient(betas)[0])

    batch, batches = 16, m.n_draws // 16
    draw_batches = np.asarray(m.draws).reshape(
        m.N, m.Kr, batches, batch).transpose(2, 0, 1, 3)
    mask = np.ones((batches, batch))
    ll_scan = float(m._jax_mxl_negloglik_scan(
        jnp.asarray(betas), jnp.asarray(m.X), jnp.asarray(y_np),
        jnp.asarray(m.panel_info), jnp.asarray(draw_batches),
        jnp.asarray(mask), m.fxidx, m.rvidx, m.Kf, m.Kr, m.Kchol, m.Kbw,
        m.rvdist, m.correlationLength, m.n_draws,
        **m._jax_negloglik_extra_kwargs()))
    assert ll_scan == pytest.approx(ll_np, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("dist", ["n", "u"])
def test_numba_kernel_uses_corr_positions(dist):
    from SearchLibrium import numba_mxl

    m = _setup(["alone.micro"], jax_backend=False, dist=dist)
    betas = _objective_betas(m)
    y_np = np.asarray(m.y, dtype=float)
    if y_np.ndim > 3:
        y_np = y_np[..., 0]
    ll_np = float(m._get_loglik_gradient(betas)[0])
    ll_nb = float(numba_mxl._negloglik_nb(
        betas,
        np.asarray(m.X, dtype=float),
        y_np,
        np.asarray(m.panel_info, dtype=float),
        np.asarray(m.draws, dtype=float),
        np.where(np.asarray(m.fxidx, dtype=bool))[0].astype(np.int64),
        np.where(np.asarray(m.rvidx, dtype=bool))[0].astype(np.int64),
        int(m.Kf), int(m.Kr), int(m.Kchol), int(m.Kbw),
        numba_mxl.encode_distributions(m.rvdist),
        int(m.correlationLength),
        np.asarray(m.rv_corr_local, dtype=np.int64),
        np.asarray(m.rv_indep_local, dtype=np.int64),
        0.0, 0.0))
    assert ll_nb == pytest.approx(ll_np, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("correlated", [["alone"], ["male"], True,
                                          ("male",), {"male"}])
def test_correlated_with_transformed_random_raises_clear_error(correlated):
    X, y, alts, ids = _data(n=60)
    m = MixedLogit(_jax=False)
    with pytest.raises(ValueError,
                       match="correlated_vars.*transformed random.*male"):
        m.setup(X=X, y=y, varnames=["alone", "male"], alts=alts,
                isvars=["alone", "male"], transvars=["male"],
                randvars={"alone": "n", "male": "n"},
                panels=ids, base_alt="walk", correlated_vars=correlated,
                n_draws=16, maxiter=5, mnl_init=False)


def test_setup_design_matrix_bypass_raises_clear_error():
    m = MixedLogit(_jax=False)
    m.correlated_vars = ["male"]
    m.randvars = ["male"]
    m.randtransvars = ["male"]
    with pytest.raises(ValueError,
                       match="correlated_vars.*transformed random.*male"):
        m.setup_design_matrix(np.zeros((0,)))

    # Same policy when only the raw transvars attribute is populated.
    m2 = MixedLogit(_jax=False)
    m2.correlated_vars = ["male"]
    m2.randvars = ["male"]
    m2.transvars = ["male"]
    with pytest.raises(ValueError,
                       match="correlated_vars.*transformed random.*male"):
        m2.setup_design_matrix(np.zeros((0,)))


def test_lowercase_mixed_logit_raises_same_error():
    from SearchLibrium.mixed_logit import MixedLogit as LegacyMixedLogit

    X, y, alts, ids = _data(n=60)
    m = LegacyMixedLogit()
    with pytest.raises(ValueError,
                       match="correlated_vars.*transformed random.*male"):
        m.setup(X=X, y=y, varnames=["alone", "male"], alts=alts,
                isvars=["alone", "male"], transvars=["male"],
                randvars={"alone": "n", "male": "n"},
                panels=ids, base_alt="walk", correlated_vars=["male"],
                n_draws=16, maxiter=5, mnl_init=False)


def test_setup_can_be_reused_after_caught_error():
    X, y, alts, ids = _data(n=60)
    m = MixedLogit(_jax=False)
    with pytest.raises(ValueError, match="correlated_vars.*transformed random"):
        m.setup(X=X, y=y, varnames=["alone", "male"], alts=alts,
                isvars=["alone", "male"], transvars=["male"],
                randvars={"alone": "n", "male": "n"}, panels=ids,
                base_alt="walk", correlated_vars=["male"],
                n_draws=16, maxiter=5, mnl_init=False)
    m.setup(X=X, y=y, varnames=["alone", "male"], alts=alts,
            isvars=["alone", "male"], randvars={"alone": "n"},
            panels=ids, base_alt="walk", correlated_vars=["alone"],
            n_draws=16, maxiter=5, mnl_init=False)
    assert (m.Kr, m.Kchol, m.Kbw) == (2, 3, 0)


def test_correlated_with_fixed_transformed_variable_is_allowed():
    X, y, alts, ids = _data(n=60)
    m = MixedLogit(_jax=False)
    m.setup(X=X, y=y, varnames=["alone", "male"], alts=alts,
            isvars=["alone", "male"], transvars=["male"],
            randvars={"alone": "n"}, panels=ids, base_alt="walk",
            correlated_vars=["alone"], n_draws=16, maxiter=5, mnl_init=False)
    assert (m.Kr, m.Kchol, m.Kbw) == (2, 3, 0)


def test_tuple_correlated_vars_is_normalized_to_list():
    m = _setup(("alone.micro",), jax_backend=False)
    assert m.correlated_vars == ["alone.micro"]
    assert (m.Kr, m.Kchol, m.Kbw) == (2, 1, 1)
    assert m.rv_corr_local == [1]
    assert len(m.Xnames) == 6
