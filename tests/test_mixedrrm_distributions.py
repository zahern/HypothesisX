"""Mixed RRM must either implement a distribution or reject it, not silently
substitute a normal coefficient."""
import numpy as np
import pytest

from SearchLibrium.mixedrrm import MixedRandomRegret


def _model(distribution):
    model = MixedRandomRegret()
    model.setup(
        X=np.tile(np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]), (3, 1)),
        y=np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        varnames=["x1", "x2"], alts=np.tile([0, 1, 2], 3),
        ids=np.repeat([0, 1, 2], 3), isvars=[], transvars=[],
        randvars={"x2": distribution}, maxiter=5,
        reg_penalty=0.0, sd_penalty=0.0,
    )
    return model


@pytest.mark.parametrize("distribution, dist_id", [
    ("n", 0), ("ln", 1), ("tn", 2), ("u", 3), ("t", 4),
])
def test_every_supported_distribution_respects_its_support(
        distribution, dist_id):
    """Draws stay in each distribution's support (JAX shares these branches)."""
    model = _model(distribution)
    assert model.dist_ids == [dist_id]
    eta = np.array([[[-1.2, 0.0, 1.4, 0.8]]])
    uni = np.array([[[0.1, 0.4, 0.6, 0.9]]])
    theta = np.array([0.25, -1.0, np.log(0.5)])  # fixed, mu, log-sd
    draws = model._beta_numpy(theta, eta, uni)[0, 1, :]

    assert np.all(np.isfinite(draws))
    if distribution == "n":
        np.testing.assert_allclose(draws, -1.0 + 0.5 * eta[0, 0])
    elif distribution == "ln":
        assert np.all(draws > 0.0)
        np.testing.assert_allclose(draws, np.exp(-1.0 + 0.5 * eta[0, 0]))
    elif distribution == "tn":
        assert np.all(draws >= 0.0)
        np.testing.assert_allclose(draws, np.abs(-1.0 + 0.5 * eta[0, 0]))
    elif distribution == "u":
        assert np.all(draws >= -1.5 - 1e-12)
        assert np.all(draws <= -0.5 + 1e-12)
        np.testing.assert_allclose(draws, -1.0 + 0.5 * (2.0 * uni[0, 0] - 1.0))
    else:  # triangular, support [-1, 1] scaled by sd around mu
        tri = np.array([np.sqrt(2 * 0.1) - 1,
                        np.sqrt(2 * 0.4) - 1,
                        1 - np.sqrt(2 * 0.4),
                        1 - np.sqrt(2 * 0.1)])
        np.testing.assert_allclose(draws, -1.0 + 0.5 * tri)
        assert np.all(draws >= -1.5 - 1e-12)
        assert np.all(draws <= -0.5 + 1e-12)


@pytest.mark.parametrize("distribution", ["n", "ln", "tn", "u", "t"])
def test_every_supported_distribution_matches_between_numpy_and_jax(
        distribution, jax_x64):
    """Each distribution branch has the same value and gradient on both paths.

    The likelihood must also respond to the mean and log-sd parameters, not
    silently ignore them. Fit-quality tolerances are not the point here: the
    two kernels implement the same fixed-draw function, so values agree to
    1e-10 and gradients (checked by a 1e-6 central difference of the NumPy
    likelihood) to 1e-5.
    """
    jax, jnp = jax_x64
    model = _model(distribution)
    eta = np.array([[[-0.7, 0.4]], [[0.2, 1.1]], [[-1.3, 0.8]]])
    uni = np.array([[[0.1, 0.8]], [[0.35, 0.55]], [[0.9, 0.2]]])
    theta = np.array([0.4, -0.2, 0.1])   # fixed, mu, log-sd
    model.n_draws = 2
    model._halton_draws = lambda n_draws: (eta.copy(), uni.copy())

    value_np = model._neg_ll_numpy(theta)
    assert np.isfinite(value_np)
    grad_np = np.empty_like(theta)
    eps = 1e-6
    for k in range(theta.size):
        step = np.zeros_like(theta)
        step[k] = eps
        grad_np[k] = (model._neg_ll_numpy(theta + step)
                      - model._neg_ll_numpy(theta - step)) / (2.0 * eps)
    assert abs(grad_np[1]) > 1e-8
    assert abs(grad_np[2]) > 1e-8

    D = model.X[:, None, :, :] - model.X[:, :, None, :]
    fn = lambda th: MixedRandomRegret._jax_mrrm_negloglik(
        th, jnp.asarray(D), jnp.asarray(np.asarray(model.y, dtype=np.int32)),
        jnp.asarray(eta), jnp.asarray(uni),
        jnp.asarray(model.fixed_idx, dtype=jnp.int32),
        jnp.asarray(model.rand_idx, dtype=jnp.int32),
        jnp.asarray(np.asarray(model.dist_ids, dtype=np.int32)),
        None,
        reg_pen=0.0, sd_pen=0.0)
    value_jax, grad_jax = jax.value_and_grad(fn)(jnp.asarray(theta))
    assert np.asarray(value_jax).dtype == np.float64
    assert float(value_jax) == pytest.approx(value_np, rel=0, abs=1e-10)
    np.testing.assert_allclose(np.asarray(grad_jax), grad_np,
                               rtol=1e-5, atol=1e-5)

    for index in (1, 2):
        shifted = theta.copy()
        shifted[index] += 0.05
        assert model._neg_ll_numpy(shifted) != pytest.approx(
            value_np, abs=1e-12)

@pytest.mark.parametrize("distribution", ["u", "t"])
def test_the_scipy_fallback_optimises_the_distribution_it_names(distribution):
    # The fallback used to send a triangular coefficient through the uniform
    # branch, so it minimised a different model than the one it reported.
    model = _model(distribution)
    model.n_draws = 24

    res = model._fit_scipy(24)

    assert np.isfinite(res.fun)
    assert res.fun == pytest.approx(model._neg_ll_numpy(res.x), rel=1e-9,
                                    abs=1e-9)


def test_scipy_fallback_uses_the_masked_shared_likelihood_with_penalties():
    """The fallback must use the same likelihood path as post-processing.

    Its old copy masked only the probability rows; unavailable alternatives
    still entered the pairwise regret sums of the available alternatives.
    """
    model = _model("n")
    avail = np.ones((3, 3))
    avail[1, 2] = 0.0
    model.avail = avail
    model.reg_penalty = 0.05
    model.sd_penalty = 0.02
    model.n_draws = 12

    res = model._fit_scipy(12)

    assert np.isfinite(res.fun)
    assert res.fun == pytest.approx(
        model._neg_ll_numpy(res.x, penalties=True), rel=1e-9, abs=1e-9)


def test_sd_rows_report_the_standard_deviation_not_its_log():
    # The parameter vector carries the log-sd.  With log-sd -1.0 the fit used
    # to report sd.x2 = -1.0, which is not a standard deviation.
    from types import SimpleNamespace

    model = _model("n")
    model.n_draws = 8
    model.fit_start_time = 0.0
    log_sd = -1.0
    model.beta = np.array([0.25, 0.5, log_sd])
    model.result = SimpleNamespace(hess_inv=np.diag([1e-2, 1e-2, 1e-2]))
    model.Hinv = np.diag([1e-2, 1e-2, 1e-2])   # as fit() stores it

    model._post_process_mixed()

    names = [str(n) for n in model.coeff_names]
    k = names.index("sd.x2")
    assert model.coeff_est[k] == pytest.approx(np.exp(log_sd))
    assert model.coeff_est[k] > 0
    # The error moves with the estimate: se(exp(l)) = exp(l) * se(l).
    assert model.stderr[k] == pytest.approx(np.exp(log_sd) * 0.1, rel=1e-9)
    assert model.zvalues[k] == pytest.approx(10.0, rel=1e-6)
    assert model.signif_lb[k] < model.coeff_est[k] < model.signif_ub[k]

    # cov_params() labels the same rows, so its diagonal must hold the sd
    # variance and not the log-sd variance.
    cov = model.cov_params()
    assert cov.loc["sd.x2", "sd.x2"] == pytest.approx(model.stderr[k] ** 2)
    assert cov.loc["x1", "x1"] == pytest.approx(1e-2)


def test_the_sd_covariance_transform_survives_a_second_call():
    # The transform must run on the theta-scale matrix, not on its own output:
    # a second call used to multiply the sd variance by exp(log_sd)**2 again.
    from types import SimpleNamespace

    model = _model("n")
    model.n_draws = 8
    model.fit_start_time = 0.0
    model.beta = np.array([0.25, 0.5, -1.0])
    model.result = SimpleNamespace(hess_inv=np.diag([1e-2, 1e-2, 1e-2]))

    model._post_process_mixed()
    first_cov = np.array(model.Hinv, copy=True)
    first_err = np.array(model.stderr, copy=True)

    model._post_process_mixed()

    assert np.allclose(model.Hinv, first_cov)
    assert np.allclose(model.stderr, first_err)


@pytest.mark.parametrize("hess_inv", [
    None,
    np.eye(2),
    np.array([[1.0, 0.0, 0.0], [0.0, np.nan, 0.0], [0.0, 0.0, 1.0]]),
])
def test_invalid_hess_inv_clears_covariance_and_reports_nan_stderr(hess_inv):
    from types import SimpleNamespace

    model = _model("n")
    model.n_draws = 8
    model.fit_start_time = 0.0
    model.beta = np.array([0.25, 0.5, -1.0])
    model.Hinv = np.eye(3)  # stale covariance from an earlier fit
    model.result = SimpleNamespace(hess_inv=hess_inv)

    model._post_process_mixed()

    assert model.Hinv is None
    assert np.all(np.isnan(model.stderr))
    with pytest.raises(ValueError, match="no covariance available"):
        model.cov_params()


def test_unknown_distribution_still_falls_back_to_normal():
    model = _model("not-a-distribution")
    assert model.dist_ids == [0]
