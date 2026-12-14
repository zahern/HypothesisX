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


def test_triangular_is_supported_and_bounded():
    model = _model("t")
    assert model.dist_ids == [4]

    eta = np.zeros((1, 1, 4))
    uni = np.array([[[0.1, 0.4, 0.6, 0.9]]])
    theta = np.array([0.25, -1.0, np.log(0.5)])  # fixed, mu, log-sd
    draws = model._beta_numpy(theta, eta, uni)[0, 1, :]

    tri = np.array([np.sqrt(2 * 0.1) - 1,
                    np.sqrt(2 * 0.4) - 1,
                    1 - np.sqrt(2 * 0.4),
                    1 - np.sqrt(2 * 0.1)])
    expected = -1.0 + 0.5 * tri
    assert np.allclose(draws, expected)
    assert np.all(draws >= -1.5 - 1e-12)
    assert np.all(draws <= -0.5 + 1e-12)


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
    model.Hinv = np.diag([1e-2, 1e-2, 1e-2])

    model._post_process_mixed()
    first_cov = np.array(model.Hinv, copy=True)
    first_err = np.array(model.stderr, copy=True)

    model._post_process_mixed()

    assert np.allclose(model.Hinv, first_cov)
    assert np.allclose(model.stderr, first_err)


def test_unknown_distribution_still_falls_back_to_normal():
    model = _model("not-a-distribution")
    assert model.dist_ids == [0]
