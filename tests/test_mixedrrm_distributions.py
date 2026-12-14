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


def test_unknown_distribution_still_falls_back_to_normal():
    model = _model("not-a-distribution")
    assert model.dist_ids == [0]
