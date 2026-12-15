"""Recovery check for MixedRandomRegret.

Data are simulated from known coefficients and a known standard deviation, and
the fit must read them back.  This is the numerical check issue #8 asks for;
until now only the shares and the distribution mapping were tested.
"""
import numpy as np
import pytest

from SearchLibrium.mixedrrm import MixedRandomRegret

N, J, M = 400, 3, 2
B1, MU2, SD2 = 0.8, -0.5, 0.4
# Absolute Monte Carlo tolerances fixed before fitting (400 situations, 128
# draws): each coefficient mean and the standard deviation.
RECOVERY_ATOL = np.array([0.15, 0.15, 0.25])


def _simulate(n_draws=128, seed=2024):
    """A simulated dataset and the model that will be fitted to it."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.2, 3.0, size=(N, J, M))
    X[:, 0, :] = 0.0                       # a zero alternative keeps the scale
    y0 = np.eye(J)[rng.integers(0, J, size=N)].ravel()
    model = MixedRandomRegret()
    model.setup(X=X.reshape(N * J, M), y=y0, varnames=["x1", "x2"],
                alts=np.tile(np.arange(J), N), ids=np.repeat(np.arange(N), J),
                isvars=[], transvars=[], randvars={"x2": "n"},
                maxiter=2000, reg_penalty=0.0, sd_penalty=0.0)
    # Simulate from the model's own draw bank, so the draws cancel out of the
    # comparison and only the parameters are estimated.
    model.n_draws = int(n_draws)
    probs = model._sim_probs_numpy(np.array([B1, MU2, np.log(SD2)]))
    cum = np.cumsum(probs, axis=1)
    y = (rng.random((N, 1)) > cum).sum(axis=1).clip(0, J - 1)
    model.y = y
    return model


def test_mixed_rrm_recovers_its_coefficients_and_standard_deviation():
    model = _simulate()
    model.fit(n_draws=128)

    assert [str(n) for n in model.coeff_names] == ["x1", "x2", "sd.x2"]
    est = np.asarray(model.coeff_est, dtype=float)
    se = np.asarray(model.stderr, dtype=float)
    truth = np.array([B1, MU2, SD2])

    assert np.all(np.isfinite(est))
    assert np.all(np.isfinite(se))
    # The tolerances are fixed constants, not scaled by the fitted standard
    # errors, and the heterogeneity must come back finite and positive.
    assert np.all(np.abs(est - truth) < RECOVERY_ATOL), (
        est, truth, se, RECOVERY_ATOL)
    assert model.coeff_est[2] > 0.0
    assert np.isfinite(model.loglik)
    probs = model.predict_proba()
    assert probs.shape == (N, J)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)


def test_fixed_draws_are_reproducible_and_two_fits_repeat():
    """The Halton draws and the full fit must repeat without hidden RNG state."""
    model = _simulate(n_draws=32)
    eta_first, uni_first = model._halton_draws(32)
    eta_second, uni_second = model._halton_draws(32)
    np.testing.assert_array_equal(eta_first, eta_second)
    np.testing.assert_array_equal(uni_first, uni_second)

    model.fit(n_draws=32)
    first_beta = np.asarray(model.beta, dtype=float).copy()
    first_est = np.asarray(model.coeff_est, dtype=float).copy()
    first_ll = float(model.loglik)
    first_prob = np.asarray(model.prob, dtype=float).copy()

    model.fit(n_draws=32)
    np.testing.assert_allclose(np.asarray(model.beta, dtype=float),
                               first_beta, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(model.coeff_est, dtype=float),
                               first_est, rtol=0, atol=1e-12)
    assert model.loglik == pytest.approx(first_ll, rel=0, abs=1e-12)
    np.testing.assert_allclose(np.asarray(model.prob, dtype=float),
                               first_prob, rtol=0, atol=1e-12)


def test_masked_alternatives_stay_zero_after_fit_and_predict_proba():
    """Masked alternatives stay zero through the public setup, fit and predict path."""
    rng = np.random.default_rng(31)
    n, j, m = 30, 3, 2
    X = rng.uniform(0.2, 3.0, size=(n, j, m))
    avail = np.ones((n, j))
    avail[:, 2] = 0.0
    chosen = rng.integers(0, 2, size=n)
    y = np.eye(j)[chosen].ravel()

    model = MixedRandomRegret()
    model.setup(X=X.reshape(n * j, m), y=y, varnames=["x1", "x2"],
                alts=np.tile(np.arange(j), n),
                ids=np.repeat(np.arange(n), j), avail=avail.ravel(),
                isvars=[], transvars=[], randvars={"x2": "n"},
                maxiter=10, reg_penalty=0.0, sd_penalty=0.0)
    model.fit(n_draws=8)

    probs = model.predict_proba()
    assert probs.shape == (n, j)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    assert np.all(probs[:, 2] == 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
