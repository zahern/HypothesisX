"""Recovery check for MixedRandomRegret.

Data are simulated from known coefficients and a known standard deviation, and
the fit must read them back.  This is the numerical check issue #8 asks for;
until now only the shares and the distribution mapping were tested.
"""
import numpy as np

from SearchLibrium.mixedrrm import MixedRandomRegret

N, J, M = 400, 3, 2
B1, MU2, SD2 = 0.8, -0.5, 0.4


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
    # Each estimate must sit within three standard errors of the truth, and
    # the standard deviation must come back positive and on the right scale.
    error_in_se = np.abs(est - truth) / np.maximum(se, 1e-12)
    assert np.all(error_in_se <= 3.0), (est, truth, se, error_in_se)
    assert model.coeff_est[2] > 0.0
    assert np.isfinite(model.loglik)
