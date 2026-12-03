"""Regression test: the Mixed Logit analytic gradient matches its objective.

``MixedLogit.get_loglik_gradient`` returns ``(negloglik, gradient)``.  The
gradient must equal the derivative of that negloglik, including the division
by the observation likelihood and any case weights.  A dropped division made
the analytic gradient disagree with the objective (``check_grad`` ~56 on this
three-parameter model), which stalled SD estimation.
"""

import numpy as np
import pytest
from scipy.optimize import check_grad

from SearchLibrium import MixedLogit

N_OBS, N_ALTS = 120, 3


def _model(weights=None):
    rng = np.random.default_rng(0)
    n, j = N_OBS, N_ALTS
    X = np.column_stack([rng.normal(size=n * j), rng.uniform(0.5, 5, size=n * j)])
    y = np.zeros(n * j, dtype=int)
    y[np.arange(n) * j + rng.integers(j, size=n)] = 1
    m = MixedLogit()
    m.setup(X=X, y=y, varnames=["x1", "cost"],
            alts=np.tile(["a", "b", "c"], n), isvars=[],
            randvars={"cost": "n"}, ids=np.repeat(np.arange(n), j),
            weights=weights, n_draws=64, maxiter=50,
            reg_penalty=0.0, l1_penalty=0.0, sd_penalty=0.0)
    m.draws, m.drawstrans = m.generate_draws(m.N, m.n_draws, m.halton)
    return m


def _assert_gradient_matches(m):
    # Off the stationary point: at an optimum both sides are trivially zero.
    betas = np.array([0.35, -0.55, 0.30])

    def f(b):
        return float(m._get_loglik_gradient(np.asarray(b, dtype=float))[0])

    def g(b):
        return np.asarray(m._get_loglik_gradient(np.asarray(b, dtype=float))[1],
                          dtype=float)

    assert check_grad(f, g, betas) < 1e-4

    eps = 1e-6
    analytic = g(betas)
    for i in range(len(betas)):
        step = np.zeros_like(betas)
        step[i] = eps
        central = (f(betas + step) - f(betas - step)) / (2 * eps)
        assert analytic[i] == pytest.approx(central, abs=1e-4)


def test_gradient_matches_finite_differences():
    _assert_gradient_matches(_model())


def test_gradient_matches_finite_differences_with_weights():
    rng = np.random.default_rng(1)
    case_weights = rng.uniform(0.5, 2.0, size=N_OBS)
    _assert_gradient_matches(_model(weights=np.repeat(case_weights, N_ALTS)))


def _panel_model(seed=2):
    """Same model on a balanced panel, with one weight per person.

    The panel likelihood is weighted once per person, so each person's weight
    is constant across periods and alternatives.
    """
    rng = np.random.default_rng(seed)
    n_people, periods, j = 40, 3, 3
    n_sit = n_people * periods
    X = np.column_stack([rng.normal(size=n_sit * j),
                         rng.uniform(0.5, 5, size=n_sit * j)])
    y = np.zeros(n_sit * j, dtype=int)
    y[np.arange(n_sit) * j + rng.integers(j, size=n_sit)] = 1
    m = MixedLogit()
    m.setup(X=X, y=y, varnames=["x1", "cost"],
            alts=np.tile(["a", "b", "c"], n_sit), isvars=[],
            randvars={"cost": "n"},
            ids=np.repeat(np.arange(n_sit), j),
            panels=np.repeat(np.arange(n_people), periods * j),
            weights=np.repeat(rng.uniform(0.5, 2.0, size=n_people),
                              periods * j),
            n_draws=64, maxiter=50,
            reg_penalty=0.0, l1_penalty=0.0, sd_penalty=0.0)
    m.draws, m.drawstrans = m.generate_draws(m.N, m.n_draws, m.halton)
    return m


def test_gradient_matches_finite_differences_with_panel_weights():
    _assert_gradient_matches(_panel_model())
