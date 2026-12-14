"""The per-case stationarity floor must not accept a fit that stopped short.

``_accept_stationary_point`` turns an optimiser failure into a successful fit
when the gradient is negligible.  The absolute floor cannot do that at large N,
because the log-likelihood gradient is a sum over cases; the per-case floor can,
so this file pins that it still rejects fits that ran out of iterations.

The gradients below are measured, not assumed: a stop-short fit and a genuine
convergence are fitted and their ``gtol_res / N`` is compared with the floor.
"""
import numpy as np
import pytest

from SearchLibrium import load_travel_mode_data
from SearchLibrium.multinomial_logit import _STATIONARITY_TOL_PER_CASE
from tests.p0_adapters import MNLAdapter
from tests.test_acdc2_recovery import _destination_data

# Measured on the fits below: a converged fit leaves 8.3e-11 per case, a fit
# stopped after three iterations leaves 8.3e-4, and a large-sample fit stopped
# after twenty-five iterations leaves 3.8e-5.  The floor is 5e-9, so rejection
# has a margin of at least three orders of magnitude.
STOP_SHORT_MARGIN = 1000.0


def _travel_mode(maxiter):
    """TravelMode MNL (N = 210) started from zero and held to ``maxiter``."""
    df = load_travel_mode_data()
    n, j = 210, 4
    design = np.stack(
        [df["wait"].to_numpy().reshape(n, j), df["gcost"].to_numpy().reshape(n, j)],
        axis=2,
    )
    choice = np.argmax(df["choice"].to_numpy().reshape(n, j), axis=1)
    model = MNLAdapter().setup(design, choice, varnames=["wait", "gcost"])
    model.maxiter = maxiter
    model.betas = np.zeros(2)
    model.fit()
    return model


@pytest.mark.parametrize("maxiter", [1, 3])
def test_a_fit_out_of_iterations_is_still_reported_as_failed(maxiter):
    model = _travel_mode(maxiter)
    per_case = model.gtol_res / model.N

    assert model.converged is False
    assert np.isfinite(per_case)
    assert per_case > STOP_SHORT_MARGIN * _STATIONARITY_TOL_PER_CASE, (
        f"a fit stopped after {maxiter} iterations left {per_case:.2e} per case, "
        f"which the per-case floor {_STATIONARITY_TOL_PER_CASE:.1e} would accept"
    )


def test_a_converged_fit_passes_the_same_per_case_floor():
    model = _travel_mode(2000)
    per_case = model.gtol_res / model.N

    assert model.converged is True
    # The floor is a floor, not the only accepted value: a real convergence is
    # well below it, so accepting stop-short fits is not its purpose.
    assert per_case < _STATIONARITY_TOL_PER_CASE, per_case


def test_the_per_case_floor_rejects_a_large_sample_fit_that_stopped_short():
    """The floor grows with N, so check it at the sample size it was added for.

    At N = 24000 the floor allows 1.2e-4 in total, twelve times the absolute
    1e-5.  This fit is still 3e-4 of log likelihood away from the optimum after
    25 iterations, so it must stay a failed fit.
    """
    data = _destination_data(0)
    adapter = MNLAdapter()
    model, _, _ = adapter.setup_with_acdc2(
        data["cost"], data["choice"], data["alternative_ids"],
        data["attributes"], data["distances"], site_ids=data["site_ids"],
        attribute_names=["surf", "patrolled"], base_varnames=["cost"],
    )
    model.maxiter = 25
    model.betas = np.zeros(5)
    model.fit()
    per_case = model.gtol_res / model.N

    assert model.N == data["choice"].size
    assert model.converged is False
    assert per_case > STOP_SHORT_MARGIN * _STATIONARITY_TOL_PER_CASE, (
        f"a large-sample fit stopped after 25 iterations left {per_case:.2e} per "
        f"case, above the {_STATIONARITY_TOL_PER_CASE:.1e} floor but accepted"
    )
