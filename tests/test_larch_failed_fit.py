"""A failed larch fit must be reported, not hidden behind ``loglik=-inf``.

The larch wrappers deliberately never raise, so the search can rank a bad
specification last.  That is only safe when the failure is reported: a
missing optional import used to turn a whole fit into ``loglik=-inf`` plus a
singularity penalty with only a debug log to say why.
"""
import time
import warnings

import numpy as np
import pytest

pytest.importorskip("larch")

from SearchLibrium.larch_models import LarchMNL


def _mnl_model():
    rng = np.random.default_rng(7)
    n, j = 30, 3
    time = rng.uniform(1, 10, size=(n, j))
    chosen = np.argmax(-time + rng.gumbel(size=(n, j)), axis=1)
    y = np.zeros(n * j)
    y[np.arange(n) * j + chosen] = 1
    model = LarchMNL()
    model.setup(
        X=time.ravel()[:, None], y=y, varnames=["time"],
        alts=np.tile(["a", "b", "c"], n), ids=np.repeat(np.arange(n), j),
        fit_intercept=True, maxiter=200,
    )
    return model


def test_unconverged_optimiser_warns_and_is_not_penalised(monkeypatch):
    import larch as lx

    monkeypatch.setattr(
        lx.Model, "maximize_loglike",
        lambda self, *a, **k: {"success": False, "nit": 7,
                               "message": "Iteration limit reached"},
    )
    model = _mnl_model()
    with pytest.warns(RuntimeWarning, match="did not converge"):
        model.fit()

    assert model.converged is False
    assert "Iteration limit reached" in model.fit_failure
    # A dead fit must not collect the singularity penalty and look ranked.
    assert getattr(model, "_singularity_penalised", False) is False


def test_hidden_exception_is_reported(monkeypatch):
    import larch as lx

    def boom(self, *a, **k):
        raise ModuleNotFoundError("No module named 'IPython'")

    monkeypatch.setattr(lx.Model, "maximize_loglike", boom)
    model = _mnl_model()
    with pytest.warns(RuntimeWarning, match="IPython"):
        model.fit()

    assert model.converged is False
    assert model.loglik == float("-inf")
    assert "IPython" in model.fit_failure
    assert getattr(model, "_singularity_penalised", False) is False


def _post_process(model, result, names=("a",)):
    """Run the post-fit contract with the counters ``_finalize`` sets."""
    model.Kf, model.Kr = len(names), 0
    model.Kftrans = model.Krtrans = model.Kchol = model.Kbw = 0
    model.Hinv = None
    model.fit_start_time = time.time()
    model.post_process(result, list(names), 30)


def test_singularity_penalty_skips_a_failed_fit():
    from types import SimpleNamespace

    failed = SimpleNamespace(success=False, x=np.zeros(1), fun=float("inf"),
                            nit=0, stderr=np.zeros(1))
    model = _mnl_model()
    _post_process(model, failed)
    assert not np.isfinite(model.loglik)
    assert not getattr(model, "_singularity_penalised", False)

    # The penalty still ranks a design that converged to a singular Hessian.
    singular = SimpleNamespace(success=True, x=np.zeros(1), fun=-10.0,
                               nit=5, stderr=np.zeros(1))
    model = _mnl_model()
    _post_process(model, singular)
    assert getattr(model, "_singularity_penalised", False) is True


def test_converged_fit_reports_no_failure():
    model = _mnl_model()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit()

    assert model.converged
    assert model.fit_failure is None
    assert not [w for w in caught
                if issubclass(w.category, RuntimeWarning)
                and "Larch" in str(w.message)]
