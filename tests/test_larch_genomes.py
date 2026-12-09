"""Larch wrappers must accept the genome representation used by Search.

Genomes carry string alternative labels, bracketed ASC column names and
individual-specific variables.  Larch needs integer alternative ids and
identifier-safe column names internally, so these are mapped rather than
passed through.
"""
import numpy as np
import pytest

pytest.importorskip("larch")

from SearchLibrium.larch_models import LarchMNL, LarchMixedLogit


def test_observed_shares_follow_alternative_labels_when_rows_are_shuffled():
    model = LarchMNL().setup(
        X=np.array([[1.0], [2.0], [3.0], [4.0]]),
        y=np.array([1, 1, 0, 0]), varnames=["x"],
        ids=np.array([10, 20, 10, 20]), alts=np.array(["b", "b", "a", "a"]),
    )
    np.testing.assert_allclose(model.obs_prob, [0.0, 1.0])


def test_larch_mnl_accepts_genome_labels_and_isvars():
    rng = np.random.default_rng(0)
    n, j = 40, 3
    time = rng.uniform(1, 10, size=(n, j))
    income = rng.normal(size=n)
    asc_a = (np.arange(j) == 0)[None, :].repeat(n, axis=0)
    asc_b = (np.arange(j) == 1)[None, :].repeat(n, axis=0)
    X = np.column_stack([time.ravel(), income.repeat(j),
                         asc_a.ravel(), asc_b.ravel()])
    chosen = np.argmax(-time + 0.4 * income[:, None]
                       + rng.gumbel(size=(n, j)), axis=1)
    y = np.zeros(n * j)
    y[np.arange(n) * j + chosen] = 1

    model = LarchMNL()
    model.setup(
        X=X, y=y, varnames=["time", "income", "asc[a]", "asc[b]"],
        alts=np.tile(["a", "b", "c"], n), ids=np.repeat(np.arange(n), j),
        isvars=["income"], fit_intercept=False, maxiter=60)
    model.fit()

    assert model.converged
    assert np.isfinite(model.loglik)
    names = list(model.coeff_names)
    assert "time" in names
    assert "asc[a]" in names and "asc[b]" in names
    assert any(name.startswith("income") for name in names)


def test_larch_mixed_accepts_random_individual_specific_variable():
    rng = np.random.default_rng(1)
    n, j = 50, 3
    time = rng.uniform(1, 10, size=(n, j))
    income = rng.normal(size=n)
    X = np.column_stack([time.ravel(), income.repeat(j)])
    chosen = np.argmax(-time + rng.gumbel(size=(n, j)), axis=1)
    y = np.zeros(n * j)
    y[np.arange(n) * j + chosen] = 1

    model = LarchMixedLogit()
    model.setup(
        X=X, y=y, varnames=["time", "income"],
        alts=np.tile(["a", "b", "c"], n), ids=np.repeat(np.arange(n), j),
        isvars=["income"], randvars={"income": "n"}, n_draws=16,
        fit_intercept=False, maxiter=30)
    model.fit()

    assert np.isfinite(model.loglik)
    names = list(map(str, model.coeff_names))
    assert any(name.startswith("sd.income") for name in names)
