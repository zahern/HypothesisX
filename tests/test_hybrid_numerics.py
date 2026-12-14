"""Numerics of the hybrid choice likelihood (issue #19).

The two backends must agree on the value and the gradient when they see the
same draws, the draws must be deterministic, and a parameter that is not
finite must fail loudly instead of returning NaN.
"""
import inspect

import numpy as np
import pytest

from SearchLibrium.hybrid_choice import HybridChoiceModel
from tests.test_hybrid_choice import _iclv_data


def _model(jax=False, n=80, seed=0, **over):
    """Two constructs, each with two Gaussian indicators."""
    X, y, ids, alts, case_frame, truth = _iclv_data(n=n)
    rng = np.random.default_rng(3)
    frame = dict(case_frame)
    frame["i3"] = 0.4 + 1.1 * truth["z"] + 0.7 * rng.standard_normal(n)
    frame["i4"] = -0.2 + 0.9 * truth["z"] + 0.5 * rng.standard_normal(n)
    kwargs = dict(
        X=X, y=y, varnames=["cost"], alts=alts, ids=ids,
        latent_spec={
            "safety": {"indicators": ["i1", "i2"], "structural": ["z"]},
            "environment": {"indicators": ["i3", "i4"],
                            "structural": ["z"]},
        },
        choice_lvs=None, case_ids=np.unique(ids), case_frame=frame,
        n_draws=16, draw_seed=seed,
    )
    kwargs.update(over)
    model = HybridChoiceModel(_jax=jax)
    model.setup(**kwargs)
    return model


def test_the_same_seed_repeats_the_draws_and_the_objective():
    first = _model(seed=0)
    again = _model(seed=0)

    np.testing.assert_array_equal(first._blocks["zeta"], again._blocks["zeta"])
    x = np.asarray(first._x0, dtype=float)
    assert first._numpy_objective()(x) == pytest.approx(
        again._numpy_objective()(x), rel=0, abs=0)


def test_the_draws_are_antithetic_in_every_latent_dimension():
    model = _model(n_draws=16)
    zeta = np.asarray(model._blocks["zeta"], dtype=float)
    r, n_lv = zeta.shape

    assert (r, n_lv) == (16, 2)
    # The second half mirrors the first, so every dimension sums to zero and
    # the simulation has no level bias.
    np.testing.assert_array_equal(zeta[:r // 2], -zeta[r // 2:])
    np.testing.assert_allclose(zeta.sum(axis=0), 0.0, atol=1e-12)
    # Each dimension uses its own draws: the two columns must differ.
    assert not np.array_equal(zeta[:, 0], zeta[:, 1])


def test_an_odd_draw_count_grows_to_an_even_antithetic_pair():
    # Five draws cannot be paired, so the model uses six: the extra draw is
    # cheaper than a silently asymmetric set.
    model = _model(n_draws=5)
    zeta = np.asarray(model._blocks["zeta"], dtype=float)

    assert zeta.shape == (6, 2)
    np.testing.assert_array_equal(zeta[:3], -zeta[3:])


def test_a_different_seed_changes_the_draws_and_the_value():
    first = _model(seed=0)
    other = _model(seed=1)

    assert not np.array_equal(first._blocks["zeta"], other._blocks["zeta"])
    x = np.asarray(first._x0, dtype=float)
    assert first._numpy_objective()(x) != other._numpy_objective()(x)


def test_the_two_backends_agree_on_the_value_and_the_gradient():
    pytest.importorskip("jax")

    numpy_model = _model(jax=False)
    jax_model = _model(jax=True)
    f_numpy = numpy_model._numpy_objective()
    fun, jac, _ = jax_model._jax_objective()

    x0 = np.asarray(numpy_model._x0, dtype=float)
    rng = np.random.default_rng(4)
    points = [x0,
              x0 + 0.3 * rng.normal(size=x0.size),
              x0 - 0.5 * rng.normal(size=x0.size)]

    for x in points:
        assert np.isfinite(f_numpy(x))
        np.testing.assert_allclose(fun(x), f_numpy(x), rtol=1e-9, atol=1e-6)

        g = jac(x)
        eps = 1e-6
        finite = np.empty_like(g)
        for i in range(g.size):
            step = np.zeros_like(x)
            step[i] = eps
            finite[i] = (f_numpy(x + step) - f_numpy(x - step)) / (2.0 * eps)
        np.testing.assert_allclose(g, finite, rtol=1e-4, atol=1e-4)


def test_a_non_finite_parameter_is_reported_on_the_numpy_path():
    model = _model()
    f = model._numpy_objective()
    x = np.asarray(model._x0, dtype=float)

    for value in (np.nan, np.inf, -np.inf):
        bad = x.copy()
        bad[0] = value
        with pytest.raises(ValueError, match="not finite"):
            f(bad)


def test_a_non_finite_parameter_is_reported_on_the_jax_path():
    pytest.importorskip("jax")
    model = _model(jax=True)
    fun, jac, _ = model._jax_objective()
    x = np.asarray(model._x0, dtype=float)
    bad = x.copy()
    bad[0] = np.nan

    with pytest.raises(ValueError, match="not finite"):
        fun(bad)
    with pytest.raises(ValueError, match="not finite"):
        jac(bad)


def test_the_jax_objective_has_no_dead_closure():
    pytest.importorskip("jax")

    source = inspect.getsource(HybridChoiceModel._jax_objective)
    assert "def obj(" not in source
    fun, jac, hess = _model(jax=True)._jax_objective()
    assert callable(fun) and callable(jac) and callable(hess)


def test_a_fit_records_the_gradient_engine():
    numeric = _model(jax=False, maxiter=2)
    numeric.fit()
    assert numeric.gradient_engine == "numeric"

    pytest.importorskip("jax")
    traced = _model(jax=True, maxiter=2)
    traced.fit()
    assert traced.gradient_engine == "jax"
