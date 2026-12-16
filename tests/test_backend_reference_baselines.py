"""Frozen numerical reference baselines for the native kernels (issue #25).

The expected numbers live in ``tests/reference_baselines.json``.  They are
checked against the independent formulas in ``tests/reference_baselines.py``
first, then the production NumPy, Numba and JAX kernels must reproduce them.
"""
import math
import os

os.environ.setdefault("SL_QUIET", "1")
os.environ.setdefault("JAX_ENABLE_X64", "True")

import numpy as np
import pytest

from tests import reference_baselines as rb

pytestmark = pytest.mark.backend


@pytest.fixture(scope="module")
def reference():
    return rb.load_reference()


def _check(actual, expected, atol, message=""):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=0.0,
        atol=atol,
        err_msg=message,
    )


MIXED_RRM_CASES = [
    pytest.param(rb.MRRM_AVAIL, "mixed_rrm", id="all-available"),
    pytest.param(rb.MRRM_MASKED_AVAIL, "mixed_rrm_masked", id="masked"),
]


def test_frozen_numbers_match_the_independent_formulas(reference):
    computed = {
        "mnl": rb.mnl_reference(),
        "rrm": rb.rrm_reference(),
        "rrm_all_available": rb.rrm_reference(
            avail=np.ones_like(rb.RRM_AVAIL)),
        "mixed_rrm": rb.mixed_rrm_reference(),
        "mixed_rrm_masked": rb.mixed_rrm_masked_reference(),
        "mixed_logit_panel": rb.mixed_logit_panel_reference(),
        "hybrid": rb.hybrid_reference(),
    }
    # The hybrid and panel mixed-logit reference gradients come from central
    # differences (eps=1e-6).  Their rounding floor is around 1e-10 and can
    # shift with the NumPy/BLAS build; the kernel checks below keep the
    # tighter tolerances stored in the JSON file.
    finite_difference_keys = {
        ("hybrid", "gradient_nll"),
        ("mixed_logit_panel", "gradient_nll"),
    }
    for name, values in computed.items():
        for key, value in values.items():
            tol = 1e-8 if (name, key) in finite_difference_keys else 1e-12
            _check(value, reference[name][key], tol, f"{name}.{key}")


def test_shared_draws_are_explicit_and_frozen(reference):
    draws = reference["shared_draws"]
    _check(rb.MRRM_ETA, draws["mixed_rrm"]["eta"], 0.0)
    _check(rb.MRRM_UNI, draws["mixed_rrm"]["uni"], 0.0)
    _check(rb.MXL_DRAWS, draws["mixed_logit_panel"], 0.0)
    _check(rb.HYB_ZETA, draws["hybrid"], 0.0)


def test_frozen_probabilities_can_be_checked_by_hand(reference):
    # MNL case 1 has utilities 0 and -0.5, with alternative 2 unavailable.
    e = math.exp(-0.5)
    mnl_probs = np.asarray(reference["mnl"]["probabilities"])
    assert mnl_probs[1, 0] == pytest.approx(1.0 / (1.0 + e), abs=1e-15)
    assert mnl_probs[1, 1] == pytest.approx(e / (1.0 + e), abs=1e-15)
    assert mnl_probs[1, 2] == 0.0
    np.testing.assert_allclose(mnl_probs.sum(axis=1), 1.0, atol=1e-12)
    chosen = (1, 0, 2)
    by_hand = -sum(math.log(mnl_probs[n, c]) for n, c in enumerate(chosen))
    assert by_hand == pytest.approx(
        reference["mnl"]["negative_log_likelihood"], abs=1e-12)

    rrm_probs = np.asarray(reference["rrm"]["probabilities"])
    assert rrm_probs[1, 2] == 0.0
    np.testing.assert_allclose(rrm_probs.sum(axis=1), 1.0, atol=1e-12)

    mrrm_probs = np.asarray(reference["mixed_rrm_masked"]["probabilities"])
    assert mrrm_probs[1, 2] == 0.0
    np.testing.assert_allclose(mrrm_probs.sum(axis=1), 1.0, atol=1e-12)


def test_mnl_numpy_matches_frozen_reference(reference):
    model = rb.build_mnl()
    tol = reference["tolerances"]
    ref = reference["mnl"]
    probs = model.compute_probabilities(rb.MNL_BETA, model.X, model.avail)
    _check(probs, ref["probabilities"], tol["probability"])
    value, grad = model.get_loglik_and_gradient(
        rb.MNL_BETA, model.X, model.y, model.weights, model.avail)[:2]
    _check(value, ref["negative_log_likelihood"], tol["value"])
    _check(grad, ref["gradient_nll"], tol["gradient"])
    covariance, message = model._numerical_covariance(
        rb.MNL_BETA, model.X, model.y, model.weights, model.avail)
    assert message == ""
    _check(covariance, ref["covariance"], tol["covariance"])


def test_mnl_jax_matches_frozen_reference(reference, jax_x64):
    from SearchLibrium import MultinomialLogit

    jax, jnp = jax_x64
    model = rb.build_mnl()
    args = (
        jnp.asarray(model.X), jnp.asarray(model.y), jnp.asarray(model.avail),
        jnp.asarray(model.fxidx), jnp.asarray(model.fxtransidx),
        model.Kf, model.Kftrans,
    )
    fn = lambda beta: MultinomialLogit._jax_mnl_negloglik(beta, *args)
    value, grad = jax.value_and_grad(fn)(jnp.asarray(rb.MNL_BETA))
    hessian = jax.hessian(fn)(jnp.asarray(rb.MNL_BETA))
    tol = reference["tolerances"]
    ref = reference["mnl"]
    assert np.asarray(value).dtype == np.float64
    assert np.asarray(grad).dtype == np.float64
    _check(value, ref["negative_log_likelihood"], tol["value"])
    _check(grad, ref["gradient_nll"], tol["gradient"])
    _check(hessian, ref["expected_information"], tol["hessian"])


def test_rrm_numpy_matches_masked_frozen_reference(reference):
    model = rb.build_rrm()
    tol = reference["tolerances"]
    ref = reference["rrm"]
    probs = model.compute_probability(rb.RRM_BETA)
    _check(probs, ref["probabilities"], tol["probability"])
    value, grad = model.get_loglike_gradient(rb.RRM_BETA, None)
    _check(value, ref["negative_log_likelihood"], tol["value"])
    _check(grad, ref["gradient_nll"], tol["gradient"])


def test_rrm_numba_matches_masked_frozen_reference(reference):
    from SearchLibrium.numba_rrm import (_rrm_negloglik_and_grad_nb,
                                         _rrm_negloglik_nb)

    model = rb.build_rrm()
    X = np.ascontiguousarray(model.X, dtype=float)
    y = np.asarray(model.y, dtype=np.int64)
    avail = np.ascontiguousarray(rb.RRM_AVAIL, dtype=float)
    tol = reference["tolerances"]
    ref = reference["rrm"]
    _check(_rrm_negloglik_nb(rb.RRM_BETA, X, y, avail, True),
           ref["negative_log_likelihood"], tol["value"])
    grad = np.empty(2)
    value = _rrm_negloglik_and_grad_nb(rb.RRM_BETA, X, y, avail, True, grad)
    _check(value, ref["negative_log_likelihood"], tol["value"])
    _check(grad, ref["gradient_nll"], tol["gradient"])


def test_rrm_jax_matches_frozen_all_available_reference(reference, jax_x64):
    # The JAX RRM kernel has no availability argument, so this check uses the
    # all-available design.  Masked RRM is covered by NumPy and Numba above.
    from SearchLibrium.rrm import RandomRegret

    jax, jnp = jax_x64
    X = jnp.asarray(rb.RRM_X)
    y = jnp.asarray(rb.RRM_CHOSEN.astype(np.int64))
    fn = lambda beta: RandomRegret._jax_rrm_negloglik(beta, X, y)
    value, grad = jax.value_and_grad(fn)(jnp.asarray(rb.RRM_BETA))
    tol = reference["tolerances"]
    ref = reference["rrm_all_available"]
    assert np.asarray(value).dtype == np.float64
    _check(value, ref["negative_log_likelihood"], tol["value"])
    _check(grad, ref["gradient_nll"], tol["gradient"])


@pytest.mark.parametrize("avail, ref_key", MIXED_RRM_CASES)
def test_mixed_rrm_numpy_matches_frozen_reference(reference, avail, ref_key):
    model = rb.build_mixed_rrm(avail=avail)
    tol = reference["tolerances"]
    ref = reference[ref_key]
    assert model.n_draws == rb.MRRM_ETA.shape[2]
    probs = model._sim_probs_numpy(rb.MRRM_THETA)
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    assert np.all(probs[np.asarray(avail) == 0] == 0.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    _check(probs, ref["probabilities"], tol["probability"])
    value = model._neg_ll_numpy(rb.MRRM_THETA)
    _check(value, ref["negative_log_likelihood"], tol["value"])
    # The NumPy fallback has no analytic gradient; central differences of its
    # objective must still point along the frozen gradient.
    eps = 1e-6
    grad = np.empty(3)
    for k in range(3):
        step = np.zeros(3)
        step[k] = eps
        grad[k] = (model._neg_ll_numpy(rb.MRRM_THETA + step)
                   - model._neg_ll_numpy(rb.MRRM_THETA - step)) / (2.0 * eps)
    _check(grad, ref["gradient_nll"], tol["gradient"])


@pytest.mark.parametrize("avail, ref_key", MIXED_RRM_CASES)
def test_mixed_rrm_jax_matches_frozen_reference(reference, jax_x64, avail,
                                                 ref_key):
    from SearchLibrium.mixedrrm import MixedRandomRegret

    jax, jnp = jax_x64
    model = rb.build_mixed_rrm(avail=avail)
    D = model.X[:, None, :, :] - model.X[:, :, None, :]
    fn = lambda theta: MixedRandomRegret._jax_mrrm_negloglik(
        theta,
        jnp.asarray(D),
        jnp.asarray(np.asarray(model.y, dtype=np.int32)),
        jnp.asarray(rb.MRRM_ETA),
        jnp.asarray(rb.MRRM_UNI),
        jnp.asarray(model.fixed_idx, dtype=jnp.int32),
        jnp.asarray(model.rand_idx, dtype=jnp.int32),
        jnp.asarray(np.asarray(model.dist_ids, dtype=np.int32)),
        jnp.asarray(avail),
        reg_pen=0.0,
        sd_pen=0.0,
    )
    value, grad = jax.value_and_grad(fn)(jnp.asarray(rb.MRRM_THETA))
    tol = reference["tolerances"]
    ref = reference[ref_key]
    assert np.asarray(value).dtype == np.float64
    _check(value, ref["negative_log_likelihood"], tol["value"])
    _check(grad, ref["gradient_nll"], tol["gradient"])


@pytest.mark.parametrize("avail, ref_key", MIXED_RRM_CASES)
def test_mixed_rrm_numba_matches_frozen_reference(reference, avail, ref_key):
    from SearchLibrium.numba_rrm import _mrrm_negloglik_and_grad_nb

    model = rb.build_mixed_rrm(avail=avail)
    D = np.asarray(model.X[:, None, :, :] - model.X[:, :, None, :])
    grad = np.empty(3)
    value = _mrrm_negloglik_and_grad_nb(
        rb.MRRM_THETA, D, np.asarray(model.y, dtype=np.int64),
        rb.MRRM_ETA, rb.MRRM_UNI,
        np.asarray(model.fixed_idx, dtype=np.int64),
        np.asarray(model.rand_idx, dtype=np.int64),
        np.asarray(model.dist_ids, dtype=np.int64),
        np.ascontiguousarray(avail, dtype=float),
        True, 1, 1, 0.0, 0.0, grad,
    )
    tol = reference["tolerances"]
    ref = reference[ref_key]
    _check(value, ref["negative_log_likelihood"], tol["value"])
    _check(grad, ref["gradient_nll"], tol["gradient"])


def test_mixed_logit_panel_numpy_matches_frozen_reference(reference):
    model = rb.build_mixed_logit_panel()
    value, grad = model._get_loglik_gradient(rb.MXL_THETA)[:2]
    tol = reference["tolerances"]
    ref = reference["mixed_logit_panel"]
    _check(value, ref["negative_log_likelihood"], tol["value"])
    _check(grad, ref["gradient_nll"], tol["gradient"])


def test_mixed_logit_panel_jax_matches_frozen_reference(reference, jax_x64):
    from SearchLibrium import MixedLogit

    jax, jnp = jax_x64
    model = rb.build_mixed_logit_panel()
    y = np.asarray(model.y).reshape(model.N, model.P, model.J)
    rvdist = [d for d in model.rvdist if d is not False]
    fn = lambda betas: MixedLogit._jax_mxl_negloglik(
        betas, jnp.asarray(model.X), jnp.asarray(y),
        jnp.asarray(model.panel_info), jnp.asarray(model.draws),
        jnp.asarray(model.fxidx), jnp.asarray(model.rvidx),
        model.Kf, model.Kr, model.Kchol, model.Kbw,
        rvdist, model.correlationLength,
        reg_penalty=0.0, sd_penalty=0.0,
    )
    value, grad = jax.value_and_grad(fn)(jnp.asarray(rb.MXL_THETA))
    tol = reference["tolerances"]
    ref = reference["mixed_logit_panel"]
    assert np.asarray(value).dtype == np.float64
    _check(value, ref["negative_log_likelihood"], tol["value"])
    _check(grad, ref["gradient_nll"], tol["gradient"])


def test_hybrid_numpy_matches_frozen_reference(reference):
    model = rb.build_hybrid(_jax=False)
    assert [str(name) for name in model.coeff_names] == list(rb.HYB_PARAM_NAMES)
    assert np.array_equal(model._blocks["zeta"], rb.HYB_ZETA)
    value = model._numpy_objective()(rb.HYB_PARAMS)
    tol = reference["tolerances"]
    ref = reference["hybrid"]
    _check(value, ref["negative_log_likelihood"], tol["value"])


def test_hybrid_jax_matches_frozen_reference(reference, jax_x64):
    model = rb.build_hybrid(_jax=True)
    fun, jac, _hess = model._jax_objective()
    tol = reference["tolerances"]
    ref = reference["hybrid"]
    value = fun(rb.HYB_PARAMS)
    grad = jac(rb.HYB_PARAMS)
    assert np.asarray(grad).dtype == np.float64
    _check(value, ref["negative_log_likelihood"], tol["value"])
    _check(grad, ref["gradient_nll"], tol["gradient"])
