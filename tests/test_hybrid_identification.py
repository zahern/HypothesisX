"""Latent identification of the hybrid choice model (issue #17).

The scale of every construct is fixed by drawing ``zeta`` as a unit standard
normal.  These tests pin that strategy and the flags that guard it.
"""
import logging

import numpy as np
import pytest

from SearchLibrium.hybrid_choice import HybridChoiceModel
from tests.test_hybrid_choice import _iclv_data


def _two_latent(n=200, seed=3, **over):
    """Two constructs, two Gaussian indicators each.

    The first construct uses the indicators of ``_iclv_data`` (loadings 1.0 and
    0.8).  The second is a real latent factor of its own, ``eta2 = 0.6 z +
    zeta2`` with loadings 1.1 and 0.9, so both constructs are identified in the
    reference data.  Its indicators must not be driven by ``z`` alone: that
    leaves the loadings at about zero, where the Hessian is singular.
    """
    X, y, ids, alts, case_frame, truth = _iclv_data(n=n)
    rng = np.random.default_rng(seed)
    eta2 = 0.6 * truth["z"] + rng.standard_normal(n)
    frame = dict(case_frame)
    frame["i3"] = 0.4 + 1.1 * eta2 + 0.6 * rng.standard_normal(n)
    frame["i4"] = -0.2 + 0.9 * eta2 + 0.5 * rng.standard_normal(n)
    kwargs = dict(
        X=X, y=y, varnames=["cost"], alts=alts, ids=ids,
        latent_spec={
            "safety": {"indicators": ["i1", "i2"], "structural": ["z"]},
            "environment": {"indicators": ["i3", "i4"],
                            "structural": ["z"]},
        },
        choice_lvs=None, case_ids=np.unique(ids), case_frame=frame,
        n_draws=64, draw_seed=0,
    )
    kwargs.update(over)
    model = HybridChoiceModel(_jax=False)
    model.setup(**kwargs)
    return model


def test_every_construct_uses_one_normalisation():
    model = _two_latent()
    names = [str(n) for n in model.coeff_names]
    lvs = model._layout["lvs"]

    assert [lv["name"] for lv in lvs] == ["safety", "environment"]
    for lv in lvs:
        # one loading per indicator, and a free intercept and error scale for
        # each Gaussian item
        assert len(names[lv["lambda"]]) == 2
        assert len(names[lv["alpha"]]) == 2
        assert len(names[lv["logsigma"]]) == 2
    # The scale is fixed by the unit draw, so no disturbance variance and no
    # second fixed loading may appear: the model uses one strategy, not both.
    assert not any("psi" in name or "var_zeta" in name for name in names)
    for lv in lvs:
        for k in range(lv["lambda"].start, lv["lambda"].stop):
            assert model._bounds[k] == (None, None), names[k]

    zeta = model._blocks["zeta"]
    assert zeta.shape[1] == 2
    assert abs(float(zeta.mean())) < 1e-12
    assert abs(float(zeta.std()) - 1.0) < 0.2


def test_a_single_indicator_construct_is_flagged(caplog):
    with caplog.at_level(logging.WARNING, logger="SearchLibrium.hybrid_choice"):
        model = _two_latent(latent_spec={
            "safety": {"indicators": ["i1"], "structural": ["z"]}})

    text = " ".join(record.getMessage() for record in caplog.records)
    assert "weakly identified" in text
    # It is a warning, not an error: the model still builds.
    assert len(model.coeff_names) > 0


def test_a_two_indicator_construct_is_not_flagged(caplog):
    # The flag must stay quiet on the identified case, or it says nothing.
    with caplog.at_level(logging.WARNING, logger="SearchLibrium.hybrid_choice"):
        _two_latent()

    text = " ".join(record.getMessage() for record in caplog.records)
    assert "weakly identified" not in text


def test_a_repeated_indicator_in_one_construct_is_named():
    # A name listed twice is a typo, not a cross-loading; the message must not
    # name the same construct on both sides.
    with pytest.raises(ValueError, match="indicator 'i1' is listed twice"):
        _two_latent(latent_spec={
            "safety": {"indicators": ["i1", "i1"], "structural": ["z"]}})


def test_a_known_identified_model_has_a_finite_hessian():
    model = _two_latent(n_draws=128, maxiter=300)
    model.fit()

    assert model.converged
    assert model.Hinv is not None
    assert np.all(np.isfinite(model.Hinv))
    stderr = np.asarray(model.stderr, dtype=float)
    assert stderr.shape == (len(model.coeff_names),)
    assert np.all(np.isfinite(stderr))
    # A singular direction reports a tiny error, not a real one.
    assert np.all(stderr > 1e-3)

    # Each loading lies within three of its own standard errors of the value
    # the data were built with.  Measured at n_draws=128: the differences are
    # -0.06, -0.07, +0.16 and -0.01, or -0.8, -1.0, +2.1 and -0.1 standard
    # errors.  The earlier reference data had no second factor: its loadings
    # collapsed to 0.09 with an error near zero, which this rule catches.
    names = [str(n) for n in model.coeff_names]
    est = np.asarray(model.coeff_est, dtype=float)
    for name, truth in (("lambda_safety_i1", 1.0),
                        ("lambda_safety_i2", 0.8),
                        ("lambda_environment_i3", 1.1),
                        ("lambda_environment_i4", 0.9)):
        k = names.index(name)
        assert abs(est[k] - truth) <= 3.0 * stderr[k], name


def test_each_loading_belongs_to_its_own_construct():
    model = _two_latent()
    names = [str(n) for n in model.coeff_names]

    for lv in model._layout["lvs"]:
        for name in names[lv["lambda"]]:
            assert name.startswith("lambda_%s_" % lv["name"])
        for name in names[lv["alpha"]]:
            assert name.startswith("alpha_%s_" % lv["name"])
