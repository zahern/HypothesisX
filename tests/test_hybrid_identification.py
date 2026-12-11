"""Latent identification of the hybrid choice model (issue #17).

The scale of every construct is fixed by drawing ``zeta`` as a unit standard
normal.  These tests pin that strategy and the flags that guard it.
"""
import logging

import numpy as np
import pytest

from SearchLibrium.hybrid_choice import HybridChoiceModel
from tests.test_hybrid_choice import _iclv_data


def _two_latent(n=120, seed=3, **over):
    """Two constructs, two Gaussian indicators each."""
    X, y, ids, alts, case_frame, truth = _iclv_data(n=n)
    rng = np.random.default_rng(seed)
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
    # second fixed loading may appear.
    assert not any("psi" in name or "var_zeta" in name for name in names)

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


def test_a_known_identified_model_has_a_finite_hessian():
    model = _two_latent(n_draws=16, maxiter=40)
    model.fit()

    assert model.Hinv is not None
    assert np.all(np.isfinite(model.Hinv))
    stderr = np.asarray(model.stderr, dtype=float)
    assert stderr.shape == (len(model.coeff_names),)
    assert np.all(np.isfinite(stderr))
    assert np.any(stderr > 1e-6)


def test_each_loading_belongs_to_its_own_construct():
    model = _two_latent()
    names = [str(n) for n in model.coeff_names]

    for lv in model._layout["lvs"]:
        for name in names[lv["lambda"]]:
            assert name.startswith("lambda_%s_" % lv["name"])
        for name in names[lv["alpha"]]:
            assert name.startswith("alpha_%s_" % lv["name"])
