"""Tests for the latent-class membership intercept / specification handling."""

from __future__ import annotations

import numpy as np
import pytest

from SearchLibrium.latent_class import LatentClassMixedLogit


def _lc_frame(n=500, j=3, seed=5):
    rng = np.random.default_rng(seed)
    beta = np.array([[-1.0, 0.3], [-0.2, 0.9]])
    z = rng.normal(size=n)
    p1 = 1.0 / (1.0 + np.exp(-(1.0 + 0.8 * z)))
    cls = (rng.random(n) < p1).astype(int)
    X, y, ids, alts = [], [], [], []
    for i in range(n):
        x = rng.normal(size=(j, 2))
        u = x @ beta[cls[i]]
        pr = np.exp(u - u.max())
        pr /= pr.sum()
        ch = int(rng.choice(j, p=pr))
        for a in range(j):
            X.append([x[a, 0], x[a, 1], float(a == 1), float(a == 2), z[i]])
            y.append(int(a == ch))
            ids.append(i)
            alts.append(a + 1)
    return np.asarray(X, float), np.asarray(y, float), np.asarray(ids), np.asarray(alts)


def test_membership_intercept_is_prepended():
    X, y, ids, alts = _lc_frame()
    util = ["x1", "x2", "asc2", "asc3"]
    model = LatentClassMixedLogit(
        n_classes=2, maxiter=40, class_maxiter=30, random_state=0,
        n_init=1, membership_intercept=True,
        membership_standardize=True)
    model.setup(
        X=X, y=y, varnames=util + ["z"], ids=ids, alts=alts,
        class_params_spec=[util] * 2, membership_vars=["z"])
    assert model.K_membership == 2
    assert model.membership_vars[0] == "_inter"
    assert np.allclose(model.X_membership[:, 0], 1.0)
    # Standardisation must not turn the intercept column into zeros.
    assert np.allclose(model.X_membership[:, 0], 1.0)
    model.fit(em_method="squarem")
    assert np.asarray(model.class_gammas).shape == (1, 2)
    assert np.isfinite(model.loglik)


def test_inter_marker_in_member_spec_enables_intercept():
    X, y, ids, alts = _lc_frame(n=300)
    util = ["x1", "x2", "asc2", "asc3"]
    spec = np.array([["_inter", "z"]], dtype=object)
    model = LatentClassMixedLogit(
        n_classes=2, maxiter=20, class_maxiter=20, random_state=0,
        n_init=1, membership_standardize=False)
    model.setup(
        X=X, y=y, varnames=util + ["z"], ids=ids, alts=alts,
        class_params_spec=[util] * 2, member_params_spec=spec)
    assert model.K_membership == 2
    assert model.membership_vars == ["_inter", "z"]
    assert np.allclose(model.X_membership[:, 0], 1.0)


def test_member_spec_without_intercept_keeps_legacy_behaviour():
    X, y, ids, alts = _lc_frame(n=300)
    util = ["x1", "x2", "asc2", "asc3"]
    model = LatentClassMixedLogit(
        n_classes=2, maxiter=20, class_maxiter=20, random_state=0,
        n_init=1)
    model.setup(
        X=X, y=y, varnames=util + ["z"], ids=ids, alts=alts,
        class_params_spec=[util] * 2, membership_vars=["z"])
    assert model.K_membership == 1
    assert model.membership_vars == ["z"]
    assert not np.allclose(model.X_membership[:, 0], 1.0)
