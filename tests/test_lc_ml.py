"""Tests for the ML-guided latent-class workflow (SearchLibrium.lc_ml)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from SearchLibrium.lc_ml import (
    MembershipDiscovery,
    discover_membership,
    fit_latent_classes,
    search_joint_latent_class,
    search_within_classes,
)


def _make_lc_frame(n=900, j=3, seed=13):
    rng = np.random.default_rng(seed)
    beta = np.array([[-1.2, 0.4], [-0.2, 1.1]])
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    p1 = 1.0 / (1.0 + np.exp(-(0.4 + 1.8 * z1 - 1.2 * z2)))
    cls = (rng.random(n) < p1).astype(int)
    rows = []
    for i in range(n):
        x = rng.normal(size=(j, 2))
        u = x @ beta[cls[i]]
        pr = np.exp(u - u.max())
        pr /= pr.sum()
        chosen = int(rng.choice(j, p=pr))
        for a in range(j):
            rows.append({
                "choice_id": i,
                "alt": a + 1,
                "choice": int(a == chosen),
                "ind_id": i,
                "x1": x[a, 0],
                "x2": x[a, 1],
                "asc2": float(a == 1),
                "asc3": float(a == 2),
                "z1": z1[i],
                "z2": z2[i],
                "z3": rng.normal(),
            })
    return pd.DataFrame(rows), ["x1", "x2", "asc2", "asc3"]


@pytest.fixture(scope="module")
def fitted():
    df, util = _make_lc_frame()
    model = fit_latent_classes(
        df, util, n_classes=2, n_init=2, maxiter=80, class_maxiter=60,
        smart_init=True, seed=0)
    persons = df.drop_duplicates("ind_id").set_index("ind_id")[
        ["z1", "z2", "z3"]]
    return df, util, model, persons


@pytest.fixture(scope="module")
def manual_discovery(fitted):
    """Deterministic posterior with the same membership signal.

    This isolates the ML stage from EM's local optima / label switching, so the
    test is about ``discover_membership`` rather than about LC recovery.
    """
    df, util, model, persons = fitted
    z1 = persons["z1"].to_numpy()
    z2 = persons["z2"].to_numpy()
    p1 = 1.0 / (1.0 + np.exp(-(0.4 + 1.8 * z1 - 1.2 * z2)))
    posterior = np.column_stack([1.0 - p1, p1])
    disc = discover_membership(
        posterior=posterior, person_frame=persons,
        candidate_vars=["z1", "z2", "z3"], top_k=2, cv=3,
        n_estimators=200, importance_repeats=3, random_state=0)
    return disc, persons


def test_fit_latent_classes_returns_two_segments(fitted):
    df, util, model, persons = fitted
    assert model.n_classes == 2
    assert model.posterior.shape == (df["ind_id"].nunique(), 2)
    assert np.all(np.asarray(model.class_probs) > 0.10)
    assert np.isfinite(model.loglik)
    assert np.isfinite(model.bic)


def test_discover_membership_selects_signal_and_predicts(manual_discovery):
    disc, persons = manual_discovery
    assert isinstance(disc, MembershipDiscovery)
    assert disc.selected_vars
    assert len(disc.selected_vars) == 2
    assert set(disc.selected_vars) == {"z1", "z2"}
    assert disc.cv_auc > 0.85
    assert disc.cv_accuracy > 0.80
    proba = disc.predict_proba(persons)
    assert proba.shape == (len(persons), 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-8)
    spec = disc.member_params_spec(include_intercept=True)
    assert spec.shape == (1, 3)
    assert spec[0, 0] == "_inter"


def test_search_within_classes_runs_per_segment(fitted, manual_discovery, tmp_path):
    df, util, model, persons = fitted
    disc, _ = manual_discovery
    assignment = pd.Series(disc.hard_labels, index=persons.index)
    results = search_within_classes(
        df, assignment, utility_vars=util, choice_set=[1, 2, 3],
        p_val=0.20, ctrl=(40, 0.01, 4, 2), output_dir=str(tmp_path))
    assert set(results) == {0, 1}
    for sol in results.values():
        assert sol is not None
        assert np.isfinite(float(sol.get("bic")))
        assert sol.get("converged")


def test_search_joint_latent_class_smoke(fitted, manual_discovery, tmp_path):
    df, util, model, persons = fitted
    disc, _ = manual_discovery
    keep = set(persons.index[:200])
    sub = df[df["ind_id"].isin(keep)].reset_index(drop=True)
    sol = search_joint_latent_class(
        sub, disc, utility_vars=["x1", "x2", "asc2"],
        choice_set=[1, 2, 3], p_val=0.30, ctrl=(50, 0.1, 3, 3),
        output_dir=str(tmp_path / "joint"),
        param_kwargs={"maxiter": 100, "lc_n_init": 1,
                      "lc_smart_init": True})
    assert sol is not None
    assert sol.get("class_params_spec") is not None
    assert sol.get("member_params_spec") is not None
    assert np.isfinite(float(sol.get("bic", np.inf)))
