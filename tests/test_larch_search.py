"""Larch-backed candidate search (#30): native/Larch agreement, comparable
objectives, determinism, held-out scoring, clear failures, end-to-end AGDS."""
import copy
import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("larch")
pytest.importorskip("jax")

from SearchLibrium.larch_models import LarchMixedLogit  # noqa: E402
from SearchLibrium.search import Parameters, Search  # noqa: E402

ASVARS = ["asc1", "asc2", "x", "time"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    rows, case = [], 0
    for person in range(150):
        b_time, inc = -1.0 + 0.8 * rng.normal(), rng.normal()
        for _ in range(4):
            x, t = rng.normal(size=3), rng.uniform(0, 2, size=3)
            v = (0.5 * x + b_time * t + np.array([0, 0.3, -0.2])
                 + np.array([0, 0.5, -0.4]) * inc)
            ch = int(np.argmax(v + rng.gumbel(size=3)))
            for j in range(3):
                rows.append((person, case, j, float(j == 1), float(j == 2),
                             x[j], t[j], inc, int(j == ch)))
            case += 1
    return pd.DataFrame(rows, columns=["pid", "cid", "alt", *ASVARS, "inc", "ch"])


def _search(df, criterions=(("bic", -1),), **kw):
    args = dict(
        criterions=list(criterions), df=df, varnames=ASVARS + ["inc"],
        asvarnames=ASVARS, isvarnames=["inc"], choice_set=[0, 1, 2],
        choices=df["ch"].to_numpy(), alt_var=df["alt"].to_numpy(),
        choice_id=df["cid"].to_numpy(), ind_id=df["pid"].to_numpy(),
        models=["multinomial", "larch_mnl", "mixed_logit", "larch_mixed"],
        n_draws=200, auto_as_is=False, l1_penalty=0.0, l2_penalty=0.0,
        pval_penalty=0.0, larch_opts={"draw_method": "halton"})
    args.update(kw)
    return Search(Parameters(**args))


def _sol(**kw):
    sol = {"asvars": list(ASVARS), "isvars": ["inc"], "asc_ind": False,
           "randvars": {}, "corvars": [], "bcvars": []}
    sol.update(kw)
    return copy.deepcopy(sol)


def _coef(model):
    # native reports isvars as 'inc.1', Larch as 'inc_1'
    return {str(n).replace("inc.", "inc_"): float(v)
            for n, v in zip(model.coeff_names, model.coeff_est)}


def _assert_same_fit(native, larch, ll_tol, coef_tol):
    assert native.loglik == pytest.approx(larch.loglik, abs=ll_tol)
    a, b = _coef(native), _coef(larch)
    assert a.keys() == b.keys()
    for name in a:
        assert a[name] == pytest.approx(b[name], abs=coef_tol), name


def test_native_and_larch_mnl_agree(data):
    s = _search(data)
    native = s.evaluate_mnl(_sol())[-1]["model"]
    larch = s.evaluate_larch_mnl(_sol())[-1]["model"]
    _assert_same_fit(native, larch, ll_tol=0.02, coef_tol=0.01)


@pytest.mark.parametrize("engine", ["numba", "jax"])
def test_larch_mnl_stops_at_the_maximum(data, engine):
    """Stock Larch 6.0.46 drops the last case from numba's ``d_logloss``, so
    SLSQP reported success with score entries near 1."""
    s = _search(data, larch_opts={"compute_engine": engine})
    m = s.evaluate_larch_mnl(_sol())[-1]["model"]._larch_model
    assert m.compute_engine == engine
    score = np.asarray(m.d_loglike(m.pvals), dtype=float)
    np.testing.assert_allclose(
        np.asarray(m.d_logloss(m.pvals)), -score / m.total_weight(), atol=1e-8)
    assert np.abs(score).max() < 0.3


@pytest.mark.parametrize("dist", ["n", "u", "t", "nln"])
def test_native_and_larch_panel_mixed_logit_agree(data, dist):
    out = _search(data).compare_mixed_implementations(
        _sol(randvars={"time": dist}), n_draws=200)
    _assert_same_fit(out["native"], out["larch"], ll_tol=0.25, coef_tol=0.03)


def test_larch_honours_the_search_pval_penalty(data):
    """An insignificant parameter costs what ``pval_penalty`` says, not the
    model default, or native and Larch candidates rank on different scales."""
    df = data.assign(x=np.random.default_rng(0).normal(size=len(data)))
    free = _search(df).evaluate_larch_mnl(_sol())
    taxed = _search(df, pval_penalty=7.0).evaluate_larch_mnl(_sol())
    assert taxed[-1]["model"].loglik == pytest.approx(free[-1]["model"].loglik)
    lost = free[2] - taxed[2]
    assert lost > 0 and lost % 7.0 == pytest.approx(0.0, abs=1e-6)


def test_intercept_isvar_requests_constants_like_native(data):
    sol = _sol(asvars=["x", "time"], isvars=["intercept", "inc"])
    model = _search(data).evaluate_larch_mnl(sol)[-1]["model"]
    assert {"ASC_1", "ASC_2", "inc_1", "inc_2"} <= set(_coef(model))


def test_larch_mixed_candidate_is_deterministic(data):
    sols = [_sol(randvars={"time": "n", "x": "u"}) for _ in range(2)]
    a, b = (_search(data).evaluate_larch_mixed(s) for s in sols)
    assert a[:3] == b[:3]


def test_larch_mixed_held_out_mae(data):
    s = _search(data, criterions=[("bic", -1), ("mae", -1)], val_share=0.25)
    with warnings.catch_warnings():
        # the maxiter=0 scoring pass must not be reported as a failed fit
        warnings.filterwarnings("error", message="Larch optimiser did not")
        out = s.evaluate_larch_mixed(_sol(randvars={"time": "tn"}))
    assert np.isfinite(out[3]) and 0 <= out[3] < 15
    assert out[-1]["model"].tn_signs == {"B_time": -1.0}


@pytest.mark.parametrize("kw, reason", [
    (dict(randvars={"time": "weibull"}), "Unsupported Larch mixing"),
    (dict(randvars={"time": "n", "x": "u"}, corvars=["time", "x"]),
     "require Normal"),
])
def test_unsupported_mixed_specs_fail_clearly(data, kw, reason):
    model = LarchMixedLogit().setup(
        X=data[ASVARS].to_numpy(), y=data["ch"], varnames=list(ASVARS),
        alts=data["alt"], ids=data["cid"], n_draws=10, **kw)
    with pytest.warns(RuntimeWarning, match=reason):
        model.fit()
    assert not model.converged and model.loglik == -np.inf


def test_generated_correlated_coefficients_are_normal(data):
    """Larch rejects non-Normal correlated coefficients, so a candidate that
    asks for them wastes a fit."""
    s = _search(data, models=["larch_mnl", "larch_mixed"], random_state=0,
                allow_random=True, allow_corvars=True, distr=["n", "u"])
    correlated = 0
    for _ in range(200):
        sol = s.generate_solution()
        for candidate in (copy.deepcopy(sol), s.perturb_add_corfeature(sol)):
            correlated += bool(candidate["corvars"])
            assert len(candidate["corvars"]) != 1
            assert all(candidate["randvars"][v] == "n"
                       for v in candidate["corvars"]), candidate["randvars"]
    assert correlated


def test_agds_searches_larch_models_end_to_end(data, monkeypatch, tmp_path):
    from SearchLibrium.call_meta import call_agds
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    fits, original = [], Search.fit_larch

    def spy(self, cls_name, *args, **kw):
        model = original(self, cls_name, *args, **kw)
        fits.append((cls_name, dict(kw.get("randvars") or {}),
                     list(kw.get("corvars") or []), kw.get("panels"), model))
        return model

    monkeypatch.setattr(Search, "fit_larch", spy)
    df = data[data["pid"] < 60]
    param = _search(df, models=["larch_mnl", "larch_mixed"], n_draws=20,
                    random_state=0, allow_random=True, allow_corvars=True,
                    distr=["n", "ln", "nln", "tn", "u", "t", "f"]).param
    best = call_agds(param, ctrl=(3, 1, 0.9, 0.5))

    assert best["model_n"] in {"larch_mnl", "larch_mixed"}
    assert np.isfinite(best.obj(0))
    assert any(name == "LarchMixedLogit" for name, *_ in fits)
    for name, randvars, corvars, panels, model in fits:
        if name == "LarchMNL":
            assert not randvars
        else:
            assert randvars and "f" not in randvars.values()
            assert panels is not None
            assert all(randvars.get(v) == "n" for v in corvars)
            assert any(str(n).startswith(("sd.", "chol."))
                       for n in model.coeff_names)


@pytest.mark.parametrize("kind", ["numba", "jax", "nested", "mixed", "latent"])
def test_unavailable_alternatives_are_excluded(data, kind):
    """Availability used to be ignored without any warning."""
    from SearchLibrium.larch_models import (
        LarchLatentClass, LarchMNL, LarchNestedLogit)
    cols = ["x", "time"]
    avail = np.ones(len(data))
    avail[((data["alt"] == 2) & (data["ch"] == 0)
           & (data["cid"] % 2 == 0)).to_numpy()] = 0
    cls, kw = {
        "numba": (LarchMNL, {"compute_engine": "numba"}),
        "jax": (LarchMNL, {"compute_engine": "jax"}),
        "nested": (LarchNestedLogit, {"nests": {"a": [0], "b": [1, 2]}}),
        "mixed": (LarchMixedLogit, {"randvars": {"time": "n"}, "n_draws": 20}),
        "latent": (LarchLatentClass, {"num_classes": 2,
                                      "class_params_spec": [cols, cols]}),
    }[kind]

    def fit(availability):
        m = cls().setup(X=data[cols].to_numpy(), y=data["ch"], varnames=cols,
                        alts=data["alt"], ids=data["cid"], fit_intercept=False,
                        avail=availability, ftol=1e-9, **kw)
        m.fit()
        return m

    masked, full = fit(avail), fit(None)
    assert masked.converged
    assert masked.loglik > full.loglik + 10
    if kind in {"numba", "jax"}:
        v = data[cols].to_numpy() @ np.array(
            [_coef(masked)[c] for c in cols])
        expv = (np.exp(v) * avail).reshape(-1, 3)
        chosen = data["ch"].to_numpy().reshape(-1, 3).astype(bool)
        by_hand = np.log(expv[chosen] / expv.sum(axis=1)).sum()
        assert masked.loglik == pytest.approx(by_hand, abs=1e-6)


def test_search_fits_nested_candidates_with_their_nests(data):
    s = _search(data, models=["larch_nested"], nests={"a": [0], "b": [1, 2]})
    result = s.evaluate_larch_nested(_sol(model_n="larch_nested"))
    model = result[-1]["model"]
    assert model.converged and np.isfinite(result[1])
    assert "Mu_b" in _coef(model)
