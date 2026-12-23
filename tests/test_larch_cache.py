"""Reuse between Larch candidates (#30): compiled likelihoods, seeded draws and
data loading are shared, and nothing mutable leaks from one candidate to the next."""
import gc
import weakref

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("larch")
pytest.importorskip("jax")

from SearchLibrium import larch_cache  # noqa: E402
from SearchLibrium.larch_models import LarchMixedLogit, LarchMNL  # noqa: E402

VARS = ["x", "time", "inc"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    n, J = 200, 3
    inc, x, t = rng.normal(size=n), rng.normal(size=(n, J)), rng.uniform(0, 2, (n, J))
    taste = np.repeat(rng.normal(size=n // 4), 4)
    v = 0.5 * x - (1 + 0.5 * taste)[:, None] * t + np.outer(inc, [0, 0.4, -0.3])
    ch = np.argmax(v + rng.gumbel(size=(n, J)), axis=1)
    return pd.DataFrame({
        "cid": np.repeat(np.arange(n), J), "alt": np.tile(np.arange(J), n),
        "pid": np.repeat(np.arange(n) // 4, J), "x": x.ravel(), "time": t.ravel(),
        "inc": np.repeat(inc, J), "ch": (np.arange(J) == ch[:, None]).ravel().astype(int)})


@pytest.fixture(autouse=True)
def fresh_cache():
    larch_cache.clear()
    yield
    larch_cache.clear()


def _fit(df, randvars=None, varnames=("x", "time"), panels=True, **kw):
    cls = LarchMixedLogit if randvars else LarchMNL
    args = dict(X=df[list(varnames)].to_numpy(), y=df["ch"], varnames=list(varnames),
                alts=df["alt"], ids=df["cid"], n_draws=20, draw_seed=1, ftol=1e-8)
    if randvars:
        args.update(randvars=randvars, panels=df["pid"] if panels else None)
    else:
        args.update(compute_engine="jax")
    args.update(kw)
    m = cls().setup(**args)
    m.fit()
    assert m.converged
    return m


def _same(a, b, atol=0.0):
    assert list(a.coeff_names) == list(b.coeff_names)
    np.testing.assert_allclose(a.loglik, b.loglik, rtol=0, atol=atol)
    np.testing.assert_allclose(a.coeff_est, b.coeff_est, rtol=0, atol=atol)
    np.testing.assert_allclose(a.stderr, b.stderr, rtol=0, atol=atol)


def test_same_structure_reuses_compiled_functions(data):
    _fit(data, {"time": "n"})
    compiled = larch_cache.info()["compiled"].misses
    assert compiled > 0
    _fit(data, {"x": "n"})  # another random variable, same structure
    info = larch_cache.info()["compiled"]
    assert info.misses == compiled and info.hits >= compiled


def test_different_structure_is_compiled_separately(data):
    _fit(data, {"time": "n"})
    before = larch_cache.info()["compiled"].misses
    _fit(data, {"time": "u"})
    assert larch_cache.info()["compiled"].misses > before


@pytest.mark.parametrize("randvars,kw", [
    ({"time": "n"}, {}),
    ({"time": "tn"}, {}),
    ({"x": "ln", "time": "nln"}, {"panels": False}),
    ({"x": "u", "time": "t"}, {"common_draws": True}),
    ({"x": "n", "time": "n"}, {"corvars": ["x", "time"]}),
    ({"inc": "n"}, {"varnames": VARS, "isvars": ["inc"]}),
    (None, {"varnames": VARS, "isvars": ["inc"]}),
])
def test_reused_functions_match_stock_larch(data, randvars, kw):
    stock = _fit(data, randvars, reuse=False, **kw)
    assert larch_cache.info()["compiled"].misses == 0
    cold = _fit(data, randvars, **kw)
    warm = _fit(data, randvars, **kw)
    assert larch_cache.info()["compiled"].hits > 0
    _same(cold, stock, atol=1e-6)
    _same(warm, cold)


def test_availability_is_honoured_after_reuse(data):
    avail = np.ones(len(data))
    drop = (data["alt"] == 2) & (data["ch"] == 0) & (data["cid"] % 2 == 0)
    avail[drop.to_numpy()] = 0
    full = _fit(data, {"time": "n"}, avail=np.ones(len(data)))
    masked = _fit(data, {"time": "n"}, avail=avail)
    stock = _fit(data, {"time": "n"}, avail=avail, reuse=False)
    _same(masked, stock, atol=1e-6)
    assert abs(masked.loglik - full.loglik) > 1


def test_tn_sign_is_not_shared_between_candidates(data):
    flipped = data.assign(time=-data["time"])
    neg = _fit(data, {"time": "tn"})
    pos = _fit(flipped, {"time": "tn"})
    names = list(neg.coeff_names)
    i = names.index("time")
    assert neg.coeff_est[i] < 0 < pos.coeff_est[i]
    _same(pos, _fit(flipped, {"time": "tn"}, reuse=False), atol=1e-6)


def test_later_candidates_do_not_change_earlier_ones(data):
    first = _fit(data, {"time": "n"})
    pvals = np.array(first._larch_model.pvals)
    loglike = first._larch_model.loglike()
    other = data.assign(time=data["time"] * 2 + 1, x=-data["x"])
    _fit(other, {"time": "n"})
    larch_model = first._larch_model
    np.testing.assert_array_equal(larch_model.pvals, pvals)
    assert larch_model.loglike() == loglike
    _same(_fit(data, {"time": "n"}), first)


def test_cache_does_not_keep_candidates_alive(data):
    model = _fit(data, {"time": "n"})
    ref = weakref.ref(model._larch_model)
    assert larch_cache.info()["compiled"].size > 0
    del model
    gc.collect()
    assert ref() is None


def test_seeded_draws_are_shared_and_read_only(data):
    a = _fit(data, {"time": "n"})._larch_model._draws
    b = _fit(data, {"x": "n"})._larch_model._draws
    assert a is b
    with pytest.raises(ValueError):
        a[0] = 0.5
    c = _fit(data, {"x": "n"}, draw_seed=2)._larch_model._draws
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("panels", [True, False])
def test_requested_halton_draws_are_the_ones_used(data, panels, reuse):
    """Larch discarded injected draws and silently used its own instead."""
    from SearchLibrium.Halton import Halton
    m = _fit(data, {"time": "n"}, panels=panels, draw_method="halton", reuse=reuse)
    people = 50 if panels else 200
    want = Halton(use_sobol=False, seed=1).generate_draws(people, 20, 1)
    np.testing.assert_allclose(m._larch_model._draws, want.transpose(0, 2, 1))


def test_cache_is_bounded_and_can_be_cleared(data, monkeypatch):
    monkeypatch.setattr(larch_cache._compiled, "maxsize", 2)
    _fit(data, {"time": "n"})
    _fit(data, {"time": "u"})
    assert larch_cache.info()["compiled"].size == 2
    from SearchLibrium.sparseea_agds import reclaim_memory
    reclaim_memory(force=True)
    assert larch_cache.info()["compiled"].size == 0
    assert larch_cache.info()["draws"].size == 0


@pytest.mark.parametrize("engine", ["jax", "numba"])
def test_plain_columns_need_no_generated_code(data, engine, monkeypatch):
    import sharrow
    stock = _fit(data, compute_engine=engine, reuse=False)
    calls, original = [], sharrow.DataTree.setup_flow

    def spy(self, *a, **k):
        calls.append(a)
        return original(self, *a, **k)

    monkeypatch.setattr(sharrow.DataTree, "setup_flow", spy)
    fast = _fit(data, compute_engine=engine)
    assert not calls
    _same(fast, stock, atol=1e-6)
    np.testing.assert_array_equal(fast._larch_model.dataset["ca"],
                                  stock._larch_model.dataset["ca"])


def test_search_can_turn_reuse_off(data):
    from SearchLibrium.search import Parameters, Search
    s = Search(Parameters(
        criterions=[("bic", -1)], df=data, varnames=["x", "time"],
        asvarnames=["x", "time"], isvarnames=[], choice_set=[0, 1, 2],
        choices=data["ch"].to_numpy(), alt_var=data["alt"].to_numpy(),
        choice_id=data["cid"].to_numpy(), ind_id=data["pid"].to_numpy(),
        models=["larch_mixed"], n_draws=20, larch_opts={"reuse": False}))
    s.evaluate_larch_mixed({"asvars": ["x", "time"], "isvars": [], "asc_ind": False,
                            "randvars": {"time": "n"}, "corvars": [], "bcvars": []})
    assert larch_cache.info()["compiled"].misses == 0
