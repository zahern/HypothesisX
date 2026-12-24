"""Each complex Larch family recovers known parameters (#30)."""
import numpy as np
import pytest
from scipy.optimize import minimize

pytest.importorskip("larch")
pytest.importorskip("jax")

from SearchLibrium.larch_models import (  # noqa: E402
    LarchLatentClass, LarchMixedLogit, LarchNestedLogit)
from SearchLibrium.multinomial_nested import CrossNestedLogit  # noqa: E402

COLS = ["x", "time"]


def _fit(cls, X, choice, people=None, **kw):
    n, J, _ = X.shape
    m = cls().setup(
        X=X.reshape(n * J, 2), varnames=COLS, fit_intercept=False,
        y=(np.arange(J) == choice[:, None]).ravel().astype(int),
        alts=np.tile(np.arange(J), n), ids=np.repeat(np.arange(n), J),
        panels=None if people is None else np.repeat(people, J), **kw)
    m.fit()
    assert m.converged
    return m, dict(zip(map(str, m.coeff_names), np.asarray(m.coeff_est, float)))


def test_nested_logit_recovers_the_nest_parameter():
    rng = np.random.default_rng(0)
    n, mu = 6000, 0.5
    X = np.stack([rng.normal(size=(n, 4)), rng.uniform(0, 2, (n, 4))], axis=-1)
    v = X @ [0.8, -1.0]
    nests = np.array([[0, 1], [2, 3]])
    within = np.exp(v[:, nests] / mu)
    upper = within.sum(-1) ** mu
    p_nest = upper / upper.sum(1, keepdims=True)
    p = (p_nest[..., None] * within / within.sum(-1, keepdims=True)).reshape(n, 4)
    choice = (rng.random((n, 1)) > p.cumsum(1)).sum(1).clip(0, 3)
    m, est = _fit(LarchNestedLogit, X, choice, nests={"a": [0, 1], "b": [2, 3]})
    assert est["x"] == pytest.approx(0.8, abs=0.08)
    assert est["time"] == pytest.approx(-1.0, abs=0.1)
    others = [v for k, v in est.items() if k not in COLS]
    assert others and np.allclose(others, mu, atol=0.08), est


@pytest.mark.parametrize("dist", ["n", "u", "t"])
def test_mixed_logit_recovers_mean_and_spread(dist):
    rng = np.random.default_rng(1)
    people, T = 500, 8
    X = np.stack([rng.normal(size=(people * T, 3)),
                  rng.uniform(0, 2, (people * T, 3))], axis=-1)
    z = {"n": rng.normal(size=people), "u": rng.uniform(-1, 1, people),
         "t": rng.triangular(-1, 0, 1, people)}[dist]
    spread = {"n": 0.8, "u": 1.5, "t": 2.0}[dist]
    person = np.repeat(np.arange(people), T)
    b = -1.0 + spread * z[person]
    v = 0.6 * X[..., 0] + b[:, None] * X[..., 1]
    choice = np.argmax(v + rng.gumbel(size=v.shape), axis=1)
    m, est = _fit(LarchMixedLogit, X, choice, person, randvars={"time": dist},
                  n_draws=100, draw_method="halton")
    se = dict(zip(map(str, m.coeff_names), np.asarray(m.stderr, float)))
    for name, truth in {"x": 0.6, "time": -1.0, "sd.time": spread}.items():
        value = abs(est[name]) if name.startswith("sd.") else est[name]
        assert se[name] < 0.2
        assert abs(value - truth) < 3 * se[name], (name, value, truth, se[name])


def test_latent_class_recovers_both_classes():
    rng = np.random.default_rng(2)
    n = 6000
    X = np.stack([rng.normal(size=(n, 3)), rng.uniform(-2, 2, (n, 3))], axis=-1)
    truth = np.array([[2.0, 0.0], [0.0, -2.0]])
    cls = (rng.random(n) < 0.4).astype(int)
    v = np.einsum("njk,nk->nj", X, truth[cls])
    choice = np.argmax(v + rng.gumbel(size=v.shape), axis=1)
    m, est = _fit(LarchLatentClass, X, choice, num_classes=2,
                  class_params_spec=[COLS, COLS])
    by_class = np.array([[v for k, v in est.items() if c in k]
                         for c in COLS]).T
    by_class = by_class[np.argsort(-by_class[:, 0])]
    np.testing.assert_allclose(by_class, truth, atol=0.3)


# ── CrossNestedLogit against Larch ──────────────────────────────────────────
# Larch 6 has no allocation parameters, so it cannot fit a cross-nested logit
# directly.  The model is exactly a nested logit with one copy of the shared
# alternative per nest, where copy m has utility V + log(share m) and Larch's
# nest parameter is 1 / scale; adding the copies back gives P(alternative).
CROSS_TRUTH = np.array([1.0, -0.7, 2.5, 1.8, 0.4])  # x, time, scales, alpha
CROSS_NESTS = {"road": [0, 1], "mass": [1, 2, 3]}


def _cross_nested(X, y, nests=CROSS_NESTS, **kw):
    n, J, _ = X.shape
    m = CrossNestedLogit()
    m.setup(X=X.reshape(-1, 2), y=y.ravel(), varnames=COLS, nests=nests,
            alts=np.tile(np.arange(J), n), ids=np.repeat(np.arange(n), J),
            ftol=1e-12, gtol=1e-8, **kw)
    return m


def _cross_nested_data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4, 2))
    any_y = np.tile([1.0, 0, 0, 0], (n, 1))
    p = _cross_nested(X, any_y).compute_probabilities(CROSS_TRUTH, X, None)
    choice = (rng.random((n, 1)) > p.cumsum(1)).sum(1).clip(0, 3)
    return X, np.eye(4)[choice]


def _larch_cross_probabilities(X):
    """``f(params) -> (N, 4)`` probabilities, computed by Larch alone."""
    import larch as lx
    import pandas as pd
    from larch import P, X as LX

    n, original = len(X), [0, 1, 2, 3, 1]  # the fifth is the copy of 1
    frame = pd.DataFrame({
        "case": np.repeat(np.arange(n), 5), "alt": np.tile(np.arange(1, 6), n),
        "x": X[:, original, 0].ravel(), "time": X[:, original, 1].ravel(),
        "in_road": np.tile([0, 1, 0, 0, 0], n),
        "in_mass": np.tile([0, 0, 0, 0, 1], n),
        "ch": np.tile([1, 0, 0, 0, 0], n)}).set_index(["case", "alt"])
    m = lx.Model(lx.Dataset.construct.from_idca(frame))
    m.utility_ca = (P.x * LX.x + P.time * LX.time
                    + P.share_road * LX.in_road + P.share_mass * LX.in_mass)
    m.choice_ca_var = "ch"
    m.graph.new_node(parameter="mu_road", children=[1, 2], name="road")
    m.graph.new_node(parameter="mu_mass", children=[5, 3, 4], name="mass")
    names = [str(p) for p in m.pnames]

    def probabilities(b):
        value = {"x": b[0], "time": b[1], "mu_road": 1 / b[2],
                 "mu_mass": 1 / b[3], "share_road": np.log(b[4]),
                 "share_mass": np.log(1 - b[4])}
        p = np.asarray(m.probability([value[k] for k in names]), float)[:, :5]
        return np.column_stack([p[:, 0], p[:, 1] + p[:, 4], p[:, 2], p[:, 3]])

    return probabilities


@pytest.mark.parametrize("params", [
    CROSS_TRUTH, [0.3, 0.2, 1.0, 1.0, 0.7], [-1.5, 0.8, 6.0, 1.2, 0.05]])
def test_cross_nested_probabilities_match_larch(params):
    X, y = _cross_nested_data(300, seed=2)
    ours = _cross_nested(X, y).compute_probabilities(np.array(params), X, None)
    np.testing.assert_allclose(
        ours, _larch_cross_probabilities(X)(params), atol=1e-10)


def test_cross_nested_fit_matches_a_fit_on_larch_probabilities():
    """An optimiser that only sees Larch's numbers finds the same estimates."""
    X, y = _cross_nested_data(2000, seed=4)
    ours = _cross_nested(X, y)
    ours.fit()
    larch_p = _larch_cross_probabilities(X)

    def nll(b):
        return -float(np.log(np.sum(larch_p(b) * y, axis=1)).sum())

    ref = minimize(nll, [0, 0, 1.3, 1.3, 0.5], method="L-BFGS-B",
                   bounds=[(None, None)] * 2 + [(1, None)] * 2 + [(0.01, 0.99)],
                   options={"ftol": 1e-13, "gtol": 1e-6})
    assert ours.converged and ref.success
    assert ours.loglik == pytest.approx(-ref.fun, abs=1e-5)
    np.testing.assert_allclose(ours.coeff_est, ref.x, atol=2e-3)

    steps = np.eye(5) * 1e-3
    H = np.array([[(nll(ref.x + a + b) - nll(ref.x + a - b)
                    - nll(ref.x - a + b) + nll(ref.x - a - b)) / 4e-6
                   for a in steps] for b in steps])
    np.testing.assert_allclose(
        ours.stderr, np.sqrt(np.diag(np.linalg.inv(H))), rtol=0.01)


def test_cross_nested_without_overlap_matches_larch_nested_logit():
    """Disjoint nests are Larch's own nested logit, fitted by Larch itself."""
    X, y = _cross_nested_data(3000, seed=6)
    nests = {"a": [0, 1], "b": [2, 3]}
    ours = _cross_nested(X, y, nests=nests)
    ours.fit()
    larch, est = _fit(LarchNestedLogit, X, y.argmax(1), nests=nests)
    b = np.asarray(ours.coeff_est)
    assert ours.loglik == pytest.approx(larch.loglik, abs=1e-3)
    np.testing.assert_allclose(
        [b[0], b[1], 1 / b[2], 1 / b[3]],
        [est["x"], est["time"], est["Mu_a"], est["Mu_b"]], atol=5e-3)


def test_cross_nested_fit_does_not_depend_on_the_starting_point():
    X, y = _cross_nested_data(2000, seed=8)
    fits = [_cross_nested(X, y, random_state=s) for s in range(6)]
    for m in fits:
        m.fit()
        assert m.converged
    assert np.ptp([m.loglik for m in fits]) < 1e-5
    np.testing.assert_allclose(
        [m.coeff_est for m in fits], [fits[0].coeff_est] * 6, atol=2e-3)
