"""Each complex Larch family recovers known parameters (#30)."""
import numpy as np
import pytest

pytest.importorskip("larch")
pytest.importorskip("jax")

from SearchLibrium.larch_models import (  # noqa: E402
    LarchLatentClass, LarchMixedLogit, LarchNestedLogit)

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
