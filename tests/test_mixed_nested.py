"""MixedNested must actually estimate random coefficients inside nests."""
import numpy as np

from SearchLibrium.mixed_nested import MixedNested


def _panel(n=60, j=3, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((n * j, 1))
    y = np.zeros(n * j)
    ids = np.repeat(np.arange(n), j)
    alts = np.tile(["a", "b", "c"], n)
    for i in range(n):
        time = rng.uniform(1, 10, size=j)
        chosen = int(np.argmax(-time + rng.gumbel(size=j)))
        x[i * j:(i + 1) * j, 0] = time
        y[i * j + chosen] = 1
    return x, y, ids, alts


def test_mixed_nested_fits_random_coefficient_inside_one_level_nests():
    x, y, ids, alts = _panel()
    model = MixedNested(_jax=False)
    model.setup(
        X=x, y=y, varnames=["time"], alts=alts, ids=ids,
        nests={"motor": ["a", "b"], "other": ["c"]},
        randvars={"time": "n"}, panels=None, fit_intercept=False,
        n_draws=24, maxiter=80)
    model.fit()

    assert model.converged
    assert np.isfinite(model.loglik)
    assert np.isfinite(model.bic)
    assert np.asarray(model.ind_pred_prob).shape == (60, 3)
    names = [str(n) for n in model.coeff_names]
    assert "sd.time" in names
    assert "lambda_motor" in names and "lambda_other" in names


def test_mixed_nested_supports_multilevel_tree_and_prediction():
    x, y, ids, alts = _panel(n=50)
    cost = np.linspace(0.5, 5.0, x.shape[0]).reshape(-1, 1)
    X = np.column_stack([x, cost])
    model = MixedNested(_jax=False)
    model.setup(
        X=X, y=y, varnames=["time", "cost"], alts=alts, ids=ids,
        nests={"root": {"sub_nests": {
            "motor": {"alternatives": ["a", "b"]},
            "other": {"alternatives": ["c"]}}}},
        randvars={"time": "n"}, panels=None, fit_intercept=False,
        n_draws=16, maxiter=50)
    model.fit()
    assert model.converged
    assert {"lambda_root", "lambda_motor", "lambda_other"} <= set(
        map(str, model.coeff_names))
    X_new = X[:3 * 3].reshape(3, 3, 2)
    prob = model.predict_proba(X_new, avail=np.ones((3, 3)))
    assert prob.shape == (3, 3)
    assert np.allclose(prob.sum(axis=1), 1.0)


def test_mixed_nested_accepts_fixed_boxcox():
    x, y, ids, alts = _panel(n=45)
    cost = np.linspace(0.5, 5.0, x.shape[0]).reshape(-1, 1)
    X = np.column_stack([x, cost])
    model = MixedNested(_jax=False)
    model.setup(
        X=X, y=y, varnames=["time", "cost"], alts=alts, ids=ids,
        nests={"motor": ["a", "b"], "other": ["c"]},
        randvars={"time": "n"}, panels=None, fit_intercept=False,
        transvars=["cost"], n_draws=16, maxiter=40)
    model.fit()
    assert np.isfinite(model.loglik)
    assert "lambda.cost" in list(map(str, model.coeff_names))


def test_mixed_nested_requires_random_and_nests():
    x, y, ids, alts = _panel(n=10)
    for kwargs in (
        dict(nests={"a": ["a", "b"], "c": ["c"]}, randvars={}),
        dict(nests={}, randvars={"time": "n"}),
    ):
        try:
            MixedNested(_jax=False).setup(
                X=x, y=y, varnames=["time"], alts=alts, ids=ids,
                panels=None, fit_intercept=False, **kwargs)
        except ValueError:
            continue
        raise AssertionError("invalid MixedNested setup should raise")
