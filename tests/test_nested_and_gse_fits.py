"""Fits of the multi-layer nested, cross-nested and gradient-score models.

Each model once failed in ``setup`` or ``fit`` on every backend.  The reference
probabilities below are written straight from the textbook formulas, with
plain powers and sums, so they share no code with the package.
"""

import copy
import pickle

import numpy as np
import pytest

from SearchLibrium import MultiLayerNestedLogit, MultinomialLogit
from SearchLibrium.MixedLogitGSE import MixedLogitGSE
from SearchLibrium.multinomial_nested import CrossNestedLogit

BETA = np.array([1.0, -0.7])
# None follows the engine (JAX by default); False is the NumPy path.
BACKENDS = pytest.mark.parametrize("backend", [None, False],
                                   ids=["default", "numpy"])

TREE = {
    "private": {"sub_nests": {"car": {"alternatives": [0, 1]}},
                "alternatives": [2]},
    "public": {"alternatives": [3, 4]},
}
TREE_LAMBDAS = {"private": 0.8, "car": 0.4, "public": 0.5}

CROSS = {"road": {"alternatives": [0, 1]}, "mass": {"alternatives": [1, 2, 3]}}
CROSS_MU = np.array([2.5, 1.8])
CROSS_ALPHA = 0.4


# ── Reference formulas ──────────────────────────────────────────────────────
def share(part, whole):
    """part / whole, and 0 for a nest with no available alternative."""
    return np.divide(part, whole, out=np.zeros_like(part), where=whole > 0)


def tree_probs(V, lambdas, avail=None):
    """Nested logit on TREE: a node's value is lam * log(sum(exp(v / lam)))."""
    expV = np.exp(V) * (1.0 if avail is None else avail)
    pr, car, pub = (lambdas[k] for k in ("private", "car", "public"))
    s_car = expV[:, 0] ** (1 / car) + expV[:, 1] ** (1 / car)
    s_pr = s_car ** (car / pr) + expV[:, 2] ** (1 / pr)
    s_pub = expV[:, 3] ** (1 / pub) + expV[:, 4] ** (1 / pub)
    root = s_pr ** pr + s_pub ** pub
    p_pr, p_pub = s_pr ** pr / root, s_pub ** pub / root
    p_car = p_pr * share(s_car ** (car / pr), s_pr)
    return np.column_stack([
        p_car * share(expV[:, 0] ** (1 / car), s_car),
        p_car * share(expV[:, 1] ** (1 / car), s_car),
        p_pr * share(expV[:, 2] ** (1 / pr), s_pr),
        p_pub * share(expV[:, 3] ** (1 / pub), s_pub),
        p_pub * share(expV[:, 4] ** (1 / pub), s_pub)])


def cross_probs(V, mu, alpha, avail=None):
    """Cross-nested logit on CROSS; alternative 1 is split alpha / 1-alpha."""
    member = np.array([[1.0, alpha, 0.0, 0.0], [0.0, 1.0 - alpha, 1.0, 1.0]])
    expV = np.exp(V) * (1.0 if avail is None else avail)
    terms = [(a * expV) ** m for a, m in zip(member, mu)]
    sums = [t.sum(axis=1, keepdims=True) for t in terms]
    root = sum(s ** (1 / m) for s, m in zip(sums, mu))
    return sum(s ** (1 / m) / root * share(t, np.repeat(s, 4, axis=1))
               for t, s, m in zip(terms, sums, mu))


# ── Data ────────────────────────────────────────────────────────────────────
def draw_choices(P, rng):
    pick = (rng.random((len(P), 1)) > np.cumsum(P, axis=1)).sum(axis=1)
    return np.eye(P.shape[1])[np.minimum(pick, P.shape[1] - 1)]


def long_format(X, y):
    N, J, K = X.shape
    return dict(X=X.reshape(-1, K), y=y.ravel(),
                varnames=[f"x{k + 1}" for k in range(K)],
                alts=np.tile(np.arange(J), N), ids=np.repeat(np.arange(N), J))


def tree_data(N, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, 5, 2))
    return X, draw_choices(tree_probs(X @ BETA, TREE_LAMBDAS), rng)


def cross_data(N, seed=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, 4, 2))
    return X, draw_choices(cross_probs(X @ BETA, CROSS_MU, CROSS_ALPHA), rng)


def masked(y, seed=9):
    """Random availability that always keeps the chosen alternative."""
    draw = np.random.default_rng(seed).random(y.shape) > 0.25
    return np.maximum(draw.astype(float), y)


def loglik(P, y):
    return float(np.sum(np.log(np.sum(P * y, axis=1))))


def finite_difference(f, x, eps=1e-6):
    steps = np.eye(len(x)) * eps
    return np.array([(f(x + s) - f(x - s)) / (2 * eps) for s in steps])


TIGHT = dict(ftol=1e-11, gtol=1e-7)


# ── MultiLayerNestedLogit ───────────────────────────────────────────────────
@BACKENDS
def test_multi_layer_fit_recovers_betas_and_lambdas(backend):
    X, y = tree_data(3000)
    model = MultiLayerNestedLogit(_jax=backend)
    model.setup(nests=TREE, **long_format(X, y), **TIGHT)
    model.fit()

    est = np.asarray(model.coeff_est)
    lam = dict(zip(model.lambdas_mapping, est[2:]))
    assert model.converged
    np.testing.assert_allclose(est[:2], BETA, atol=0.12)
    for name, true in TREE_LAMBDAS.items():
        assert lam[name] == pytest.approx(true, abs=0.15), name
    # The reported value is the nested likelihood, not the parent's plain MNL.
    assert model.loglik == pytest.approx(
        loglik(tree_probs(X @ est[:2], lam), y), abs=1e-6)
    assert model.loglik >= loglik(tree_probs(X @ BETA, TREE_LAMBDAS), y)
    assert np.all(np.asarray(model.stderr) > 0)


@pytest.mark.parametrize("use_avail", [False, True])
def test_multi_layer_gradient_matches_finite_differences(use_avail):
    X, y = tree_data(80)
    avail = masked(y) if use_avail else None
    w = np.random.default_rng(1).uniform(0.5, 2.0, 80)
    model = MultiLayerNestedLogit()
    model.setup(nests=TREE, **long_format(X, y), weights=np.repeat(w, 5),
                avail=None if avail is None else avail.ravel())
    names = list(model.lambdas_mapping)
    at = np.r_[0.4, -0.2, 0.9, 0.6, 0.7]

    def nll(b):
        P = tree_probs(X @ b[:2], dict(zip(names, b[2:])), avail)
        return -float(np.sum(w * np.log(np.sum(P * y, axis=1))))

    value, grad = model.get_loglik_and_gradient(
        at, model.X, model.y, model.weights, model.avail)[:2]
    assert value == pytest.approx(nll(at), abs=1e-8)
    np.testing.assert_allclose(grad, finite_difference(nll, at), atol=1e-5)


def test_multi_layer_rejects_an_alternative_in_two_nests():
    X, y = tree_data(20)
    with pytest.raises(ValueError, match="exactly one nest"):
        MultiLayerNestedLogit().setup(
            nests={"a": {"alternatives": [0, 1, 2]},
                   "b": {"alternatives": [2, 3, 4]}}, **long_format(X, y))


# ── CrossNestedLogit ────────────────────────────────────────────────────────
def cross_model(X, y, backend=None, nests=CROSS, **kwargs):
    model = CrossNestedLogit(_jax=backend)
    model.setup(nests=nests, **long_format(X, y), **kwargs)
    return model


@pytest.mark.parametrize("use_avail", [False, True])
def test_cross_nested_probabilities_match_the_gev_formula(use_avail):
    X, y = cross_data(50)
    avail = masked(y) if use_avail else None
    model = cross_model(X, y)
    P = model.compute_probabilities(
        np.r_[BETA, CROSS_MU, CROSS_ALPHA], X, avail)
    np.testing.assert_allclose(
        P, cross_probs(X @ BETA, CROSS_MU, CROSS_ALPHA, avail), atol=1e-12)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)


def test_cross_nested_with_unit_scales_is_multinomial_logit():
    X, y = cross_data(50)
    P = cross_model(X, y).compute_probabilities(np.r_[BETA, 1, 1, 0.3], X, None)
    expV = np.exp(X @ BETA)
    np.testing.assert_allclose(P, expV / expV.sum(axis=1, keepdims=True),
                               atol=1e-12)


@pytest.mark.parametrize("use_avail", [False, True])
def test_cross_nested_gradient_matches_finite_differences(use_avail):
    X, y = cross_data(80)
    avail = masked(y) if use_avail else None
    w = np.random.default_rng(1).uniform(0.5, 2.0, 80)
    model = cross_model(X, y, weights=np.repeat(w, 4),
                        avail=None if avail is None else avail.ravel())
    at = np.r_[0.4, -0.2, 1.7, 2.2, 0.35]

    def nll(b):
        P = cross_probs(X @ b[:2], b[2:4], b[4], avail)
        return -float(np.sum(w * np.log(np.sum(P * y, axis=1))))

    value, grad = model.get_loglik_and_gradient(
        at, model.X, model.y, model.weights, model.avail)[:2]
    assert value == pytest.approx(nll(at), abs=1e-8)
    np.testing.assert_allclose(grad, finite_difference(nll, at), atol=1e-5)


@BACKENDS
def test_cross_nested_fit_recovers_parameters(backend):
    X, y = cross_data(5000)
    model = cross_model(X, y, backend, **TIGHT)
    model.fit()

    est = np.asarray(model.coeff_est)
    truth = np.r_[BETA, CROSS_MU, CROSS_ALPHA]
    se = np.asarray(model.stderr)
    assert model.converged
    assert list(model.coeff_names) == [
        "x1", "x2", "lambda_road", "lambda_mass", "alpha"]
    assert np.all(np.isfinite(se)) and np.all(se > 0)
    assert np.all(np.abs(est - truth) < 3.5 * se), (est, se)
    np.testing.assert_allclose(est, truth, atol=0.5)
    assert model.loglik == pytest.approx(
        loglik(cross_probs(X @ est[:2], est[2:4], est[4]), y), abs=1e-6)
    assert model.loglik >= loglik(
        cross_probs(X @ BETA, CROSS_MU, CROSS_ALPHA), y)


def test_cross_nested_standard_errors_match_an_independent_hessian():
    X, y = cross_data(2000)
    model = cross_model(X, y, **TIGHT)
    model.fit()
    est = np.asarray(model.coeff_est)

    def nll(b):
        return -loglik(cross_probs(X @ b[:2], b[2:4], b[4]), y)

    H = np.array([finite_difference(
        lambda b: finite_difference(nll, b, 1e-4)[i], est, 1e-4)
        for i in range(5)])
    np.testing.assert_allclose(
        model.stderr, np.sqrt(np.diag(np.linalg.inv(H))), rtol=0.01)
    assert model.covariance_status == "observed"


def test_cross_nested_without_overlap_is_a_nested_logit():
    """With disjoint nests mu is 1/lambda and alpha has nothing to split."""
    X, y = cross_data(1500)
    nests = {"a": {"alternatives": [0, 1]}, "b": {"alternatives": [2, 3]}}
    cross = cross_model(X, y, nests=nests, **TIGHT)
    cross.fit()
    nested = MultiLayerNestedLogit()
    nested.setup(nests=nests, **long_format(X, y), **TIGHT)
    nested.fit()

    est = np.asarray(cross.coeff_est)
    assert np.all(est[2:4] > 1.0)  # interior, so the two bounds do not matter
    np.testing.assert_allclose(
        np.r_[est[:2], 1 / est[2:4]], nested.coeff_est, atol=2e-3)
    assert cross.loglik == pytest.approx(nested.loglik, abs=1e-4)
    # alpha is not estimated; the others keep usable standard errors.
    assert cross.stderr[4] == 0 and np.all(np.asarray(cross.stderr)[:4] > 0)


def test_cross_nested_scale_at_its_bound_keeps_other_standard_errors():
    """On plain MNL data a scale stops at 1 and is reported as held there."""
    rng = np.random.default_rng(12)
    X = rng.normal(size=(800, 4, 2))
    expV = np.exp(X @ BETA)
    y = draw_choices(expV / expV.sum(axis=1, keepdims=True), rng)
    model = cross_model(X, y, **TIGHT)
    model.fit()
    est, se = np.asarray(model.coeff_est), np.asarray(model.stderr)
    held = np.isclose(est[2:4], 1.0)
    assert held.any()
    assert model.converged
    assert np.all(se[:2] > 0)
    assert np.all(se[2:4][held] == 0)
    assert "bound" in model.covariance_message


@pytest.mark.parametrize("nests, message", [
    ({"a": {"alternatives": [0, 1]}, "b": {"alternatives": [1, 2]}}, "3"),
    ({"a": {"alternatives": [0, 1]}, "b": {"alternatives": [1, 2, 3, 4]}}, "4"),
])
def test_cross_nested_rejects_nests_that_do_not_cover_the_choice_set(
        nests, message):
    X, y = cross_data(20)
    with pytest.raises(ValueError, match=message):
        cross_model(X, y, nests=nests)


# ── Behaviour both nested models share ──────────────────────────────────────
def small_model(name, **kwargs):
    if name == "multi_layer":
        X, y = tree_data(300)
        model, nests = MultiLayerNestedLogit(), TREE
    else:
        X, y = cross_data(300)
        model, nests = CrossNestedLogit(), CROSS
    data = long_format(np.exp(X) if "transvars" in kwargs else X, y)
    model.setup(nests=nests, **data, **kwargs)
    return model


BOTH = pytest.mark.parametrize("name", ["multi_layer", "cross"])


@BOTH
def test_setup_and_fit_print_nothing(name, capsys):
    small_model(name).fit()
    assert capsys.readouterr().out == ""


@BOTH
@pytest.mark.parametrize("clone", [
    copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m))],
    ids=["deepcopy", "pickle"])
def test_fitted_model_can_be_copied(name, clone):
    model = small_model(name)
    model.fit()
    twin = clone(model)
    np.testing.assert_array_equal(
        twin.compute_probabilities(twin.coeff_est, twin.X, None),
        model.compute_probabilities(model.coeff_est, model.X, None))


@BOTH
def test_summary_names_every_parameter_and_can_be_repeated(name, capsys):
    model = small_model(name)
    model.fit()
    model.summarise()
    model.summarise()
    out = capsys.readouterr().out
    assert len(model.coeff_names) == len(model.coeff_est)
    nest = "car" if name == "multi_layer" else "road"
    assert out.count(f"lambda_{nest}") == 2


@BOTH
def test_box_cox_gradient_matches_finite_differences(name):
    model = small_model(name, transvars=["x2"])
    # x1, x2, the Box-Cox exponent of x2, then the nest parameters.
    nest = [0.9, 0.6, 0.7] if name == "multi_layer" else [1.7, 2.2, 0.35]
    at = np.r_[0.4, -0.2, 0.5, nest]
    assert len(model.betas) == len(at)
    args = (model.X, model.y, model.weights, model.avail)

    value, grad = model.get_loglik_and_gradient(at, *args)[:2]
    V = 0.4 * model.X[..., 0] - 0.2 * (model.X[..., 1] ** 0.5 - 1) / 0.5
    P = (tree_probs(V, dict(zip(model.lambdas_mapping, nest)))
         if name == "multi_layer" else cross_probs(V, nest[:2], nest[2]))
    assert value == pytest.approx(-loglik(P, model.y), abs=1e-8)
    np.testing.assert_allclose(
        grad, finite_difference(
            lambda b: model.get_loglik_and_gradient(b, *args)[0], at),
        atol=1e-3)


@BOTH
def test_fit_with_intercepts_beats_the_plain_logit(name):
    model = small_model(name, fit_intercept=True, **TIGHT)
    model.fit()
    mnl = MultinomialLogit()
    X, y = tree_data(300) if name == "multi_layer" else cross_data(300)
    mnl.setup(**long_format(X, y), fit_intercept=True, l1_penalty=0,
              l2_penalty=0, **TIGHT)
    mnl.fit()
    assert model.converged
    assert len(model.coeff_names) == len(model.coeff_est)
    assert model.loglik > mnl.loglik


@BOTH
def test_fit_without_an_analytic_gradient_reaches_the_same_optimum(name):
    """The specification search calls setup with ``return_grad=False``."""
    plain, numeric = small_model(name, **TIGHT), small_model(
        name, return_grad=False, **TIGHT)
    plain.fit()
    numeric.fit()
    assert numeric.loglik == pytest.approx(plain.loglik, abs=1e-3)


# ── MixedLogitGSE ───────────────────────────────────────────────────────────
@BACKENDS
@pytest.mark.parametrize("random_gamma", [False, True])
def test_gse_fits_with_gradient_scores(backend, random_gamma, capsys):
    rng = np.random.default_rng(1)
    N, J = 200, 3
    X = rng.normal(size=(N, J, 2))
    g = rng.normal(size=(N, 2))
    person = BETA + np.array([0.8, 0.0]) * g + 0.3 * rng.normal(size=(N, 2))
    U = np.einsum("njk,nk->nj", X, person) + rng.gumbel(size=(N, J))
    y = (U == U.max(axis=1, keepdims=True)).astype(float)
    model = MixedLogitGSE(_jax=backend)
    model.setup(**long_format(X, y), randvars={"x1": "n", "x2": "n"},
                n_draws=100, gradient_scores=g, random_gamma=random_gamma)
    model.fit()

    est = np.asarray(model.coeff_est)
    names = list(model.coefficient_names)
    assert "Could not evaluate" not in capsys.readouterr().out
    assert model.converged and np.isfinite(model.loglik)
    # Two means, two loadings, two loading spreads when random, two spreads.
    assert len(est) == len(names) == (8 if random_gamma else 6)
    np.testing.assert_allclose(est[:2], BETA, atol=0.5)
    np.testing.assert_allclose(est[2:4], [0.8, 0.0], atol=0.5)
