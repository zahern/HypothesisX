"""Regression tests for issue #15: global versus selected latent indices.

The joint negative log likelihood is checked against JAX derivatives with
identical, fixed simulation draws. No model fitting is required.
"""

import numpy as np
import pytest

from SearchLibrium.hybrid_choice import HybridChoiceModel, _hybrid_components


def _model(choice_lvs):
    n, j = 12, 3
    ids = np.repeat(np.arange(n), j)
    alts = np.tile(["bike", "bus", "car"], n)
    x = np.tile([1.0, 2.0, 3.0], n)[:, None]
    y = np.zeros(n * j)
    y[np.arange(n) * j] = 1.0
    z = np.linspace(-1.0, 1.0, n)
    case_frame = {
        "z": z,
        "safe1": 0.6 + 0.5 * z,
        "safe2": -0.2 + 0.7 * z,
        "env1": 0.1 - 0.4 * z,
        "env2": 0.3 - 0.6 * z,
    }
    model = HybridChoiceModel(_jax=False)
    model.setup(
        X=x, y=y, ids=ids, alts=alts, varnames=["cost"],
        latent_spec={
            "safety": {"structural": ["z"], "indicators": ["safe1", "safe2"]},
            "environment": {"structural": ["z"], "indicators": ["env1", "env2"]},
        },
        choice_lvs=choice_lvs, case_frame=case_frame,
        case_ids=np.arange(n), fit_intercept=False,
        n_draws=8, draw_seed=123,
    )
    return model


def _parameters(model):
    theta = np.asarray(model._x0, dtype=float).copy()
    values = {
        "gamma_safety_z": 0.3,
        "gamma_environment_z": 0.7,
        "beta_safety_bus": 0.4,
        "beta_safety_car": -0.2,
        "beta_environment_bus": 0.8,
        "beta_environment_car": 0.5,
        "B_cost": -0.6,
    }
    for name, value in values.items():
        if name in model.coeff_names:
            theta[model.coeff_names.index(name)] = value
    return theta


def _central_gradient(fun, theta, relative_step=1e-5):
    theta = np.asarray(theta, dtype=float)
    out = np.empty_like(theta)
    for k in range(theta.size):
        h = relative_step * max(1.0, abs(theta[k]))
        plus, minus = theta.copy(), theta.copy()
        plus[k] += h
        minus[k] -= h
        out[k] = (fun(plus) - fun(minus)) / (2.0 * h)
    return out


def _jax_gradient(model):
    pytest.importorskip("jax")
    import jax
    jax.config.update("jax_enable_x64", True)
    if not jax.config.jax_enable_x64:
        pytest.skip("JAX float64 is required for finite-difference parity")
    _, jac, _ = model._jax_objective()
    return jac


@pytest.mark.parametrize(
    ("selected", "expected"),
    [
        (["safety"], [(0, 1), (0, 2)]),
        (["environment"], [(1, 1), (1, 2)]),
        (["safety", "environment"], [(0, 1), (0, 2), (1, 1), (1, 2)]),
        (["environment", "safety"], [(1, 1), (1, 2), (0, 1), (0, 2)]),
    ],
)
def test_selected_latents_have_correct_global_indices_and_names(selected, expected):
    model = _model(selected)
    assert list(model._layout["beta_terms"]) == expected
    names = model.coeff_names[model._layout["beta"]]
    assert names == [f"beta_{model._layout['lvs'][li]['name']}_{model.alts[a]}"
                     for li, a in expected]


@pytest.mark.parametrize(
    "choice_lvs",
    [["safety"], ["environment"],
     ["safety", "environment"], ["environment", "safety"]],
)
def test_joint_gradient_matches_central_difference(choice_lvs):
    model = _model(choice_lvs)
    theta = _parameters(model)
    numerical = _central_gradient(model._numpy_objective(), theta)
    analytical = np.asarray(_jax_gradient(model)(theta), dtype=float)
    assert np.all(np.isfinite(numerical))
    assert np.all(np.isfinite(analytical))
    scale = np.maximum.reduce([np.ones_like(numerical),
                               np.abs(numerical), np.abs(analytical)])
    assert np.max(np.abs(analytical - numerical) / scale) < 1e-5


def test_environment_bus_coefficient_has_correct_nonzero_gradient():
    model = _model(["environment"])
    theta = _parameters(model)
    idx = model.coeff_names.index("beta_environment_bus")
    numerical = _central_gradient(model._numpy_objective(), theta)
    analytical = np.asarray(_jax_gradient(model)(theta), dtype=float)
    assert abs(numerical[idx]) > 1e-6
    assert analytical[idx] == pytest.approx(numerical[idx], rel=1e-5, abs=1e-5)
    assert "beta_safety_bus" not in model.coeff_names


def test_reordering_preserves_joint_objective_and_named_gradients():
    a = _model(["safety", "environment"])
    b = _model(["environment", "safety"])
    theta_a = _parameters(a)
    theta_b = np.array([theta_a[a.coeff_names.index(name)] for name in b.coeff_names])
    np.testing.assert_allclose(a._blocks["zeta"], b._blocks["zeta"])
    assert a._numpy_objective()(theta_a) == pytest.approx(
        b._numpy_objective()(theta_b), rel=1e-12, abs=1e-12)
    ga = np.asarray(_jax_gradient(a)(theta_a), dtype=float)
    gb = np.asarray(_jax_gradient(b)(theta_b), dtype=float)
    gb_aligned = np.array([gb[b.coeff_names.index(name)] for name in a.coeff_names])
    np.testing.assert_allclose(ga, gb_aligned, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("choice_lvs", [[], ["nope"], ["safety", "safety"]])
def test_invalid_choice_lvs_are_rejected(choice_lvs):
    """A bad selection must fail here, not produce mislabelled parameters."""
    with pytest.raises(ValueError):
        _model(choice_lvs)


@pytest.mark.parametrize(
    "choice_lvs",
    [["safety", "environment"], ["environment", "safety"], ["environment"]],
)
def test_each_utility_term_uses_its_own_latent_draw(choice_lvs):
    """The draw behind a beta term must be the term's own construct.

    Zeroing the draws hides a swapped global index, so give the two constructs
    distinct draws and compare against the hand-built utility.
    """
    model = _model(choice_lvs)
    theta = np.zeros_like(model._x0, dtype=float)
    beta = {("safety", "bus"): 0.5, ("environment", "bus"): -0.7,
            ("safety", "car"): 0.9, ("environment", "car"): 0.4}
    for (lv, alt), value in beta.items():
        if f"beta_{lv}_{alt}" in model.coeff_names:
            theta[model.coeff_names.index(f"beta_{lv}_{alt}")] = value

    # All coefficients are zero, so eta is the construct's own draw.
    zeta = np.asarray(model._blocks["zeta"], dtype=float).copy()
    zeta[:, 0] = 1.0
    zeta[:, 1] = -2.0
    model._blocks["zeta"] = zeta
    _, logp = _hybrid_components(theta, model._blocks, model._layout, np)

    base = model.alts.index(model.base_alt)
    for alt in ("bus", "car"):
        a = model.alts.index(alt)
        expected = np.zeros_like(logp[:, a, :])
        for lv in ("safety", "environment"):
            name = f"beta_{lv}_{alt}"
            if name in model.coeff_names:
                expected = expected + beta[(lv, alt)] * zeta[None, :, list(model.latent_spec).index(lv)]
        np.testing.assert_allclose(logp[:, a, :] - logp[:, base, :], expected, atol=1e-12)


@pytest.mark.parametrize(
    "choice_lvs", [["safety"], ["environment"], ["environment", "safety"]]
)
def test_layout_keeps_global_order_and_one_parameter_per_term(choice_lvs):
    """Layout invariants: global order, one beta per term, unique labels."""
    model = _model(choice_lvs)
    assert [lv["name"] for lv in model._layout["lvs"]] == list(model.latent_spec)

    terms = model._layout["beta_terms"]
    assert len(terms) == len(choice_lvs) * (len(model.alts) - 1)
    for li, alt in terms:
        # li indexes the full latent list, never the selected subset.
        assert 0 <= li < len(model.latent_spec)
        assert model.alts[alt] != model.base_alt

    names = [str(n) for n in model.coeff_names]
    assert len(names) == len(set(names)), f"duplicate coefficient labels: {names}"


def test_environment_utility_uses_global_latent_not_safety():
    model = _model(["environment"])
    theta = np.zeros_like(model._x0)
    theta[model.coeff_names.index("gamma_environment_z")] = 1.2
    theta[model.coeff_names.index("beta_environment_bus")] = 0.8
    # Isolate the deterministic latent component and remove base utility.
    model._blocks["zeta"] = np.zeros_like(model._blocks["zeta"])
    model._blocks["Z"][:] = 1.0
    _, logp = _hybrid_components(theta, model._blocks, model._layout, np)
    bus = model.alts.index("bus")
    bike = model.alts.index("bike")
    np.testing.assert_allclose(logp[:, bus, :] - logp[:, bike, :], 0.96, atol=1e-12)
