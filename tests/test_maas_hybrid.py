"""Stage 4 of issue #32: state-to-utility coupling and the joint likelihood.

The fixtures are synthetic.  No respondent-level QUT23501 data is needed to
check that the state enters the bundle and adoption utilities, that the joint
likelihood is a mean over state paths, and that the state term cannot absorb an
observed-covariate taste.
"""
import numpy as np
import pytest

from SearchLibrium.hybrid_choice import (HybridChoiceModel,
                                         _hybrid_components,
                                         ordinal_probabilities)
from SearchLibrium.maas_dynamics import STATE_NAMES, DynamicsRates
from SearchLibrium.maas_hybrid import (ADOPTION_FEE, MaaSData,
                                       MaaSHybridLoadings, adoption_loglik,
                                       bundle_loglik, bundle_probability,
                                       joint_loglik, orthogonalise,
                                       state_path_draws)

_K = len(STATE_NAMES)


def _one_response(**overrides):
    """One respondent, two priced items, priced at $20 and $40."""
    fields = dict(
        items=np.array([[1.0, 0.0]]),
        item_price=np.array([[20.0, 40.0]]),
        item_x=np.zeros((1, 2, 0)),
        price=np.array([20.0]),
        cov=np.ones((1, 1)),
        purchase=np.array([1.0]),
        payg=np.array([0.0]),
        interest=np.array([1.0]),
    )
    fields.update(overrides)
    return MaaSData(**fields)


def _loadings(**overrides):
    """Loadings that price both items at -0.05 and switch the state off."""
    fields = dict(
        item_theta=np.zeros(0),
        item_beta=np.zeros(2),
        item_gamma=np.array([-0.05, -0.05]),
        item_delta=np.zeros((2, _K)),
        cov_pi=np.zeros((1, 2)),
        adoption_beta=np.zeros(2),
        adoption_gamma=np.zeros(2),
        adoption_delta=np.zeros((2, _K)),
        interest_pi=np.zeros(1),
        interest_beta=0.0,
        interest_delta=np.zeros(_K),
        interest_thresholds=np.array([-1.0, 1.0]),
    )
    fields.update(overrides)
    return MaaSHybridLoadings(**fields)


# --- bundle items ------------------------------------------------------
def test_bundle_utility_matches_hand_calculation():
    data = _one_response()
    prob = bundle_probability(_loadings(), data, np.zeros(1), np.zeros((1, _K)))

    # V_i = -0.05 * price_i, so V = -1 and -2
    np.testing.assert_allclose(
        prob, [[1.0 / (1.0 + np.exp(1.0)), 1.0 / (1.0 + np.exp(2.0))]],
        rtol=0, atol=1e-12,
    )


def test_state_loadings_enter_the_bundle_utility():
    delta = np.zeros((2, _K))
    delta[1, STATE_NAMES.index("quality")] = 1.0
    state = np.zeros((1, _K))
    state[0, STATE_NAMES.index("quality")] = 0.5

    prob = bundle_probability(_loadings(item_delta=delta), _one_response(),
                              np.zeros(1), state)

    # item 2: -0.05 * 40 + 1.0 * 0.5 = -1.5; item 1 has no state loading
    assert prob[0, 1] == pytest.approx(1.0 / (1.0 + np.exp(1.5)))
    assert prob[0, 0] == pytest.approx(1.0 / (1.0 + np.exp(1.0)))


def test_zero_state_loadings_leave_the_static_utility():
    data = _one_response()
    loadings = _loadings()

    flat = bundle_probability(loadings, data, np.zeros(1), np.zeros((1, _K)))
    high = bundle_probability(loadings, data, np.zeros(1),
                              np.full((1, _K), 0.9))
    np.testing.assert_array_equal(flat, high)


def test_bundle_likelihood_is_a_product_of_item_densities():
    value = bundle_loglik(_loadings(), _one_response(), np.zeros((1, 1)),
                          np.zeros((1, 1, 1, _K)))

    p0 = 1.0 / (1.0 + np.exp(1.0))     # item 1 is chosen
    p1 = 1.0 / (1.0 + np.exp(2.0))     # item 2 is not
    assert value[0, 0] == pytest.approx(np.log(p0) + np.log(1.0 - p1))


# --- adoption ----------------------------------------------------------
def test_adoption_likelihood_matches_hand_calculation():
    loadings = _loadings(
        cov_pi=np.array([[0.5, -0.2]]),
        adoption_beta=np.array([0.3, 0.4]),
        adoption_gamma=np.array([-0.02, -0.1]),
        interest_pi=np.array([0.4]),
        interest_beta=0.5,
    )
    value = adoption_loglik(loadings, _one_response(), np.full((1, 1), 0.7),
                            np.zeros((1, 1, 1, _K)))

    d5 = 0.5 + 0.3 * 0.7 - 0.02 * 20.0          # cov, eta, bundle price
    d6 = -0.2 + 0.4 * 0.7 - 0.1 * ADOPTION_FEE  # cov, eta, monthly fee
    f8 = 0.4 + 0.5 * 0.7                        # cov, eta; thresholds carry mu
    p5 = 1.0 / (1.0 + np.exp(-d5))
    p6 = 1.0 / (1.0 + np.exp(-d6))
    p1 = ordinal_probabilities(f8, [-1.0, 1.0])[1]
    assert value[0, 0] == pytest.approx(
        np.log(p5) + np.log(1.0 - p6) + np.log(p1))


def test_adoption_reads_the_state_at_the_end_of_the_horizon():
    delta = np.zeros((2, _K))
    delta[0, STATE_NAMES.index("subscription")] = 1.0   # D5 loads on c
    loadings = _loadings(adoption_delta=delta)

    eta = np.zeros((1, 2))
    state = np.zeros((2, 3, 1, _K))
    state[1, -1, 0, STATE_NAMES.index("subscription")] = 1.0

    at_horizon = adoption_loglik(loadings, _one_response(), eta, state)
    assert at_horizon[0, 1] > at_horizon[0, 0]

    # The start of the path holds no subscription, so the draws agree there.
    at_start = adoption_loglik(loadings, _one_response(), eta, state, step=0)
    assert at_start[0, 0] == pytest.approx(at_start[0, 1])


# --- joint likelihood over the draw loop -------------------------------
def test_joint_likelihood_averages_over_draws():
    bundle = np.array([[-1.0, -2.0]])
    adoption = np.array([[-0.5, -0.2]])

    expected = np.log(np.exp(-1.5) + np.exp(-2.2)) - np.log(2.0)
    assert joint_loglik(bundle, adoption) == pytest.approx(expected)
    meas = np.array([[-0.1, -0.1]])
    assert joint_loglik(bundle, adoption, meas) == pytest.approx(expected - 0.1)
    assert joint_loglik(bundle, adoption, weights=[2.0]) == pytest.approx(
        2.0 * expected)


def test_joint_likelihood_needs_one_draw_count():
    with pytest.raises(ValueError, match=r"share the \(n, R\) shape"):
        joint_loglik(np.zeros((3, 2)), np.zeros((3, 4)))
    with pytest.raises(ValueError, match="measurement"):
        joint_loglik(np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((3, 1)))


# --- state paths -------------------------------------------------------
def test_state_path_draws_are_short_and_reproducible():
    price = np.array([20.0, 100.0, 400.0])
    first = state_path_draws(DynamicsRates(), 2, price=price, n_draws=4, seed=3)

    assert first.shape == (4, 3, 3, _K)
    np.testing.assert_array_equal(
        first, state_path_draws(DynamicsRates(), 2, price=price, n_draws=4,
                                seed=3))
    other = state_path_draws(DynamicsRates(), 2, price=price, n_draws=4, seed=4)
    assert not np.array_equal(first[..., 2], other[..., 2])
    assert set(np.unique(first[..., 2]).tolist()) <= {0.0, 1.0}


def test_path_draws_validate_the_horizon_and_seed():
    rates = DynamicsRates()
    with pytest.raises(ValueError, match="horizon"):
        state_path_draws(rates, 0, price=10.0)
    with pytest.raises(ValueError, match="n_draws"):
        state_path_draws(rates, 2, price=10.0, n_draws=0)
    with pytest.raises(ValueError, match="seed"):
        state_path_draws(rates, 2, price=10.0, seed=None)


# --- identification ----------------------------------------------------
def test_state_is_projected_off_the_covariate_design():
    rng = np.random.default_rng(0)
    n = 60
    price = rng.uniform(20.0, 200.0, n)
    state = np.column_stack([
        rng.uniform(0.0, 1.0, n),
        1.0 - np.exp(-price / 100.0),       # the quality stock follows price
        rng.uniform(0.0, 1.0, n),
        rng.uniform(0.0, 1.0, n),
    ])
    design = np.column_stack([price, rng.standard_normal(n)])

    residual = orthogonalise(state, design)

    assert residual.shape == state.shape
    np.testing.assert_allclose(design.T @ residual, 0.0, atol=1e-9)
    np.testing.assert_allclose(residual.mean(axis=0), 0.0, atol=1e-12)
    assert np.abs(residual).max() > 1e-3


def test_state_that_repeats_a_covariate_carries_no_taste():
    # A quality stock that is exactly a linear function of price explains
    # nothing beyond price, so its residual is empty and delta cannot absorb
    # the price taste.
    price = np.linspace(20.0, 200.0, 25)
    state = np.column_stack([np.zeros_like(price), price / 100.0,
                             np.zeros_like(price), np.zeros_like(price)])
    np.testing.assert_allclose(orthogonalise(state, price), 0.0, atol=1e-10)


# --- input validation --------------------------------------------------
def test_data_is_validated():
    with pytest.raises(ValueError, match="0 or 1"):
        _one_response(items=np.array([[2.0, 0.0]]))
    with pytest.raises(ValueError, match="item_price"):
        _one_response(item_price=np.array([[20.0]]))
    with pytest.raises(ValueError, match="integer"):
        _one_response(interest=np.array([1.5]))


def test_interest_codes_must_fit_the_thresholds():
    data = _one_response(interest=np.array([3.0]))
    with pytest.raises(ValueError, match="categories"):
        adoption_loglik(_loadings(), data, np.zeros((1, 1)),
                        np.zeros((1, 1, 1, _K)))


def test_loadings_are_validated():
    with pytest.raises(ValueError, match="state columns"):
        _loadings(item_delta=np.zeros((2, _K - 1)))
    with pytest.raises(ValueError, match="two columns"):
        _loadings(cov_pi=np.zeros((1, 1)))
    with pytest.raises(ValueError, match="increase"):
        _loadings(interest_thresholds=np.array([1.0, 1.0]))


# --- stage 3 measurement and stage 4 paths share one draw loop ---------
def _maas_frame(n=40, seed=5):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    eta = 0.4 * z + rng.standard_normal(n)
    ind = 1.0 + 0.9 * eta + 0.5 * rng.standard_normal(n)
    data = MaaSData(
        items=(rng.random((n, 3)) < 0.5).astype(float),
        item_price=np.tile([20.0, 50.0, 100.0], (n, 1)),
        item_x=np.zeros((n, 3, 0)),
        price=20.0 + 40.0 * rng.integers(0, 4, n).astype(float),
        cov=z[:, None],
        purchase=(rng.random(n) < 0.5).astype(float),
        payg=(rng.random(n) < 0.5).astype(float),
        interest=rng.integers(0, 5, n),
    )
    return data, z, ind


def test_measurement_and_state_draws_share_one_loop():
    data, z, ind = _maas_frame()
    n, j = data.n, 2
    cost = np.random.default_rng(1).uniform(0.5, 5.0, (n, j))
    chosen = (cost + np.random.default_rng(2).gumbel(size=(n, j))).argmin(axis=1)
    ids = np.repeat(np.arange(n), j)
    y = np.zeros(n * j)
    y[np.arange(n) * j + chosen] = 1.0

    model = HybridChoiceModel(_jax=False)
    model.setup(
        X=cost.reshape(-1, 1), y=y, varnames=["cost"], alts=np.tile(["a", "b"], n),
        ids=ids,
        latent_spec={"att": {"indicators": ["ind"], "structural": ["z"]}},
        choice_lvs=["att"], case_ids=np.unique(ids),
        case_frame={"z": z, "ind": ind}, fit_intercept=True,
        n_draws=8, draw_seed=0,
    )
    meas, _ = _hybrid_components(np.asarray(model._x0, dtype=float),
                                 model._blocks, model._layout, np)
    assert meas.shape == (n, 8)

    loadings = MaaSHybridLoadings(
        item_theta=np.zeros(0),
        item_beta=np.full(3, 0.2), item_gamma=np.full(3, -0.01),
        item_delta=np.zeros((3, _K)),
        cov_pi=np.zeros((1, 2)), adoption_beta=np.zeros(2),
        adoption_gamma=np.array([-0.01, -0.1]),
        adoption_delta=np.zeros((2, _K)),
        interest_pi=np.zeros(1), interest_beta=0.2,
        interest_delta=np.zeros(_K),
        interest_thresholds=np.array([-1.5, -0.5, 0.5, 1.5]),   # J = 5
    )
    state = state_path_draws(DynamicsRates(), 2, price=data.price, n_draws=8,
                             seed=1)
    eta = (0.4 * model._blocks["Z"][:, 0][:, None]
           + model._blocks["zeta"][None, :, 0])

    bundle = bundle_loglik(loadings, data, eta, state)
    adoption = adoption_loglik(loadings, data, eta, state)
    value = joint_loglik(bundle, adoption, meas,
                         weights=model._blocks["weights"])

    assert np.isfinite(value)
    assert value < 0.0
    with pytest.raises(ValueError, match="measurement"):
        joint_loglik(bundle, adoption, meas[:, :4])
    with pytest.raises(ValueError, match="draws"):
        bundle_loglik(loadings, data, eta, state[:4])
