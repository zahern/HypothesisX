"""Stage 2 of issue #32: state vector, flows, feedback and stability.

The fixtures are synthetic.  No respondent-level QUT23501 data is needed to
check that the transition equation, the stock-flow identity, the direction of
the feedback and the state bounds hold.
"""
from dataclasses import replace

import numpy as np
import pytest

from SearchLibrium.maas_dynamics import (
    STATE_NAMES,
    DynamicsRates,
    MaaSPath,
    quality_target,
    simulate,
    subscription_probability,
    transition,
)


def test_one_period_matches_a_hand_calculation():
    rates = DynamicsRates(
        rho_a=0.5,
        rho_q=0.5,
        rho_u=0.5,
        kappa_a=0.2,
        attitude_reference=0.6,
        quality_reference=0.4,
        nu0=-1.0,
        nu_attitude=2.0,
        nu_price=-0.01,
        nu_quality=1.0,
        usage_max=2.0,
    )
    step = transition(
        rates,
        attitude=0.4,
        quality=0.6,
        usage=0.5,
        subscription=0.0,
        price=50.0,
        target=0.8,
    )

    # q' = 0.6 + 0.5 * (0.8 - 0.6)
    assert step.quality[0] == pytest.approx(0.7)
    # a' = 0.4 + 0.5 * (0.6 - 0.4) + 0.2 * (0.6 - 0.4): the feedback reads
    # quality at t, not the new quality.
    assert step.attitude[0] == pytest.approx(0.54)
    # logit = -1 + 2 * 0.54 + 1 * 0.7 - 0.01 * 50 = 0.28
    prob = 1.0 / (1.0 + np.exp(-0.28))
    assert step.subscription_prob[0] == pytest.approx(prob)
    # Mean-field mode: the subscription state is its own probability.
    assert step.subscription[0] == pytest.approx(prob)
    # u' = 0.5 + 0.5 * (2 * prob * 0.54 - 0.5)
    assert step.usage[0] == pytest.approx(0.5 + 0.5 * (2.0 * prob * 0.54 - 0.5))
    assert step.quality_flow[0] == pytest.approx(0.1)
    assert bool(step.clipped[0]) is False


def test_quality_target_rises_with_price_and_saturates():
    rates = DynamicsRates()
    prices = np.array([0.0, 20.0, 75.0, 200.0, 1340.0])
    target = quality_target(prices, rates=rates)

    assert target[0] == pytest.approx(0.0)
    assert np.all(np.diff(target) > 0.0)
    assert float(target.max()) <= 1.0
    # Add-ons raise the target, and nothing leaves [0, 1].
    more = quality_target([20.0, 20.0], addons=[0, 4], rates=rates)
    assert more[1] > more[0]
    assert float(quality_target([1340.0], addons=[9], rates=rates)[0]) <= 1.0


def test_attitude_decay_balances_the_stock_and_its_flows():
    rates = DynamicsRates(rho_a=0.5, kappa_a=0.0, attitude_reference=0.0)
    path = simulate(rates, 10, price=0.0, attitude=1.0)

    # With no feedback and an empty reference the stock halves each period.
    assert path.attitude[-1, 0] == pytest.approx(0.5 ** 10)
    # Conservation: the change in the stock equals the sum of its flows.
    np.testing.assert_allclose(
        path.attitude[-1, 0] - path.attitude[0, 0],
        path.attitude_flow[1:, 0].sum(),
    )
    # The quality stock is bounded by its target, so its flows also balance.
    np.testing.assert_allclose(
        path.quality[-1, 0] - path.quality[0, 0],
        path.quality_flow[1:, 0].sum(),
    )
    assert bool(path.clipped.any()) is False


def test_quality_flow_responds_monotonically_to_price():
    rates = DynamicsRates()
    prices = [20.0, 50.0, 100.0, 400.0]
    paths = [simulate(rates, 60, price=price) for price in prices]
    final = [float(path.quality[-1, 0]) for path in paths]

    assert final == sorted(final)
    assert len(set(final)) == len(final)
    # A higher price also gives a higher target, so the first flow is larger.
    first = [float(path.quality_flow[1, 0]) for path in paths]
    assert first == sorted(first)


def test_subscription_probability_follows_satisfaction_and_price():
    rates = DynamicsRates()
    by_attitude = subscription_probability(
        rates, attitude=np.array([0.0, 0.25, 0.5, 0.75, 1.0]), quality=0.5,
        price=50.0,
    )
    by_quality = subscription_probability(
        rates, attitude=0.5, quality=np.array([0.0, 0.5, 1.0]), price=50.0
    )
    by_price = subscription_probability(
        rates, attitude=0.5, quality=0.5, price=np.array([0.0, 50.0, 200.0])
    )

    assert np.all(np.diff(by_attitude) > 0.0)
    assert np.all(np.diff(by_quality) > 0.0)
    assert np.all(np.diff(by_price) < 0.0)
    assert float(by_attitude.min()) > 0.0
    assert float(by_attitude.max()) < 1.0


def test_feedback_from_quality_raises_attitude():
    # A quality stock above the reference pulls attitude up, and a stronger
    # feedback closes the gap faster.
    def final_attitude(kappa):
        rates = DynamicsRates(
            kappa_a=kappa, attitude_reference=0.2, quality_reference=0.2
        )
        return float(simulate(rates, 30, price=400.0, attitude=0.2).attitude[-1, 0])

    values = [final_attitude(kappa) for kappa in (0.0, 0.1, 0.3)]
    assert values == sorted(values)
    assert values[0] < values[-1]


def test_bundle_quality_reaches_the_subscription_decision():
    # Hold the direct price term at zero: only the quality channel is left,
    # so a more expensive bundle must raise the subscription probability.
    rates = replace(DynamicsRates(), nu_price=0.0)
    cheap = simulate(rates, 40, price=20.0)
    rich = simulate(rates, 40, price=400.0)

    assert rich.quality[-1, 0] > cheap.quality[-1, 0]
    assert rich.subscription_prob[-1, 0] > cheap.subscription_prob[-1, 0]


def test_states_stay_bounded_and_finite_under_extreme_rates():
    rates = DynamicsRates(
        rho_a=1.0,
        rho_q=1.0,
        rho_u=1.0,
        kappa_a=5.0,
        attitude_reference=1.0,
        quality_reference=0.0,
        usage_max=3.0,
        quality_scale=1e-6,
    )
    path = simulate(
        rates,
        500,
        price=1e6,
        attitude=1.0,
        quality=1.0,
        usage=3.0,
        subscription=1.0,
    )
    states = path.states

    assert states.shape == (501, 1, len(STATE_NAMES))
    assert np.all(np.isfinite(states))
    for column in (0, 1, 2):
        assert float(states[..., column].min()) >= 0.0
        assert float(states[..., column].max()) <= 1.0
    assert float(states[..., 3].min()) >= 0.0
    assert float(states[..., 3].max()) <= rates.usage_max
    # The bound did real work here, and it was reported rather than hidden.
    assert bool(path.clipped.any()) is True


def test_usage_follows_the_subscription_probability():
    # The subscription equation is memoryless, so usage is driven by the
    # current probability: low satisfaction lets it fall, high satisfaction
    # lets it rise.
    rates = replace(DynamicsRates(), nu_price=0.0)
    low = simulate(
        rates, 10, price=0.0, attitude=0.0, quality=0.0, usage=0.5
    )
    high = simulate(
        rates, 10, price=1340.0, attitude=1.0, quality=1.0, usage=0.5
    )

    assert high.subscription_prob[-1, 0] > low.subscription_prob[-1, 0]
    assert low.usage[-1, 0] < low.usage[0, 0]
    assert high.usage[-1, 0] > high.usage[0, 0]
    for path in (low, high):
        np.testing.assert_allclose(
            path.usage[-1, 0] - path.usage[0, 0], path.usage_flow[1:, 0].sum()
        )


def test_mean_field_path_is_deterministic():
    rates = DynamicsRates()
    first = simulate(rates, 12, price=120.0, subscription=0.3)
    second = simulate(rates, 12, price=120.0, subscription=0.3)

    np.testing.assert_array_equal(first.attitude, second.attitude)
    assert first.subscription_prob[0, 0] == second.subscription_prob[0, 0]


def test_seeded_draws_reproduce_and_differ_across_seeds():
    rates = replace(DynamicsRates(), nu0=0.0)
    prices = np.full(4, 100.0)
    first = simulate(rates, 20, price=prices, seed=7, draw=True)
    again = simulate(rates, 20, price=prices, seed=7, draw=True)
    other = simulate(rates, 20, price=prices, seed=8, draw=True)

    np.testing.assert_array_equal(first.subscription, again.subscription)
    assert not np.array_equal(first.subscription, other.subscription)
    assert set(np.unique(first.subscription).tolist()) <= {0.0, 1.0}


def test_draws_need_a_seed():
    with pytest.raises(ValueError, match="seed"):
        simulate(DynamicsRates(), 5, price=10.0, draw=True)


def test_path_reports_the_final_state():
    path = simulate(DynamicsRates(), 5, price=[50.0, 100.0])
    final = path.final

    assert isinstance(path, MaaSPath)
    assert len(path) == 6
    assert set(final) == set(STATE_NAMES)
    assert final["quality"].shape == (2,)
    np.testing.assert_allclose(final["quality"], path.quality[-1])
    assert path.states[0, :, 1].tolist() == path.quality[0].tolist()


@pytest.mark.parametrize(
    "bad",
    [
        {"rho_a": 1.5},
        {"rho_q": -0.1},
        {"rho_u": 2.0},
        {"kappa_a": -1.0},
        {"usage_max": 0.0},
        {"quality_scale": 0.0},
        {"attitude_reference": 1.5},
        {"quality_reference": -0.2},
        {"addon_bonus": -0.1},
    ],
)
def test_invalid_rates_are_rejected(bad):
    with pytest.raises(ValueError):
        DynamicsRates(**bad)


def test_inputs_are_validated():
    rates = DynamicsRates()
    with pytest.raises(ValueError, match="respondents"):
        simulate(rates, 5, price=[10.0, 20.0], attitude=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="at least 1"):
        simulate(rates, 0, price=10.0)
    with pytest.raises(ValueError, match="negative"):
        simulate(rates, 5, price=-1.0)
    with pytest.raises(ValueError, match="attitude"):
        simulate(rates, 5, price=10.0, attitude=1.5)
    with pytest.raises(ValueError, match="usage"):
        simulate(rates, 5, price=10.0, usage=2.0)
    with pytest.raises(ValueError, match="target"):
        simulate(rates, 5, price=10.0, target=1.4)
    with pytest.raises(ValueError, match="share one length"):
        transition(
            rates, attitude=0.5, quality=[0.5, 0.5], usage=0.0,
            subscription=0.0, price=10.0, target=0.5,
        )
