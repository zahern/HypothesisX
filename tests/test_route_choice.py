"""Tests for the three-level route-choice model."""
import numpy as np
import pytest

from SearchLibrium.route_choice import (
    crash_weight,
    effective_crash,
    generalized_cost,
    lambda_from_score,
    route_logsum,
    route_probabilities,
)


def test_mode_crash_weights():
    assert crash_weight("car") == 1.0
    assert crash_weight("transit") == pytest.approx(0.30)
    assert crash_weight("shared") == pytest.approx(0.50)
    assert crash_weight("walk") == 0.0
    assert crash_weight("bike") == 0.0


def test_effective_crash_uses_mode_weight():
    c = np.array([[3.0e-5, 1.8e-5, 1.6e-5]])
    assert np.allclose(effective_crash(c, "car"), c)
    assert np.allclose(effective_crash(c, "transit"), 0.3 * c)
    assert np.allclose(effective_crash(c, "walk"), 0.0)


def test_probabilities_sum_to_one():
    time = np.array([[50.0, 57.0, 66.0],
                     [10.0, 11.0, 14.0]])
    crash = np.array([[3.4e-5, 1.8e-5, 1.6e-5],
                      [2.0e-5, 1.1e-5, 9.0e-6]])
    p = route_probabilities(time, crash, 1e5, scale=1.0)
    assert p.shape == time.shape
    assert np.allclose(p.sum(axis=1), 1.0)


def test_zero_lambda_chooses_fastest():
    time = np.array([[50.0, 57.0, 66.0]])
    crash = np.array([[3.4e-5, 1.8e-5, 1.6e-5]])
    p = route_probabilities(time, crash, 0.0, scale=1e-6)
    assert p.argmax(axis=1)[0] == 0


def test_large_lambda_chooses_safest():
    time = np.array([[50.0, 57.0, 66.0]])
    crash = np.array([[3.4e-5, 1.8e-5, 1.6e-5]])
    p = route_probabilities(time, crash, 1e9, scale=1e-6)
    assert p.argmax(axis=1)[0] == 2


def test_transit_is_closer_to_fastest_than_car():
    time = np.array([[50.0, 57.0, 66.0]])
    crash = np.array([[3.4e-5, 1.8e-5, 1.6e-5]])
    lam = 1.0e6
    p_car = route_probabilities(time, crash, lam, mode="car", scale=1.0)
    p_transit = route_probabilities(time, crash, lam, mode="transit", scale=1.0)
    # Less safety weight in transit means less reason to divert from fastest.
    assert p_transit[0, 0] > p_car[0, 0]


def test_logsum_increases_with_cost():
    cheap = route_logsum(np.array([[10.0, 12.0, 14.0]]),
                         np.array([[1e-5, 0.8e-5, 0.7e-5]]),
                         1e5)
    dear = route_logsum(np.array([[20.0, 22.0, 24.0]]),
                        np.array([[1e-5, 0.8e-5, 0.7e-5]]),
                        1e5)
    assert dear[0] > cheap[0]


def test_lambda_increases_with_safety_score():
    lam = lambda_from_score(np.array([-1.0, 0.0, 1.0]), base=15.0)
    assert lam[0] < lam[1] < lam[2]
