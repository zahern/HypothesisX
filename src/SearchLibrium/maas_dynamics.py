"""System-dynamics stocks, flows and feedback (issue #32, stage 2).

Stage 1 rebuilt the survey inputs; this module turns them into a discrete-time
state process.  One respondent, one period:

.. code-block:: text

    q_{t+1} = q_t + rho_q * (Q(bundle_n) - q_t)                  quality
    a_{t+1} = a_t + rho_a * (a_bar - a_t)
                  + kappa_a * (q_t - q*_n)                       attitude
    P(c_{t+1} = 1) = logit(nu_0 + nu_attitude * a_{t+1}
                                 + nu_quality * q_{t+1}
                                 + nu_price * price_n)           subscription
    u_{t+1} = u_t + rho_u * (usage_max * c_{t+1} * a_{t+1} - u_t)   usage

so the state vector is ``(attitude, quality, subscription, usage)``.  The
attitude equation reads quality at ``t``, not ``t + 1``: the feedback from
quality to satisfaction takes one period, which is the lag in the issue.

The loop is then: a bundle buys service quality, quality moves attitude,
attitude and quality move the subscription decision, and the subscription
sets usage intensity.

Two modes
---------
``draw=False`` (the default) is the *mean-field* path.  The subscription
state is its probability, so the whole path is deterministic and the flow
tests can compare scenarios without sampling noise.  ``draw=True`` takes a
``seed`` and draws the subscription as a Bernoulli state, which the later
likelihood stages need.

Identification limit
--------------------
The survey is one wave, so it cannot identify how fast these stocks move.
``rho_a``, ``rho_q``, ``rho_u``, ``kappa_a`` and the subscription feedback
coefficients are **fixed assumptions**, not estimated parameters, and they
stay outside the estimated parameter vector.  A simulation therefore shows
the behaviour of a mechanism, not a forecast.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "DYNAMICS_LIMITATION",
    "DynamicsRates",
    "MaaSPath",
    "STATE_NAMES",
    "Step",
    "quality_target",
    "simulate",
    "subscription_probability",
    "transition",
]

#: Order of the state vector in :attr:`MaaSPath.states`.
STATE_NAMES = ("attitude", "quality", "subscription", "usage")

DYNAMICS_LIMITATION = (
    "The QUT23501 survey is cross-sectional, so the transition rates are "
    "fixed assumptions rather than estimates. Simulated paths show the "
    "behaviour of the mechanism, not a forecast."
)


def _vector(value, name):
    """Return *value* as a finite 1-D float array."""
    array = np.atleast_1d(np.asarray(value, dtype=float))
    if array.ndim != 1:
        raise ValueError("%s must be a scalar or a 1-D array" % name)
    if not np.all(np.isfinite(array)):
        raise ValueError("%s must be finite" % name)
    return array


def _broadcast(value, n, name):
    """Return *value* as an array of length *n*, or raise."""
    array = _vector(value, name)
    if array.size == 1:
        return np.full(n, float(array[0]))
    if array.size != n:
        raise ValueError(
            "%s has %d values for %d respondents" % (name, array.size, n)
        )
    return array


def _sigmoid(x):
    """Logistic function that does not overflow at large negative values."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    high = x >= 0.0
    out[high] = 1.0 / (1.0 + np.exp(-x[high]))
    low = np.exp(x[~high])
    out[~high] = low / (1.0 + low)
    return out


@dataclass(frozen=True)
class DynamicsRates:
    """Fixed rates of the state process, calibrated outside the estimator.

    Every field is an assumption.  They are grouped in one frozen object so a
    scenario run can change one rate with :func:`dataclasses.replace` and
    leave the rest alone, and so nothing here can drift into the estimated
    parameter vector by accident.
    """

    #: Fraction of the gap to the target that closes in one period.
    rho_a: float = 0.30
    rho_q: float = 0.50
    rho_u: float = 0.40
    #: Strength of the quality -> attitude feedback.
    kappa_a: float = 0.20
    #: Subscription decision: intercept and feedback loadings.
    nu0: float = -1.00
    nu_attitude: float = 1.00
    nu_price: float = -0.01
    nu_quality: float = 1.00
    #: Highest usage intensity of a fully subscribed, fully satisfied user.
    usage_max: float = 1.00
    #: Attitude and quality references: ``a_bar`` and ``q*_n``.
    attitude_reference: float = 0.50
    quality_reference: float = 0.50
    #: Dollars at which ``Q(bundle)`` has closed 63% of the quality gap.
    quality_scale: float = 100.0
    #: Extra quality target per add-on in the bundle.
    addon_bonus: float = 0.05

    def __post_init__(self):
        for name in ("rho_a", "rho_q", "rho_u"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    "%s must be in [0, 1], got %r" % (name, value)
                )
        # kappa_a may be 0: that switches the feedback off, which the
        # conservation test needs.
        for name in ("kappa_a", "addon_bonus"):
            if not float(getattr(self, name)) >= 0.0:
                raise ValueError("%s must not be negative" % name)
        for name in ("usage_max", "quality_scale"):
            if not float(getattr(self, name)) > 0.0:
                raise ValueError("%s must be positive" % name)
        for name in ("attitude_reference", "quality_reference"):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError("%s must be in [0, 1]" % name)
        values = np.asarray(
            [getattr(self, field) for field in self.__dataclass_fields__],
            dtype=float,
        )
        if not np.all(np.isfinite(values)):
            raise ValueError("every rate must be finite")


def quality_target(price, addons=0, rates=DynamicsRates()):
    """Return ``Q(bundle)``: the service-quality target of a bundle, in [0, 1].

    More spending buys better service with diminishing returns,
    ``1 - exp(-price / quality_scale)``, and each add-on adds a fixed bonus.
    A free bundle therefore has quality target 0, and no bundle can exceed 1.
    """
    price = _vector(price, "price")
    addons = _vector(addons, "addons")
    if np.any(price < 0.0) or np.any(addons < 0.0):
        raise ValueError("price and addons must not be negative")
    base = 1.0 - np.exp(-price / float(rates.quality_scale))
    return np.clip(base + float(rates.addon_bonus) * addons, 0.0, 1.0)


def subscription_probability(rates, *, attitude, quality, price):
    """Return the subscription probability of the feedback loop."""
    logit = (
        float(rates.nu0)
        + float(rates.nu_attitude) * np.asarray(attitude, dtype=float)
        + float(rates.nu_quality) * np.asarray(quality, dtype=float)
        + float(rates.nu_price) * np.asarray(price, dtype=float)
    )
    return _sigmoid(logit)


@dataclass(frozen=True)
class Step:
    """One period of the process for one or more respondents.

    ``*_flow`` fields are the *realised* flows: they equal the requested flow
    unless ``clipped`` is true, where the state hit its bound.  The identity
    ``next = previous + flow`` therefore always holds.
    """

    attitude: np.ndarray
    quality: np.ndarray
    subscription: np.ndarray
    usage: np.ndarray
    attitude_flow: np.ndarray
    quality_flow: np.ndarray
    usage_flow: np.ndarray
    subscription_prob: np.ndarray
    clipped: np.ndarray


def transition(
    rates,
    *,
    attitude,
    quality,
    usage,
    subscription,
    price,
    target,
    draw=False,
    rng=None,
):
    """Advance one period: quality, then attitude, then subscription, then usage.

    ``target`` is ``Q(bundle)`` for each respondent.  In the default
    mean-field mode the subscription state is its probability; with
    ``draw=True`` a Bernoulli draw from ``rng`` gives a 0/1 state.
    """
    attitude = _vector(attitude, "attitude")
    quality = _vector(quality, "quality")
    usage = _vector(usage, "usage")
    subscription = _vector(subscription, "subscription")
    price = _vector(price, "price")
    target = _vector(target, "target")
    sizes = {
        value.size
        for value in (attitude, quality, usage, subscription, price, target)
    }
    if len(sizes) != 1:
        raise ValueError(
            "transition inputs must be scalars or share one length, got %s"
            % sorted(sizes)
        )

    requested_quality = float(rates.rho_q) * (target - quality)
    next_quality = np.clip(quality + requested_quality, 0.0, 1.0)

    # The feedback reads quality at t, so the loop closes with one period lag.
    requested_attitude = float(rates.rho_a) * (
        float(rates.attitude_reference) - attitude
    ) + float(rates.kappa_a) * (quality - float(rates.quality_reference))
    next_attitude = np.clip(attitude + requested_attitude, 0.0, 1.0)

    prob = subscription_probability(
        rates, attitude=next_attitude, quality=next_quality, price=price
    )
    if draw:
        if rng is None:
            raise ValueError(
                "draw=True needs an rng, so a path can be reproduced from a seed"
            )
        next_subscription = (rng.random(prob.shape) < prob).astype(float)
    else:
        next_subscription = prob

    requested_usage = float(rates.rho_u) * (
        float(rates.usage_max) * next_subscription * next_attitude - usage
    )
    next_usage = np.clip(usage + requested_usage, 0.0, float(rates.usage_max))

    clipped = (
        (next_quality != quality + requested_quality)
        | (next_attitude != attitude + requested_attitude)
        | (next_usage != usage + requested_usage)
    )
    return Step(
        attitude=next_attitude,
        quality=next_quality,
        subscription=next_subscription,
        usage=next_usage,
        attitude_flow=next_attitude - attitude,
        quality_flow=next_quality - quality,
        usage_flow=next_usage - usage,
        subscription_prob=prob,
        clipped=clipped,
    )


@dataclass(frozen=True)
class MaaSPath:
    """A simulated state path: every array has shape ``(periods + 1, n)``.

    Row 0 is the initial state and its flows are zero, so
    ``state[t] == state[t - 1] + flow[t]`` and
    ``state[-1] - state[0] == flow[1:].sum(axis=0)``.
    """

    attitude: np.ndarray
    quality: np.ndarray
    subscription: np.ndarray
    usage: np.ndarray
    attitude_flow: np.ndarray
    quality_flow: np.ndarray
    usage_flow: np.ndarray
    subscription_prob: np.ndarray
    clipped: np.ndarray

    def __len__(self):
        return int(self.attitude.shape[0])

    @property
    def states(self):
        """The four states as one array, shape ``(periods + 1, n, 4)``."""
        return np.stack([getattr(self, name) for name in STATE_NAMES], axis=-1)

    @property
    def final(self):
        """The last state, one array per respondent."""
        return {name: getattr(self, name)[-1] for name in STATE_NAMES}


def simulate(
    rates,
    n_periods,
    *,
    price,
    attitude=0.5,
    quality=0.5,
    usage=0.0,
    subscription=0.0,
    addons=0,
    target=None,
    seed=None,
    draw=False,
):
    """Simulate ``n_periods`` steps for the respondents in *price*.

    The number of respondents comes from ``price``; every other argument is a
    scalar or one value per respondent.  ``target`` defaults to
    ``quality_target(price, addons, rates)``.  A path holds the initial state
    in row 0, so it has ``n_periods + 1`` rows.
    """
    n_periods = int(n_periods)
    if n_periods < 1:
        raise ValueError("n_periods must be at least 1")
    price_vec = _vector(price, "price")
    if np.any(price_vec < 0.0):
        raise ValueError("price must not be negative")
    n = price_vec.size

    states = {
        "attitude": _broadcast(attitude, n, "attitude"),
        "quality": _broadcast(quality, n, "quality"),
        "usage": _broadcast(usage, n, "usage"),
        "subscription": _broadcast(subscription, n, "subscription"),
    }
    for name in ("attitude", "quality", "subscription"):
        if np.any((states[name] < 0.0) | (states[name] > 1.0)):
            raise ValueError("the initial %s must be in [0, 1]" % name)
    if np.any((states["usage"] < 0.0) | (states["usage"] > rates.usage_max)):
        raise ValueError("the initial usage must be in [0, usage_max]")

    if target is None:
        target_vec = quality_target(
            price_vec, _broadcast(addons, n, "addons"), rates
        )
    else:
        target_vec = _broadcast(target, n, "target")
        if np.any((target_vec < 0.0) | (target_vec > 1.0)):
            raise ValueError("the quality target must be in [0, 1]")

    if draw and seed is None:
        raise ValueError("draw=True needs a seed")
    rng = None if seed is None else np.random.default_rng(int(seed))

    rows = {name: [states[name]] for name in STATE_NAMES}
    flows = {name: [np.zeros(n)] for name in ("attitude_flow", "quality_flow",
                                              "usage_flow")}
    probs = [
        subscription_probability(
            rates,
            attitude=states["attitude"],
            quality=states["quality"],
            price=price_vec,
        )
    ]
    clipped = [np.zeros(n, dtype=bool)]

    for _ in range(n_periods):
        step = transition(
            rates,
            attitude=states["attitude"],
            quality=states["quality"],
            usage=states["usage"],
            subscription=states["subscription"],
            price=price_vec,
            target=target_vec,
            draw=draw,
            rng=rng,
        )
        states = {
            "attitude": step.attitude,
            "quality": step.quality,
            "usage": step.usage,
            "subscription": step.subscription,
        }
        for name in STATE_NAMES:
            rows[name].append(states[name])
        flows["attitude_flow"].append(step.attitude_flow)
        flows["quality_flow"].append(step.quality_flow)
        flows["usage_flow"].append(step.usage_flow)
        probs.append(step.subscription_prob)
        clipped.append(step.clipped)

    def stack(items):
        return np.stack(items) if items else np.zeros((0, n))

    return MaaSPath(
        attitude=stack(rows["attitude"]),
        quality=stack(rows["quality"]),
        subscription=stack(rows["subscription"]),
        usage=stack(rows["usage"]),
        attitude_flow=stack(flows["attitude_flow"]),
        quality_flow=stack(flows["quality_flow"]),
        usage_flow=stack(flows["usage_flow"]),
        subscription_prob=stack(probs),
        clipped=stack(clipped),
    )
