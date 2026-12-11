"""Couple the simulated MaaS state to the bundle and adoption utilities (stage 4).

Stage 1 rebuilt the survey inputs, stage 2 built the state process and stage 3
added the identified ordinal measurement.  This module maps a *state path* into
the two utility systems that the QUT23501 survey observes.

Bundle items are binary: one item per option code, chosen or not.  With ``eta``
the latent variable and ``s`` the state vector::

    V_{n,i} = x_{n,i}' theta + beta_i eta_n + gamma_i price_{n,i}
              + delta_i' s_{n,r,0}

Adoption has three observed outcomes::

    P(D5_n = 1) = logit(w_n' pi_5 + beta_5 eta_n + gamma_5 price_n
                        + delta_5' s_{n,r,T})
    P(D6_n = 1) = logit(w_n' pi_6 + beta_6 eta_n + lambda_6 fee
                        + delta_6' s_{n,r,T}),      fee = $10 a month
    P(F8_n = k) = ordered logit with thresholds mu

The bundle item utility reads the state at the start of the path, because the
respondent designs the bundle from the state they are in.  The adoption items
read the state at the end of the short horizon ``T``, because stated intention
follows the simulated path.  Draw ``r`` of the state loop is draw ``r`` of the
latent loop, so the joint likelihood is the mean over draws::

    L_n = (1/R) sum_r exp(meas_{n,r} + bundle_{n,r} + adoption_{n,r})

``meas`` is the latent measurement log-density that the hybrid choice kernel
returns, so this module never repeats the measurement equations.  Only the
discrete items of one respondent enter the bundle term, so that term is a
product of Bernoulli densities, not a multinomial one.

Identification
--------------
The state is a function of the bundle price: a higher price buys a higher
quality target, so the quality stock rises with price.  A state term in the
utility would then repeat the price term, and ``gamma`` and ``delta`` would not
separate.  :func:`orthogonalise` removes the part of the state that the utility
covariates already explain (a linear projection, the Frisch-Waugh-Lovell
device), so a state loading cannot absorb an observed-covariate taste.  With
``delta = 0`` the utility is exactly the static one, and the taste parameters
keep their own scale.

The transition rates stay outside the estimated parameters (see
:mod:`SearchLibrium.maas_dynamics`), so the likelihood here is conditional on
assumed rates, not identified by a one-wave survey.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:  # package import
    from .hybrid_choice import ordinal_probabilities_xp
    from .maas_dynamics import STATE_NAMES, simulate
except ImportError:  # pragma: no cover - flat import
    from hybrid_choice import ordinal_probabilities_xp
    from maas_dynamics import STATE_NAMES, simulate

__all__ = [
    "ADOPTION_FEE",
    "MaaSData",
    "MaaSHybridLoadings",
    "adoption_loglik",
    "bundle_loglik",
    "bundle_probability",
    "joint_loglik",
    "orthogonalise",
    "state_path_draws",
]

#: Pay-as-you-go fee of D6, in dollars a month.
ADOPTION_FEE = 10.0

#: Floor for an observed-category probability before the log, as in the
#: ordinal measurement kernel.
_MIN_PROB = 1e-12

#: Length of the state vector, the last axis of a path.
_STATE_K = len(STATE_NAMES)


def _array(value, name, ndim):
    """Return *value* as a finite float array of exactly *ndim* dimensions."""
    array = np.asarray(value, dtype=float)
    if array.ndim != ndim:
        raise ValueError(
            "%s must be %d-dimensional, got %d" % (name, ndim, array.ndim)
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("%s must be finite" % name)
    return array


def _bernoulli_loglik(observed, index, xp=np):
    """Log density of a 0/1 observation under ``logit(index)``.

    ``y * index - log(1 + exp(index))`` is ``log p`` when ``y = 1`` and
    ``log(1 - p)`` when ``y = 0``, with one ``logaddexp`` and no overflow.
    ``xp`` is ``numpy`` or ``jax.numpy``, so the Stage 5 gradient can reuse
    this kernel inside a trace instead of writing it again.
    """
    index = xp.asarray(index, dtype=float)
    return xp.asarray(observed, dtype=float) * index - xp.logaddexp(0.0, index)


def _check_state(state, n, n_draws, xp=np):
    """Validate a path of shape ``(n_draws, periods, n, len(STATE_NAMES))``."""
    state = xp.asarray(state, dtype=float)
    if state.ndim != 4 or state.shape[2:] != (n, _STATE_K):
        raise ValueError(
            "state must be (draws, periods, %d, %d), got %s"
            % (n, _STATE_K, state.shape)
        )
    if state.shape[0] != n_draws:
        raise ValueError(
            "state has %d draws for %d likelihood draws"
            % (state.shape[0], n_draws)
        )
    if xp is np and not np.all(np.isfinite(state)):
        raise ValueError("state must be finite")
    return state


def _check_eta(eta, n, xp=np):
    """Validate a ``(n, R)`` latent draw block."""
    eta = xp.asarray(eta, dtype=float)
    if eta.ndim != 2 or eta.shape[0] != n:
        raise ValueError(
            "eta must be (n, R) with n = %d, got %s" % (n, eta.shape)
        )
    return eta


#: Dimensions of the array fields of :class:`MaaSData`.
_DATA_NDIM = {
    "items": 2,
    "item_price": 2,
    "item_x": 3,
    "price": 1,
    "cov": 2,
    "purchase": 1,
    "payg": 1,
    "interest": 1,
}

#: Dimensions of the array fields of :class:`MaaSHybridLoadings`.
_LOADING_NDIM = {
    "item_theta": 1,
    "item_beta": 1,
    "item_gamma": 1,
    "item_delta": 2,
    "cov_pi": 2,
    "adoption_beta": 1,
    "adoption_gamma": 1,
    "adoption_delta": 2,
    "interest_pi": 1,
    "interest_delta": 1,
    "interest_thresholds": 1,
}


@dataclass(frozen=True)
class MaaSData:
    """Observed MaaS outcomes, one row per respondent.

    Parameters
    ----------
    items
        ``(n, n_items)`` 0/1 matrix: was option code ``i`` in the bundle.
    item_price
        ``(n, n_items)`` stated price of each item.
    item_x
        ``(n, n_items, k)`` other item attributes; pass ``k = 0`` when the
        price is the only item attribute.
    price
        ``(n,)`` bundle price, from :func:`SearchLibrium.maas_survey.bundle_summary`.
    cov
        ``(n, w)`` case covariates ``w_n`` of the adoption equations.
    purchase, payg
        ``(n,)`` D5 purchase intention and D6 pay-as-you-go, as 0/1.
    interest
        ``(n,)`` F8 interest as integer codes ``0..J-1``.  The survey codes 1
        as "Very interested", so recode it before the fit.
    """

    items: np.ndarray
    item_price: np.ndarray
    item_x: np.ndarray
    price: np.ndarray
    cov: np.ndarray
    purchase: np.ndarray
    payg: np.ndarray
    interest: np.ndarray

    def __post_init__(self):
        for name, ndim in _DATA_NDIM.items():
            object.__setattr__(self, name,
                               _array(getattr(self, name), name, ndim))
        n = self.n
        if np.any((self.items != 0.0) & (self.items != 1.0)):
            raise ValueError("items must hold 0 or 1")
        if self.item_price.shape != self.items.shape:
            raise ValueError(
                "item_price must be %s like items, got %s"
                % (self.items.shape, self.item_price.shape)
            )
        if self.item_x.shape[:2] != self.items.shape:
            raise ValueError(
                "item_x must be (n, n_items, k) = (%d, %d, k), got %s"
                % (n, self.n_items, self.item_x.shape)
            )
        if np.any(self.item_price < 0.0):
            raise ValueError("item_price must not be negative")
        for name in ("price", "cov", "purchase", "payg", "interest"):
            if getattr(self, name).shape[0] != n:
                raise ValueError(
                    "%s needs one row per respondent, got %d for %d"
                    % (name, getattr(self, name).shape[0], n)
                )
        if np.any(self.price < 0.0):
            raise ValueError("price must not be negative")
        for name in ("purchase", "payg"):
            values = getattr(self, name)
            if np.any((values != 0.0) & (values != 1.0)):
                raise ValueError("%s must hold 0 or 1" % name)
        if (np.any(self.interest < 0.0)
                or np.any(self.interest != np.round(self.interest))):
            raise ValueError(
                "interest must hold integer category codes from 0, got "
                "%s..%s" % (self.interest.min(), self.interest.max())
            )

    @property
    def n(self):
        """Number of respondents."""
        return int(self.items.shape[0])

    @property
    def n_items(self):
        """Number of bundle items."""
        return int(self.items.shape[1])


@dataclass(frozen=True)
class MaaSHybridLoadings:
    """Loadings that map covariates, the latent variable and the state to utility.

    Parameters
    ----------
    item_theta
        ``(k,)`` observed-covariate tastes of the bundle items.
    item_alpha
        ``(n_items,)`` item intercepts, or ``None`` for none.  Each option
        code has one stated price, so the price coefficient is shared and the
        intercept carries the item's own popularity.
    item_beta, item_gamma, item_delta
        ``(n_items,)``, ``(n_items,)`` and ``(n_items, 4)``.  The latent
        loading, the price coefficient and the state loadings, one per item.
    cov_pi
        ``(w, 2)`` covariate tastes of D5 and D6.
    adoption_beta, adoption_gamma, adoption_delta
        ``(2,)``, ``(2,)`` and ``(2, 4)``.  The latent loading, the cost
        coefficient (bundle price for D5, the monthly fee for D6) and the
        state loadings of D5 and D6.
    interest_pi, interest_beta, interest_delta
        ``(w,)``, a scalar and ``(4,)``: the F8 predictor.  It has no free
        intercept, because the thresholds carry the location (stage 3).
    interest_thresholds
        ``(J - 1,)`` increasing cut points of the F8 ordered logit.
    """

    item_theta: np.ndarray
    item_beta: np.ndarray
    item_gamma: np.ndarray
    item_delta: np.ndarray
    cov_pi: np.ndarray
    adoption_beta: np.ndarray
    adoption_gamma: np.ndarray
    adoption_delta: np.ndarray
    interest_pi: np.ndarray
    interest_beta: float
    interest_delta: np.ndarray
    interest_thresholds: np.ndarray
    item_alpha: np.ndarray | None = None

    def __post_init__(self):
        for name, ndim in _LOADING_NDIM.items():
            object.__setattr__(self, name,
                               _array(getattr(self, name), name, ndim))
        object.__setattr__(self, "interest_beta", float(self.interest_beta))
        if not math.isfinite(self.interest_beta):
            raise ValueError("interest_beta must be finite")
        if self.item_alpha is None:
            object.__setattr__(self, "item_alpha",
                               np.zeros(self.item_beta.size))
        else:
            object.__setattr__(self, "item_alpha",
                               _array(self.item_alpha, "item_alpha", 1))
            if self.item_alpha.size != self.item_beta.size:
                raise ValueError(
                    "item_alpha has %d values for %d items"
                    % (self.item_alpha.size, self.item_beta.size)
                )
        if not (self.item_beta.size == self.item_gamma.size
                == self.item_delta.shape[0]):
            raise ValueError(
                "item_beta, item_gamma and item_delta must agree on the "
                "number of items, got %d, %d and %d"
                % (self.item_beta.size, self.item_gamma.size,
                   self.item_delta.shape[0])
            )
        if self.item_delta.shape[1] != _STATE_K:
            raise ValueError(
                "item_delta must have %d state columns, got %d"
                % (_STATE_K, self.item_delta.shape[1])
            )
        if self.cov_pi.shape[1] != 2:
            raise ValueError(
                "cov_pi must have two columns, one per adoption item, got %d"
                % self.cov_pi.shape[1]
            )
        for name in ("adoption_beta", "adoption_gamma"):
            if getattr(self, name).size != 2:
                raise ValueError(
                    "%s must hold D5 and D6, got %d values"
                    % (name, getattr(self, name).size)
                )
        if self.adoption_delta.shape != (2, _STATE_K):
            raise ValueError(
                "adoption_delta must be (2, %d), got %s"
                % (_STATE_K, self.adoption_delta.shape)
            )
        if self.interest_pi.size != self.cov_pi.shape[0]:
            raise ValueError(
                "interest_pi has %d values for %d covariates"
                % (self.interest_pi.size, self.cov_pi.shape[0])
            )
        if self.interest_delta.size != _STATE_K:
            raise ValueError(
                "interest_delta must have %d values, got %d"
                % (_STATE_K, self.interest_delta.size)
            )
        if self.interest_thresholds.size < 1:
            raise ValueError("the F8 item needs at least one threshold")
        if np.any(np.diff(self.interest_thresholds) <= 0.0):
            raise ValueError(
                "interest_thresholds must increase, got %s"
                % self.interest_thresholds.tolist()
            )


def state_path_draws(rates, horizon, *, price, n_draws=8, seed=0):
    """Draw full state paths of a short horizon, one per simulation draw.

    Returns an array of shape ``(n_draws, horizon + 1, n, 4)`` whose last axis
    follows :data:`SearchLibrium.maas_dynamics.STATE_NAMES`.  Draw ``r`` calls
    :func:`SearchLibrium.maas_dynamics.simulate` with ``draw=True`` and
    ``seed = seed + r``, so a run is reproducible from ``seed``.

    Memory grows as ``n_draws * (horizon + 1) * n * 4`` numbers, which is why
    the horizon is short: 32 draws, 2 periods and 528 respondents hold about
    1.6 MB.
    """
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    n_draws = int(n_draws)
    if n_draws < 1:
        raise ValueError("n_draws must be at least 1")
    if seed is None:
        raise ValueError(
            "state path draws need a seed, so a run can be repeated"
        )
    paths = [
        simulate(rates, horizon, price=price, seed=int(seed) + r, draw=True)
        for r in range(n_draws)
    ]
    return np.stack([path.states for path in paths])


def orthogonalise(values, design):
    """Remove the part of *values* that the linear *design* already explains.

    ``values`` has one row per respondent and any number of trailing columns;
    ``design`` has one row per respondent and one column per covariate.  A
    constant is added to the design, so the residual has zero mean.  The
    result is the least-squares residual, so ``design' @ residual`` is zero up
    to rounding.

    Use it on the state columns before they enter a utility.  The state is a
    function of the bundle price, so an unprojected state term would repeat
    the price term and ``gamma`` would not separate from ``delta``.  After the
    projection a state loading can carry only what the observed covariates do
    not, and the taste parameters keep their own scale.
    """
    values = np.asarray(values, dtype=float)
    design = np.asarray(design, dtype=float)
    if design.ndim == 1:
        design = design[:, None]
    if design.ndim != 2:
        raise ValueError("design must be 1- or 2-dimensional")
    if design.shape[0] != values.shape[0]:
        raise ValueError(
            "design has %d rows for %d value rows"
            % (design.shape[0], values.shape[0])
        )
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(design))):
        raise ValueError("values and design must be finite")
    design = np.column_stack([np.ones(design.shape[0]), design])
    flat = values.reshape(values.shape[0], -1)
    coef, *_ = np.linalg.lstsq(design, flat, rcond=None)
    return (flat - design @ coef).reshape(values.shape)


def _bundle_index(loadings, data, eta, state):
    """Bundle item linear index for one draw: shape ``(n, n_items)``."""
    base = (loadings.item_alpha + data.item_x @ loadings.item_theta
            + loadings.item_gamma * data.item_price)
    return (base + loadings.item_beta * eta[:, None]
            + state @ loadings.item_delta.T)


def bundle_probability(loadings, data, eta, state):
    """P(item ``i`` is in the bundle | eta, state) for one draw.

    ``eta`` is ``(n,)`` and ``state`` is ``(n, 4)``, the state at the period
    the bundle is designed.  The result is ``(n, n_items)``.
    """
    eta = _array(eta, "eta", 1)
    state = _array(state, "state", 2)
    if state.shape != (data.n, _STATE_K):
        raise ValueError(
            "state must be (%d, %d), got %s" % (data.n, _STATE_K, state.shape)
        )
    if eta.size != data.n:
        raise ValueError("eta has %d values for %d respondents"
                         % (eta.size, data.n))
    # 0.5 * (1 + tanh(x / 2)) is the logistic cdf without overflow.
    return 0.5 * (1.0 + np.tanh(0.5 * _bundle_index(loadings, data, eta, state)))


def bundle_loglik(loadings, data, eta, state, step=0, xp=np):
    """Log density of every bundle item, summed over items: ``(n, R)``.

    ``eta`` is ``(n, R)`` and ``state`` is ``(R, horizon + 1, n, 4)``.
    ``step`` selects the period of the path, by default the start, where the
    respondent designs the bundle.  The draws are evaluated together, so the
    index array is ``(n, n_items, R)``.  ``xp`` is ``numpy`` or ``jax.numpy``.
    """
    eta = _check_eta(eta, data.n, xp)
    state = _check_state(state, data.n, eta.shape[1], xp)
    base = (loadings.item_alpha
            + xp.matmul(data.item_x, loadings.item_theta)
            + loadings.item_gamma * data.item_price)          # (n, items)
    index = (base[:, :, None]
             + loadings.item_beta[None, :, None] * eta[:, None, :]
             + xp.einsum("ik,rnk->nir", loadings.item_delta, state[:, step]))
    return _bernoulli_loglik(data.items[:, :, None], index, xp).sum(axis=1)


def adoption_loglik(loadings, data, eta, state, step=-1, xp=np):
    """Log density of D5, D6 and F8 together: ``(n, R)``.

    The cost terms are ``gamma_5 * price`` for D5 and ``lambda_6 * fee`` for
    D6, with ``fee = ADOPTION_FEE``.  ``step`` selects the period of the path,
    by default the end of the short horizon.  ``xp`` is ``numpy`` or
    ``jax.numpy``.
    """
    eta = _check_eta(eta, data.n, xp)
    state = _check_state(state, data.n, eta.shape[1], xp)
    categories = loadings.interest_thresholds.size + 1
    if int(np.max(data.interest)) >= categories:
        raise ValueError(
            "interest holds code %d but interest_thresholds defines %d "
            "categories (0..%d)"
            % (int(np.max(data.interest)), categories, categories - 1)
        )
    base = data.cov @ loadings.cov_pi
    cost = xp.stack([
        loadings.adoption_gamma[0] * xp.asarray(data.price),
        xp.full(data.n, loadings.adoption_gamma[1] * ADOPTION_FEE),
    ], axis=1)
    interest_base = data.cov @ loadings.interest_pi
    codes = xp.asarray(data.interest, dtype=xp.int32)[:, None, None]
    here = state[:, step]                                     # (R, n, 4)
    index = (base[:, :, None] + cost[:, :, None]
             + loadings.adoption_beta[None, :, None] * eta[:, None, :]
             + xp.einsum("jk,rnk->njr", loadings.adoption_delta, here))
    loglik = (_bernoulli_loglik(data.purchase[:, None], index[:, 0, :], xp)
              + _bernoulli_loglik(data.payg[:, None], index[:, 1, :], xp))
    predictor = (interest_base[:, None] + loadings.interest_beta * eta
                 + xp.einsum("k,rnk->nr", loadings.interest_delta, here))
    p = ordinal_probabilities_xp(predictor, loadings.interest_thresholds,
                                 "logit", xp)
    picked = xp.take_along_axis(p, codes, axis=2)[:, :, 0]
    return loglik + xp.log(xp.maximum(picked, _MIN_PROB))


def joint_loglik(bundle, adoption, meas=None, weights=None, xp=np):
    """Full-information simulated log-likelihood over the draws.

    ``L_n = (1/R) sum_r exp(meas + bundle + adoption)``, summed over
    respondents with ``weights`` (default one each).  Every part must be
    ``(n, R)`` with the same ``R``: draw ``r`` of the measurement, the bundle
    and the state path describe the same respondent-history.  ``meas`` is the
    latent measurement log-density from the hybrid choice kernel, or ``None``
    when the caller has no latent variables.

    The choice-only value stays separate from this joint value, as in
    :class:`SearchLibrium.hybrid_choice.HybridChoiceModel`: the joint value
    contains the indicator and adoption densities and cannot be compared with
    a plain logit likelihood.
    """
    bundle = xp.asarray(bundle, dtype=float)
    adoption = xp.asarray(adoption, dtype=float)
    if bundle.ndim != 2 or bundle.shape != adoption.shape:
        raise ValueError(
            "bundle and adoption must share the (n, R) shape, got %s and %s"
            % (bundle.shape, adoption.shape)
        )
    total = bundle + adoption
    if meas is not None:
        meas = xp.asarray(meas, dtype=float)
        if meas.shape != total.shape:
            raise ValueError(
                "measurement must be (n, R) = %s like the other parts, got %s"
                % (total.shape, meas.shape)
            )
        total = total + meas
    if xp is np and not np.all(np.isfinite(total)):
        raise ValueError("the joint log-likelihood is not finite")
    n, draws = total.shape
    if draws < 1:
        raise ValueError("joint_loglik needs at least one draw")
    top = xp.max(total, axis=1, keepdims=True)
    log_mean = (top + xp.log(xp.exp(total - top).sum(axis=1, keepdims=True))
                )[:, 0] - math.log(draws)
    if weights is None:
        w = np.ones(n)
    else:
        w = _array(weights, "weights", 1)
        if w.size != n:
            raise ValueError(
                "weights has %d values for %d respondents" % (w.size, n)
            )
    total_sum = xp.sum(w * log_mean)
    # A traced sum has no Python value; the NumPy path keeps its float.
    return float(total_sum) if xp is np else total_sum
