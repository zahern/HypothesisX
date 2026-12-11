"""Synthetic recovery of the latent block (issue #32, stage 6).

Stage 5 fits the latent families on the real export, but a fit on one
external dataset cannot show whether the estimator returns the parameters
that generated the data, because the truth is not known there.  These helpers
generate a measurement block from known parameters, refit it from several
start values and compare the fit, and its posterior scores, with the truth.

What is recovered
-----------------
The block is the one the search estimates for a latent family: the Stage 3
ordinal measurement (no free item intercept, thresholds from bounded gaps,
``Var(zeta) = 1``) on two ordinal indicators plus one Gaussian indicator, and
the structural coefficients ``gamma`` that place ``eta`` on the observed
covariates.  A
1-latent and a 2-latent problem are available.  The two latent variables of a
2-latent problem share no indicator, so the fitted kernel recovers both at
once without a rotation between them; the report says so instead of claiming
a general 2-factor rotation test.

Sign of a loading
-----------------
``eta`` enters through ``lambda * eta`` with ``eta ~ N(gamma' z, 1)``.  The
normal prior is symmetric, so flipping the sign of ``lambda`` and ``gamma``
for one latent variable leaves the likelihood unchanged.
:func:`fit_measurement` aligns that one sign to the truth before it measures
an error, and reports which latent variables were flipped.  Every other
parameter is compared as estimated.

Posterior scores
----------------
:func:`posterior_scores` gives ``E[eta_n | indicators_n]`` on a Gaussian
quadrature grid.  With disjoint indicator sets the marginal posterior of one
latent variable is exact up to the grid, so the check does not depend on a
draw seed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:  # package import
    from .hybrid_choice import (latent_layout, latent_measurement,
                                ordinal_probabilities_xp)
    from .ordered_logit import thresholds_from_increments
except ImportError:  # pragma: no cover - flat import
    from hybrid_choice import (latent_layout, latent_measurement,
                               ordinal_probabilities_xp)
    from ordered_logit import thresholds_from_increments

__all__ = ["RecoveryProblem", "align_signs", "fit_measurement",
           "measurement_loglik", "measurement_problem", "posterior_scores",
           "recovery_summary"]


@dataclass(frozen=True)
class RecoveryProblem:
    """One synthetic measurement block together with its true parameters."""

    layout: tuple
    names: tuple
    params: np.ndarray
    start: np.ndarray
    ind: np.ndarray
    Z: np.ndarray
    zeta: np.ndarray
    eta: np.ndarray
    bounds: tuple

    @property
    def n(self):
        """Number of respondents."""
        return int(self.ind.shape[0])

    @property
    def n_latents(self):
        """Number of latent variables."""
        return int(self.eta.shape[1])


def _spec(n_latents, n_categories, n_ordinal):
    """Latent specs, each with ``n_ordinal`` ordinal and one Gaussian item."""
    spec, names = {}, []
    for li in range(int(n_latents)):
        lv = "lv%d" % (li + 1)
        ordinals = ["%s_ordinal%d" % (lv, k + 1) for k in range(n_ordinal)]
        gaussian = lv + "_gaussian"
        names += ordinals + [gaussian]
        spec[lv] = {
            "indicators": ordinals + [gaussian],
            "structural": ["z1", "z2"],
            "ordinal": {name: int(n_categories) for name in ordinals},
            "distr": "logit",
        }
    return spec, names


def measurement_problem(*, n=400, n_latents=1, n_categories=4, n_ordinal=2,
                        seed=0):
    """Return one synthetic measurement block with known parameters.

    Each latent variable has ``n_ordinal`` ordinal indicators of
    ``n_categories`` categories and one Gaussian indicator, and two
    structural covariates.  Two ordinal items, not one, because the loading of
    a single coarse item is weakly identified and that would dominate the
    recovery error.  The truth is set by name, so the values do not depend on
    the layout order, and the indicators are drawn from it.
    """
    n = int(n)
    if n < 50:
        raise ValueError("a recovery problem needs at least 50 respondents")
    n_lat = int(n_latents)
    if n_lat not in (1, 2):
        raise ValueError("n_latents must be 1 or 2, got %d" % n_lat)
    n_cat = int(n_categories)
    if n_cat < 3:
        raise ValueError("n_categories must be at least 3")
    n_ord = int(n_ordinal)
    if n_ord < 1:
        raise ValueError("n_ordinal must be at least 1")
    rng = np.random.default_rng(int(seed))
    spec, ind_names = _spec(n_lat, n_cat, n_ord)
    ind = np.zeros((n, len(ind_names)))
    names, x0, bounds = [], [], []

    def push(name, value, bound=(None, None)):
        names.append(name)
        x0.append(float(value))
        bounds.append(bound)
        return len(names) - 1

    lvs = latent_layout(spec, ind, ind_names, ["z1", "z2"], push)
    start = np.asarray(x0, dtype=float)
    truth = start.copy()
    for li, lv in enumerate(lvs):
        truth[lv["gamma"]] = (0.6 + 0.15 * li, -0.5 - 0.10 * li)
        truth[lv["alpha"]] = (1.0 + 0.4 * li,)
        truth[lv["lambda"]] = ([1.1 - 0.1 * k for k in range(n_ord)]
                                + [0.7])
        truth[lv["logsigma"]] = (math.log(0.6),)
        for block in lv["ordinal_items"].values():
            truth[block] = [-1.0] + [0.9] * (n_cat - 2)

    Z = rng.normal(size=(n, 2))
    zeta = rng.standard_normal((n, n_lat))
    eta = np.empty((n, n_lat))
    for li, lv in enumerate(lvs):
        eta[:, li] = Z @ truth[lv["gamma"]] + zeta[:, li]
        for mi, col in enumerate(lv["indicators"]):
            loading = float(truth[lv["lambda"]][mi])
            if mi in lv["ordinal_items"]:
                tau = thresholds_from_increments(
                    truth[lv["ordinal_items"][mi]], np)
                probs = ordinal_probabilities_xp(loading * eta[:, li], tau,
                                                 lv["distr"], np)
                cdf = np.cumsum(probs, axis=1)
                ind[:, col] = (rng.random(n)[:, None] > cdf).sum(axis=1)
                continue
            sd = math.exp(float(truth[lv["logsigma"]][lv["logsigma_pos"][mi]]))
            mean = (float(truth[lv["alpha"]][lv["alpha_pos"][mi]])
                    + loading * eta[:, li])
            ind[:, col] = mean + sd * rng.standard_normal(n)
    return RecoveryProblem(layout=tuple(lvs), names=tuple(names),
                           params=truth, start=start, ind=ind, Z=Z,
                           zeta=zeta, eta=eta, bounds=tuple(bounds))


def _draws(n_draws, n_latents, seed):
    """Antithetic standard-normal draws, one column per latent variable."""
    r = max(4, int(n_draws))
    if r % 2:
        r += 1
    rng = np.random.default_rng(int(seed))
    half = rng.standard_normal((r // 2, n_latents))
    return np.vstack([half, -half])


def _density(params, problem, zeta, xp=np):
    """Log measurement density of the block, shape ``(n, n_draws)``."""
    blocks = {"ind": xp.asarray(problem.ind, dtype=float),
              "Z": xp.asarray(problem.Z, dtype=float),
              "zeta": xp.asarray(zeta, dtype=float)}
    meas, _ = latent_measurement(params, blocks, {"lvs": problem.layout}, xp)
    return meas


def measurement_loglik(params, problem, zeta, xp=np):
    """Simulated log-likelihood of the block, summed over respondents.

    ``eta`` is integrated by the mean of the measurement density over the
    normal draws, as :func:`SearchLibrium.maas_hybrid.joint_loglik` does for
    the full model.  Summing the draws instead would count each respondent
    ``n_draws`` times and reward a fit that spreads the draws apart.
    """
    meas = _density(params, problem, zeta, xp)
    peak = xp.max(meas, axis=1, keepdims=True)
    kept = xp.exp(meas - peak)
    per_n = peak[:, 0] + xp.log(xp.sum(kept, axis=1) / meas.shape[1])
    return xp.sum(per_n)


def align_signs(params, problem):
    """Match each latent sign to the truth and return ``(params, flipped)``.

    The normal prior makes ``lambda`` and ``gamma`` of one latent variable
    identified only up to a common sign, so a fit can land on the mirror
    solution.  The structural part has the sign, and the flip is reported
    rather than hidden.
    """
    params = np.asarray(params, dtype=float).copy()
    flipped = []
    for li, lv in enumerate(problem.layout):
        fitted = problem.Z @ params[lv["gamma"]]
        reference = problem.Z @ problem.params[lv["gamma"]]
        negate = float(fitted @ reference) < 0.0
        if negate:
            params[lv["gamma"]] *= -1.0
            params[lv["lambda"]] *= -1.0
        flipped.append(bool(negate))
    return params, flipped


def fit_measurement(problem, *, starts=4, n_draws=200, seed=0, jitter=0.3,
                    maxiter=2000, gradient="auto"):
    """Fit the measurement block from several start values.

    Start 0 is the layout's own default (zero structural coefficients, unit
    loadings).  The other starts are the truth plus normal noise of size
    ``jitter``, so the fit does not begin at the answer.
    Every start records its log-likelihood, its convergence flag and the
    largest parameter error after the sign alignment.  Returns one row per
    start; the best row is the one with the highest log-likelihood.
    """
    from scipy.optimize import minimize

    zeta = _draws(n_draws, problem.n_latents, seed)

    def objective(params):
        return -float(measurement_loglik(params, problem, zeta))

    fun, jac, engine = objective, None, "numeric"
    if gradient in ("auto", "jax"):
        try:
            from .jax_utils import ensure_jax_environment

            ensure_jax_environment()
            import jax
            import jax.numpy as jnp

            def traced(params):
                return -measurement_loglik(params, problem, zeta, jnp)

            traced = jax.jit(jax.value_and_grad(traced))

            def value(params):
                return float(traced(jnp.asarray(params))[0])

            def grad(params):
                return np.asarray(traced(jnp.asarray(params))[1], dtype=float)

            start = value(problem.params)
            if not (np.isfinite(start)
                    and np.all(np.isfinite(grad(problem.params)))):
                raise ValueError("non-finite JAX objective at the truth")
            if abs(start - objective(problem.params)) > 1e-6 * max(1.0,
                                                                   abs(start)):
                raise ValueError("JAX and NumPy objectives disagree")
            fun, jac, engine = value, grad, "jax"
        except Exception:
            if gradient == "jax":
                raise

    rng = np.random.default_rng(int(seed) + 1)
    rows = []
    for k in range(max(1, int(starts))):
        if k == 0:
            start = problem.start.copy()
        else:
            noise = rng.standard_normal(problem.params.size)
            start = problem.params + float(jitter) * noise
        result = minimize(
            fun, start, jac=jac, method="L-BFGS-B", bounds=problem.bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": 1e-5,
                     "maxcor": 30, "maxfun": 200000},
        )
        params = np.asarray(result.x, dtype=float)
        aligned, flipped = align_signs(params, problem)
        rows.append({
            "start": k,
            "loglik": -float(fun(params)),
            "truth_loglik": -float(fun(problem.params)),
            "converged": bool(result.success),
            "iterations": int(getattr(result, "nit", 0) or 0),
            "max_error": float(np.max(np.abs(aligned - problem.params))),
            "flipped": flipped,
            "params": aligned,
            "engine": engine,
        })
    frame = pd.DataFrame(rows, columns=["start", "loglik", "truth_loglik",
                                        "converged", "iterations",
                                        "max_error", "flipped", "params",
                                        "engine"])
    frame.attrs["engine"] = engine
    return frame


def posterior_scores(params, problem, *, points=241, span=6.0):
    """Return ``E[eta_n | indicators_n]``, one column per latent variable.

    ``eta = gamma' z + zeta`` with ``zeta`` standard normal.  The posterior is
    read on a Gaussian grid over ``zeta``, weighted by the measurement density
    the kernel already computes, so no draw seed enters.  A latent variable
    with its own indicators gives its exact marginal posterior; the fixed
    columns of the other latent variables add a constant that cancels.
    """
    grid = np.linspace(-float(span), float(span), int(points))
    log_weight = -0.5 * grid * grid
    n_lat = problem.n_latents
    out = np.empty((problem.n, n_lat))
    for li in range(n_lat):
        zeta = np.zeros((grid.size, n_lat))
        zeta[:, li] = grid
        meas = np.asarray(_density(params, problem, zeta), dtype=float)
        log_post = meas + log_weight[None, :]
        log_post -= log_post.max(axis=1, keepdims=True)
        weight = np.exp(log_post)
        weight /= weight.sum(axis=1, keepdims=True)
        out[:, li] = weight @ grid
    return out


def recovery_summary(fit, problem, *, points=241):
    """Score the best fit of one problem: error, log-likelihood and scores.

    ``posterior`` and ``prior`` hold the correlation with the true latent
    values and their root-mean-square error; the prior is the zero predictor,
    so a score has to beat it to carry information.
    """
    best = fit.loc[fit["loglik"].idxmax()]
    params = best["params"]
    scores = posterior_scores(params, problem, points=points)
    truth = problem.eta
    rmse = np.sqrt(np.mean((scores - truth) ** 2, axis=0))
    prior = np.sqrt(np.mean(truth ** 2, axis=0))
    corr = np.array([float(np.corrcoef(scores[:, li], truth[:, li])[0, 1])
                     for li in range(problem.n_latents)])
    return {
        "max_error": float(best["max_error"]),
        "truth_loglik": float(best["truth_loglik"]),
        "best_loglik": float(best["loglik"]),
        "converged": int(fit["converged"].sum()),
        "starts": int(len(fit)),
        "spread": float(fit["loglik"].max() - fit["loglik"].min()),
        "posterior_corr": corr,
        "posterior_rmse": rmse,
        "prior_rmse": prior,
    }
