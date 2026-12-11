"""Search the four MaaS candidate families (issue #32, stage 5).

The four families share one dataset, one set of observed outcomes and one
held-out target:

===========  =======  =======  =========================================
family       latent   state    bundle item utility
===========  =======  =======  =========================================
static       no       no       ``alpha_i``
dynamic      no       yes      ``alpha_i + delta_i' s``
latent       yes      no       ``alpha_i + beta_i eta``
full         yes      yes      ``alpha_i + beta_i eta + delta_i' s``
===========  =======  =======  =========================================

Every family is fitted by maximum simulated likelihood on the training
respondents and scored on the same held-out respondents by the mean log
density of the same outcomes: the bundle items, D5, D6 and F8.  The
measurement density is part of the estimation objective of the latent
families but not of the score, so the score compares like with like.  The
joint likelihood of a latent family is therefore *not* comparable with the
joint likelihood of a family without a latent variable, and the table reports
the choice part separately.

Identification notes
--------------------
* Each option code has one stated price, so a price coefficient on an item
  would be a linear combination of the item intercepts and is not
  identified.  The item utility therefore carries the intercept only.  The
  price effect is identified in D5, where the bundle price varies across
  respondents, and in D6 through the fixed monthly fee.
* The latent variable is identified as in stage 3: ``Var(zeta) = 1``, no free
  intercept on an ordinal item, and the error scale fixed at one.
* The state rates are fixed assumptions (stage 2), so the dynamic families
  are conditional on them.  A better fit is evidence about the mechanism, not
  an identified rate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:  # package import
    from .hybrid_choice import (latent_layout, latent_measurement,
                                ordinal_probabilities_xp, ordinal_start)
    from .maas_dynamics import STATE_NAMES, DynamicsRates
    from .maas_hybrid import (ADOPTION_FEE, MaaSData, MaaSHybridLoadings,
                              adoption_loglik, bundle_loglik, joint_loglik,
                              state_path_draws)
    from .maas_survey import (ITEM_CODES, ITEM_COLUMNS, bundle_matrix,
                              bundle_summary, item_counts, option_catalog)
    from .ordered_logit import thresholds_from_increments
except ImportError:  # pragma: no cover - flat import
    from hybrid_choice import (latent_layout, latent_measurement,
                               ordinal_probabilities_xp, ordinal_start)
    from maas_dynamics import STATE_NAMES, DynamicsRates
    from maas_hybrid import (ADOPTION_FEE, MaaSData, MaaSHybridLoadings,
                             adoption_loglik, bundle_loglik, joint_loglik,
                             state_path_draws)
    from maas_survey import (ITEM_CODES, ITEM_COLUMNS, bundle_matrix,
                             bundle_summary, item_counts, option_catalog)
    from ordered_logit import thresholds_from_increments

__all__ = [
    "FAMILIES",
    "FAMILY_SPECS",
    "FamilyFit",
    "FamilySpec",
    "MaaSProblem",
    "build_problem",
    "compare_families",
    "fit_family",
    "score_family",
    "split_respondents",
]

#: The four candidate families, in the order the comparison reports them.
FAMILIES = ("static", "dynamic", "latent", "full")

#: Perceived-safety items of public transport, the ordinal indicators.
F6_PUBLIC = tuple("F6_Public_%d" % i for i in range(1, 6))
#: Age in years and full-time employment, the structural covariates.
AGE_COLUMN = "S2_NEW"
EMPLOYED_COLUMN = "A4_1"

_STATE_K = len(STATE_NAMES)
_LATENT_NAME = "safety"


@dataclass(frozen=True)
class FamilySpec:
    """Which blocks of the model a candidate family switches on."""

    name: str
    latent: bool
    dynamic: bool


FAMILY_SPECS = {
    "static": FamilySpec("static", latent=False, dynamic=False),
    "dynamic": FamilySpec("dynamic", latent=False, dynamic=True),
    "latent": FamilySpec("latent", latent=True, dynamic=False),
    "full": FamilySpec("full", latent=True, dynamic=True),
}


@dataclass(frozen=True)
class MaaSProblem:
    """One dataset with the latent measurement block, ready to fit.

    ``indicators`` holds the ordinal indicator codes ``0..n_categories - 1``
    and ``structural`` the covariates of the latent variable.  The adoption
    covariates are ``data.cov``.
    """

    data: MaaSData
    indicators: np.ndarray
    structural: np.ndarray
    indicator_names: tuple
    structural_names: tuple
    n_categories: int

    def __post_init__(self):
        indicators = np.asarray(self.indicators, dtype=float)
        structural = np.asarray(self.structural, dtype=float)
        if indicators.ndim != 2:
            raise ValueError("indicators must be (n, n_ind)")
        if structural.ndim != 2 or structural.shape[0] != indicators.shape[0]:
            raise ValueError("structural must be (n, n_z) with the same n")
        if not (np.all(np.isfinite(indicators))
                and np.all(np.isfinite(structural))):
            raise ValueError("indicators and structural must be finite")
        n_cat = int(self.n_categories)
        if n_cat < 2:
            raise ValueError("n_categories must be at least 2")
        if np.any(indicators != np.round(indicators)):
            raise ValueError("indicators must hold integer category codes")
        if indicators.size and (indicators.min() < 0.0
                                or indicators.max() > n_cat - 1):
            raise ValueError(
                "indicators must be coded 0..%d" % (n_cat - 1))
        if len(self.indicator_names) != indicators.shape[1]:
            raise ValueError("indicator_names must name every indicator")
        if len(self.structural_names) != structural.shape[1]:
            raise ValueError("structural_names must name every covariate")
        object.__setattr__(self, "indicators", indicators)
        object.__setattr__(self, "structural", structural)
        object.__setattr__(self, "n_categories", n_cat)

    def subset(self, index):
        """Return the problem for the respondents in *index*."""
        index = np.asarray(index, dtype=int)
        data = self.data
        return MaaSProblem(
            data=MaaSData(
                items=data.items[index],
                item_price=data.item_price[index],
                item_x=data.item_x[index],
                price=data.price[index],
                cov=data.cov[index],
                purchase=data.purchase[index],
                payg=data.payg[index],
                interest=data.interest[index],
            ),
            indicators=self.indicators[index],
            structural=self.structural[index],
            indicator_names=self.indicator_names,
            structural_names=self.structural_names,
            n_categories=self.n_categories,
        )


@dataclass(frozen=True)
class FamilyFit:
    """One fitted candidate family."""

    family: str
    spec: FamilySpec
    layout: dict
    names: tuple
    params: np.ndarray
    loglik: float
    choice_loglik: float
    n_params: int
    converged: bool
    iterations: int
    gradient: str = "numeric"


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------
def build_problem(codes, labels=None, catalog=None):
    """Assemble the MaaS problem from a QUT23501 export.

    ``codes`` is the Codes frame.  ``catalog`` is the option catalogue from
    :func:`SearchLibrium.maas_survey.option_catalog`; without it the labels
    frame is needed to parse the prices.  Items that no respondent chose are
    dropped, because their intercept has no information.

    The outcomes are recoded so a higher value is more positive: D5 and D6
    become 0/1, F8 becomes ``0..4`` with 4 = "Very interested", and the
    perceived-safety items become ``0..4`` with 4 = "Extremely safe".
    """
    if catalog is None:
        if labels is None:
            raise ValueError("build_problem needs the labels or a catalogue")
        catalog = option_catalog(codes, labels)

    counts = item_counts(codes)
    chosen = [int(code) for code in counts.index if counts[code] > 0]
    if not chosen:
        raise ValueError("no option code was chosen, so there is no bundle")
    matrix = bundle_matrix(codes)
    columns = [ITEM_COLUMNS[ITEM_CODES.index(code)] for code in chosen]
    items = matrix[columns].to_numpy(dtype=float)
    prices = np.array([
        0.0 if pd.isna(catalog.at[code, "price"])
        else float(catalog.at[code, "price"])
        for code in chosen
    ])
    summary = bundle_summary(codes, catalog=catalog)

    age = pd.to_numeric(codes[AGE_COLUMN], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(age)):
        raise ValueError("%s must hold a numeric age" % AGE_COLUMN)
    age = (age - age.mean()) / age.std()
    employed = pd.to_numeric(codes[EMPLOYED_COLUMN], errors="coerce")
    employed = employed.fillna(0.0).to_numpy(dtype=float)
    cov = np.column_stack([age, employed])

    data = MaaSData(
        items=items,
        item_price=np.tile(prices, (items.shape[0], 1)),
        item_x=np.zeros((items.shape[0], items.shape[1], 0)),
        price=summary["price"].to_numpy(dtype=float),
        cov=cov,
        purchase=(pd.to_numeric(codes["D5"]) == 1).to_numpy(dtype=float),
        payg=(pd.to_numeric(codes["D6"]) == 1).to_numpy(dtype=float),
        interest=5.0 - pd.to_numeric(codes["F8"]).to_numpy(dtype=float),
    )
    indicators = np.column_stack([
        5.0 - pd.to_numeric(codes[name]).to_numpy(dtype=float)
        for name in F6_PUBLIC
    ])
    return MaaSProblem(
        data=data,
        indicators=indicators,
        structural=cov,
        indicator_names=F6_PUBLIC,
        structural_names=(AGE_COLUMN, EMPLOYED_COLUMN),
        n_categories=5,
    )


def split_respondents(n, *, share=0.3, seed=0):
    """Return ``(train, test)`` indices: disjoint, complete and reproducible."""
    n = int(n)
    if n < 2:
        raise ValueError("a split needs at least two respondents")
    if not 0.0 < share < 1.0:
        raise ValueError("share must be in (0, 1)")
    order = np.random.default_rng(int(seed)).permutation(n)
    n_test = min(max(1, int(round(share * n))), n - 1)
    return order[n_test:], order[:n_test]


# ----------------------------------------------------------------------
# parameter layout
# ----------------------------------------------------------------------
def _latent_spec(problem):
    """The one latent variable of the search: perceived public safety."""
    names = list(problem.indicator_names)
    return {
        _LATENT_NAME: {
            "indicators": names,
            "structural": list(problem.structural_names),
            "ordinal": {name: problem.n_categories for name in names},
            "distr": "logit",
        }
    }


def _layout(problem, spec):
    """Parameter names, start values, bounds and slices for one family."""
    data = problem.data
    n_items = data.n_items
    n_cov = data.cov.shape[1]
    names, x0, bounds = [], [], []

    def push(name, value, bound=(None, None)):
        names.append(name)
        x0.append(float(value))
        bounds.append(bound)
        return len(names) - 1

    layout = {}

    start = len(names)
    for i in range(n_items):
        share = float(np.clip(data.items[:, i].mean(), 0.01, 0.99))
        push("item_alpha_%d" % i, math.log(share / (1.0 - share)))
    layout["item_alpha"] = slice(start, len(names))

    start = len(names)
    for k in range(n_cov):
        push("pi5_%d" % k, 0.0)
        push("pi6_%d" % k, 0.0)
    layout["cov_pi"] = slice(start, len(names))

    start = len(names)
    push("cost5", -0.01)
    push("cost6", -0.1)
    layout["adoption_gamma"] = slice(start, len(names))

    start = len(names)
    for k in range(n_cov):
        push("f8_%d" % k, 0.0)
    layout["interest_pi"] = slice(start, len(names))

    n_interest = int(data.interest.max()) + 1
    increments = ordinal_start(data.interest, n_interest, "logit")
    start = len(names)
    for k in range(n_interest - 1):
        push("mu_%d" % (k + 1), increments[k],
             (None, None) if k == 0 else (1e-6, None))
    layout["interest_thresholds"] = slice(start, len(names))

    if spec.latent:
        layout["lvs"] = latent_layout(
            _latent_spec(problem), problem.indicators,
            list(problem.indicator_names), list(problem.structural_names), push)
        start = len(names)
        for i in range(n_items):
            push("beta_item_%d" % i, 0.1)
        layout["item_beta"] = slice(start, len(names))
        start = len(names)
        push("beta5", 0.1)
        push("beta6", 0.1)
        layout["adoption_beta"] = slice(start, len(names))
        layout["interest_beta"] = push("beta_f8", 0.1)

    if spec.dynamic:
        start = len(names)
        for i in range(n_items):
            for k in range(_STATE_K):
                push("delta_item_%d_%s" % (i, STATE_NAMES[k]), 0.0)
        layout["item_delta"] = slice(start, len(names))
        start = len(names)
        for label in ("d5", "d6"):
            for k in range(_STATE_K):
                push("delta_%s_%s" % (label, STATE_NAMES[k]), 0.0)
        layout["adoption_delta"] = slice(start, len(names))
        start = len(names)
        for k in range(_STATE_K):
            push("delta_f8_%s" % STATE_NAMES[k], 0.0)
        layout["interest_delta"] = slice(start, len(names))

    return layout, names, np.asarray(x0, dtype=float), bounds


def _loadings(params, problem, layout, spec):
    """Build the Stage 4 loadings from one parameter vector."""
    data = problem.data
    n_items = data.n_items
    return MaaSHybridLoadings(
        item_theta=np.zeros(0),
        item_beta=(params[layout["item_beta"]] if spec.latent
                   else np.zeros(n_items)),
        item_gamma=np.zeros(n_items),
        item_delta=(params[layout["item_delta"]].reshape(n_items, _STATE_K)
                    if spec.dynamic else np.zeros((n_items, _STATE_K))),
        cov_pi=params[layout["cov_pi"]].reshape(-1, 2),
        adoption_beta=(params[layout["adoption_beta"]] if spec.latent
                       else np.zeros(2)),
        adoption_gamma=params[layout["adoption_gamma"]],
        adoption_delta=(params[layout["adoption_delta"]].reshape(2, _STATE_K)
                        if spec.dynamic else np.zeros((2, _STATE_K))),
        interest_pi=params[layout["interest_pi"]],
        interest_beta=(float(params[layout["interest_beta"]]) if spec.latent
                       else 0.0),
        interest_delta=(params[layout["interest_delta"]] if spec.dynamic
                        else np.zeros(_STATE_K)),
        interest_thresholds=thresholds_from_increments(
            params[layout["interest_thresholds"]]),
        item_alpha=params[layout["item_alpha"]],
    )


def _latent_parts(params, problem, layout, spec, zeta):
    """Return ``(eta, measurement log-density)`` for one family."""
    n = problem.data.n
    if not spec.latent:
        return np.zeros((n, zeta.shape[0])), None
    blocks = {"ind": problem.indicators, "Z": problem.structural,
              "zeta": zeta}
    meas, etas = latent_measurement(params, blocks, {"lvs": layout["lvs"]}, np)
    return etas[0], meas


def _draws(n_draws, seed):
    """Antithetic standard-normal draws for one latent variable."""
    r = max(4, int(n_draws))
    if r % 2:
        r += 1
    half = np.random.default_rng(int(seed)).standard_normal((r // 2, 1))
    return np.vstack([half, -half])


def _choice_loglik(params, problem, layout, spec, state, zeta, weights):
    """Bundle and adoption log-likelihood, latent variables integrated out."""
    eta, _ = _latent_parts(params, problem, layout, spec, zeta)
    loadings = _loadings(params, problem, layout, spec)
    bundle = bundle_loglik(loadings, problem.data, eta, state)
    adoption = adoption_loglik(loadings, problem.data, eta, state)
    return joint_loglik(bundle, adoption, None, weights)


def _objective(params, problem, layout, spec, state, zeta, weights):
    """Negative joint log-likelihood, the estimation objective."""
    eta, meas = _latent_parts(params, problem, layout, spec, zeta)
    loadings = _loadings(params, problem, layout, spec)
    bundle = bundle_loglik(loadings, problem.data, eta, state)
    adoption = adoption_loglik(loadings, problem.data, eta, state)
    return -joint_loglik(bundle, adoption, meas, weights)


def _jax_objective(problem, layout, spec, state, zeta, weights):
    """Return ``(value, gradient)`` callables for the negative log-likelihood.

    The likelihood is written once more in ``jax.numpy``, because the NumPy
    kernels take the loadings dataclass, whose validation cannot run inside a
    trace.  One automatic-differentiation gradient replaces the ``2 * P``
    finite differences a numeric gradient costs, which is what lets the
    four-family search converge.  :func:`fit_family` compares the value with
    the NumPy path at the start values before it uses this one.
    """
    from .jax_utils import ensure_jax_environment

    ensure_jax_environment()
    import jax
    import jax.numpy as jnp

    data = problem.data
    n = data.n
    n_items = data.n_items
    draws = zeta.shape[0]
    jstate = jnp.asarray(state, dtype=float)
    jzeta = jnp.asarray(zeta, dtype=float)
    jitems = jnp.asarray(data.items, dtype=float)
    jcov = jnp.asarray(data.cov, dtype=float)
    jprice = jnp.asarray(data.price, dtype=float)
    jpurchase = jnp.asarray(data.purchase, dtype=float)
    jpayg = jnp.asarray(data.payg, dtype=float)
    jinterest = jnp.asarray(data.interest, dtype=jnp.int32)
    jind = jnp.asarray(problem.indicators, dtype=float)
    jstructural = jnp.asarray(problem.structural, dtype=float)
    jweights = (jnp.ones(n) if weights is None
                else jnp.asarray(weights, dtype=float))
    # D5 pays the bundle price, D6 the fixed monthly fee.
    fee = jnp.stack([jprice, jnp.full(n, ADOPTION_FEE, dtype=float)], axis=1)

    def negloglik(params):
        if spec.latent:
            meas, etas = latent_measurement(
                params, {"ind": jind, "Z": jstructural, "zeta": jzeta},
                {"lvs": layout["lvs"]}, jnp)
            eta = etas[0]
        else:
            meas = jnp.zeros((n, draws))
            eta = jnp.zeros((n, draws))

        alpha = params[layout["item_alpha"]]
        beta = (params[layout["item_beta"]] if spec.latent
                else jnp.zeros(n_items))
        delta = (params[layout["item_delta"]].reshape(n_items, _STATE_K)
                 if spec.dynamic else jnp.zeros((n_items, _STATE_K)))
        index = (alpha[None, :, None]
                 + beta[None, :, None] * eta[:, None, :]
                 + jnp.einsum("ik,rnk->nir", delta, jstate[:, 0]))
        bundle = (jitems[:, :, None] * index
                  - jnp.logaddexp(0.0, index)).sum(axis=1)

        cost = params[layout["adoption_gamma"]][None, :] * fee
        adoption_beta = (params[layout["adoption_beta"]] if spec.latent
                         else jnp.zeros(2))
        adoption_delta = (params[layout["adoption_delta"]].reshape(2, _STATE_K)
                          if spec.dynamic else jnp.zeros((2, _STATE_K)))
        interest_beta = (params[layout["interest_beta"]] if spec.latent
                         else 0.0)
        interest_delta = (params[layout["interest_delta"]] if spec.dynamic
                          else jnp.zeros(_STATE_K))
        thresholds = thresholds_from_increments(
            params[layout["interest_thresholds"]], jnp)
        here = jstate[:, -1]
        index = ((jcov @ params[layout["cov_pi"]].reshape(-1, 2))[:, :, None]
                 + cost[:, :, None]
                 + adoption_beta[None, :, None] * eta[:, None, :]
                 + jnp.einsum("jk,rnk->njr", adoption_delta, here))
        adoption = (
            jpurchase[:, None] * index[:, 0, :]
            - jnp.logaddexp(0.0, index[:, 0, :])
            + jpayg[:, None] * index[:, 1, :]
            - jnp.logaddexp(0.0, index[:, 1, :])
        )
        predictor = ((jcov @ params[layout["interest_pi"]])[:, None]
                     + interest_beta * eta
                     + jnp.einsum("k,rnk->nr", interest_delta, here))
        prob = ordinal_probabilities_xp(predictor, thresholds, "logit", jnp)
        picked = jnp.take_along_axis(prob, jinterest[:, None, None], axis=2)
        adoption = adoption + jnp.log(jnp.maximum(picked[:, :, 0], 1e-12))

        total = bundle + adoption + meas
        top = jnp.max(total, axis=1)
        joint = (top + jnp.log(jnp.exp(total - top[:, None]).sum(axis=1))
                 - math.log(draws))
        return -jnp.sum(jweights * joint)

    value_and_grad = jax.jit(jax.value_and_grad(negloglik))

    def value(x):
        return float(value_and_grad(jnp.asarray(x, dtype=float))[0])

    def gradient(x):
        return np.asarray(value_and_grad(jnp.asarray(x, dtype=float))[1],
                          dtype=float)

    return value, gradient


# ----------------------------------------------------------------------
# fit and score
# ----------------------------------------------------------------------
def fit_family(problem, family, *, n_draws=32, seed=0, horizon=2, rates=None,
               maxiter=5000, weights=None, gradient="auto"):
    """Fit one candidate family by maximum simulated likelihood.

    ``gradient`` is ``"auto"`` (use JAX when it is installed and its value
    agrees with the NumPy objective at the start values), ``"jax"`` (require
    JAX) or ``"numeric"`` (finite differences).  The engine that was used is
    recorded on the fit.
    """
    if family not in FAMILY_SPECS:
        raise ValueError(
            "unknown family %r, expected one of %s" % (family, list(FAMILIES))
        )
    from scipy.optimize import minimize

    spec = FAMILY_SPECS[family]
    layout, names, x0, bounds = _layout(problem, spec)
    zeta = _draws(n_draws, seed)
    state = state_path_draws(rates or DynamicsRates(), horizon,
                             price=problem.data.price, n_draws=zeta.shape[0],
                             seed=seed)

    def objective(x):
        return _objective(x, problem, layout, spec, state, zeta, weights)

    fun, jac, engine = objective, None, "numeric"
    if gradient in ("auto", "jax"):
        try:
            value, grad = _jax_objective(problem, layout, spec, state, zeta,
                                         weights)
            start = value(x0)
            if not (np.isfinite(start) and np.all(np.isfinite(grad(x0)))):
                raise ValueError("non-finite JAX objective at the start")
            if abs(start - objective(x0)) > 1e-6 * max(1.0, abs(start)):
                raise ValueError("JAX and NumPy objectives disagree")
            fun, jac, engine = value, grad, "jax"
        except Exception:
            if gradient == "jax":
                raise

    result = minimize(
        fun, x0, jac=jac, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-9, "gtol": 1e-5,
                 "maxfun": 500000},
    )
    params = np.asarray(result.x, dtype=float)
    return FamilyFit(
        family=family,
        spec=spec,
        layout=layout,
        names=tuple(names),
        params=params,
        loglik=-float(objective(params)),
        choice_loglik=_choice_loglik(params, problem, layout, spec, state,
                                     zeta, weights),
        n_params=len(names),
        converged=bool(result.success),
        iterations=int(getattr(result, "nit", 0) or 0),
        gradient=engine,
    )


def score_family(fit, problem, *, n_draws=32, seed=0, horizon=2, rates=None,
                 weights=None):
    """Mean log density per respondent of the bundle items and adoption answers.

    The measurement density is left out, so the four families are scored on
    the same target.
    """
    zeta = _draws(n_draws, seed)
    state = state_path_draws(rates or DynamicsRates(), horizon,
                             price=problem.data.price, n_draws=zeta.shape[0],
                             seed=seed)
    total = _choice_loglik(fit.params, problem, fit.layout, fit.spec, state,
                           zeta, weights)
    return total / problem.data.n


def compare_families(problem, *, share=0.3, seed=0, n_draws=32, horizon=2,
                     rates=None, maxiter=5000, log=None, gradient="auto"):
    """Fit the four families on a training split and score them on the rest.

    Returns one row per family: the parameter count, the training joint and
    choice log-likelihoods, the held-out mean log score, and the optimiser
    status.  The held-out score is the comparison; the joint value is only
    comparable between families that have the same outcome set.
    """
    train, test = split_respondents(problem.data.n, share=share, seed=seed)
    train_problem = problem.subset(train)
    test_problem = problem.subset(test)
    rows = []
    for family in FAMILIES:
        fit = fit_family(train_problem, family, n_draws=n_draws, seed=seed,
                         horizon=horizon, rates=rates, maxiter=maxiter,
                         gradient=gradient)
        score = score_family(fit, test_problem, n_draws=n_draws, seed=seed,
                             horizon=horizon, rates=rates)
        if log is not None:
            log("%s: %d params, joint %.1f, test %.4f, %d iterations, %s"
                " (%s gradient)"
                % (family, fit.n_params, fit.loglik, score, fit.iterations,
                   "converged" if fit.converged else "not converged",
                   fit.gradient))
        rows.append({
            "family": family,
            "n_params": fit.n_params,
            "train_joint": fit.loglik,
            "train_choice": fit.choice_loglik,
            "test_score": score,
            "converged": fit.converged,
            "iterations": fit.iterations,
            "gradient": fit.gradient,
        })
    return pd.DataFrame(rows, columns=["family", "n_params", "train_joint",
                                       "train_choice", "test_score",
                                       "converged", "iterations",
                                       "gradient"])
