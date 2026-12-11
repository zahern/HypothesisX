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

Item coverage
-------------
:func:`build_problem` drops an option code that no respondent chose.
A split can create the same empty cell inside the training data, and an
intercept with no chosen observation has no finite maximum.  The comparison
therefore drops such an item from the fit and from the held-out target, so
the four families stay on one outcome set and the held-out score does not
measure where the optimiser stopped.

Stopping rule
-------------
``ftol`` is a relative-decrease test on an objective of order ``1e3``, so on
its own it stops the optimiser while the gradient is still of order one.
The fit therefore stops on the projected gradient, keeps ``ftol`` only as a
floating-point floor, and records the final projected gradient norm.  A fit
counts as converged only if the optimiser reports success *and* that norm is
below the tolerance, which is ``1e-6`` per respondent.  The norm is computed
at the reported parameters: the solver's own last gradient can belong to a
line-search point, and a forward difference at that point is only as accurate
as the tolerance it is tested against.  L-BFGS-B keeps 30 corrections, not
the default 10: the full family is ill-conditioned and the short history
stalled at a gradient of ``6e-2`` while the objective had stopped moving, and
the longer history reached the tolerance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

try:  # package import
    from .hybrid_choice import latent_layout, latent_measurement, ordinal_start
    from .maas_dynamics import STATE_NAMES, DynamicsRates
    from .maas_hybrid import (MaaSData, MaaSHybridLoadings, adoption_loglik,
                              bundle_loglik, joint_loglik, state_path_draws)
    from .maas_survey import (ITEM_CODES, ITEM_COLUMNS, bundle_matrix,
                              bundle_summary, item_counts, option_catalog)
    from .ordered_logit import thresholds_from_increments
except ImportError:  # pragma: no cover - flat import
    from hybrid_choice import latent_layout, latent_measurement, ordinal_start
    from maas_dynamics import STATE_NAMES, DynamicsRates
    from maas_hybrid import (MaaSData, MaaSHybridLoadings, adoption_loglik,
                             bundle_loglik, joint_loglik, state_path_draws)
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
    gradient_norm: float = math.nan
    gradient_tol: float = math.nan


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


def _drop_items(problem, keep):
    """Return *problem* with the items whose ``keep`` entry is false removed.

    An item that no training respondent chose has no finite
    maximum-likelihood intercept, so the optimiser pushes it towards minus
    infinity and the held-out score then depends on where it stopped.  This
    is the same rule :func:`build_problem` applies to the whole sample.
    """
    keep = np.asarray(keep, dtype=bool)
    if keep.shape != (problem.data.n_items,):
        raise ValueError("keep must mark every item")
    if keep.all():
        return problem
    data = problem.data
    return MaaSProblem(
        data=MaaSData(
            items=data.items[:, keep],
            item_price=data.item_price[:, keep],
            item_x=data.item_x[:, keep],
            price=data.price,
            cov=data.cov,
            purchase=data.purchase,
            payg=data.payg,
            interest=data.interest,
        ),
        indicators=problem.indicators,
        structural=problem.structural,
        indicator_names=problem.indicator_names,
        structural_names=problem.structural_names,
        n_categories=problem.n_categories,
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


def _loadings_values(params, problem, layout, spec, xp):
    """Slice the Stage 4 loadings out of one parameter vector."""
    data = problem.data
    n_items = data.n_items
    return dict(
        item_theta=xp.zeros(0),
        item_beta=(params[layout["item_beta"]] if spec.latent
                   else xp.zeros(n_items)),
        item_gamma=xp.zeros(n_items),
        item_delta=(params[layout["item_delta"]].reshape(n_items, _STATE_K)
                    if spec.dynamic else xp.zeros((n_items, _STATE_K))),
        cov_pi=params[layout["cov_pi"]].reshape(-1, 2),
        adoption_beta=(params[layout["adoption_beta"]] if spec.latent
                       else xp.zeros(2)),
        adoption_gamma=params[layout["adoption_gamma"]],
        adoption_delta=(params[layout["adoption_delta"]].reshape(2, _STATE_K)
                        if spec.dynamic else xp.zeros((2, _STATE_K))),
        interest_pi=params[layout["interest_pi"]],
        interest_beta=(params[layout["interest_beta"]] if spec.latent
                       else 0.0),
        interest_delta=(params[layout["interest_delta"]] if spec.dynamic
                        else xp.zeros(_STATE_K)),
        interest_thresholds=thresholds_from_increments(
            params[layout["interest_thresholds"]], xp),
        item_alpha=params[layout["item_alpha"]],
    )


def _loadings(params, problem, layout, spec):
    """Build the Stage 4 loadings from one parameter vector."""
    return MaaSHybridLoadings(
        **_loadings_values(params, problem, layout, spec, np))


def _traced_loadings(params, problem, layout, spec, xp):
    """The same loadings for a traced parameter vector.

    :class:`MaaSHybridLoadings` validates its fields with NumPy, and a traced
    value has no NumPy form, so the JAX path fills the same attribute names on
    a plain namespace.  The kernels only read the attributes, so both paths
    run the same functions.
    """
    return SimpleNamespace(
        **_loadings_values(params, problem, layout, spec, xp))


def _latent_parts(params, problem, layout, spec, zeta, xp=np):
    """Return ``(eta, measurement log-density)`` for one family."""
    n = problem.data.n
    if not spec.latent:
        return xp.zeros((n, zeta.shape[0])), None
    blocks = {"ind": xp.asarray(problem.indicators, dtype=float),
              "Z": xp.asarray(problem.structural, dtype=float),
              "zeta": xp.asarray(zeta, dtype=float)}
    meas, etas = latent_measurement(params, blocks, {"lvs": layout["lvs"]}, xp)
    return etas[0], meas


def _draws(n_draws, seed):
    """Antithetic standard-normal draws for one latent variable."""
    r = max(4, int(n_draws))
    if r % 2:
        r += 1
    half = np.random.default_rng(int(seed)).standard_normal((r // 2, 1))
    return np.vstack([half, -half])


def _central_gradient(fun, params, step=1e-6):
    """Central-difference gradient of *fun* at *params*.

    One pass over the parameter vector costs ``2 * P`` evaluations, which is
    one iteration of a numeric fit, and it measures the point that the fit
    reports instead of the last point the line search visited.
    """
    params = np.asarray(params, dtype=float)
    grad = np.empty(params.shape)
    shift = np.zeros(params.size)
    for i in range(params.size):
        shift[i] = step * max(1.0, abs(params[i]))
        plus = float(fun(params + shift))
        minus = float(fun(params - shift))
        grad[i] = (plus - minus) / (2.0 * shift[i])
        shift[i] = 0.0
    return grad


def _projected_gradient_norm(params, grad, bounds):
    """Largest gradient component that a bound does not block.

    A component that points out of the feasible set cannot be reduced, so it
    is set to zero before the norm is taken.  This is the norm L-BFGS-B uses
    for its own ``gtol`` test.  A gradient of the wrong size or with a
    non-finite entry gives ``nan``, which no tolerance accepts.
    """
    params = np.asarray(params, dtype=float)
    grad = np.asarray(grad, dtype=float)
    if grad.shape != params.shape:
        return math.nan
    projected = grad.copy()
    for i, (lower, upper) in enumerate(bounds):
        if lower is not None and params[i] <= lower and grad[i] > 0.0:
            projected[i] = 0.0
        elif upper is not None and params[i] >= upper and grad[i] < 0.0:
            projected[i] = 0.0
    if not projected.size:
        return 0.0
    return float(np.max(np.abs(projected)))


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

    The Stage 4 kernels take an ``xp`` argument, so they run unchanged under
    ``jax.numpy`` and this function only slices the parameters and asks JAX
    for the gradient.  One automatic-differentiation pass replaces the
    ``2 * P`` finite differences a numeric gradient costs, which is what lets
    the four-family search converge.  :func:`fit_family` compares the value
    with the NumPy path before it uses this one.
    """
    from .jax_utils import ensure_jax_environment

    ensure_jax_environment()
    import jax
    import jax.numpy as jnp

    data = problem.data
    jstate = jnp.asarray(state, dtype=float)
    jzeta = jnp.asarray(zeta, dtype=float)
    jweights = None if weights is None else jnp.asarray(weights, dtype=float)

    def negloglik(params):
        eta, meas = _latent_parts(params, problem, layout, spec, jzeta, jnp)
        loadings = _traced_loadings(params, problem, layout, spec, jnp)
        bundle = bundle_loglik(loadings, data, eta, jstate, xp=jnp)
        adoption = adoption_loglik(loadings, data, eta, jstate, xp=jnp)
        return -joint_loglik(bundle, adoption, meas, jweights, xp=jnp)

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
    recorded on the fit, together with the final projected gradient norm.

    The fit stops on the projected gradient, not on a small change in the
    objective, and reports convergence only when the norm is below
    ``1e-6`` per respondent.  ``ftol`` stays at a floating-point floor.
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

    gtol = 1e-6 * max(problem.data.n, 1)
    result = minimize(
        fun, x0, jac=jac, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-15, "gtol": gtol,
                 "maxcor": 30, "maxfun": 1000000},
    )
    params = np.asarray(result.x, dtype=float)
    if jac is not None:
        final_grad = jac(params)
    else:
        final_grad = _central_gradient(fun, params)
    gradient_norm = _projected_gradient_norm(params, final_grad, bounds)
    # ``nan`` fails this comparison, so a fit whose gradient cannot be
    # measured is never reported as converged.
    stationary = gradient_norm <= gtol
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
        converged=bool(result.success) and stationary,
        iterations=int(getattr(result, "nit", 0) or 0),
        gradient=engine,
        gradient_norm=gradient_norm,
        gradient_tol=gtol,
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
    choice log-likelihoods, the held-out mean log score, the optimiser
    status and the final projected gradient norm.  The held-out score is the
    comparison; the joint value is only comparable between families that
    have the same outcome set.  An item that no training respondent chose is
    dropped from the fit and from the held-out target.
    """
    train, test = split_respondents(problem.data.n, share=share, seed=seed)
    train_problem = problem.subset(train)
    test_problem = problem.subset(test)
    keep = np.asarray(train_problem.data.items, dtype=float).sum(axis=0) > 0
    if not keep.all():
        train_problem = _drop_items(train_problem, keep)
        test_problem = _drop_items(test_problem, keep)
        if log is not None:
            log("dropped %d item(s) that no training respondent chose"
                % int((~keep).sum()))
    rows = []
    for family in FAMILIES:
        fit = fit_family(train_problem, family, n_draws=n_draws, seed=seed,
                         horizon=horizon, rates=rates, maxiter=maxiter,
                         gradient=gradient)
        score = score_family(fit, test_problem, n_draws=n_draws, seed=seed,
                             horizon=horizon, rates=rates)
        if log is not None:
            log("%s: %d params, joint %.1f, test %.4f, %d iterations, %s"
                " (%s gradient, |grad| %.2e of %.2e)"
                % (family, fit.n_params, fit.loglik, score, fit.iterations,
                   "converged" if fit.converged else "not converged",
                   fit.gradient, fit.gradient_norm, fit.gradient_tol))
        rows.append({
            "family": family,
            "n_params": fit.n_params,
            "train_joint": fit.loglik,
            "train_choice": fit.choice_loglik,
            "test_score": score,
            "converged": fit.converged,
            "iterations": fit.iterations,
            "gradient": fit.gradient,
            "gradient_norm": fit.gradient_norm,
        })
    return pd.DataFrame(rows, columns=["family", "n_params", "train_joint",
                                       "train_choice", "test_score",
                                       "converged", "iterations", "gradient",
                                       "gradient_norm"])
