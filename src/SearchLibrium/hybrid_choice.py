"""Hybrid choice model (ICLV) for SearchLibrium.

A hybrid choice model — also called an integrated choice and latent variable
(ICLV) model — couples a discrete-choice model to a *structural equation
model* of one or more latent variables::

    structural:   eta_l = z_i' gamma_l + zeta_l,        zeta_l ~ N(0, 1)
    measurement:  I_im = alpha_lm + lambda_lm * eta_l + nu_im,
                  nu_im ~ N(0, sigma_lm^2)          (m indexes indicators)
    ordinal:      I_im = k  iff  tau_m,k-1 < lambda_lm * eta_l + eps_im <= tau_m,k
                  eps_im ~ standard logistic or N(0, 1)
    utility:      U_ij = x_ij' theta + beta_lj * eta_il + ASC_j + e_ij

so attitudes/perceptions that are only observed through a battery of
indicators enter the choice model as explanatory variables, and the
structural equation says which observables move them.

Estimation is full-information maximum simulated likelihood: for every case
the latent variables are drawn from their structural distribution, the
measurement densities and the logit choice probability are multiplied, and
the product is averaged over draws.

Identification follows the usual ICLV normalisation:

* ``Var(zeta_l) = 1`` fixes the scale of each latent variable;
* the structural equation has **no free intercept** (the mean of ``eta_l``
  is ``z_i' gamma_l``), because a constant shift of ``eta`` would be
  absorbed by the alternative-specific constants;
* each latent variable enters the utility with a loading per non-base
  alternative (``beta_lj``).  A single generic loading would shift every
  alternative equally and cancel in the logit.

Indicators are Gaussian by default.  An indicator listed in a latent
variable's ``ordinal`` mapping is measured as an ordered category instead: its
item location is carried by the thresholds ``tau`` (there is no free
intercept, because only ``tau - alpha`` is identified), and the error scale is
fixed at one, so ``lambda`` is identified against ``Var(zeta) = 1``.  The
threshold rule is shared with :class:`SearchLibrium.ordered_logit.OrderedLogit`
through :func:`ordered_logit.thresholds_from_increments`.

The class implements the standard :class:`DiscreteChoiceModel`
``setup()`` / ``fit()`` contract, so :class:`SearchLibrium.search.Search`
can fit it exactly like the native logit estimators and score it with
AIC/BIC/log-likelihood/MAE.  ``model.loglik`` (and therefore AIC/BIC) is the
**choice-part** likelihood with the latent variables integrated out, so a
hybrid model is comparable with a plain logit on the same choices;
``model.joint_loglik`` keeps the full-information value that identified the
parameters.
"""
from __future__ import annotations

import logging
import math
from time import time
from types import SimpleNamespace

import numpy as np

try:  # package import
    from ._choice_model import DiscreteChoiceModel
    from .ordered_logit import thresholds_from_increments
except ImportError:  # pragma: no cover - flat import
    from _choice_model import DiscreteChoiceModel
    from ordered_logit import thresholds_from_increments

logger = logging.getLogger(__name__)

_LOG_2PI = math.log(2.0 * math.pi)
# Floor for an observed-category probability before the log, as in
# ``OrderedLogit.get_loglike_obs``.
_MIN_PROB = 1e-12


# ----------------------------------------------------------------------
# ordinal measurement kernel
# ----------------------------------------------------------------------
def _cdf(x, distr, xp):
    """Standard-logistic or standard-normal cdf, under numpy and jax."""
    if distr == "logit":
        # 0.5 * (1 + tanh(x / 2)) is the logistic cdf without overflow and
        # is the same expression under numpy and jax.
        return 0.5 * (1.0 + xp.tanh(0.5 * x))
    if xp is np:
        from scipy.special import ndtr
        return ndtr(x)
    from jax.scipy.stats import norm as _jnorm  # pragma: no cover - jax path
    return _jnorm.cdf(x)


def _ordinal_prob(eta, thresholds, distr, xp):
    """P(I = k | eta) for k = 0..J-1, shape ``eta.shape + (J,)``.

    ``eta`` is the latent predictor ``lambda * eta_n`` and ``thresholds`` are
    the ``J - 1`` cut points, so category ``k`` covers
    ``(tau[k-1], tau[k]]``.
    """
    cut = xp.concatenate((xp.array([-xp.inf]), thresholds, xp.array([xp.inf])))
    z = eta[..., None]
    return _cdf(cut[1:] - z, distr, xp) - _cdf(cut[:-1] - z, distr, xp)


def ordinal_probabilities_xp(eta, thresholds, distr, xp):
    """Category probabilities of an ordinal item under numpy or jax.

    The numpy entry point is :func:`ordinal_probabilities`, which also
    validates its inputs; this one is for code that runs inside a trace.
    """
    return _ordinal_prob(eta, thresholds, distr, xp)


def ordinal_probabilities(eta, thresholds, distr="logit"):
    """Category probabilities of an ordinal measurement item (numpy).

    ``thresholds`` holds the ``J - 1`` ordered cut points and ``eta`` the
    latent predictor.  The result has shape ``eta.shape + (J,)`` and sums to
    one over the last axis.  Use it to check the likelihood against a hand
    calculation, and for the ordered adoption items of the MaaS model.
    """
    eta = np.asarray(eta, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float).ravel()
    if thresholds.size < 1:
        raise ValueError("an ordinal item needs at least one threshold")
    if np.any(np.diff(thresholds) <= 0):
        raise ValueError(f"thresholds must increase, got {thresholds.tolist()}")
    if distr not in ("logit", "probit"):
        raise ValueError(f"distr must be 'logit' or 'probit', got {distr!r}")
    return _ordinal_prob(eta, thresholds, distr, np)


def ordinal_start(vals, n_cat, distr="logit"):
    """Starting increments for one ordinal item, from its marginal."""
    from scipy import stats as _stats

    counts = np.bincount(np.asarray(vals, dtype=int), minlength=n_cat)
    cum = np.cumsum(counts.astype(float))[:-1] / max(float(counts.sum()), 1)
    cum = np.clip(cum, 0.02, 0.98)
    quantile = _stats.norm.ppf if distr == "probit" else _stats.logistic.ppf
    tau = np.asarray(quantile(cum), dtype=float)
    inc = np.zeros(n_cat - 1)
    inc[0] = tau[0]
    inc[1:] = np.maximum(np.diff(tau), 0.05)
    return inc


def _block(push, entries):
    """Push ``(name, value, bound)`` triples and return their slice."""
    start = stop = None
    for name, value, bound in entries:
        index = push(name, value, bound)
        if start is None:
            start = index
        stop = index + 1
    return slice(start, stop) if start is not None else slice(0, 0)


def latent_layout(latent_spec, ind, ind_names, z_names, push):
    """Build the latent-variable part of a parameter layout.

    ``push(name, value, bound)`` appends one parameter and returns its index;
    the caller owns the parameter vector.  ``ind`` is the ``(n, n_ind)``
    indicator matrix and ``ind_names`` its columns.  Returns the ``lvs``
    entries that :func:`latent_measurement` reads.
    """
    lvs = []
    ind_pos = {name: i for i, name in enumerate(ind_names)}
    for lv, spec in latent_spec.items():
        ordinal = spec["ordinal"]
        entry = {
            "name": lv,
            "distr": spec["distr"],
            "z": tuple(z_names.index(z) for z in spec["structural"]),
        }
        entry["gamma"] = _block(push, [
            (f"gamma_{lv}_{z}", 0.0, (None, None))
            for z in spec["structural"]])

        # Gaussian items keep a free intercept and error scale. Ordinal items
        # get neither: tau carries the item location and the error scale is
        # one, so lambda is identified against Var(zeta) = 1.
        # alpha_pos/logsigma_pos map an indicator index to its slot in the
        # compact Gaussian block; ordinal items have no slot.
        entry["alpha_pos"] = {}
        alpha = []
        for mi, name in enumerate(spec["indicators"]):
            if name in ordinal:
                continue
            entry["alpha_pos"][mi] = len(alpha)
            alpha.append((f"alpha_{lv}_{name}",
                          float(np.mean(ind[:, ind_pos[name]])),
                          (None, None)))
        entry["alpha"] = _block(push, alpha)

        entry["lambda"] = _block(push, [
            (f"lambda_{lv}_{name}", 1.0, (None, None))
            for name in spec["indicators"]])

        entry["logsigma_pos"] = {}
        sigma = []
        for mi, name in enumerate(spec["indicators"]):
            if name in ordinal:
                continue
            entry["logsigma_pos"][mi] = len(sigma)
            sd = float(np.std(ind[:, ind_pos[name]]))
            if not np.isfinite(sd) or sd <= 0:
                sd = 1.0
            sigma.append((f"sigma_{lv}_{name}",
                          math.log(max(0.5 * sd, 1e-3)), (-6.0, 6.0)))
        entry["logsigma"] = _block(push, sigma)

        entry["ordinal_items"] = {}
        for mi, name in enumerate(spec["indicators"]):
            n_cat = ordinal.get(name)
            if n_cat is None:
                continue
            inc = ordinal_start(ind[:, ind_pos[name]], n_cat, spec["distr"])
            # First increment is the level of tau_1 (free); the later ones are
            # gaps and cannot be negative.
            entry["ordinal_items"][mi] = _block(push, [
                (f"tau_{lv}_{name}_{k + 1}", float(inc[k]),
                 (None, None) if k == 0 else (1e-6, None))
                for k in range(n_cat - 1)])

        entry["indicators"] = tuple(ind_pos[name]
                                    for name in spec["indicators"])
        lvs.append(entry)
    return lvs


# ----------------------------------------------------------------------
# likelihood kernel (shared by the NumPy and JAX paths)
# ----------------------------------------------------------------------
def _lse(a, axis, xp):
    """logsumexp that behaves identically under numpy and jax."""
    amax = xp.max(a, axis=axis, keepdims=True)
    amax = xp.where(xp.isfinite(amax), amax, 0.0)
    return xp.log(xp.sum(xp.exp(a - amax), axis=axis, keepdims=True)) + amax


def latent_measurement(params, blocks, layout, xp):
    """Log measurement density of the latent variables, shape (n, R).

    Also returns the latent draws: one ``(n, R)`` array per latent variable,
    so a caller can put them into a utility.  ``blocks`` needs ``ind``, ``Z``
    and ``zeta``; ``layout`` needs the ``lvs`` entries that
    :func:`latent_layout` builds.
    """
    n = blocks['ind'].shape[0]
    r = blocks['zeta'].shape[0]
    log_meas = xp.zeros((n, r))
    etas = []
    for li, lv in enumerate(layout['lvs']):
        zcols = lv['z']
        if zcols:
            z = blocks['Z'][:, list(zcols)]
            gamma = xp.sum(z * params[lv['gamma']][None, :], axis=1)
        else:
            gamma = xp.zeros((n,))
        eta = gamma[:, None] + blocks['zeta'][None, :, li]   # (n, r)
        etas.append(eta)
        alpha_pos = lv['alpha_pos']
        logsigma_pos = lv['logsigma_pos']
        ord_items = lv['ordinal_items']
        for mi, col in enumerate(lv['indicators']):
            if mi in ord_items:
                tau = thresholds_from_increments(params[ord_items[mi]], xp)
                p = _ordinal_prob(params[lv['lambda']][mi] * eta, tau,
                                  lv['distr'], xp)                # (n, r, J)
                obs = blocks['ind'][:, col].astype(xp.int32)[:, None, None]
                p = xp.take_along_axis(p, obs, axis=2)[:, :, 0]    # (n, r)
                log_meas = log_meas + xp.log(xp.maximum(p, _MIN_PROB))
                continue
            mu = params[lv['alpha']][alpha_pos[mi]] + params[lv['lambda']][mi] * eta
            sd = xp.exp(params[lv['logsigma']][logsigma_pos[mi]])
            resid = (blocks['ind'][:, col][:, None] - mu) / sd
            log_meas = (log_meas - 0.5 * resid * resid
                        - xp.log(sd) - 0.5 * _LOG_2PI)
    return log_meas, etas


def _hybrid_components(params, blocks, layout, xp):
    """Return (log measurement density, log choice probabilities).

    ``log_meas`` has shape (n_cases, n_draws); ``logp`` has shape
    (n_cases, n_alts, n_draws).
    """
    theta = params[layout['theta']].reshape(layout['K'])
    V = xp.dot(blocks['util'], theta)                    # (n, j)
    r = blocks['zeta'].shape[0]
    log_meas, etas = latent_measurement(params, blocks, layout, xp)

    V3 = V[:, :, None] * xp.ones((1, 1, r))
    terms = layout['beta_terms']
    if terms:
        E = xp.stack([etas[li] for li, _ in terms], axis=1)          # (n, P, r)
        M = blocks['beta_mask']                                     # (j, P)
        V3 = V3 + xp.einsum(
            'jp,npr->njr', M,
            E * params[layout['beta']][None, :, None])
    V3 = xp.where(blocks['avail'][:, :, None] > 0, V3, -1e10)
    logp = V3 - _lse(V3, 1, xp)
    return log_meas, logp


def _check_parameters(params):
    """Reject a parameter vector that is not finite, with a clear error."""
    if not np.all(np.isfinite(params)):
        bad = int(np.flatnonzero(~np.isfinite(params))[0])
        raise ValueError(
            "hybrid choice: parameter %d is not finite (%r)"
            % (bad, float(params[bad])))


def _hybrid_case_negloglik(params, blocks, layout, xp):
    """Negative log-likelihood contribution of each case, shape (n,).

    The sum over cases is :func:`_hybrid_negloglik`.  Kept apart because the
    sandwich covariance needs the per-case scores.
    """
    log_meas, logp = _hybrid_components(params, blocks, layout, xp)
    logp_chosen = xp.sum(blocks['onehot'][:, :, None] * logp, axis=1)
    joint = log_meas + logp_chosen                        # (n, r)
    ll_n = _lse(joint, 1, xp)[:, 0] - math.log(log_meas.shape[1])
    return -blocks['weights'] * ll_n


def _hybrid_negloglik(params, blocks, layout, xp):
    return xp.sum(_hybrid_case_negloglik(params, blocks, layout, xp))


# ----------------------------------------------------------------------
class HybridChoiceModel(DiscreteChoiceModel):
    """Integrated choice and latent variable (hybrid choice) model.

    Status: ``BETA`` (see the model maturity table in the README).  Recovery,
    gradient, inference and prediction checks live in
    ``tests/test_hybrid_choice.py``; the model is not yet part of the
    cross-model numerical validation suite.

    Limitations
    -----------
    * ``latent_spec`` must give every latent variable both indicators and
      structural covariates, and the latent variable must also be listed in
      ``choice_lvs`` so that it enters utility.
    * The latent variable is integrated by simulation over ``n_draws`` draws,
      so estimates shift slightly with ``draw_seed`` and are not comparable
      across different draw counts.
    * The likelihood kernel is benchmarked against Biogeme 3.3 and against an
      exact Gauss-Hermite integral in ``tests/test_hybrid_benchmark.py``.  A
      one-off fitted comparison with Biogeme 3.3 on a two-indicator model with
      the same draws matched the estimates to about 1e-5, Biogeme's
      classical standard errors to about 3e-4 relative and its robust errors
      to about 6e-4; rerun it with
      ``python benchmarks/bench_iclv_biogeme_fit.py``.
    * ``stderr`` is the classical standard error, from the inverse of a
      numeric Hessian.  ``setup(robust=True)`` reports the sandwich instead:
      ``Hinv @ (sum_i s_i s_i') @ Hinv``, with ``s_i`` the numeric score of
      case ``i``.  The robust errors carry the simulation noise of the draws.
      On the benchmark fit they matched Biogeme's robust column to about
      6e-4 relative, and its classical column to about 3e-4.

    Identification
    --------------
    ``zeta`` is drawn as a unit standard normal, so ``Var(eta) = 1`` for every
    construct and one strategy fixes the scale: no free disturbance variance
    and no second fixed loading.  A Gaussian indicator keeps a free intercept
    and a free error scale, and an ordered indicator keeps its thresholds and
    a unit error scale, so both types are identified against that unit
    variance.  A construct with one indicator is fitted but its loading is
    weakly identified, so it is flagged at setup.
    """

    __status__ = "BETA"

    def __init__(self, _jax=None):
        super().__init__(jax=_jax)
        self.descr = "Hybrid Choice Model (ICLV)"
        self.method = "l-bfgs-b"
        self.latent_spec = {}
        self.choice_lvs = []
        self.n_cases = 0
        self._layout = None
        self._blocks = None
        self._jax_ok = False
        self.gradient_engine = "numeric"
        # Inference: classical (Hessian) errors unless robust=True is asked
        # for, in which case the sandwich replaces them in stderr.
        self.robust = False
        self.robust_varcov = None
        self.robust_se = None
        self.stderr_classical = None

    # -- setup ---------------------------------------------------------
    def setup(self, X=None, y=None, varnames=None, alts=None, ids=None,
              isvars=None, avail=None, weights=None, base_alt=None,
              fit_intercept=True, latent_spec=None, choice_lvs=None,
              case_ids=None, case_frame=None, n_draws=32, draw_seed=0,
              robust=False,
              maxiter=2000, ftol=1e-6, gtol=1e-6, init_coeff=None,
              **kwargs):
        """Prepare the hybrid choice model.

        Parameters
        ----------
        X, y, varnames, alts, ids
            Usual long-format choice data: one row per case x alternative,
            ``y`` a binary chosen indicator.
        isvars
            Subset of ``varnames`` that are individual-specific; they enter
            the utility through one coefficient per non-base alternative.
        latent_spec
            ``{lv_name: {"indicators": [...], "structural": [...]}}``.  The
            indicator and structural columns are read from ``case_frame``, a
            DataFrame or a ``{column: values}`` mapping.
            Add ``"ordinal": {indicator: n_categories}`` to measure an
            indicator as an ordered category instead of a Gaussian one;
            codes must be the integers ``0 .. n_categories - 1``.  Optional
            ``"distr": "logit"`` (default) or ``"probit"`` sets its link.
        choice_lvs
            Latent variables that enter the utility (default: all of them).
        case_ids, case_frame
            One row per choice situation.  ``case_ids`` gives the ids (in any
            order); ``case_frame`` is a DataFrame or ``{column: values}``
            mapping aligned with ``case_ids`` holding indicator and
            structural covariates: the structural/measurement *data*.
        robust
            If True, report the sandwich (robust) standard errors in
            ``stderr``, ``zvalues`` and ``pvalues`` instead of the classical
            ones.  ``robust_se`` holds them either way, and
            ``cov_params(robust=True)`` returns their covariance.
        """
        self.reset_attributes()
        self.fit_start_time = time()

        latent_spec = dict(latent_spec or {})
        if not latent_spec:
            raise ValueError("hybrid choice needs at least one latent variable")

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if not np.all(np.isfinite(y)):
            raise ValueError("y must hold only finite values")
        if y.size and not np.isin(y, (0.0, 1.0)).all():
            raise ValueError(
                "y must hold the chosen indicator as 0 (not chosen) or "
                "1 (chosen), so one row per case is selected")
        varnames = [str(v) for v in (varnames or [])]
        if X.shape[0] != y.size:
            raise ValueError(f"X rows ({X.shape[0]}) != y size ({y.size})")
        if X.shape[1] != len(varnames):
            raise ValueError(f"X cols ({X.shape[1]}) != varnames ({len(varnames)})")

        ids = np.asarray(ids).ravel()
        if ids.size != y.size:
            raise ValueError("ids must have one entry per long-format row")
        if ids.dtype.kind in "fc" and not np.all(np.isfinite(ids)):
            raise ValueError("case ids must be finite")
        alt_raw = (np.asarray(alts).ravel() if alts is not None
                   else np.zeros(y.size, dtype=int))

        # --- case / alternative indexing ------------------------------
        case_codes, case_inv = np.unique(ids, return_inverse=True)
        # keep first-appearance order so ids line up with the caller's frame
        _, first_pos = np.unique(case_inv, return_index=True)
        order = case_inv[first_pos]
        case_codes = case_codes[order]
        remap = np.empty(case_codes.size, dtype=int)
        remap[order] = np.arange(case_codes.size)
        case_idx = remap[case_inv]

        alt_labels, alt_inv = np.unique(alt_raw, return_inverse=True)
        alt_labels = [str(a) for a in alt_labels]
        J = len(alt_labels)
        # Each case-alternative pair may appear once.  A repeated row would
        # overwrite the first one silently and make the design depend on row
        # order.
        pairs = np.zeros((case_codes.size, J), dtype=int)
        np.add.at(pairs, (case_idx, alt_inv), 1)
        if (pairs > 1).any():
            hit = np.argwhere(pairs > 1)[0]
            raise ValueError(
                "duplicate case-alternative row: case %r, alternative %r"
                % (case_codes[hit[0]], alt_labels[hit[1]]))
        if base_alt is None:
            base = 0
        else:
            if str(base_alt) in alt_labels:
                base = alt_labels.index(str(base_alt))
            else:
                try:
                    base = int(base_alt)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"base_alt {base_alt!r} is not one of {alt_labels}")
                if not 0 <= base < J:
                    raise ValueError(f"base_alt index {base} out of range")

        self.alts = alt_labels
        self.base_alt = alt_labels[base]
        self.alt_codes = list(range(J))
        self.base_alt_code = base
        self.varnames = list(varnames)
        self.isvars = [str(v) for v in (isvars or []) if str(v) in varnames]
        self.fit_intercept = bool(fit_intercept)
        self.sample_size = int(case_codes.size)
        self.n_cases = int(case_codes.size)
        self.maxiter = int(maxiter)
        self.ftol = float(ftol)
        self.gtol = float(gtol)
        self.n_draws = int(n_draws)
        self.draw_seed = int(draw_seed)
        self.robust = bool(robust)

        # --- case-level data (indicators + structural covariates) -----
        ind_names = sorted({str(i) for spec in latent_spec.values()
                            for i in (spec.get("indicators") or [])})
        z_names = sorted({str(z) for spec in latent_spec.values()
                          for z in (spec.get("structural") or [])})
        if not ind_names:
            raise ValueError("every hybrid choice model needs at least one "
                             "indicator")
        case_values = self._case_columns(case_frame, case_ids,
                                         ind_names + z_names, case_codes)
        self.indicator_names = ind_names
        self.structural_names = z_names
        self.latent_spec = {}
        for lv, spec in latent_spec.items():
            inds = [str(i) for i in (spec.get("indicators") or [])]
            if not inds:
                raise ValueError(f"latent variable {lv!r} has no indicator")
            ordinal = {str(k): int(v)
                       for k, v in (spec.get("ordinal") or {}).items()}
            unknown = [k for k in ordinal if k not in inds]
            if unknown:
                raise ValueError(
                    f"ordinal indicator(s) {unknown} of latent variable "
                    f"{lv!r} are not in its indicator list {inds}")
            for name, n_cat in ordinal.items():
                if n_cat < 2:
                    raise ValueError(
                        f"ordinal indicator {name!r} needs at least 2 "
                        f"categories, got {n_cat}")
            distr = str(spec.get("distr", "logit")).lower()
            if distr not in ("logit", "probit"):
                raise ValueError(
                    f"latent variable {lv!r}: distr must be 'logit' or "
                    f"'probit', got {distr!r}")
            self.latent_spec[str(lv)] = {
                "indicators": inds,
                "structural": [str(z) for z in (spec.get("structural") or [])],
                "ordinal": ordinal,
                "distr": distr,
            }

        # One indicator per construct: a shared indicator would be a
        # cross-loading, which this model does not estimate.
        owner = {}
        for lv, spec in self.latent_spec.items():
            for name in spec["indicators"]:
                if name in owner:
                    raise ValueError(
                        "indicator %r is assigned to latent variables %r "
                        "and %r; cross-loadings are not supported"
                        % (name, owner[name], lv))
                owner[name] = lv
            if len(spec["indicators"]) < 2:
                logger.warning(
                    "hybrid choice: latent variable %r has one indicator, "
                    "so its loading is weakly identified", lv)

        lv_names = list(self.latent_spec)
        if choice_lvs is None:
            choice_lvs = list(lv_names)
        choice_lvs = [str(lv) for lv in choice_lvs]
        unknown = [lv for lv in choice_lvs if lv not in self.latent_spec]
        if unknown:
            raise ValueError(f"choice_lvs {unknown} are not in latent_spec")
        if not choice_lvs:
            raise ValueError("at least one latent variable must enter utility")
        self.choice_lvs = choice_lvs

        N = self.sample_size
        self.ind = np.column_stack(
            [case_values[name] for name in ind_names]).astype(float)
        if z_names:
            self.Z = np.column_stack(
                [case_values[name] for name in z_names]).astype(float)
        else:
            self.Z = np.zeros((N, 0))
        # A missing indicator or covariate would reach the optimiser as NaN
        # and only fail there, with no hint about the column.
        for label, block in (("indicator", self.ind), ("covariate", self.Z)):
            if block.size and not np.all(np.isfinite(block)):
                bad = np.argwhere(~np.isfinite(block))[0]
                name = (ind_names[bad[1]] if label == "indicator"
                        else z_names[bad[1]])
                raise ValueError(
                    "%s %r is not finite at case %r"
                    % (label, name, case_codes[bad[0]]))

        # Ordinal items index their category, so they must arrive as the
        # integers 0..J-1. A 1-based Likert code (the raw survey layout) would
        # silently read the next category up.
        for lv, spec in self.latent_spec.items():
            for name, n_cat in spec["ordinal"].items():
                vals = self.ind[:, ind_names.index(name)]
                if not np.all(np.isfinite(vals)):
                    raise ValueError(
                        f"ordinal indicator {name!r} has missing or "
                        f"non-finite values")
                if np.any(vals != np.round(vals)):
                    raise ValueError(
                        f"ordinal indicator {name!r} must hold integer "
                        f"categories, got non-integer values")
                if vals.size and (vals.min() < 0 or vals.max() > n_cat - 1):
                    raise ValueError(
                        f"ordinal indicator {name!r} must be coded "
                        f"0..{n_cat - 1}; got {vals.min():.0f}.."
                        f"{vals.max():.0f}")

        # --- utility design ------------------------------------------
        util, design_names = self._utility_design(X, varnames, case_idx,
                                                  alt_inv, N, J)
        self.X = X
        self.Xnames = design_names

        onehot = np.zeros((N, J))
        onehot[case_idx, alt_inv] = y
        chosen_per_case = onehot.sum(axis=1)
        missing = chosen_per_case == 0.0
        if missing.any():
            raise ValueError(
                "case %r has no chosen alternative; every case needs "
                "exactly one" % (case_codes[int(np.argmax(missing))],))
        several = chosen_per_case > 1.0
        if several.any():
            raise ValueError(
                "case %r has more than one chosen alternative; every case "
                "needs exactly one" % (case_codes[int(np.argmax(several))],))
        # Every case has exactly one choice, so nothing is dropped here.
        keep = np.ones(N, dtype=bool)

        avail_arr = np.ones((N, J), dtype=bool)
        if avail is not None:
            a = np.asarray(avail).ravel()
            if a.size != y.size:
                raise ValueError("avail must have one entry per row")
            avail_arr = np.zeros((N, J), dtype=bool)
            avail_arr[case_idx, alt_inv] = a > 0
        else:
            avail_arr = np.ones((N, J), dtype=bool)
        avail_arr &= np.ones((N, J), dtype=bool)
        # rows that are absent from the long format are unavailable
        present = np.zeros((N, J), dtype=bool)
        present[case_idx, alt_inv] = True
        avail_arr &= present
        unavailable_choice = (onehot > 0.0) & ~avail_arr
        if unavailable_choice.any():
            hit = np.argwhere(unavailable_choice)[0]
            raise ValueError(
                "case %r chose the alternative %r, which is not available"
                % (case_codes[hit[0]], alt_labels[hit[1]]))

        w = np.ones(N)
        if weights is not None:
            wraw = np.asarray(weights, dtype=float).ravel()
            if wraw.size != y.size:
                raise ValueError("weights must have one entry per row")
            w = np.zeros(N)
            np.add.at(w, case_idx, wraw)
            counts = np.bincount(case_idx, minlength=N).astype(float)
            w = np.divide(w, np.where(counts > 0, counts, 1.0))

        self._blocks = {
            "util": util[keep],
            "onehot": onehot[keep],
            "avail": avail_arr[keep],
            "ind": self.ind[keep],
            "Z": self.Z[keep],
            "weights": w[keep],
        }
        self._blocks["zeta"] = self._make_draws(len(lv_names))
        self._keep = keep

        # observed shares for MAE / plots
        shares = self._blocks["onehot"].mean(axis=0)
        self.obs_prob = np.asarray(shares, dtype=float)

        # --- parameter layout + starting values ----------------------
        layout, names, x0, bounds = self._build_layout(lv_names, ind_names,
                                                       z_names)
        self._layout = layout
        self._blocks["beta_mask"] = np.asarray(layout["beta_mask"], dtype=float)
        self.coeff_names = names
        self._x0 = x0
        self._bounds = bounds
        if init_coeff is not None:
            init = np.asarray(init_coeff, dtype=float).ravel()
            if init.size == len(x0):
                x0 = init.copy()
            else:
                x0[:init.size] = init[:x0.size]
            self._x0 = x0
        return self

    # -- helpers -------------------------------------------------------
    @staticmethod
    def _case_columns(case_frame, case_ids, names, case_codes):
        """Extract ``names`` per case, aligned to ``case_codes``."""
        if case_frame is None:
            raise ValueError("hybrid choice needs case_frame with the "
                             "indicator and structural columns")
        if hasattr(case_frame, "columns"):
            frame = case_frame
            missing = [n for n in names if n not in frame.columns]
            if missing:
                raise ValueError(f"case_frame is missing {missing}")
            if case_ids is not None:
                frame = frame.copy()
                frame.index = np.asarray(case_ids).ravel()
                frame = frame.reindex(case_codes)
                if frame.isnull().all(axis=1).any():
                    raise ValueError("case_ids do not match the case_frame index")
            else:
                frame = frame.iloc[:len(case_codes)]
            return {n: np.asarray(frame[n].values, dtype=float) for n in names}
        values = dict(case_frame)
        wanted = len(case_codes)
        if case_ids is not None:
            given = np.asarray(case_ids).ravel()
            if not np.array_equal(given, np.asarray(case_codes)):
                raise ValueError(
                    "a dict case_frame is read in the order given, so "
                    "case_ids must match that order; pass a DataFrame to "
                    "align by case id instead")
        out = {}
        for name in names:
            column = np.asarray(values[name], dtype=float).ravel()
            if column.size != wanted:
                raise ValueError(
                    "case_frame column %r has %d values for %d cases"
                    % (name, column.size, wanted))
            out[name] = column
        return out

    def _utility_design(self, X, varnames, case_idx, alt_inv, N, J):
        """Build (n_cases, n_alts, K) utility design plus column names."""
        isvars = set(self.isvars)
        cols = []
        names = []
        for k, name in enumerate(varnames):
            if name in isvars:
                for a in range(J):
                    if a == self.base_alt_code:
                        continue
                    cols.append(X[:, k] * (alt_inv == a))
                    names.append(f"{name}_{self.alts[a]}")
            else:
                cols.append(X[:, k])
                names.append(name)
        if self.fit_intercept:
            for a in range(J):
                if a == self.base_alt_code:
                    continue
                cols.append((alt_inv == a).astype(float))
                names.append(f"ASC_{self.alts[a]}")
        if not cols:
            raise ValueError("the utility has no variables")
        design = np.column_stack(cols).astype(float)
        util = np.zeros((N, J, design.shape[1]))
        util[case_idx, alt_inv, :] = design
        return util, names

    def _make_draws(self, n_lv):
        """Antithetic standard-normal draws, shape (n_draws, n_lv)."""
        r = max(4, int(self.n_draws))
        if r % 2:
            r += 1
        rng = np.random.default_rng(self.draw_seed)
        half = rng.standard_normal((r // 2, n_lv))
        return np.vstack([half, -half])

    def _build_layout(self, lv_names, ind_names, z_names):
        """Parameter vector layout, coefficient names, start, bounds."""
        layout = {"lvs": []}
        names, x0, bounds = [], [], []

        def push(name, value, bound=(None, None)):
            names.append(name)
            x0.append(float(value))
            bounds.append(bound)
            return len(names) - 1

        layout["lvs"] = latent_layout(self.latent_spec, self.ind, ind_names,
                                      z_names, push)

        beta_terms = []
        for lv in self.choice_lvs:
            li = lv_names.index(lv)
            for a in range(len(self.alts)):
                if a == self.base_alt_code:
                    continue
                beta_terms.append((li, a))
        start = len(names)
        # ``li`` indexes the full latent list, so the name must come from
        # ``lv_names``; ``choice_lvs`` may be a subset or reordered.
        for li, a in beta_terms:
            push(f"beta_{lv_names[li]}_{self.alts[a]}", 0.1)
        layout["beta"] = slice(start, len(names))
        layout["beta_terms"] = tuple(beta_terms)
        layout["beta_mask"] = np.zeros((len(self.alts), len(beta_terms)))
        for p, (_, a) in enumerate(beta_terms):
            layout["beta_mask"][a, p] = 1.0

        layout["K"] = self._blocks["util"].shape[2]
        layout["theta"] = slice(len(names), len(names) + layout["K"])
        for name in self.Xnames:
            push(f"B_{name}" if not str(name).startswith("ASC_") else name, 0.0)

        return layout, names, np.asarray(x0, dtype=float), bounds

    # -- objective -----------------------------------------------------
    def _numpy_objective(self):
        layout, blocks = self._layout, self._blocks

        def f(params):
            point = np.asarray(params, dtype=float)
            _check_parameters(point)
            value = float(_hybrid_negloglik(point, blocks, layout, np))
            if not np.isfinite(value):
                raise ValueError("hybrid choice: the objective is not "
                                 "finite at these parameters")
            return value
        return f

    def _jax_objective(self):
        layout, blocks = self._layout, self._blocks
        try:
            from .jax_utils import ensure_jax_environment
            ensure_jax_environment()
        except Exception:
            pass
        import jax
        import jax.numpy as jnp

        jblocks = {k: jnp.asarray(v) for k, v in blocks.items()}

        def f(params):
            return _hybrid_negloglik(params, jblocks, layout, jnp)

        value_and_grad = jax.jit(jax.value_and_grad(f))
        hessian = jax.jit(jax.hessian(f))

        def _checked(x):
            point = np.asarray(x, dtype=float)
            _check_parameters(point)
            return jnp.asarray(point)

        def fun(x):
            v, _ = value_and_grad(_checked(x))
            return float(v)

        def jac(x):
            _, g = value_and_grad(_checked(x))
            return np.asarray(g, dtype=float)

        def hess(x):
            return np.asarray(hessian(jnp.asarray(x)), dtype=float)

        return fun, jac, hess

    @staticmethod
    def _numeric_hessian(f, x, step=1e-4):
        n = x.size
        H = np.zeros((n, n))
        f0 = f(x)
        step_i = step * np.maximum(1.0, np.abs(x))
        for i in range(n):
            xp_ = x.copy()
            xp_[i] += step_i[i]
            fp = f(xp_)
            for j in range(i, n):
                xpp = x.copy()
                xpp[i] += step_i[i]
                xpp[j] += step_i[j]
                fpp = f(xpp)
                xj = x.copy()
                xj[j] += step_i[j]
                fj = f(xj)
                H[i, j] = H[j, i] = (fpp - fp - fj + f0) / (step_i[i] * step_i[j])
        return 0.5 * (H + H.T)

    # -- fit -----------------------------------------------------------
    def fit(self, **kwargs):
        self.fit_start_time = time()
        if self._layout is None or self._blocks is None:
            raise RuntimeError("call setup() before fit()")
        names = list(self.coeff_names)
        x0 = np.asarray(self._x0, dtype=float)

        from scipy.optimize import minimize

        f_np = self._numpy_objective()
        f_obj, jac_fn, hess_fn = f_np, None, None
        self._jax_ok = False
        if bool(getattr(self, "_jax", False)):
            try:
                fun_jax, jac_jax, hess_jax = self._jax_objective()
                # smoke test before committing to the JAX path
                v0, g0 = fun_jax(x0), jac_jax(x0)
                if not (np.isfinite(v0) and np.all(np.isfinite(g0))):
                    raise ValueError("non-finite JAX objective at the start")
                f_obj, jac_fn, hess_fn = fun_jax, jac_jax, hess_jax
                self._jax_ok = True
            except Exception:  # pragma: no cover - depends on install
                logger.warning(
                    "hybrid choice: the JAX gradient is unavailable, so the "
                    "fit uses central differences and its last digits may "
                    "differ", exc_info=True)
                self._jax_ok = False
        self.gradient_engine = "jax" if self._jax_ok else "numeric"

        res = minimize(
            f_obj, x0, jac=jac_fn, method="L-BFGS-B", bounds=self._bounds,
            options={"maxiter": int(self.maxiter), "ftol": float(self.ftol),
                     "gtol": float(self.gtol), "maxfun": 200000},
        )
        x = self._orient_latent_signs(np.asarray(res.x, dtype=float))
        fun = float(f_obj(x))
        if res.fun is not None and np.isfinite(res.fun):
            fun = min(fun, float(res.fun))

        # Hessian at the optimum -> standard errors
        Hinv = None
        try:
            H = hess_fn(x) if hess_fn is not None else None
            if H is None or not np.all(np.isfinite(H)):
                H = self._numeric_hessian(f_np, x)
            if np.all(np.isfinite(H)):
                H = 0.5 * (H + H.T)
                Hinv = np.linalg.pinv(H)
                if not np.all(np.isfinite(Hinv)):
                    Hinv = None
        except Exception:  # pragma: no cover
            logger.debug("hybrid choice: Hessian failed", exc_info=True)
            Hinv = None
        self.Hinv = Hinv

        # gradient norm for the search's near-convergence test
        try:
            if jac_fn is not None:
                g = np.asarray(jac_fn(x), dtype=float)
            else:
                step = 1e-5
                g = np.array([
                    (f_obj(x + step * np.eye(x.size)[i])
                     - f_obj(x - step * np.eye(x.size)[i])) / (2 * step)
                    for i in range(x.size)])
            self.gtol_res = float(np.max(np.abs(g))) if g.size else np.inf
        except Exception:  # pragma: no cover
            self.gtol_res = np.inf
        self.ftol_res = abs(fun - float(f_obj(x))) if np.isfinite(fun) else np.inf
        self.total_fun_eval = int(getattr(res, "nfev", 0) or 0)

        ok = bool(np.isfinite(fun))
        if ok and not bool(getattr(res, "success", False)):
            ok = self.gtol_res < 1e-3
        self._x_fit = x
        # The joint MSL likelihood also contains the indicator densities, so
        # it is not comparable with a plain logit's likelihood.  Rank on the
        # choice part (the latent variables integrated out); the joint value is
        # the full-information likelihood that identified the parameters.
        self.joint_loglik = -fun
        try:
            choice_ll = self._choice_loglik(x)
        except Exception:  # pragma: no cover
            logger.debug("hybrid choice: choice-only likelihood failed",
                         exc_info=True)
            choice_ll = -fun
        self.choice_loglik = float(choice_ll)
        self.Kf, self.Kr = len(names), 0
        self.Kftrans = self.Krtrans = self.Kchol = self.Kbw = 0
        result = SimpleNamespace(success=ok, x=x, fun=-float(choice_ll),
                                 nit=int(getattr(res, "nit", 0) or 0),
                                 stderr=None)
        self.post_process(result, names, self.n_cases)
        self._set_robust_errors(x)
        self.betas = np.asarray(self.coeff_est, dtype=float)
        try:
            self.pred_prob = self._predict_probs()
        except Exception:  # pragma: no cover
            self.pred_prob = self.obs_prob
        self.latent_scores = self._latent_scores()
        return self

    # -- inference -----------------------------------------------------
    def _case_objective(self):
        """Per-case negative log-likelihood, shape (n,), as a function."""
        layout, blocks = self._layout, self._blocks

        def f(params):
            point = np.asarray(params, dtype=float)
            _check_parameters(point)
            return _hybrid_case_negloglik(point, blocks, layout, np)
        return f

    def _set_robust_errors(self, x, step=1e-5):
        """Sandwich (robust) covariance and its standard errors.

        ``V = Hinv @ (sum_i s_i s_i') @ Hinv`` with ``Hinv`` the inverse
        Hessian of the joint negative log-likelihood that ``fit`` already
        stored, and ``s_i`` the score of case ``i``.  The scores come from
        central differences of the per-case likelihood, so the robust errors
        hold the simulation noise of the draws.

        The covariance is stored even when ``robust`` is False, so
        ``robust_se`` and ``cov_params(robust=True)`` always answer.  A
        failure leaves both ``None`` and keeps the classical errors.
        """
        self.stderr_classical = (None if self.stderr is None else
                                 np.array(self.stderr, dtype=float, copy=True))
        self.robust_varcov = None
        self.robust_se = None
        Hinv = getattr(self, "Hinv", None)
        if Hinv is None:
            return
        try:
            f_case = self._case_objective()
            p = int(np.asarray(x).size)
            n = int(self._blocks["onehot"].shape[0])
            scores = np.empty((n, p))
            h = step * np.maximum(1.0, np.abs(x))
            for k in range(p):
                e = np.zeros(p)
                e[k] = h[k]
                scores[:, k] = (f_case(x + e) - f_case(x - e)) / (2.0 * h[k])
            V = np.asarray(Hinv, dtype=float) @ (scores.T @ scores) @ Hinv
            V = 0.5 * (V + V.T)
            if not np.all(np.isfinite(V)):
                raise ValueError("the sandwich covariance is not finite")
        except Exception:  # pragma: no cover - depends on the fit
            logger.warning("hybrid choice: the robust covariance failed, so "
                           "only the classical errors are available",
                           exc_info=True)
            return
        self.robust_varcov = V
        self.robust_se = np.sqrt(np.abs(np.diag(V)))
        if bool(getattr(self, "robust", False)):
            self._report_robust_errors()

    def _report_robust_errors(self):
        """Put the robust errors into ``stderr``, ``zvalues``, ``pvalues``.

        Mirrors the classical rules of ``post_process``: a parameter whose
        name holds ``lambda`` is tested against one, and an error that is zero
        or not finite means the coefficient is unidentified, so it reports
        z = 0 and p = 1.  AIC/BIC keep the penalty that the classical p-values
        gave them.
        """
        from scipy import stats as ss

        se = np.asarray(self.robust_se, dtype=float).ravel()
        est = np.asarray(self.coeff_est, dtype=float).ravel()
        if se.size != est.size:
            return
        mask = np.array([1.0 if "lambda" in str(n) else 0.0
                         for n in self.coeff_names[:se.size]])
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(se > 0, (est - mask) / se, 0.0)
        z = np.clip(np.nan_to_num(z), -1e5, 1e5)
        if self.sample_size < 100:
            pvals = 2 * (1 - ss.t.cdf(np.abs(z), df=self.sample_size))
        else:
            pvals = 2 * (1 - ss.norm.cdf(np.abs(z)))
        unidentified = ~np.isfinite(se) | (np.abs(se) <= 1e-12)
        self.stderr = se
        self.zvalues = np.where(unidentified, 0.0, z)
        self.pvalues = np.where(unidentified, 1.0, pvals)

    # -- identification ------------------------------------------------
    def _orient_latent_signs(self, x):
        """Report each latent variable in its positive-loading orientation.

        ``(eta, lambda, beta, gamma)`` and ``(-eta, -lambda, -beta, -gamma)``
        give exactly the same likelihood, so the optimiser may return either
        orientation.  Flipping the sign of one loading, of that variable's
        structural coefficients and of its utility loadings leaves the
        measurement intercepts, log-likelihood and standard errors unchanged
        and makes the estimates interpretable.
        """
        x = np.array(x, dtype=float, copy=True)
        beta_start = self._layout["beta"].start
        terms = self._layout["beta_terms"]
        for li, lv in enumerate(self._layout["lvs"]):
            lam = x[lv["lambda"]]
            if lam.size == 0 or lam[0] >= 0:
                continue
            x[lv["lambda"]] *= -1.0
            if lv["z"]:
                x[lv["gamma"]] *= -1.0
            for p, (lv_pos, _) in enumerate(terms):
                if lv_pos == li:
                    x[beta_start + p] *= -1.0
        return x

    def _choice_loglik(self, params):
        """Log-likelihood of the choices alone, latent variables integrated out.

        ``log (1/R) sum_r P(choice | eta_r)`` summed over choice situations.
        Drops the indicator densities so the number is on the same scale as a
        conventional logit likelihood and AIC/BIC can rank the two.
        """
        log_meas, logp = _hybrid_components(params, self._blocks,
                                            self._layout, np)
        chosen = np.sum(self._blocks['onehot'][:, :, None] * logp, axis=1)
        r = log_meas.shape[1]
        ll_n = _lse(chosen, 1, np)[:, 0] - math.log(r)
        return float(np.sum(self._blocks['weights'] * ll_n))

    # -- prediction ----------------------------------------------------
    def _predict_probs(self):
        """Aggregate predicted shares implied by the fitted parameters."""
        layout, blocks = self._layout, self._blocks
        params = np.asarray(self._x_fit, dtype=float)
        log_meas, logp = _hybrid_components(params, blocks, layout, np)
        p = np.exp(logp)                                 # (n, j, r)
        p = p.mean(axis=2)                               # (n, j)
        p = p * blocks["avail"]
        total = p.sum(axis=1, keepdims=True)
        p = np.divide(p, np.where(total > 0, total, 1.0))
        return p.mean(axis=0)

    def _latent_scores(self):
        """Posterior mean latent variable per kept case (structural E[eta|z])."""
        layout, blocks = self._layout, self._blocks
        params = np.asarray(self._x_fit, dtype=float)
        out = {}
        for li, lv in enumerate(layout["lvs"]):
            if lv["z"]:
                g = blocks["Z"][:, list(lv["z"])] @ params[lv["gamma"]]
            else:
                g = np.zeros(blocks["Z"].shape[0])
            out[lv["name"]] = np.asarray(g)
        return out

    def predict_proba(self, case_frame=None, X=None, varnames=None,
                      alts=None, ids=None, isvars=None, avail=None):
        """Choice probabilities for new data, using the fitted parameters.

        Falls back to the in-sample probabilities when the extra data are not
        supplied, so callers can treat ``pred_prob`` as the general answer.
        """
        if case_frame is None or X is None:
            return np.asarray(self.pred_prob, dtype=float)
        raise NotImplementedError(
            "out-of-sample prediction is available by re-running setup()/fit() "
            "with init_coeff set to the fitted coefficients (maxiter=0)")
