"""Behaviourally Interacted ACDC destination-choice models.

BI-ACDC-CL  : Behaviourally Interacted Agglomeration and Competing Destinations
              Conditional Logit.
BI-ACDC-MXL : the random-coefficient (mixed logit) extension.

Utility for trip i and destination j::

    V_ij = beta_d ln(d_ij)
         + sum_g beta_g L_jg
         + sum_g (theta_g AC_ijg + phi_g AS_ijg)
         + sum_r sum_g gamma_rg Z_ir L_jg
         + sum_r delta_r Z_ir ln(d_ij)
         + sum_r sum_g (eta_rg Z_ir AC_ijg + kappa_rg Z_ir AS_ijg)

There are no destination constants alpha_j. L_j, AC_j and AS_j are fixed
attributes of a site, so a constant per destination would absorb all of their
main effects.

Individual characteristics Z_ir are constant within a choice set, so they enter
only through interactions with destination-varying terms. This module enforces
that rule, the interaction hierarchy and within-choice-set identification.

Status: reference implementation. Both model forms fit wide ``(N, J)``
designs, run through the experiment configuration and run path, and are used
to validate the production estimators.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field, replace
from itertools import combinations, product
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr
from scipy.stats import chi2

from ._choice_model import sandwich_covariance
from .choice_checks import check_terms, duplicate_alternatives
from .spatial.acdc import expanded_acdc2, map_acdc2_to_alternatives, pool_acdc2

logger = logging.getLogger(__name__)

DIST = "ln_dist"
RANDOM_DISTRIBUTIONS = frozenset({"n", "ln", "nln", "tn"})
_FIT_METHODS = {
    "bfgs": "BFGS",
    "l-bfgs-b": "L-BFGS-B",
    "slsqp": "SLSQP",
}
_METHOD_OPTION_KEYS = {
    "BFGS": frozenset({"maxiter", "gtol"}),
    "L-BFGS-B": frozenset({"maxiter", "ftol", "gtol"}),
    "SLSQP": frozenset({"maxiter", "ftol"}),
}


def _trace_callback(trace, last, loglike):
    def record(xk):
        theta = np.asarray(xk, dtype=float)
        if (
            last["theta"] is not None
            and np.array_equal(theta, last["theta"])
        ):
            value = last["value"]
        else:
            value = loglike(theta)
        trace.append({
            "iteration": len(trace),
            "loglike": float(value),
        })
    return record


def _resolve_fit_method(method, options):
    """Map a method name to SciPy and reject options that method ignores."""
    key = str(method).strip().lower()
    if key not in _FIT_METHODS:
        raise ValueError(f"unsupported optimizer: {method}")
    resolved = _FIT_METHODS[key]
    fitted_options = {} if options is None else dict(options)
    unsupported = set(fitted_options) - _METHOD_OPTION_KEYS[resolved]
    if unsupported:
        raise ValueError(
            f"optimizer {resolved} does not support option(s): "
            f"{sorted(unsupported)}"
        )
    return resolved, fitted_options


# ---------------------------------------------------------------------------
# Specification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BIACDCSpec:
    """One candidate BI-ACDC utility specification.

    Parameters
    ----------
    landuse : destination land-use main effects L_jg (column names).
    acdc : land-use categories g with precomputed ``AC_g`` / ``AS_g`` columns.
    interactions : (individual_column, target) pairs. ``target`` is
        ``"ln_dist"``, a land-use name, ``"AC_<g>"`` or ``"AS_<g>"``.
    random : mapping of coefficient name -> distribution (``"n"``,
        ``"ln"``, ``"nln"`` or ``"tn"``). Empty for BI-ACDC-CL.
    include_distance : include beta_d ln(d_ij).
    correlated : give the random coefficients a full covariance matrix.
        Requires at least two random coefficients.
    """

    landuse: tuple[str, ...] = ()
    acdc: tuple[str, ...] = ()
    interactions: tuple[tuple[str, str], ...] = ()
    random: Mapping[str, str] = field(default_factory=dict)
    include_distance: bool = True
    correlated: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "landuse", tuple(self.landuse))
        object.__setattr__(self, "acdc", tuple(self.acdc))
        object.__setattr__(self, "interactions", tuple(tuple(p) for p in self.interactions))
        object.__setattr__(self, "random", dict(self.random))
        self.validate_hierarchy()

    # -- names ------------------------------------------------------------
    @property
    def main_effects(self) -> tuple[str, ...]:
        names = [DIST] if self.include_distance else []
        names += list(self.landuse)
        for g in self.acdc:
            names += [f"AC_{g}", f"AS_{g}"]
        return tuple(names)

    @property
    def interaction_names(self) -> tuple[str, ...]:
        return tuple(f"{z}x{t}" for z, t in self.interactions)

    @property
    def coef_names(self) -> tuple[str, ...]:
        return self.main_effects + self.interaction_names

    @property
    def n_params(self) -> int:
        r = len(self.random)
        chol = r * (r - 1) // 2 if self.correlated else 0
        return len(self.coef_names) + r + chol

    @property
    def model_name(self) -> str:
        return "BI-ACDC-MXL" if self.random else "BI-ACDC-CL"

    def key(self) -> tuple:
        """Order-independent key used to deduplicate candidates."""
        return (
            self.include_distance,
            tuple(sorted(self.landuse)),
            tuple(sorted(self.acdc)),
            tuple(sorted(self.interactions)),
            tuple(sorted(self.random.items())),
            self.correlated,
        )

    # -- constraints -----------------------------------------------------
    def validate_hierarchy(self) -> None:
        mains = set(self.main_effects)
        if len(set(self.interactions)) != len(self.interactions):
            raise ValueError("duplicate interaction terms")
        for z, t in self.interactions:
            if t not in mains:
                raise ValueError(
                    f"interaction {z}x{t} requires main effect {t!r} in the model"
                )
        if not self.coef_names:
            raise ValueError("specification must include at least one term")
        unknown = set(self.random) - set(self.coef_names)
        if unknown:
            raise ValueError(f"random coefficients not in model: {sorted(unknown)}")
        bad = {d for d in self.random.values() if d not in RANDOM_DISTRIBUTIONS}
        if bad:
            raise ValueError(f"unsupported distributions: {sorted(bad)}")
        if not isinstance(self.correlated, bool):
            raise ValueError("correlated must be boolean")
        if self.correlated and len(self.random) < 2:
            raise ValueError(
                "correlated coefficients require at least two random "
                "coefficients"
            )


# ---------------------------------------------------------------------------
# Design matrix and identification
# ---------------------------------------------------------------------------

def build_design(data: Mapping[str, np.ndarray], spec: BIACDCSpec,
                 distance: str = "distance") -> np.ndarray:
    """Return X with shape (N, J, K) in ``spec.coef_names`` order.

    ``data`` maps column names to arrays of shape (N, J). Individual columns
    may be (N,) or (N, J); they must be constant within each choice set.
    """
    ref = np.asarray(data[distance] if spec.include_distance else
                     data[spec.main_effects[0]], dtype=float)
    if ref.ndim != 2:
        raise ValueError("destination columns must have shape (N, J)")
    n, j = ref.shape

    def dest(name: str) -> np.ndarray:
        if name == DIST:
            d = np.asarray(data[distance], dtype=float)
            if np.any(d <= 0):
                raise ValueError("distance must be strictly positive")
            return np.log(d)
        arr = np.asarray(data[name], dtype=float)
        if arr.shape != (n, j):
            raise ValueError(f"{name} must have shape {(n, j)}")
        return arr

    def indiv(name: str) -> np.ndarray:
        arr = np.asarray(data[name], dtype=float)
        if arr.shape == (n,):
            return arr[:, None]
        if arr.shape == (n, j):
            if not np.allclose(arr, arr[:, :1]):
                raise ValueError(f"individual variable {name} varies within choice sets")
            return arr[:, :1]
        raise ValueError(f"{name} must have shape {(n,)} or {(n, j)}")

    cols = [dest(m) for m in spec.main_effects]
    cols += [indiv(z) * dest(t) for z, t in spec.interactions]
    X = np.stack(cols, axis=-1)
    if not np.all(np.isfinite(X)):
        raise ValueError("design contains non-finite values")
    return X


def identification_report(X: np.ndarray, names: Sequence[str],
                          availability: np.ndarray | None = None,
                          cond_tol: float = 1e8) -> dict:
    """Check within-choice-set variation, rank and conditioning.

    Conditional logit identifies coefficients only from differences across
    alternatives in the same choice set, so the design is demeaned within case.
    """
    n, j, k = X.shape
    av = np.ones((n, j), bool) if availability is None else np.asarray(availability, bool)
    w = av / av.sum(axis=1, keepdims=True)
    Xc = (X - np.einsum("nj,njk->nk", w, X)[:, None, :])[av]
    no_var = [names[c] for c in range(k) if np.allclose(Xc[:, c], 0.0)]
    sv = np.linalg.svd(Xc, compute_uv=False)
    rank = int(np.sum(sv > sv[0] * 1e-10)) if sv.size and sv[0] > 0 else 0
    cond = float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else np.inf
    return {
        "rank": rank, "n_params": k, "condition_number": cond,
        "no_within_variation": no_var,
        "identified": rank == k and not no_var and cond < cond_tol,
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class BIACDCConditionalLogit:
    """BI-ACDC-CL with an independent reference likelihood."""

    def __init__(self, spec: BIACDCSpec):
        if spec.random:
            raise ValueError("use BIACDCMixedLogit for random coefficients")
        self.spec = spec
        self.result_ = None
        self._theta_fit = None
        self.Hinv = None
        self.stderr = None
        self.robust_varcov = None
        self.robust_se = None
        self.inference_status = None
        self.cluster_index = None
        self.n_clusters = None

    @property
    def coeff_names(self) -> list[str]:
        if self.result_ is None:
            return list(self.spec.coef_names)
        return list(self.result_["coef"])

    @property
    def coeff_est(self) -> np.ndarray:
        if self.result_ is None:
            raise RuntimeError("model has not been fitted")
        return np.asarray(list(self.result_["coef"].values()), dtype=float)

    @property
    def converged(self) -> bool:
        return bool(self.result_ and self.result_["success"])

    @property
    def loglik(self) -> float | None:
        if self.result_ is None:
            return None
        return float(self.result_["loglike"])

    @property
    def aic(self) -> float | None:
        if self.result_ is None:
            return None
        n_params = float(self.result_["n_params"])
        return 2 * n_params - 2 * float(self.result_["loglike"])

    @property
    def bic(self) -> float | None:
        if self.result_ is None:
            return None
        return float(self.result_["bic"])

    def _setup(self, data, choice, availability, distance):
        X = build_design(data, self.spec, distance)
        n, j, _ = X.shape
        y = np.asarray(choice, dtype=int)
        av = (
            np.ones((n, j), bool)
            if availability is None
            else np.asarray(availability, bool)
        )
        self._setup_design(X, y, av)

    def _setup_design(self, X, y, av):
        self.X = np.asarray(X, dtype=float)
        n, j, _ = self.X.shape
        self.y = np.asarray(y, dtype=int)
        self.av = np.asarray(av, dtype=bool)
        if self.y.shape != (n,) or np.any(self.y < 0) or np.any(self.y >= j):
            raise ValueError("choice must hold one alternative index per case")
        if self.av.shape != (n, j):
            raise ValueError("availability must have shape (N, J)")
        if not self.av.any(axis=1).all():
            raise ValueError("each choice set needs an available alternative")
        if not self.av[np.arange(n), self.y].all():
            raise ValueError("chosen alternative is unavailable")
        self.ident_ = identification_report(self.X, self.spec.coef_names, self.av)
        if not self.ident_["identified"]:
            raise ValueError(f"specification not identified: {self.ident_}")
        for finding in check_terms(self.X, self.spec.coef_names, self.av):
            if finding.kind == "interchangeable":
                warnings.warn(finding.message, RuntimeWarning, stacklevel=3)

    def _set_cluster_panels(self, cluster_panels) -> None:
        if cluster_panels is None:
            self.cluster_index = None
            self.n_clusters = None
            return
        self.cluster_index, self.n_clusters = _panel_index(
            cluster_panels, len(self.y),
        )

    def _logp(self, beta):
        v = np.where(self.av, self.X @ beta, -np.inf)
        return v - logsumexp(v, axis=1, keepdims=True)

    def loglike(self, beta) -> float:
        return float(self._logp(np.asarray(beta, float))[np.arange(len(self.y)), self.y].sum())

    def _case_scores(self, theta) -> np.ndarray:
        p = np.exp(self._logp(np.asarray(theta, float)))
        chosen = self.X[np.arange(len(self.y)), self.y]
        return chosen - np.einsum("nj,njk->nk", p, self.X)

    def gradient(self, beta) -> np.ndarray:
        return self._case_scores(beta).sum(axis=0)

    def _cluster_scores(self, theta):
        scores = self._case_scores(theta)
        if self.cluster_index is None:
            return scores
        clustered = np.zeros((self.n_clusters, scores.shape[1]))
        np.add.at(clustered, self.cluster_index, scores)
        return clustered

    def _observed_information(self, theta):
        theta = np.asarray(theta, float)
        p = theta.size
        hessian = np.empty((p, p))
        step = 1e-5 * np.maximum(1.0, np.abs(theta))
        for column in range(p):
            delta = np.zeros(p)
            delta[column] = step[column]
            grad_plus = np.asarray(self.gradient(theta + delta), float)
            grad_minus = np.asarray(self.gradient(theta - delta), float)
            hessian[:, column] = (
                (grad_plus - grad_minus) / (2 * step[column])
            )
        hessian = 0.5 * (hessian + hessian.T)
        return -hessian

    def _set_inference_status(self, status: str) -> None:
        self.inference_status = status
        if isinstance(self.result_, dict):
            self.result_["inference_status"] = status

    def _compute_inference(self):
        self.Hinv = None
        self.stderr = None
        self.robust_varcov = None
        self.robust_se = None
        status = "singular_information"
        theta = self._theta_fit
        if theta is None:
            self._set_inference_status(status)
            return
        try:
            information = self._observed_information(theta)
            information = 0.5 * (information + information.T)
            if not np.all(np.isfinite(information)):
                self._set_inference_status(status)
                return
            eigenvalues = np.linalg.eigvalsh(information)
            if (
                not np.all(np.isfinite(eigenvalues))
                or eigenvalues[-1] <= 0.0
                or eigenvalues[0] <= 1e-10 * eigenvalues[-1]
            ):
                self._set_inference_status(status)
                return
            Hinv = np.linalg.inv(information)
            if not np.all(np.isfinite(Hinv)):
                self._set_inference_status(status)
                return
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            logger.warning(
                "BI-ACDC: observed information failed", exc_info=True,
            )
            self._set_inference_status(status)
            return
        self.Hinv = Hinv
        status = "ok"
        diagonal = np.diag(Hinv)
        if np.any(diagonal < 0.0):
            status = "negative_variance"
        else:
            self.stderr = np.sqrt(diagonal)
        try:
            scores = np.asarray(self._cluster_scores(theta), float)
            if (
                scores.ndim != 2
                or scores.shape[0] == 0
                or scores.shape[1] != theta.size
            ):
                self._set_inference_status(status)
                return
            varcov = sandwich_covariance(Hinv, scores=scores)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            logger.warning(
                "BI-ACDC: robust covariance failed", exc_info=True,
            )
            self._set_inference_status(status)
            return
        self.robust_varcov = varcov
        robust_diagonal = np.diag(varcov)
        if np.any(robust_diagonal < 0.0):
            status = "negative_variance"
        else:
            self.robust_se = np.sqrt(robust_diagonal)
        self._set_inference_status(status)

    def _fit_prepared(self, start=None, method="BFGS", options=None,
                      compute_inference=True):
        method_name, fit_options = _resolve_fit_method(method, options)
        self.fit_method_ = method_name
        self.fit_options_ = dict(fit_options)
        k = self.X.shape[2]
        x0 = (
            np.zeros(k)
            if start is None
            else np.asarray(start, dtype=float)
        )
        if x0.shape != (k,):
            raise ValueError(f"start must have shape ({k},)")
        initial = float(self.loglike(x0))
        trace = [{"iteration": 0, "loglike": initial}]
        last = {"theta": x0.copy(), "value": initial}

        def objective(beta):
            value = -self.loglike(beta)
            last["theta"] = np.asarray(beta, dtype=float).copy()
            last["value"] = -value
            return value

        res = minimize(
            objective, x0, jac=lambda b: -self.gradient(b),
            method=method_name, options=fit_options,
            callback=_trace_callback(trace, last, self.loglike),
        )
        self._theta_fit = np.asarray(res.x, dtype=float).copy()
        sample_size = len(self.y)
        self.result_ = {
            "model": self.spec.model_name, "coef": dict(zip(self.spec.coef_names, res.x)),
            "loglike": -res.fun, "success": bool(res.success), "n_params": k,
            "bic": 2 * res.fun + k * np.log(sample_size),
            "bic_sample_size": sample_size, "bic_sample_basis": "cases",
            "trace": trace,
        }
        if compute_inference:
            self._compute_inference()
        return self

    def fit(self, data, choice, availability=None, distance="distance", start=None,
            method="BFGS", options=None, cluster_panels=None):
        self._setup(data, choice, availability, distance)
        self._set_cluster_panels(cluster_panels)
        return self._fit_prepared(
            start=start, method=method, options=options,
        )


def _chol_pairs(n_random: int) -> tuple[tuple[int, int], ...]:
    """Return row-major lower-triangle pairs below the diagonal."""
    return tuple(
        (row, col)
        for row in range(1, n_random)
        for col in range(row)
    )


def _random_factor(
    diagonal: np.ndarray,
    off_diagonal: np.ndarray,
    pairs: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Assemble the lower-triangular random-coefficient factor."""
    factor = np.zeros((len(diagonal), len(diagonal)))
    np.fill_diagonal(factor, diagonal)
    for offset, (row, col) in enumerate(pairs):
        factor[row, col] = off_diagonal[offset]
    return factor


def _panel_index(panels, n_cases: int) -> tuple[np.ndarray, int]:
    """Map panel ids to a dense index and return the number of panels."""
    values = np.asarray(panels)
    if values.shape != (n_cases,):
        raise ValueError("panels must hold one id per case")
    missing = any(
        value is None or (isinstance(value, float) and np.isnan(value))
        for value in values.tolist()
    )
    if missing:
        raise ValueError("panels must not contain missing values")
    unique, inverse = np.unique(values, return_inverse=True)
    return inverse.reshape(-1), int(len(unique))


def _mix_chosen(
    chosen: np.ndarray,
    n_draws: int,
    panel_index: np.ndarray | None = None,
    n_panels: int | None = None,
) -> tuple[float, np.ndarray]:
    """Integrate chosen-alternative log probabilities over draws.

    Returns the total log likelihood and the posterior weight of each draw
    for each case.
    """
    if panel_index is None:
        log_norm = logsumexp(chosen, axis=1)
        loglike = float((log_norm - np.log(n_draws)).sum())
        return loglike, np.exp(chosen - log_norm[:, None])
    panel_logp = np.zeros((n_panels, n_draws))
    np.add.at(panel_logp, panel_index, chosen)
    panel_log_norm = logsumexp(panel_logp, axis=1)
    loglike = float((panel_log_norm - np.log(n_draws)).sum())
    panel_weights = np.exp(panel_logp - panel_log_norm[:, None])
    return loglike, panel_weights[panel_index]


def _random_transform(value, dist):
    if dist == "ln":
        return np.exp(value)
    if dist == "nln":
        return -np.exp(value)
    if dist == "tn":
        return np.abs(value)
    return value


def _random_slope(value, dist):
    if dist in ("ln", "nln"):
        return _random_transform(value, dist)
    if dist == "tn":
        return np.sign(value)
    return np.ones_like(value)


def _mix_betas_from_latent(mu, latent, rand_idx, rand_dist):
    n, n_draws = latent.shape[:2]
    betas = np.broadcast_to(mu, (n, n_draws, len(mu))).copy()
    for position, (coef_index, dist) in enumerate(zip(rand_idx, rand_dist)):
        value = mu[coef_index] + latent[:, :, position]
        betas[:, :, coef_index] = _random_transform(value, dist)
    return betas


def _mix_betas(mu, factor, eps, rand_idx, rand_dist):
    """Expand random coefficients for each case and draw."""
    return _mix_betas_from_latent(mu, eps @ factor.T, rand_idx, rand_dist)


def _coefficient_sd(dist, mean, latent_sd):
    """Return the SD of the random coefficient on its coefficient scale."""
    if (
        not np.isfinite(mean)
        or not np.isfinite(latent_sd)
        or latent_sd < 0
    ):
        return np.nan
    if dist == "n":
        return float(latent_sd)
    if dist in ("ln", "nln"):
        variance = latent_sd * latent_sd
        return float(
            np.sqrt(np.expm1(variance))
            * np.exp(mean + 0.5 * variance)
        )
    if dist == "tn":
        if latent_sd == 0:
            return 0.0
        ratio = mean / latent_sd
        folded_mean = (
            latent_sd * np.sqrt(2.0 / np.pi) * np.exp(-0.5 * ratio**2)
            + mean * (2.0 * ndtr(ratio) - 1.0)
        )
        variance = (
            mean * mean + latent_sd * latent_sd
            - folded_mean * folded_mean
        )
        return float(np.sqrt(max(variance, 0.0)))
    raise ValueError(f"unsupported distribution: {dist}")


def _within_choice_sd(X, availability):
    """Return the within-choice-set SD of each design column."""
    X = np.asarray(X, dtype=float)
    av = np.asarray(availability, dtype=bool)
    weights = av / av.sum(axis=1, keepdims=True)
    centered = X - np.einsum("nj,njk->nk", weights, X)[:, None, :]
    values = centered[av]
    return np.sqrt(np.mean(values * values, axis=0))


def _canonicalize_random_means(
    est, rand_idx, rand_dist, chol_pairs, k, r,
):
    """Report folded-normal latent means as absolute values."""
    for position, dist in enumerate(rand_dist):
        if dist != "tn":
            continue
        coef_index = rand_idx[position]
        if not np.isfinite(est[coef_index]) or est[coef_index] >= 0:
            continue
        est[coef_index] = -est[coef_index]
        for offset, (row, col) in enumerate(chol_pairs):
            if row == position or col == position:
                est[k + r + offset] = -est[k + r + offset]
    return est


def _folded_normal_means_negative(est, rand_idx, rand_dist) -> bool:
    """Return True when a folded-normal latent mean is negative."""
    for position, dist in enumerate(rand_dist):
        if dist != "tn":
            continue
        value = float(est[rand_idx[position]])
        if np.isfinite(value) and value < 0.0:
            return True
    return False


def _chi2_sf_df(statistic: float, df: int) -> float:
    """Return the chi-square survival function, with df=0 as a point mass."""
    if df <= 0:
        return 1.0 if statistic <= 0.0 else 0.0
    return float(chi2.sf(statistic, df))


def _chi2_bar_sf(statistic: float, df_removed: int) -> float:
    """Return the boundary-mixture p-value for df_removed parameters."""
    return 0.5 * (
        _chi2_sf_df(statistic, df_removed - 1)
        + _chi2_sf_df(statistic, df_removed)
    )


class BIACDCMixedLogit(BIACDCConditionalLogit):
    """BI-ACDC-MXL: normal, lognormal and sign-constrained coefficients.

    Distributions are normal (``"n"``), lognormal (``"ln"``), negative
    lognormal (``"nln"``) and folded normal (``"tn"``). Parameters are ordered
    [means | log-sd of random ones | below-diagonal Cholesky loadings when
    ``correlated`` is true]. Lognormal coefficients use mean/sd of the
    underlying normal on the log scale; folded-normal coefficients use the
    latent normal mean/sd and take the absolute value. With ``correlated=True``
    (or ``spec.correlated=True`` when ``correlated`` is not given) the random
    coefficients share a full covariance matrix, reported as the
    Cholesky factor L with covariance L L'. Panel integration shares one draw
    across all cases of a panel when ``fit`` or :func:`fitted_loglik` gets
    panel ids. Robust standard errors cluster by panel for panel-integrated
    fits and for cross-sectional fits that receive ``cluster_panels``.
    """

    def __init__(self, spec: BIACDCSpec, n_draws: int = 200,
                 seed: int = 12345, correlated: bool | None = None):
        if not spec.random:
            raise ValueError("BIACDCMixedLogit requires random coefficients")
        if correlated is None:
            correlated = spec.correlated
        if not isinstance(correlated, bool):
            raise ValueError("correlated must be boolean")
        if spec.correlated and not correlated:
            raise ValueError(
                "spec requests correlated coefficients; pass correlated=True"
            )
        if correlated and len(spec.random) < 2:
            raise ValueError(
                "correlated coefficients require at least two random "
                "coefficients"
            )
        if (
            isinstance(n_draws, bool)
            or not isinstance(n_draws, int)
            or n_draws < 1
        ):
            raise ValueError("n_draws must be a positive integer")
        self.spec, self.n_draws, self.seed, self.result_ = (
            spec, n_draws, seed, None
        )
        self.inference_status = None
        self.correlated = correlated
        self.rand_idx = [spec.coef_names.index(c) for c in spec.random]
        self.rand_dist = list(spec.random.values())
        self.chol_pairs = (
            _chol_pairs(len(self.rand_idx)) if correlated else ()
        )
        self.n_params = (
            len(spec.coef_names) + len(self.rand_idx) + len(self.chol_pairs)
        )
        self.panel_index = None
        self.n_panels = None
        self.cluster_index = None
        self.n_clusters = None
        self.eps_index = None
        self.eps = None

    def _draws(self, n):
        rng = np.random.default_rng(self.seed)
        return rng.standard_normal((n, self.n_draws, len(self.rand_idx)))

    def _factor(self, theta):
        k = self.X.shape[2]
        r = len(self.rand_idx)
        theta = np.asarray(theta, float)
        mu = theta[:k]
        diagonal = np.exp(theta[k:k + r])
        factor = _random_factor(
            diagonal, theta[k + r:], self.chol_pairs,
        )
        return mu, factor

    def _case_eps(self):
        index = self.eps_index
        if index is None:
            index = np.arange(len(self.y))
        return self.eps[index]

    def _betas(self, theta):
        mu, factor = self._factor(theta)
        return _mix_betas(
            mu, factor, self._case_eps(), self.rand_idx, self.rand_dist,
        )

    def _evaluate_case_scores(self, theta):
        """Return the log likelihood and per-case score contributions."""
        theta = np.asarray(theta, float)
        mu, factor = self._factor(theta)
        eps = self._case_eps()
        latent = eps @ factor.T
        betas = _mix_betas_from_latent(
            mu, latent, self.rand_idx, self.rand_dist,
        )
        k = self.X.shape[2]
        n = self.X.shape[0]
        v = np.einsum("njk,nrk->nrj", self.X, betas)
        v = np.where(self.av[:, None, :], v, -np.inf)
        logp = v - logsumexp(v, axis=2, keepdims=True)
        chosen = logp[np.arange(n), :, self.y]
        loglike, weights = _mix_chosen(
            chosen, self.n_draws, self.panel_index, self.n_panels,
        )
        probabilities = np.exp(logp)
        expected = np.einsum("nrj,njk->nrk", probabilities, self.X)
        chosen_x = self.X[np.arange(n), self.y, :]
        score = chosen_x[:, None, :] - expected
        case_scores = np.zeros((n, self.n_params))
        case_scores[:, :k] = np.einsum("nr,nrk->nk", weights, score)
        offset = k + len(self.rand_idx)
        terms = []
        for position, (coef_index, dist) in enumerate(
            zip(self.rand_idx, self.rand_dist)
        ):
            value = mu[coef_index] + latent[:, :, position]
            term = weights * score[:, :, coef_index] * _random_slope(
                value, dist,
            )
            case_scores[:, coef_index] = term.sum(axis=1)
            case_scores[:, k + position] = (
                term * factor[position, position] * eps[:, :, position]
            ).sum(axis=1)
            terms.append(term)
        for index, (row, col) in enumerate(self.chol_pairs):
            case_scores[:, offset + index] = (
                terms[row] * eps[:, :, col]
            ).sum(axis=1)
        return loglike, case_scores

    def _evaluate(self, theta):
        """Return the log likelihood and its gradient at raw parameters."""
        loglike, case_scores = self._evaluate_case_scores(theta)
        return loglike, case_scores.sum(axis=0)

    def _cluster_scores(self, theta):
        _, case_scores = self._evaluate_case_scores(theta)
        if self.cluster_index is None:
            return case_scores
        scores = np.zeros((self.n_clusters, self.n_params))
        np.add.at(scores, self.cluster_index, case_scores)
        return scores

    def loglike(self, theta) -> float:
        return self._evaluate(theta)[0]

    def gradient(self, theta) -> np.ndarray:
        return self._evaluate(theta)[1]

    def fit(self, data, choice, availability=None, distance="distance",
            start=None, method="BFGS", options=None, panels=None,
            cluster_panels=None):
        if panels is not None and cluster_panels is not None:
            raise ValueError("give either panels or cluster_panels, not both")
        self._setup(data, choice, availability, distance)
        n_cases = len(self.y)
        if panels is None:
            self.panel_index = None
            self.n_panels = n_cases
            self.eps_index = np.arange(n_cases)
        else:
            self.panel_index, self.n_panels = _panel_index(panels, n_cases)
            self.eps_index = self.panel_index
        if cluster_panels is not None:
            self._set_cluster_panels(cluster_panels)
        elif panels is not None:
            self.cluster_index = self.panel_index
            self.n_clusters = self.n_panels
        else:
            self.cluster_index = None
            self.n_clusters = None
        self.eps = self._draws(self.n_panels)
        return self._fit_prepared(
            start=start, method=method, options=options,
        )

    def _fit_prepared(self, start=None, method="BFGS", options=None,
                      compute_inference=True):
        method_name, fit_options = _resolve_fit_method(method, options)
        self.fit_method_ = method_name
        self.fit_options_ = dict(fit_options)
        n_cases = len(self.y)
        k, r = self.X.shape[2], len(self.rand_idx)
        x0 = np.zeros(self.n_params)
        for index, dist in zip(self.rand_idx, self.rand_dist):
            if dist == "tn":
                x0[index] = 1.0
        x0[k:k + r] = np.log(0.5)
        if start is not None:
            start_array = np.asarray(start, float)
            if start_array.shape != x0.shape:
                raise ValueError(
                    f"start must have shape ({self.n_params},)"
                )
            x0 = start_array
        initial = float(self.loglike(x0))
        trace = [{"iteration": 0, "loglike": initial}]
        last = {"theta": x0.copy(), "value": initial}

        def objective(theta):
            value, grad = self._evaluate(theta)
            last["theta"] = np.asarray(theta, dtype=float).copy()
            last["value"] = value
            return -value, -grad

        def run_minimize(start_point):
            return minimize(
                objective, start_point, jac=True, method=method_name,
                options=fit_options,
                callback=_trace_callback(trace, last, self.loglike),
            )

        res = run_minimize(x0)
        names = list(self.spec.coef_names) + [
            f"sd_{self.spec.coef_names[c]}" for c in self.rand_idx
        ] + [
            f"chol_{self.spec.coef_names[self.rand_idx[row]]}_"
            f"{self.spec.coef_names[self.rand_idx[col]]}"
            for row, col in self.chol_pairs
        ]
        theta_raw = np.asarray(res.x, dtype=float).copy()
        theta = _canonicalize_random_means(
            theta_raw.copy(), self.rand_idx, self.rand_dist,
            self.chol_pairs, k, r,
        )
        final_theta = theta_raw
        final_loglike = float(self.loglike(theta_raw))
        final_success = bool(res.success)
        tn_refit = False
        tn_sign_canonicalized = True
        if not np.array_equal(theta, theta_raw):
            refit = run_minimize(theta)
            refit_theta = np.asarray(refit.x, dtype=float).copy()
            refit_loglike = float(self.loglike(refit_theta))
            tn_refit = True
            if _folded_normal_means_negative(
                refit_theta, self.rand_idx, self.rand_dist,
            ):
                tn_sign_canonicalized = False
                if refit_loglike > final_loglike:
                    final_theta = refit_theta
                    final_loglike = refit_loglike
                    final_success = bool(refit.success)
                logger.warning(
                    "BI-ACDC: folded-normal refit has a negative latent mean; "
                    "keeping the higher-loglike solution"
                )
            else:
                final_theta = refit_theta
                final_loglike = refit_loglike
                final_success = bool(refit.success)
        est = final_theta.copy()
        est[k:k + r] = np.exp(est[k:k + r])
        self._theta_fit = final_theta
        sample_basis = (
            "panels" if self.panel_index is not None else "cases"
        )
        sample_size = (
            int(self.n_panels)
            if self.panel_index is not None
            else n_cases
        )
        self.result_ = {
            "model": self.spec.model_name, "coef": dict(zip(names, est)),
            "loglike": final_loglike, "success": final_success,
            "n_params": len(names),
            "bic": -2.0 * final_loglike + len(names) * np.log(sample_size),
            "bic_sample_size": sample_size,
            "bic_sample_basis": sample_basis,
            "correlated": self.correlated, "panel": self.panel_index is not None,
            "n_panels": int(self.n_panels), "trace": trace,
            "tn_refit": tn_refit,
            "tn_sign_canonicalized": tn_sign_canonicalized,
        }
        if self.converged:
            self.result_["variance_boundaries"] = self.variance_diagnostics()
        else:
            self.result_["variance_boundaries"] = None
        if compute_inference:
            self._compute_inference()
        return self

    def random_covariance(self) -> np.ndarray:
        """Return the fitted covariance matrix of the random coefficients."""
        if self.result_ is None:
            raise RuntimeError("model has not been fitted")
        est = self.coeff_est
        k, r = len(self.spec.coef_names), len(self.rand_idx)
        factor = _random_factor(
            est[k:k + r], est[k + r:], self.chol_pairs,
        )
        return factor @ factor.T

    def random_correlation(self) -> np.ndarray:
        """Return the fitted correlation matrix of the random coefficients."""
        covariance = self.random_covariance()
        sd = np.sqrt(np.diag(covariance))
        return covariance / np.outer(sd, sd)

    def _covariance_diagnostics(
        self,
        covariance: np.ndarray,
        correlation_tolerance: float,
        singular_tolerance: float,
    ) -> dict:
        """Report singularity and high correlations of the covariance."""
        r = len(self.rand_idx)
        names = [self.spec.coef_names[index] for index in self.rand_idx]
        with np.errstate(invalid="ignore", divide="ignore"):
            sd = np.sqrt(np.diag(covariance))
            pairs = []
            for first in range(r):
                for second in range(first + 1, r):
                    denominator = sd[first] * sd[second]
                    valid = bool(
                        np.isfinite(denominator) and denominator > 0
                    )
                    correlation = (
                        float(covariance[first, second] / denominator)
                        if valid
                        else float("nan")
                    )
                    finite = bool(np.isfinite(correlation))
                    pairs.append({
                        "coefficient_a": names[first],
                        "coefficient_b": names[second],
                        "correlation": correlation if finite else None,
                        "at_boundary": bool(
                            finite
                            and abs(correlation) > correlation_tolerance
                        ),
                    })
        eigenvalues = None
        if np.all(np.isfinite(covariance)):
            try:
                eigenvalues = np.linalg.eigvalsh(covariance)
            except np.linalg.LinAlgError:
                eigenvalues = None
        finite_eigenvalues = bool(
            eigenvalues is not None and np.all(np.isfinite(eigenvalues))
        )
        min_eigenvalue = (
            float(eigenvalues[0]) if finite_eigenvalues else None
        )
        max_eigenvalue = (
            float(eigenvalues[-1]) if finite_eigenvalues else None
        )
        singular = bool(
            self.correlated
            and finite_eigenvalues
            and (
                max_eigenvalue <= 0.0
                or min_eigenvalue <= singular_tolerance * max_eigenvalue
            )
        )
        correlations = [
            abs(pair["correlation"])
            for pair in pairs
            if pair["correlation"] is not None
        ]
        high_correlation = any(pair["at_boundary"] for pair in pairs)
        return {
            "n_random": r,
            "min_eigenvalue": min_eigenvalue,
            "max_eigenvalue": max_eigenvalue,
            "singular": singular,
            "singular_tolerance": float(singular_tolerance),
            "correlation_tolerance": float(correlation_tolerance),
            "max_abs_correlation": (
                float(max(correlations)) if correlations else None
            ),
            "high_correlation": high_correlation,
            "pairs": pairs,
            "at_boundary": bool(singular or high_correlation),
        }

    def variance_diagnostics(
        self,
        *,
        zero_tolerance: float = 1e-3,
        large_tolerance: float = 10.0,
        correlation_tolerance: float = 0.99,
        singular_tolerance: float = 1e-8,
    ) -> dict:
        """Report random-coefficient SDs near zero or at large variance.

        Tolerances apply in utility units to the attribute-scaled SD:
        ``coefficient_sd * attribute_within_sd``, where the attribute SD is
        computed across alternatives within each choice set. The full
        covariance matrix is also checked: a correlated fit is at the boundary
        when its smallest eigenvalue is near zero relative to the largest, and
        any fit is at the boundary when some
        ``|rho| > correlation_tolerance``.
        """
        if self.result_ is None:
            raise RuntimeError("model has not been fitted")
        if (
            isinstance(zero_tolerance, bool)
            or not np.isfinite(zero_tolerance)
            or zero_tolerance <= 0
        ):
            raise ValueError("zero_tolerance must be a positive number")
        if (
            isinstance(large_tolerance, bool)
            or not np.isfinite(large_tolerance)
            or large_tolerance <= zero_tolerance
        ):
            raise ValueError(
                "large_tolerance must be greater than zero_tolerance"
            )
        if (
            isinstance(correlation_tolerance, bool)
            or not np.isfinite(correlation_tolerance)
            or not 0 < correlation_tolerance <= 1
        ):
            raise ValueError(
                "correlation_tolerance must be between 0 and 1"
            )
        if (
            isinstance(singular_tolerance, bool)
            or not np.isfinite(singular_tolerance)
            or singular_tolerance <= 0
        ):
            raise ValueError(
                "singular_tolerance must be a positive number"
            )
        with np.errstate(over="ignore", invalid="ignore"):
            covariance_matrix = self.random_covariance()
            latent_variance = np.diag(covariance_matrix)
            latent_sd = np.sqrt(latent_variance)
            attribute_sd = _within_choice_sd(self.X, self.av)
        covariance = self._covariance_diagnostics(
            covariance_matrix, correlation_tolerance, singular_tolerance,
        )
        coefficients = {}
        for position, (index, dist) in enumerate(
            zip(self.rand_idx, self.rand_dist)
        ):
            name = self.spec.coef_names[index]
            mean = float(self.result_["coef"].get(name, 0.0))
            latent_value = float(latent_sd[position])
            latent_var = float(latent_variance[position])
            attribute_value = float(attribute_sd[index])
            with np.errstate(over="ignore", invalid="ignore"):
                coefficient_value = _coefficient_sd(
                    dist, mean, latent_value,
                )
                coefficient_var = coefficient_value * coefficient_value
                utility_value = coefficient_value * attribute_value
            latent_finite = bool(
                np.isfinite(latent_value) and np.isfinite(latent_var)
            )
            coefficient_finite = bool(
                np.isfinite(coefficient_value)
                and np.isfinite(coefficient_var)
            )
            attribute_finite = bool(
                np.isfinite(attribute_value) and attribute_value > 0
            )
            utility_finite = bool(
                coefficient_finite
                and attribute_finite
                and np.isfinite(utility_value)
            )
            finite = (
                latent_finite and coefficient_finite and attribute_finite
            )
            at_zero = bool(
                utility_finite and utility_value <= zero_tolerance
            )
            at_large = bool(
                utility_finite and utility_value >= large_tolerance
            )
            coefficients[name] = {
                "distribution": dist,
                "latent_sd": latent_value if latent_finite else None,
                "latent_variance": latent_var if latent_finite else None,
                "coefficient_sd": (
                    coefficient_value if coefficient_finite else None
                ),
                "coefficient_variance": (
                    coefficient_var if coefficient_finite else None
                ),
                "attribute_within_sd": (
                    attribute_value if attribute_finite else None
                ),
                "utility_sd": (
                    utility_value if utility_finite else None
                ),
                "finite": finite,
                "at_zero": at_zero,
                "at_large": at_large,
                "at_boundary": bool(at_zero or at_large),
            }
        return {
            "zero_tolerance": float(zero_tolerance),
            "large_tolerance": float(large_tolerance),
            "tolerance_basis": "coefficient_sd * attribute_within_sd",
            "covariance": covariance,
            "at_boundary": bool(
                covariance["at_boundary"]
                or any(
                    entry["at_boundary"]
                    for entry in coefficients.values()
                )
            ),
            "coefficients": coefficients,
        }

    def boundary_lr_tests(self, *, method=None, options=None) -> dict:
        """Likelihood-ratio tests of each random SD at its zero boundary.

        For each normal random coefficient, fit the nested model with only
        that coefficient's random term removed. With one random coefficient
        this is the equivalent BI-ACDC-CL model. The restricted fit reuses
        the full model's draws for the remaining random coefficients. The
        statistic is ``2 * (loglike_full - loglike_restricted)``. Under the
        null the SD lies on the boundary, so the p-value comes from the
        ``0.5 * chi2(df_removed - 1) + 0.5 * chi2(df_removed)`` mixture,
        where ``df_removed`` counts the removed log-sd and Cholesky
        loadings. Other distributions are not nested at zero variance and
        are skipped with a reason.
        """
        if self.result_ is None:
            raise RuntimeError("model has not been fitted")
        if method is None:
            method = getattr(self, "fit_method_", "BFGS")
            if options is None:
                options = dict(getattr(self, "fit_options_", {}))
        full_loglike = float(self.loglik)
        full_rand_names = list(self.spec.random)
        full_n_params = int(self.result_["n_params"])
        tests = {}
        for name, distribution in self.spec.random.items():
            if distribution != "n":
                tests[name] = {
                    "distribution": distribution,
                    "full_loglike": full_loglike,
                    "skipped": True,
                    "reason": (
                        f"not nested at zero variance for {distribution}"
                    ),
                }
                continue
            restricted_random = {
                key: value
                for key, value in self.spec.random.items()
                if key != name
            }
            restricted_correlated = (
                self.correlated and len(restricted_random) >= 2
            )
            restricted_spec = replace(
                self.spec,
                random=restricted_random,
                correlated=restricted_correlated,
            )
            if restricted_random:
                restricted = BIACDCMixedLogit(
                    restricted_spec,
                    n_draws=self.n_draws,
                    seed=self.seed,
                    correlated=restricted_correlated,
                )
            else:
                restricted = BIACDCConditionalLogit(restricted_spec)
            restricted._setup_design(self.X, self.y, self.av)
            if isinstance(restricted, BIACDCMixedLogit):
                restricted.panel_index = self.panel_index
                restricted.n_panels = self.n_panels
                restricted.eps_index = self.eps_index
                positions = [
                    full_rand_names.index(rand_name)
                    for rand_name in restricted_random
                ]
                restricted.eps = self.eps[:, :, positions]
            start = warm_start_vector(
                self,
                restricted_spec,
                correlated=restricted_correlated,
            )
            restricted._fit_prepared(
                start=start,
                method=method,
                options=options,
                compute_inference=False,
            )
            restricted_loglike = float(restricted.loglik)
            lr_statistic = max(
                0.0, 2.0 * (full_loglike - restricted_loglike),
            )
            df_removed = (
                full_n_params - int(restricted.result_["n_params"])
            )
            tests[name] = {
                "distribution": distribution,
                "full_loglike": full_loglike,
                "restricted_loglike": restricted_loglike,
                "restricted_model": restricted.result_["model"],
                "restricted_converged": bool(restricted.converged),
                "restricted_n_params": int(restricted.result_["n_params"]),
                "df_removed": int(df_removed),
                "lr_statistic": float(lr_statistic),
                "mixture": (
                    f"0.5*chi2_{df_removed - 1} + "
                    f"0.5*chi2_{df_removed}"
                ),
                "p_value": float(_chi2_bar_sf(lr_statistic, df_removed)),
                "skipped": False,
            }
        return {
            "test": "boundary_likelihood_ratio",
            "mixture": "0.5*chi2_(df_removed-1) + 0.5*chi2_df_removed",
            "full_loglike": full_loglike,
            "coefficients": tests,
        }


def warm_start_vector(
    previous_model: BIACDCConditionalLogit,
    spec: BIACDCSpec,
    *,
    correlated: bool = False,
) -> np.ndarray | None:
    """Return a raw start vector for ``spec`` from a fitted BI-ACDC model.

    Shared coefficient means are copied by name. Mixed-logit standard
    deviations are converted back to log-sd parameters, and matching Cholesky
    loadings are copied. Returns ``None`` when no coefficient name is shared.
    """
    if not isinstance(spec, BIACDCSpec):
        raise TypeError("spec must be a BIACDCSpec")
    if not isinstance(previous_model, BIACDCConditionalLogit):
        return None
    result = getattr(previous_model, "result_", None)
    if not result or not result.get("success"):
        return None
    previous_coef = result.get("coef", {})
    k = len(spec.coef_names)
    means = np.zeros(k)
    shared = False
    for index, name in enumerate(spec.coef_names):
        if name not in previous_coef:
            continue
        value = float(previous_coef[name])
        if np.isfinite(value):
            means[index] = value
            shared = True
    if not shared:
        return None
    if not spec.random:
        return means
    rand_names = list(spec.random)
    r = len(rand_names)
    chol_pairs = _chol_pairs(r) if correlated else ()
    start = np.zeros(k + r + len(chol_pairs))
    start[:k] = means
    start[k:k + r] = np.log(0.5)
    for position, name in enumerate(rand_names):
        sd = previous_coef.get(f"sd_{name}")
        if sd is None:
            continue
        sd = float(sd)
        if np.isfinite(sd) and sd > 0:
            start[k + position] = np.log(sd)
    offset = k + r
    for index, (row, col) in enumerate(chol_pairs):
        value = previous_coef.get(
            f"chol_{rand_names[row]}_{rand_names[col]}"
        )
        if value is not None and np.isfinite(float(value)):
            start[offset + index] = float(value)
    return start


def _scoring_design(model, data, choice, availability, distance):
    if model.result_ is None:
        raise RuntimeError("model has not been fitted")
    X = build_design(data, model.spec, distance)
    n, j, _ = X.shape
    y = np.asarray(choice, dtype=int)
    if y.shape != (n,) or np.any(y < 0) or np.any(y >= j):
        raise ValueError("choice must hold one alternative index per case")
    av = (
        np.ones((n, j), bool) if availability is None
        else np.asarray(availability, bool)
    )
    if av.shape != (n, j):
        raise ValueError("availability must have shape (N, J)")
    if not av.any(axis=1).all():
        raise ValueError("each choice set needs an available alternative")
    if not av[np.arange(n), y].all():
        raise ValueError("chosen alternative is unavailable")
    return X, y, av


def _fitted_chosen_logp(model, X, y, av, eps, case_index):
    """Return the chosen log probability of each case and draw."""
    est = model.coeff_est
    k = X.shape[2]
    r = len(model.rand_idx)
    if est.shape != (model.n_params,):
        raise ValueError(
            "fitted parameter count does not match the specification"
        )
    factor = _random_factor(est[k:k + r], est[k + r:], model.chol_pairs)
    betas = _mix_betas(
        est[:k], factor, eps[case_index], model.rand_idx, model.rand_dist,
    )
    v = np.einsum("njk,nrk->nrj", X, betas)
    v = np.where(av[:, None, :], v, -np.inf)
    logp = v - logsumexp(v, axis=2, keepdims=True)
    return logp[np.arange(len(y)), :, y]


def fitted_case_loglik(
    model: BIACDCConditionalLogit,
    data: Mapping[str, np.ndarray],
    choice: np.ndarray,
    availability: np.ndarray | None = None,
    distance: str = "distance",
) -> np.ndarray:
    """Return the per-case log likelihood of a fitted model on new data.

    Mixed-logit draws are independent across cases. Use :func:`fitted_loglik`
    with ``panels`` to integrate draws shared within each panel.
    """
    X, y, av = _scoring_design(model, data, choice, availability, distance)
    n = len(y)
    if isinstance(model, BIACDCMixedLogit):
        chosen = _fitted_chosen_logp(
            model, X, y, av, model._draws(n), np.arange(n),
        )
        return logsumexp(chosen, axis=1) - np.log(model.n_draws)
    betas = model.coeff_est[:X.shape[2]]
    v = np.where(av, X @ betas, -np.inf)
    logp = v - logsumexp(v, axis=1, keepdims=True)
    return logp[np.arange(n), y]


def fitted_loglik(
    model: BIACDCConditionalLogit,
    data: Mapping[str, np.ndarray],
    choice: np.ndarray,
    availability: np.ndarray | None = None,
    distance: str = "distance",
    panels=None,
) -> float:
    """Return the total log likelihood of a fitted model on new data.

    With ``panels`` and a fitted :class:`BIACDCMixedLogit`, each draw is
    shared across all cases of one panel before integration.
    """
    if panels is None or not isinstance(model, BIACDCMixedLogit):
        return float(np.sum(fitted_case_loglik(
            model, data, choice, availability, distance,
        )))
    X, y, av = _scoring_design(model, data, choice, availability, distance)
    panel_index, n_panels = _panel_index(panels, len(y))
    chosen = _fitted_chosen_logp(
        model, X, y, av, model._draws(n_panels), panel_index,
    )
    return _mix_chosen(chosen, model.n_draws, panel_index, n_panels)[0]


def prepare_acdc2_frame(
    frame,
    *,
    alternative_column: str,
    attribute_names: Sequence[str],
    site_attributes,
    distances,
    site_id_column: str | None = None,
    substitute_threshold: float = 0.0,
    distance_power: float = 1.0,
    pool: bool = False,
):
    """Return a copy of ``frame`` with fold-local AC/AS columns.

    AC/AS values come from :func:`SearchLibrium.spatial.acdc.expanded_acdc2`
    on site-level attributes and site-to-site distances. They are mapped to
    each row's alternative id, so one call prepares the rows of one fold
    or split.

    ``pool=True`` adds one ``AC_all`` and one ``AS_all`` column, summed over the
    attributes, instead of a pair per attribute. Use ``acdc=("all",)`` in the
    specification. Give the attributes a common scale first, such as 0/1
    presence, or the largest one dominates the sum.

    Sites that look like one place under two names, and attributes whose
    accessibility is nearly the same variable, raise a ``RuntimeWarning``.
    """
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if not isinstance(site_attributes, pd.DataFrame):
        raise TypeError("site_attributes must be a pandas DataFrame")
    names = tuple(attribute_names)
    if not names:
        raise ValueError("attribute_names must be nonempty")
    if alternative_column not in frame.columns:
        raise ValueError(
            f"alternative column {alternative_column!r} is not in the data"
        )
    missing = [name for name in names if name not in site_attributes.columns]
    if missing:
        raise ValueError(f"site_attributes is missing attribute column(s): {missing}")
    if site_id_column is None:
        ids = site_attributes.index.to_numpy()
    else:
        if site_id_column not in site_attributes.columns:
            raise ValueError(
                f"site id column {site_id_column!r} is not in site_attributes"
            )
        ids = site_attributes[site_id_column].to_numpy()
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("site ids must be unique")
    attributes = site_attributes[list(names)].to_numpy(dtype=float)
    if isinstance(distances, pd.DataFrame):
        if not distances.index.is_unique or not distances.columns.is_unique:
            raise ValueError("distance matrix site ids must be unique")
        if (
            set(distances.index.tolist()) != set(ids.tolist())
            or set(distances.columns.tolist()) != set(ids.tolist())
        ):
            raise ValueError(
                "distance matrix site ids must match site_attributes site ids"
            )
        id_list = ids.tolist()
        matrix = distances.loc[id_list, id_list].to_numpy(dtype=float)
    else:
        matrix = np.asarray(distances, dtype=float)
    if matrix.shape != (len(ids), len(ids)):
        raise ValueError("distances must be a square site-by-site matrix")
    features = expanded_acdc2(
        attributes,
        matrix,
        attribute_names=names,
        site_ids=np.asarray(ids),
        substitute_threshold=substitute_threshold,
        distance_power=distance_power,
    )
    for finding in duplicate_alternatives(ids, matrix):
        warnings.warn(finding.message, RuntimeWarning, stacklevel=2)
    if pool:
        features = pool_acdc2(features)
    elif len(names) > 1:
        alike = [f.terms for f in check_terms(features.accessibility[None], names)
                 if f.kind == "interchangeable"]
        if alike:
            pairs = ", ".join(" and ".join(pair) for pair in alike)
            warnings.warn(
                f"the accessibility of {pairs} is nearly the same variable "
                "across sites, so separate AC/AS coefficients per attribute "
                "are not reliable; pool=True gives one AC and one AS term.",
                RuntimeWarning, stacklevel=2,
            )
    empty = [
        name for name, column in features.to_dict().items()
        if not np.any(column)
    ]
    if empty:
        warnings.warn(
            f"{', '.join(empty)} is zero at every site, so its coefficient is "
            "not identified. AC_g is non-zero only where attribute g is at or "
            "below substitute_threshold and AS_g only where it is above; "
            "adjust substitute_threshold.",
            RuntimeWarning, stacklevel=2,
        )
    mapped, feature_names = map_acdc2_to_alternatives(
        features, frame[alternative_column].to_numpy(),
    )
    prepared = frame.copy()
    for index, name in enumerate(feature_names):
        prepared[name] = mapped[:, index]
    return prepared


def prepare_acdc2_fold(
    frame,
    *,
    train_idx,
    validation_idx,
    alternative_column: str,
    attribute_names: Sequence[str],
    site_attributes,
    distances,
    site_id_column: str | None = None,
    substitute_threshold: float = 0.0,
    distance_power: float = 1.0,
    pool: bool = False,
):
    """Build AC/AS columns locally on the train and validation rows of one fold.

    Train rows and validation rows are copied and mapped separately, so one
    fold preparation never mixes the two splits.
    """
    options = dict(
        alternative_column=alternative_column,
        attribute_names=attribute_names,
        site_attributes=site_attributes,
        distances=distances,
        site_id_column=site_id_column,
        substitute_threshold=substitute_threshold,
        distance_power=distance_power,
        pool=pool,
    )
    train_frame = prepare_acdc2_frame(
        frame.iloc[np.asarray(train_idx, dtype=int)], **options
    )
    validation_frame = prepare_acdc2_frame(
        frame.iloc[np.asarray(validation_idx, dtype=int)], **options
    )
    return train_frame, validation_frame


# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------

INTERACTION_BLOCKS = ("distance", "landuse", "acdc")


def _is_count(value) -> bool:
    return (
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
    )


@dataclass(frozen=True)
class BIACDCSearchSpace:
    """Admissible BI-ACDC specifications under explicit constraints.

    :meth:`iter_specs` lists every specification, which is only practical for
    small spaces. :meth:`neighbours` gives the single-step changes used by
    ``Experiment.search_space``, which handles large ones.

    ``individual`` holds the traveller variables; each may interact with
    distance, a land use, or an AC/AS term. ``min_block_interactions`` sets a
    minimum number of interactions per block, for example
    ``{"distance": 1, "landuse": 1, "acdc": 1}``.

    ``require_landuse_main`` admits ``AC_g``/``AS_g`` only together with land
    use ``g``: ``AS_g`` is non-zero exactly where ``g`` is present, so on its
    own it also picks up the attraction of ``g`` itself.

    ``random_candidates`` limits which main effects may be random; empty means
    all of them.

    Minimum-coverage settings are search-design requirements; they do not
    imply the corresponding effects are supported by the data.
    """

    landuse: tuple[str, ...]
    acdc: tuple[str, ...]
    individual: tuple[str, ...]
    min_landuse: int = 1
    min_interactions: int = 0
    max_interactions: int = 3
    max_params: int = 20
    random_candidates: tuple[str, ...] = ()
    random_distributions: tuple[str, ...] = ("n", "ln", "nln", "tn")
    max_random: int = 2
    include_correlated: bool = True
    min_acdc: int = 0
    min_block_interactions: Mapping[str, int] = field(default_factory=dict)
    require_landuse_main: bool = True

    def __post_init__(self) -> None:
        distributions = tuple(self.random_distributions)
        if not distributions:
            raise ValueError("random_distributions must not be empty")
        bad = set(distributions) - RANDOM_DISTRIBUTIONS
        if bad:
            raise ValueError(f"unsupported distributions: {sorted(bad)}")
        if (
            isinstance(self.max_random, bool)
            or not isinstance(self.max_random, int)
            or self.max_random < 1
        ):
            raise ValueError("max_random must be a positive integer")
        if not isinstance(self.include_correlated, bool):
            raise ValueError("include_correlated must be boolean")
        for name in ("landuse", "acdc", "individual", "random_candidates"):
            object.__setattr__(
                self, name, tuple(dict.fromkeys(getattr(self, name))),
            )
        object.__setattr__(self, "random_distributions", distributions)
        blocks = dict(self.min_block_interactions)
        object.__setattr__(self, "min_block_interactions", blocks)
        unknown = set(blocks) - set(INTERACTION_BLOCKS)
        if unknown:
            raise ValueError(
                f"unknown interaction block(s) {sorted(unknown)}; expected "
                f"{list(INTERACTION_BLOCKS)}"
            )
        if not _is_count(self.min_acdc) or self.min_acdc > len(self.acdc):
            raise ValueError(
                "min_acdc must be between 0 and the number of acdc variables"
            )
        if not all(_is_count(v) for v in blocks.values()):
            raise ValueError(
                "min_block_interactions must hold non-negative integers"
            )
        needed = sum(blocks.values())
        if needed > self.max_interactions:
            raise ValueError(
                "min_block_interactions needs more terms than max_interactions"
            )
        if needed and not self.individual:
            raise ValueError(
                "min_block_interactions needs individual variables"
            )
        if blocks.get("acdc") and not self.acdc:
            raise ValueError("acdc interactions need acdc variables")

    def candidate_interactions(self, spec: BIACDCSpec) -> list[tuple[str, str]]:
        return [(z, t) for z in self.individual for t in spec.main_effects]

    # -- constraints -------------------------------------------------------
    def _needs_landuse(self, g: str) -> bool:
        return self.require_landuse_main and g in self.landuse

    def _block(self, target: str) -> str:
        if target == DIST:
            return "distance"
        return "landuse" if target in self.landuse else "acdc"

    def within_limits(self, spec: BIACDCSpec) -> bool:
        """Whether ``spec`` respects every maximum and the hierarchy."""
        return (
            spec.n_params <= self.max_params
            and len(spec.interactions) <= self.max_interactions
            and len(spec.random) <= self.max_random
            and all(g in spec.landuse for g in spec.acdc
                    if self._needs_landuse(g))
        )

    def shortfall(self, spec: BIACDCSpec) -> int:
        """Number of required terms ``spec`` still lacks (0 = admissible)."""
        counts = dict.fromkeys(INTERACTION_BLOCKS, 0)
        for _z, target in spec.interactions:
            counts[self._block(target)] += 1
        return (
            max(0, self.min_landuse - len(spec.landuse))
            + max(0, self.min_acdc - len(spec.acdc))
            + max(0, self.min_interactions - len(spec.interactions))
            + sum(max(0, least - counts[block])
                  for block, least in self.min_block_interactions.items())
        )

    # -- exhaustive listing ------------------------------------------------
    def iter_specs(self, include_mixed: bool = False) -> Iterable[BIACDCSpec]:
        seen = set()
        for nl in range(self.min_landuse, len(self.landuse) + 1):
            for lu in combinations(self.landuse, nl):
                pool_acdc = [g for g in self.acdc
                             if g in lu or not self._needs_landuse(g)]
                for na in range(self.min_acdc, len(pool_acdc) + 1):
                    for ac in combinations(pool_acdc, na):
                        base = BIACDCSpec(landuse=lu, acdc=ac)
                        pool = self.candidate_interactions(base)
                        for ni in range(self.min_interactions, self.max_interactions + 1):
                            for inter in combinations(pool, ni):
                                if self.shortfall(
                                    replace(base, interactions=inter)
                                ):
                                    continue
                                for rnd, correlated in self._random_options(
                                    base, include_mixed,
                                ):
                                    spec = BIACDCSpec(
                                        landuse=lu, acdc=ac,
                                        interactions=inter, random=rnd,
                                        correlated=correlated,
                                    )
                                    if spec.n_params > self.max_params or spec.key() in seen:
                                        continue
                                    seen.add(spec.key())
                                    yield spec

    def _random_pool(self, spec: BIACDCSpec) -> list[str]:
        return [
            name for name in (self.random_candidates or spec.main_effects)
            if name in spec.main_effects
        ]

    def _random_options(self, base, include_mixed):
        yield {}, False
        if not include_mixed:
            return
        eligible = self._random_pool(base)
        for size in range(1, min(self.max_random, len(eligible)) + 1):
            for names in combinations(eligible, size):
                for distributions in product(
                    self.random_distributions, repeat=size,
                ):
                    random = dict(zip(names, distributions))
                    yield random, False
                    if self.include_correlated and size >= 2:
                        yield random, True

    # -- local moves -------------------------------------------------------
    def _build(self, landuse, acdc, interactions, random, correlated):
        """Canonically ordered spec; terms that lost their main effect go."""
        landuse = [v for v in self.landuse if v in landuse]
        acdc = [g for g in self.acdc if g in acdc
                and (g in landuse or not self._needs_landuse(g))]
        mains = BIACDCSpec(landuse=landuse, acdc=acdc).main_effects
        random = {n: random[n] for n in mains if n in random}
        return BIACDCSpec(
            landuse=landuse, acdc=acdc,
            interactions=[(z, t) for z in self.individual for t in mains
                          if (z, t) in interactions],
            random=random, correlated=correlated and len(random) >= 2,
        )

    def _structural_moves(self, spec):
        lu, ac, inter = set(spec.landuse), set(spec.acdc), set(spec.interactions)

        def with_main(target):
            """Main effects needed before ``target`` can be interacted."""
            if target == DIST or target in lu:
                return lu, ac
            if target in self.landuse:
                return lu | {target}, ac
            g = target[3:]
            own = {g} if self._needs_landuse(g) else set()
            return lu | own, ac | {g}

        for v in self.landuse:
            yield lu ^ {v}, ac, inter
        for g in self.acdc:
            if g in ac:
                yield lu, ac - {g}, inter
            else:
                yield (*with_main(f"AS_{g}"), inter)
        for pair in spec.interactions:
            yield lu, ac, inter - {pair}
        targets = [DIST, *self.landuse]
        for g in self.acdc:
            targets += [f"AC_{g}", f"AS_{g}"]
        full = len(inter) >= self.max_interactions
        for z in self.individual:
            for target in targets:
                if (z, target) in inter:
                    continue
                mains = with_main(target)
                if not full:
                    yield (*mains, inter | {(z, target)})
                    continue
                for old in spec.interactions:  # no room: swap a term
                    yield (*mains, (inter - {old}) | {(z, target)})

    def _random_moves(self, spec):
        random = dict(spec.random)
        for name in random:
            yield {n: d for n, d in random.items() if n != name}, spec.correlated
        for name in self._random_pool(spec):
            for dist in self.random_distributions:
                if random.get(name) != dist:
                    yield {**random, name: dist}, spec.correlated
        if len(random) >= 2 and (self.include_correlated or spec.correlated):
            yield random, not spec.correlated

    def neighbours(self, spec: BIACDCSpec, include_mixed: bool = False,
                   structural: bool = True) -> list[BIACDCSpec]:
        """Specifications one change away from ``spec`` within the limits.

        A change adds or drops a land use, an AC/AS pair or an interaction. A
        term whose main effect is missing brings it along, so a land use that
        matters only to some travellers can still be found. With
        ``include_mixed`` a change may also make a coefficient random, change
        its distribution, fix it, or switch correlation.
        """
        moves = []
        if structural:
            moves += [
                self._build(lu, ac, inter, spec.random, spec.correlated)
                for lu, ac, inter in self._structural_moves(spec)
            ]
        if include_mixed:
            moves += [
                self._build(spec.landuse, spec.acdc, spec.interactions, rnd, cor)
                for rnd, cor in self._random_moves(spec)
            ]
        unique = {}
        for move in moves:
            if self.within_limits(move) and move.key() != spec.key():
                unique.setdefault(move.key(), move)
        return list(unique.values())

    def starts(self) -> list[BIACDCSpec]:
        """Smallest and largest main-effects models, to search from both ends."""
        full = self._build(self.landuse, self.acdc, (), {}, False)
        starts = [BIACDCSpec()]
        if self.within_limits(full) and full.key() != starts[0].key():
            starts.append(full)
        return starts

    @staticmethod
    def to_config(base, spec: BIACDCSpec, name: str):
        """Experiment configuration that estimates ``spec`` with ``base`` settings."""
        return replace(
            base, name=name,
            model_family="bi_acdc_mxl" if spec.random else "bi_acdc_cl",
            landuse_variables=spec.landuse, acdc_variables=spec.acdc,
            interactions=spec.interactions,
            random_coefficients=dict(spec.random),
            include_distance=spec.include_distance,
            correlated_random_coefficients=spec.correlated,
            panel_integration=base.panel_integration and bool(spec.random),
        )
