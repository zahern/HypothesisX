"""Adaptive sampled-alternative estimators for destination choice.

The module accepts a long choice-set frame. Each case owns its alternatives and
likelihood denominators are evaluated only within that case. A dense universal
zone-by-case denominator is never built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import re
from typing import Iterable, Mapping, Sequence
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from collections import deque


try:
    from numba import njit, prange
    _NUMBA_OK = True
except Exception:  # pragma: no cover - numba simply absent
    _NUMBA_OK = False

    def njit(*args, **kwargs):
        """No-op stand-in for ``@njit`` and ``@njit(...)`` both."""
        if args and callable(args[0]):
            return args[0]
        return lambda func: func

    prange = range


@njit(cache=True, parallel=True)
def _choice_case_ll_nb(beta, x, valid, off, chosen_col):
    """Per-case log-likelihood contributions, compiled.

    One entry per case; the caller sums them with numpy.  Writing per-case
    values and reducing outside is deliberate: a float accumulator shared
    across ``prange`` iterations makes numba's parallel type inference fail
    with "unexpected cycle in lookup()" on this build, whereas a per-case
    output array parallelises cleanly.  ``valid`` skips padded slots so one
    compile serves any ragged shape.
    """
    n = x.shape[0]
    out = np.zeros(n)
    for i in prange(n):
        m = -np.inf
        for a in range(x.shape[1]):
            if valid[i, a]:
                v = off[i, a]
                for p in range(x.shape[2]):
                    v += x[i, a, p] * beta[p]
                if v > m:
                    m = v
        if not np.isfinite(m):
            continue
        s = 0.0
        for a in range(x.shape[1]):
            if valid[i, a]:
                v = off[i, a]
                for p in range(x.shape[2]):
                    v += x[i, a, p] * beta[p]
                s += np.exp(v - m)
        logden = m + np.log(s)
        c = chosen_col[i]
        u_chosen = off[i, c]
        for p in range(x.shape[2]):
            u_chosen += x[i, c, p] * beta[p]
        out[i] = u_chosen - logden
    return out


@njit(cache=True, parallel=True)
def _choice_case_grad_nb(beta, x, valid, off, chosen_col, chosen_x):
    """Per-case gradient contributions ``w_i * (x_chosen - E_p[x])``, compiled.

    Shape (n_cases, d); the caller contracts with the weights.  Same
    per-case-output pattern as :func:`_choice_case_ll_nb` for the same
    typing reason.
    """
    n, d = x.shape[0], x.shape[2]
    out = np.zeros((n, d))
    for i in prange(n):
        m = -np.inf
        for a in range(x.shape[1]):
            if valid[i, a]:
                v = off[i, a]
                for p in range(d):
                    v += x[i, a, p] * beta[p]
                if v > m:
                    m = v
        if not np.isfinite(m):
            continue
        s = 0.0
        for a in range(x.shape[1]):
            if valid[i, a]:
                v = off[i, a]
                for p in range(d):
                    v += x[i, a, p] * beta[p]
                s += np.exp(v - m)
        logden = m + np.log(s)
        for p in range(d):
            acc = 0.0
            for a in range(x.shape[1]):
                if valid[i, a]:
                    v = off[i, a]
                    for q in range(d):
                        v += x[i, a, q] * beta[q]
                    acc += np.exp(v - logden) * x[i, a, p]
            out[i, p] = chosen_x[i, p] - acc
    return out


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def effective_sample_size(values: np.ndarray) -> float:
    """Return the initial-positive-sequence autocorrelation ESS."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("ESS expects a one-dimensional chain")
    n = len(x)
    if n < 3 or not np.isfinite(x).all() or np.var(x) <= 1e-15:
        return float(n)
    centered = x - x.mean()
    variance = float(np.dot(centered, centered) / n)
    if variance <= 1e-15:
        return float(n)
    ac_sum = 0.0
    for lag in range(1, n - 1):
        rho = float(np.dot(centered[:-lag], centered[lag:]) / ((n - lag) * variance))
        if rho < 0.0:
            break
        ac_sum += rho
        if ac_sum > n:
            break
    return float(np.clip(n / (1.0 + 2.0 * ac_sum), 1.0, n))


def split_rhat(chains: np.ndarray) -> np.ndarray:
    """Compute split R-hat for ``(chains, draws, parameters)`` samples."""
    x = np.asarray(chains, dtype=float)
    if x.ndim == 2:
        x = x[None, ...]
    if x.ndim != 3:
        raise ValueError("R-hat expects (chains, draws, parameters)")
    n_chain, n_draw, n_param = x.shape
    if n_chain < 2 or n_draw < 4:
        return np.full(n_param, np.nan)
    half = n_draw // 2
    split = np.concatenate((x[:, :half, :], x[:, -half:, :]), axis=0)
    n_split, n_each, _ = split.shape
    means = split.mean(axis=1)
    variances = split.var(axis=1, ddof=1)
    between = n_each * means.var(axis=0, ddof=1)
    within = variances.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.sqrt((within * (n_each - 1.0) / n_each + between / n_each) / within)
    return np.where(np.isfinite(result), result, np.nan)


def r_hat(chains: np.ndarray) -> np.ndarray:
    """Compatibility alias for :func:`split_rhat`."""
    return split_rhat(chains)


def chain_diagnostics(samples: np.ndarray, chains: np.ndarray | None = None) -> dict:
    """Return ESS and, when supplied, split R-hat diagnostics."""
    x = np.asarray(samples, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    ess = np.array([effective_sample_size(x[:, j]) for j in range(x.shape[1])])
    result = {"ess": ess, "ess_min": float(np.min(ess)) if len(ess) else 0.0}
    if chains is not None:
        values = split_rhat(chains)
        result["r_hat"] = values
        result["r_hat_max"] = float(np.nanmax(values)) if np.isfinite(values).any() else float("nan")
    return result


# ---------------------------------------------------------------------------
# Explicit adaptive random-walk proposals
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Identification / information-matrix diagnostics
# ---------------------------------------------------------------------------


@dataclass
class IdentificationReport:
    """Weak-identification report for a sampled choice-set design.

    Eigen-decomposition of the *scaled* information matrix (unit diagonal, a
    correlation-like matrix) so feature-scale differences do not masquerade as
    structural collinearity.  ``weak_directions`` lists every direction whose
    scaled eigenvalue is below ``tol`` together with the feature loadings on
    it; a direction with no information means the likelihood is flat along it
    and the coefficients are not identified.
    """

    condition_number: float
    eigenvalues: np.ndarray
    suggested_drop: tuple[str, ...] = ()
    weak_directions: tuple[dict, ...] = ()
    # Features that do not vary within a case.  In a conditional logit such a
    # column is a case-level constant and cancels from the probability, so it
    # is unidentified whatever the information matrix looks like -- see the
    # constant-column pass in identify_weak_features.
    constant_features: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "condition_number": float(self.condition_number),
            "eigenvalues": [float(v) for v in np.asarray(self.eigenvalues).ravel()],
            "suggested_drop": list(self.suggested_drop),
            "constant_features": list(self.constant_features),
            "weak_directions": [
                {
                    "eigenvalue": float(d["eigenvalue"]),
                    "loadings": {k: float(v) for k, v in d["loadings"].items()},
                }
                for d in self.weak_directions
            ],
        }


def identify_weak_features(
    data,
    feature_cols: Sequence[str] | None = None,
    *,
    beta: np.ndarray | Mapping | None = None,
    tol: float = 1e-8,
    loading_threshold: float = 0.5,
    case_col: str = "case_id",
    alt_col: str = "alt_id",
    chosen_col: str = "chosen",
    offset_col: str = "log_correction",
    max_drop: int | None = None,
    protected: Sequence[str] = (),
    constant_tol: float = 1e-10,
) -> IdentificationReport:
    """Find structurally weak directions in a long choice-set frame.

    Mirrors larch's overspecification check (``larch/model/troubleshooting.py``,
    ``possible_overspec.py``) for the sampled MNL used here: eigendecompose the
    scaled exact information matrix at ``beta`` (zeros when omitted) and return
    one feature per near-null direction as ``suggested_drop``.

    A separate pass catches features that are CONSTANT WITHIN A CASE.  Those are
    case-level constants in a conditional logit -- they cancel from the
    probability -- so the estimator leaves them at the ridge (coefficient ~0)
    however much the column varies across cases.  The eigen test cannot see
    them: it rescales by ``sqrt(diag(info))``, and for such a column that
    diagonal is its own numerical residue, so the column reports a unit
    "self-correlation" and no weak direction.  The share of a feature's
    variation that lies within cases is the direct test, and any feature below
    ``constant_tol`` of it is reported in ``constant_features``.
    """
    frame = data if isinstance(data, ChoiceSetFrame) else ChoiceSetFrame.from_long(
        data, feature_cols, case_col=case_col, alt_col=alt_col,
        chosen_col=chosen_col, offset_col=offset_col)
    names = list(frame.feature_names)
    if beta is None:
        beta_vec = np.zeros(frame.dimension)
    elif isinstance(beta, Mapping):
        beta_vec = np.array([float(beta.get(n, 0.0)) for n in names])
    else:
        beta_vec = np.asarray(beta, dtype=float).reshape(-1)
    info, _, _ = frame.information(beta_vec)
    protected_set = {str(p) for p in (protected or ())}
    drops: list[str] = []
    directions: list[dict] = []

    # ── Case-constant columns (before the eigen pass) ──────────────────────
    # Within-case variation is the only variation a conditional logit can use.
    # A column without it is unidentified whatever the information matrix says
    # -- and what it says is numerical noise: the row is a difference of two
    # ~equal quantities, so its diagonal is a residue and the scaled matrix
    # picks up huge NEGATIVE eigenvalues that then masquerade as weak
    # directions.  Identify the constant columns first and run the eigen pass on
    # the remaining submatrix, so those artifacts cannot produce a drop list
    # (and cannot displace the real loaders by already-claimed names).
    d = frame.dimension
    s1 = np.zeros(d)
    s2 = np.zeros(d)
    within_ss = np.zeros(d)
    n_rows = 0
    for x in frame.x:
        xi = np.asarray(x, dtype=float)
        if xi.ndim != 2 or xi.shape[0] < 2:
            continue
        s1 += xi.sum(axis=0)
        s2 += (xi * xi).sum(axis=0)
        n_rows += xi.shape[0]
        within_ss += ((xi - xi.mean(axis=0)) ** 2).sum(axis=0)
    total_ss = np.clip(s2 - (s1 * s1) / max(n_rows, 1), 0.0, None)
    share = np.divide(within_ss, total_ss,
                      out=np.zeros(d), where=total_ss > 0)
    # ``where=total_ss > 0`` leaves the share at 0 for a column with no variance
    # at all, which is equally unidentified, so one test covers both.
    constant_mask = share <= float(constant_tol)
    constant = [names[j] for j in np.flatnonzero(constant_mask)
                if names[j] not in protected_set]
    for name in constant:
        directions.append({"eigenvalue": 0.0, "loadings": {name: 1.0}})
    drops.extend(constant)

    keep = np.flatnonzero(~constant_mask)
    keep_names = [names[j] for j in keep]
    sub = info[np.ix_(keep, keep)]
    diag = np.clip(np.diag(sub), 1e-300, None)
    scale = np.sqrt(diag)
    scaled = sub / np.outer(scale, scale)
    evals, evecs = np.linalg.eigh(0.5 * (scaled + scaled.T))
    condition = float(evals[-1] / max(evals[0], 1e-300)) if evals.size else float("nan")
    weak = np.flatnonzero(evals < float(tol))

    for idx in weak:
        # Unscale the direction: v_j = evec_j / sqrt(info_jj).
        v = evecs[:, idx] / scale
        v = v / (np.linalg.norm(v) + 1e-300)
        order = np.argsort(-np.abs(v))
        top = {keep_names[j]: float(v[j]) for j in order[: min(8, len(order))]}
        directions.append({"eigenvalue": float(evals[idx]), "loadings": top})
        # Never drop user-protected features (e.g. explicitly requested
        # behavioural interactions); fall through to the next-largest loader.
        j = next((int(k) for k in order
                  if keep_names[int(k)] not in protected_set), None)
        if j is None:
            continue
        if abs(v[j]) >= float(loading_threshold) and keep_names[j] not in drops:
            drops.append(keep_names[j])
    if max_drop is not None and len(drops) > int(max_drop):
        drops = drops[: int(max_drop)]
    return IdentificationReport(
        condition_number=condition, eigenvalues=evals,
        suggested_drop=tuple(drops), weak_directions=tuple(directions),
        constant_features=tuple(constant))


class GaussianRandomWalkProposal:
    """Haario adaptive Gaussian random walk with symmetric Hastings ratio."""

    symmetric = True

    def __init__(
        self,
        dimension: int,
        scale: float | None = None,
        eps: float = 1e-6,
        burn_in: int = 100,
        initial_cov: np.ndarray | None = None,
        seed: int | None = None,
        min_adapt_samples: int | None = None,
    ) -> None:
        self.dimension = int(dimension)
        if self.dimension < 1:
            raise ValueError("dimension must be positive")
        self.scale = float(scale) if scale is not None else 2.38 ** 2 / self.dimension
        self.eps = float(eps)
        self.burn_in = max(0, int(burn_in))
        # Do not switch to the empirical covariance until enough POST-burn-in
        # draws exist.  Switching immediately after burn-in let a frozen chain
        # (near-zero acceptance, m2~0) collapse its own proposal and never
        # recover - the 0.0008-acceptance full-spec MH failures.
        self.min_adapt_samples = (max(10, self.dimension)
                                  if min_adapt_samples is None
                                  else max(0, int(min_adapt_samples)))
        self.rng = np.random.default_rng(seed)
        self.n_observed = 0
        self.mean = np.zeros(self.dimension, dtype=float)
        self.m2 = np.zeros((self.dimension, self.dimension), dtype=float)
        self.initial_cov = (
            np.asarray(initial_cov, dtype=float).copy()
            if initial_cov is not None else np.eye(self.dimension, dtype=float)
        )
        if self.initial_cov.shape != (self.dimension, self.dimension):
            raise ValueError("initial_cov has the wrong shape")

    @property
    def covariance(self) -> np.ndarray:
        if self.n_observed < 2 or self.n_observed <= self.burn_in + self.min_adapt_samples:
            cov = self.initial_cov
        else:
            cov = self.m2 / max(self.n_observed - self.burn_in - 1, 1)
        cov = 0.5 * np.asarray(cov, dtype=float) + 0.5 * np.asarray(cov, dtype=float).T
        return self.scale * (cov + self.eps * np.eye(self.dimension))

    def propose(self, current: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        current = np.asarray(current, dtype=float)
        if current.shape != (self.dimension,):
            raise ValueError("current has the wrong shape")
        generator = rng or self.rng
        try:
            step = generator.multivariate_normal(np.zeros(self.dimension), self.covariance)
        except (ValueError, np.linalg.LinAlgError):
            step = generator.normal(size=self.dimension) * np.sqrt(np.maximum(np.diag(self.covariance), self.eps))
        return current + step

    def update(self, value: np.ndarray) -> None:
        """Update recursive moments only after the burn-in period."""
        value = np.asarray(value, dtype=float)
        if value.shape != (self.dimension,):
            raise ValueError("value has the wrong shape")
        self.n_observed += 1
        if self.n_observed <= self.burn_in:
            return
        count = self.n_observed - self.burn_in
        delta = value - self.mean
        self.mean += delta / count
        self.m2 += np.outer(delta, value - self.mean)

    observe = update


class PreconditionedRandomWalkProposal:
    """Fixed-covariance RWMH with Robbins-Monro step-size adaptation.

    This is the SearchLibrium analogue of larch's optimizer design: larch
    fixes curvature at the optimum (inverse Hessian / BHHH in
    ``larch/optimize.py``, ``optimization.py::propose_direction``) and adapts
    only a scalar step, rather than re-estimating a full covariance from a
    short walk.  Supply ``covariance`` = inverse posterior curvature (e.g.
    from :meth:`ChoiceSetFrame.information` plus the prior precision); the
    proposal is ``N(x, exp(2*log_scale) * scale * covariance)`` and
    ``log_scale`` is adapted toward ``target_accept`` (0.234 is optimal for
    RWMH) during burn-in, then frozen.
    """

    symmetric = True

    def __init__(
        self,
        dimension: int,
        covariance: np.ndarray | None = None,
        scale: float | None = None,
        eps: float = 1e-8,
        burn_in: int = 0,
        seed: int | None = None,
        target_accept: float = 0.234,
        adapt_scale: bool = True,
        adapt_rate: float = 0.6,
    ) -> None:
        self.dimension = int(dimension)
        if self.dimension < 1:
            raise ValueError("dimension must be positive")
        cov = (np.eye(self.dimension, dtype=float) if covariance is None
               else np.asarray(covariance, dtype=float).copy())
        if cov.shape != (self.dimension, self.dimension):
            raise ValueError("covariance has the wrong shape")
        cov = 0.5 * (cov + cov.T) + float(eps) * np.eye(self.dimension)
        self._chol = np.linalg.cholesky(cov)
        self.scale = float(scale) if scale is not None else 2.38 ** 2 / self.dimension
        self.burn_in = max(0, int(burn_in))
        self.target_accept = float(target_accept)
        self.adapt_scale = bool(adapt_scale)
        self.adapt_rate = float(adapt_rate)
        self.log_scale = 0.0
        self.n_observed = 0
        self.rng = np.random.default_rng(seed)
        # Appended once per MCMC step; the running rate is tracked separately
        # via n_observed, so only a recent window needs retaining.
        self.acceptance_history: deque = deque(maxlen=4096)

    @property
    def covariance(self) -> np.ndarray:
        return (self.scale * np.exp(2.0 * self.log_scale)
                * (self._chol @ self._chol.T))

    def propose(self, current: np.ndarray,
                rng: np.random.Generator | None = None) -> np.ndarray:
        current = np.asarray(current, dtype=float)
        if current.shape != (self.dimension,):
            raise ValueError("current has the wrong shape")
        generator = rng or self.rng
        step = (self._chol
                @ generator.standard_normal(self.dimension))
        return current + np.exp(self.log_scale) * np.sqrt(self.scale) * step

    def observe_acceptance(self, accepted) -> None:
        """Robbins-Monro log-scale adaptation during burn-in, then freeze."""
        flag = int(bool(accepted))
        self.n_observed += 1
        self.acceptance_history.append(flag)
        if self.adapt_scale and self.n_observed <= max(self.burn_in, 1):
            gamma = self.adapt_rate / np.sqrt(self.n_observed)
            self.log_scale += gamma * (flag - self.target_accept)

    def update(self, value: np.ndarray) -> None:
        # Fixed curvature: nothing to update from the walk.
        return None

    observe = update


class BlockRandomWalkProposal:
    """Independent adaptive Gaussian random walks for named parameter blocks."""

    symmetric = True

    def __init__(self, blocks: Mapping[str, Sequence[int]], dimension: int | None = None, **kwargs) -> None:
        self.blocks = {str(name): np.asarray(indices, dtype=int) for name, indices in blocks.items()}
        if not self.blocks or any(not len(indices) for indices in self.blocks.values()):
            raise ValueError("blocks must contain non-empty index sequences")
        inferred = max(int(indices.max()) for indices in self.blocks.values()) + 1
        self.dimension = int(dimension if dimension is not None else inferred)
        self.proposals = {
            name: GaussianRandomWalkProposal(len(indices), **kwargs)
            for name, indices in self.blocks.items()
        }

    def propose(self, current: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        out = np.asarray(current, dtype=float).copy()
        for name, indices in self.blocks.items():
            out[indices] = self.proposals[name].propose(out[indices], rng=rng)
        return out

    def update(self, value: np.ndarray) -> None:
        value = np.asarray(value, dtype=float)
        for name, indices in self.blocks.items():
            self.proposals[name].update(value[indices])

    observe = update


# ---------------------------------------------------------------------------
# HHTS competing prior
# ---------------------------------------------------------------------------


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.environ.get(name, "")).strip())
    except (TypeError, ValueError):
        return default


class HHTSCompetingPrior:
    """Dirichlet-smoothed HHTS shares blended with current utilities."""

    def __init__(
        self,
        shares: Mapping[object, Mapping[object, float]] | Mapping[object, float] | None = None,
        smoothing: float = 0.5,
        alpha: float = 0.7,
        temperature: float = 1.0,
        target_ess: float = 0.35,
        adaptation_rate: float = 0.15,
        min_alpha: float = 0.05,
        max_alpha: float = 0.95,
        min_temperature: float = 0.15,
        max_temperature: float = 8.0,
        max_history: int | None = None,
        record_history: bool = True,
    ) -> None:
        raw = shares or {}
        if raw and all(not isinstance(value, Mapping) for value in raw.values()):
            raw = {"default": raw}
        self.shares = {str(key): {zone: float(value) for zone, value in values.items()}
                       for key, values in raw.items()}
        self.smoothing = max(float(smoothing), 1e-12)
        self.alpha = float(np.clip(alpha, min_alpha, max_alpha))
        self.temperature = float(np.clip(temperature, min_temperature, max_temperature))
        self.target_ess = float(target_ess)
        self.adaptation_rate = float(adaptation_rate)
        self.min_alpha, self.max_alpha = float(min_alpha), float(max_alpha)
        self.min_temperature, self.max_temperature = float(min_temperature), float(max_temperature)
        # adapt_to_denominator_ess runs once per CHOICE CASE per Gibbs
        # iteration, so an unbounded list here grew by n_cases x outer
        # iterations (millions of dicts on the 13k-case datasets). Only the
        # most recent entry is ever read, so keep a bounded window
        # (SL_HHTS_MAX_HISTORY, default 4096; 0 disables recording).
        if max_history is None:
            max_history = _env_int("SL_HHTS_MAX_HISTORY", 4096)
        self.max_history = max(0, int(max_history))
        self.record_history = bool(record_history) and self.max_history > 0
        self.history_maxlen: int = self.max_history or 1
        self.history: deque = deque(maxlen=self.history_maxlen)

    @classmethod
    def from_hhts(
        cls,
        hhts: pd.DataFrame,
        segment: str | None = None,
        segment_col: str = "segment",
        zone_col: str = "DTAZ",
        weight_col: str | None = "weight",
        **kwargs,
    ) -> "HHTSCompetingPrior":
        if hhts is None or len(hhts) == 0:
            return cls(**kwargs)
        frame = hhts.copy()
        if segment is not None and segment_col in frame.columns:
            frame = frame[frame[segment_col].astype(str).str.lower() == str(segment).lower()]
        if zone_col not in frame.columns:
            raise KeyError(f"HHTS frame is missing '{zone_col}'")
        frame[zone_col] = pd.to_numeric(frame[zone_col], errors="coerce")
        frame = frame.dropna(subset=[zone_col])
        frame[zone_col] = frame[zone_col].astype(int)
        count = (pd.to_numeric(frame[weight_col], errors="coerce").fillna(1.0).clip(lower=0.0)
                 if weight_col and weight_col in frame.columns else pd.Series(1.0, index=frame.index))
        grouped = frame.assign(_w=count).groupby(zone_col, observed=True)['_w'].sum()
        return cls({str(segment or "default"): grouped.to_dict()}, **kwargs)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, alt_col: str = "alt_id",
                   choice_col: str = "chosen", **kwargs) -> "HHTSCompetingPrior":
        chosen = frame.loc[frame[choice_col].astype(bool), alt_col]
        counts = chosen.value_counts().to_dict()
        return cls({"default": counts}, **kwargs)

    def probabilities(self, zones: Sequence[object], utilities: np.ndarray | None = None,
                      segment: str | None = None, adapt: bool = True) -> np.ndarray:
        zones = list(zones)
        if not zones:
            raise ValueError("zones must not be empty")
        counts = self.shares.get(str(segment or "default"), self.shares.get("default", {}))
        count_vec = np.array([max(float(counts.get(zone, counts.get(str(zone), 0.0))), 0.0)
                              for zone in zones], dtype=float)
        empirical = (count_vec + self.smoothing) / (count_vec.sum() + self.smoothing * len(zones))
        if utilities is None:
            q = empirical
        else:
            utility = np.nan_to_num(np.asarray(utilities, dtype=float), nan=0.0, posinf=50.0, neginf=-50.0)
            scaled = utility / self.temperature
            utility_prob = np.exp(scaled - logsumexp(scaled))
            q = self.alpha * empirical + (1.0 - self.alpha) * utility_prob
        q = np.maximum(q, np.finfo(float).tiny)
        q /= q.sum()
        if adapt:
            self.adapt_to_denominator_ess(q)
        return q

    def adapt_to_denominator_ess(self, probabilities: np.ndarray) -> float:
        q = np.asarray(probabilities, dtype=float)
        ess = float(1.0 / np.sum(np.square(q)))
        target = self.target_ess * len(q) if 0.0 < self.target_ess <= 1.0 else self.target_ess
        error = float(np.clip((target - ess) / max(target, 1e-12), -1.0, 1.0))
        self.alpha = float(np.clip(self.alpha + self.adaptation_rate * error, self.min_alpha, self.max_alpha))
        self.temperature = float(np.clip(self.temperature * np.exp(self.adaptation_rate * error),
                                         self.min_temperature, self.max_temperature))
        if self.record_history:
            self.history.append({"denominator_ess": ess, "alpha": self.alpha, "temperature": self.temperature})
        return ess

    def sample_choice_sets(self, observations: pd.DataFrame, zone_ids: Sequence[object],
                           sample_size: int, segment: str | None = None,
                           chosen_col: str = "DTAZ", case_col: str = "ptour_id",
                           utility_col: str | None = None,
                           rng: np.random.Generator | None = None) -> pd.DataFrame:
        """Sample each case and emit McFadden corrections from the actual q."""
        if int(sample_size) < 2:
            raise ValueError("sample_size must be at least two")
        if rng is None:
            # A private unseeded stream made the sample impossible to replay.
            raise ValueError(
                "sample_choice_sets needs an explicit random source: pass "
                "rng=<numpy Generator>, e.g. np.random.default_rng(seed)"
            )
        generator = rng
        rows = []
        for _, observation in observations.iterrows():
            chosen = observation[chosen_col]
            candidates = list(zone_ids)
            if chosen not in candidates:
                candidates.append(chosen)
            utility = None if utility_col is None else np.full(len(candidates), float(observation[utility_col]))
            q = self.probabilities(candidates, utility, segment=segment)
            chosen_idx = candidates.index(chosen)
            remaining = [index for index in range(len(candidates)) if index != chosen_idx]
            take = min(int(sample_size) - 1, len(remaining))
            picked = generator.choice(remaining, size=take, replace=False, p=q[remaining] / q[remaining].sum()) if take else []
            selected = [chosen_idx, *[int(index) for index in np.asarray(picked).ravel()]]
            for index in selected:
                rows.append({case_col: observation[case_col], "alt_zone": candidates[index],
                             "sampling_prob": float(q[index]),
                             "log_correction": float(-np.log(q[index]))})
        result = pd.DataFrame(rows)
        result.attrs["universal_denominator"] = False
        result.attrs["proposal"] = "hhts_utility_mixture"
        return result


# ---------------------------------------------------------------------------
# Long-format likelihood and estimators
# ---------------------------------------------------------------------------


@dataclass
class ChoiceSetFrame:
    x: tuple[np.ndarray, ...]
    chosen: tuple[int, ...]
    offsets: tuple[np.ndarray, ...]
    case_ids: tuple[object, ...]
    alt_ids: tuple[np.ndarray, ...]
    feature_names: tuple[str, ...]
    weights: tuple[float, ...]

    @property
    def n_cases(self) -> int:
        return len(self.x)

    @property
    def dimension(self) -> int:
        return int(self.x[0].shape[1]) if self.x else 0

    @property
    def max_alternatives(self) -> int:
        return max((len(values) for values in self.x), default=0)

    @classmethod
    def from_long(cls, data: pd.DataFrame, feature_cols: Sequence[str],
                  case_col: str = "case_id", alt_col: str = "alt_id",
                  chosen_col: str = "chosen", offset_col: str = "log_correction",
                  q_col: str | None = None, weight_col: str | None = None) -> "ChoiceSetFrame":
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise ValueError("a non-empty long-format DataFrame is required")
        if bool(data.attrs.get("universal_denominator", False)):
            raise AssertionError("universal denominator frames are forbidden")
        missing = [column for column in [case_col, alt_col, *feature_cols] if column not in data.columns]
        if missing:
            raise KeyError(f"choice-set frame is missing columns: {missing}")
        if chosen_col not in data.columns:
            raise KeyError(f"choice-set frame needs '{chosen_col}'")
        frame = data.copy()
        if offset_col not in frame.columns and q_col is None:
            frame[offset_col] = 0.0
        elif offset_col not in frame.columns:
            q = pd.to_numeric(frame[q_col], errors="coerce")
            if (q <= 0).any() or not np.isfinite(q).all():
                raise ValueError("sampling probabilities must be finite and positive")
            frame[offset_col] = -np.log(q)
        frame[offset_col] = pd.to_numeric(frame[offset_col], errors="coerce").fillna(0.0)
        frame[chosen_col] = frame[chosen_col].astype(bool)
        xs, chosen, offsets, ids, alts, weights = [], [], [], [], [], []
        for case_id, group in frame.groupby(case_col, sort=False, observed=True):
            group = group.reset_index(drop=True)
            selected = group[chosen_col].to_numpy()
            if selected.sum() != 1:
                raise ValueError(f"case {case_id!r} must have exactly one chosen alternative")
            if len(group) < 2:
                raise ValueError(f"case {case_id!r} has fewer than two alternatives")
            values = group.loc[:, feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite utility feature in case {case_id!r}")
            xs.append(values)
            chosen.append(int(np.flatnonzero(selected)[0]))
            offsets.append(group[offset_col].to_numpy(float))
            ids.append(case_id)
            alts.append(group[alt_col].to_numpy(copy=True))
            weights.append(float(pd.to_numeric(group[weight_col], errors="coerce").fillna(1.0).iloc[0])
                           if weight_col and weight_col in group.columns else 1.0)
        return cls(tuple(xs), tuple(chosen), tuple(offsets), tuple(ids), tuple(alts),
                   tuple(str(column) for column in feature_cols), tuple(weights))

    # -- vectorised evaluation -------------------------------------------------
    # The per-case Python loop below dominated the destination MH walltime
    # (7h46m on QLD: 6909-13175 cases x 2000 draws).  Cases are ragged, so we
    # lazily pack them once into a padded (n_cases, max_alts, d) stack plus a
    # validity mask and evaluate every case in a handful of BLAS calls.  The
    # cache is built on first use and keyed on shape + object identity, so the
    # numbers are bit-identical to the loop; only the evaluation order changes.
    # -- backend selection ----------------------------------------------------
    # NumPy is the default and is already ~50x faster than the original Python
    # per-case loop.  JAX is opt-in (SEARCHLIBRIUM_MH_BACKEND=jax) and mainly
    # buys GPU offload and jit-compiled repeated evaluation for very large
    # frames; at QLD sizes (13k cases x 20 alts x 5 features) NumPy BLAS is
    # already at memory bandwidth, so jax is usually NOT faster here.  Kept
    # because it is the only path that scales when n_cases x max_alts grows by
    # orders of magnitude, and because it enables grad-based samplers later.
    BACKEND = os.environ.get("SEARCHLIBRIUM_MH_BACKEND", "numpy").strip().lower()

    @staticmethod
    def _jax_modules():
        """Return (jnp, jitted evaluate) or (None, None) if jax is unavailable."""
        if not getattr(ChoiceSetFrame, "_jax_cache_ready", False):
            ChoiceSetFrame._jax_cache = (None, None)
            ChoiceSetFrame._jax_cache_ready = True
            try:
                from .jax_utils import ensure_jax_environment

                if not ensure_jax_environment():
                    return None, None
                import jax
                import jax.numpy as jnp

                ChoiceSetFrame._jax_cache = (jnp, jax)
            except Exception as exc:  # noqa: BLE001
                logger.debug("ChoiceSetFrame: jax backend unavailable (%r)", exc)
                ChoiceSetFrame._jax_cache = (None, None)
        return ChoiceSetFrame._jax_cache

    def _packed(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cache = getattr(self, "_packed_cache", None)
        key = (self.n_cases, self.dimension, self.max_alternatives, self.BACKEND)
        if cache is not None and cache[0] == key:
            return cache[1]
        n, d = self.n_cases, self.dimension
        k = self.max_alternatives
        if n == 0 or d == 0:
            empty = np.zeros((0, 0, 0))
            self._packed_cache = (key, (empty, empty, empty, empty, empty))
            return self._packed_cache[1]
        stacked = np.zeros((n, k, d), dtype=float)
        mask = np.zeros((n, k), dtype=bool)
        offs = np.zeros((n, k), dtype=float)
        chosen_utility = np.zeros((n, d), dtype=float)
        weights = np.zeros(n, dtype=float)
        for i in range(n):
            block = np.asarray(self.x[i], dtype=float)
            m = block.shape[0]
            stacked[i, :m] = block
            mask[i, :m] = True
            offs[i, :m] = np.asarray(self.offsets[i], dtype=float)[:m]
            chosen = int(self.chosen[i])
            if chosen >= m:
                raise ValueError(
                    f"case {self.case_ids[i]!r} has chosen index {chosen} but only "
                    f"{m} alternatives")
            chosen_utility[i] = block[chosen]
            weights[i] = float(self.weights[i])
        packed = (stacked, mask, offs, chosen_utility, weights)
        self._packed_cache = (key, packed)
        return packed

    def _evaluate(self, beta: np.ndarray, indices: Iterable[int] | None,
                  want_gradient: bool):
        beta = np.asarray(beta, dtype=float)
        stacked, mask, offs, chosen_utility, weights = self._packed()
        n_cases = self.n_cases
        if indices is None:
            sel = np.arange(n_cases)
        else:
            sel = np.asarray(list(indices), dtype=int)
            if sel.size == 0:
                return 0.0, (np.zeros(self.dimension) if want_gradient else None)

        if self.BACKEND in ("jax", "numba"):
            if self.BACKEND == "numba":
                if _NUMBA_OK:
                    try:
                        return self._evaluate_numba(beta, sel, want_gradient)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "ChoiceSetFrame: numba evaluation failed (%r) - "
                            "falling back to numpy", exc)
                        self.BACKEND = "numpy"
                elif not getattr(ChoiceSetFrame, "_numba_warned", False):
                    ChoiceSetFrame._numba_warned = True
                    logger.warning(
                        "ChoiceSetFrame: SEARCHLIBRIUM_MH_BACKEND=numba but "
                        "numba is not installed - using numpy instead")
                    self.BACKEND = "numpy"
            else:
                jnp, jax = self._jax_modules()
                if jnp is not None:
                    try:
                        return self._evaluate_jax(jnp, jax, beta, sel, want_gradient)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "ChoiceSetFrame: jax evaluation failed (%r) - falling "
                            "back to numpy for the rest of this run", exc)
                        self.BACKEND = "numpy"

        x = stacked[sel]                                  # (n, k, d)
        valid = mask[sel]                                 # (n, k)
        w = weights[sel]                                  # (n,)
        off = offs[sel]                                   # (n, k)
        chosen_col = np.asarray(self.chosen, dtype=int)[sel]
        row_ix = np.arange(sel.size)

        utility = x @ beta + off                          # (n, k)
        masked = np.where(valid, utility, -np.inf)
        denominator = logsumexp(masked, axis=1)           # (n,)
        probability = np.where(valid, np.exp(masked - denominator[:, None]), 0.0)

        u_chosen = utility[row_ix, chosen_col]           # (n,)
        ll = float(np.sum(w * (u_chosen - denominator)))

        if not want_gradient:
            return ll, None
        # E[U_j] under the softmax, then the standard CLL gradient term.
        expected = np.einsum("na,nap->np", probability, x)          # (n, d)
        gradient = np.einsum("n,np->p", w, chosen_utility[sel] - expected)
        return ll, gradient

    def _evaluate_numba(self, beta, sel, want_gradient):
        """Compiled evaluation on the same padded arrays as the numpy path.

        Reuses ``_packed`` unchanged, so numba/numpy/jax all see identical
        inputs and the comparison is apples-to-apples.
        """
        stacked, mask, offs, chosen_utility, weights = self._packed()
        x = np.ascontiguousarray(stacked[sel])
        valid = np.ascontiguousarray(mask[sel])
        off = np.ascontiguousarray(offs[sel])
        chosen_col = np.ascontiguousarray(
            np.asarray(self.chosen, dtype=np.int64)[sel])
        chosen_x = np.ascontiguousarray(chosen_utility[sel])
        w = np.ascontiguousarray(weights[sel])
        beta64 = np.ascontiguousarray(np.asarray(beta, dtype=np.float64))
        per_case = _choice_case_ll_nb(beta64, x, valid, off, chosen_col)
        ll = float(np.sum(w * per_case))
        if not want_gradient:
            return ll, None
        per_grad = _choice_case_grad_nb(beta64, x, valid, off, chosen_col, chosen_x)
        gradient = np.einsum("n,np->p", w, per_grad)
        return ll, np.asarray(gradient, dtype=float)

    def _evaluate_jax(self, jnp, jax, beta, sel, want_gradient):
        """Same computation on the JAX backend.

        The padded arrays are transferred once and cached as device buffers;
        ``beta`` is the only thing crossing the boundary per call.  jax is
        created with x64 enabled (jax_utils.ensure_jax_environment) so the
        result matches the numpy path bit-for-bit rather than silently
        degrading to float32.
        """
        stacked, mask, offs, chosen_utility, weights = self._packed()
        cache = getattr(self, "_packed_device", None)
        if not isinstance(cache, dict):
            cache = {}
            self._packed_device = cache
        key = (int(sel.size), sel.tobytes())
        device = cache.get(key)
        if device is None:
            device = (jnp.asarray(stacked[sel]), jnp.asarray(mask[sel]),
                      jnp.asarray(offs[sel]), jnp.asarray(chosen_utility[sel]),
                      jnp.asarray(weights[sel]),
                      jnp.asarray(np.asarray(self.chosen, dtype=int)[sel]))
            cache[key] = device
        x, valid, off, chosen_x, w, chosen_col = device

        beta_j = jnp.asarray(beta, dtype=jnp.float64)
        utility = jnp.einsum("nap,p->na", x, beta_j) + off
        neg_inf = jnp.asarray(-np.inf, dtype=utility.dtype)
        masked = jnp.where(valid, utility, neg_inf)
        maximum = jnp.max(masked, axis=1, keepdims=True)
        # guard all -inf rows (cannot happen for a valid case, but keep it safe)
        maximum = jnp.where(jnp.isfinite(maximum), maximum, 0.0)
        denominator = jnp.squeeze(
            maximum + jnp.log(jnp.sum(jnp.exp(masked - maximum), axis=1, keepdims=True)),
            axis=1)
        probability = jnp.where(valid, jnp.exp(masked - denominator[:, None]), 0.0)
        row_ix = jnp.arange(sel.size)
        u_chosen = utility[row_ix, chosen_col]
        ll = float(jnp.sum(w * (u_chosen - denominator)))
        if not want_gradient:
            return ll, None
        expected = jnp.einsum("na,nap->np", probability, x)
        gradient = jnp.einsum("n,np->p", w, chosen_x - expected)
        return ll, np.asarray(gradient, dtype=float)

    def loglike_and_gradient(self, beta: np.ndarray, indices: Iterable[int] | None = None):
        ll, gradient = self._evaluate(beta, indices, want_gradient=True)
        return ll, gradient

    def information(self, beta: np.ndarray):
        """Exact observed information, gradient and BHHH/OPG at ``beta``.

        The MNL score for case n is ``x_chosen - E_p[x]``; the observed
        information is ``sum_n (E[xx'] - E[x]E[x]')`` and OPG is the outer
        product of the per-case scores.  These are the same curvature
        quantities larch exposes as ``jax_d2_loglike`` and uses in BHHH
        (``propose_direction`` solves ``BHHH direction = gradient``).
        """
        x, mask, offs, chosen_x, weights = self._packed()
        util = np.einsum("nap,p->na", x, beta) + offs
        util = np.where(mask, util, -np.inf)
        denominator = logsumexp(util, axis=1)
        p = np.where(mask, np.exp(util - denominator[:, None]), 0.0)
        ex = np.einsum("na,nap->np", p, x)
        n, k, d = x.shape
        info = np.zeros((d, d))
        w = np.asarray(weights, dtype=float)
        for i in range(n):
            xi = x[i, mask[i]]
            pi = p[i, mask[i]]
            ei = pi @ xi
            info += w[i] * ((xi * pi[:, None]).T @ xi - np.outer(ei, ei))
        gradient = np.einsum("n,np->p", w, chosen_x - ex)
        scores = (chosen_x - ex) * w[:, None]
        opg = scores.T @ scores
        return info, gradient, opg

    def casewise_loglike(self, beta: np.ndarray) -> np.ndarray:
        """Per-case log-likelihood contributions (offsets included).

        Used by the latent-class E-step: each class gets its own beta and the
        per-case values enter the responsibility update.
        """
        x, mask, offs, chosen_x, weights = self._packed()
        util = np.einsum("nap,p->na", x, beta) + offs
        util = np.where(mask, util, -np.inf)
        denominator = logsumexp(util, axis=1)
        row = np.arange(x.shape[0])
        chosen_col = np.asarray(self.chosen, dtype=int)
        return util[row, chosen_col] - denominator

    def loglike(self, beta: np.ndarray) -> float:
        # Value-only path: the MH accept/reject loop never uses the gradient,
        # so skip building it (it is the same cost as the log-likelihood).
        ll, _ = self._evaluate(beta, None, want_gradient=False)
        return ll


@dataclass
class ChoiceEstimate:
    method: str
    feature_names: tuple[str, ...]
    coef: np.ndarray
    std_err: np.ndarray
    loglike: float
    acceptance_rate: float = float("nan")
    diagnostics: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @property
    def coef_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in zip(self.feature_names, self.coef)}

    @property
    def std_err_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in zip(self.feature_names, self.std_err)}

    def as_dict(self) -> dict:
        return {"method": self.method, "coef": self.coef_dict,
                "std_err": self.std_err_dict, "loglike": float(self.loglike),
                "acceptance_rate": float(self.acceptance_rate),
                "diagnostics": self.diagnostics, "metadata": self.metadata}


ChoiceEstimateResult = ChoiceEstimate


def _normal_logprior(beta: np.ndarray, scale: float) -> float:
    return float(-0.5 * np.sum(np.square(beta / max(float(scale), 1e-12))))


def _opg_se(frame: ChoiceSetFrame, beta: np.ndarray) -> np.ndarray:
    scores = [frame.loglike_and_gradient(beta, [index])[1] for index in range(frame.n_cases)]
    if not scores:
        return np.full(len(beta), np.nan)
    information = np.asarray(scores).T @ np.asarray(scores)
    covariance = np.linalg.pinv(information + 1e-8 * np.eye(len(beta)))
    return np.sqrt(np.clip(np.diag(covariance), 0.0, None))


def _mh_estimate(frame: ChoiceSetFrame, seed: int, draws: int, burn_in: int,
                 initial: np.ndarray | None, prior_scale: float, proposal=None) -> ChoiceEstimate:
    rng = np.random.default_rng(seed)
    beta = np.zeros(frame.dimension) if initial is None else np.asarray(initial, dtype=float).copy()
    if beta.shape != (frame.dimension,):
        raise ValueError("initial has the wrong shape")
    prop = proposal or GaussianRandomWalkProposal(frame.dimension, burn_in=burn_in, seed=seed + 1)
    current = frame.loglike(beta) + _normal_logprior(beta, prior_scale)
    retained, accepted, accepted_retained = [], 0, 0
    total = max(0, int(burn_in)) + max(1, int(draws))
    for iteration in range(total):
        candidate = prop.propose(beta, rng=rng)
        candidate_score = frame.loglike(candidate) + _normal_logprior(candidate, prior_scale)
        accepted_flag = bool(np.log(rng.random()) < min(0.0, candidate_score - current))
        if accepted_flag:
            beta, current = candidate, candidate_score
            accepted += 1
        # PreconditionedRandomWalkProposal adapts its scalar step from the
        # accept/reject flag; moment-based proposals keep the value update.
        if hasattr(prop, "observe_acceptance"):
            prop.observe_acceptance(accepted_flag)
        else:
            prop.update(beta)
        if iteration >= burn_in:
            retained.append(beta.copy())
            if accepted_flag:
                accepted_retained += 1
    samples = np.asarray(retained, dtype=float)
    # Report the POSTERIOR MEAN of the retained draws, not the last chain state.
    # A single endpoint draw carries Monte-Carlo noise (e.g. c_logsum read 8.77
    # for work vs -3.17 for edu/nonmand on the same spec) and made the reported
    # LL the LL of one arbitrary draw.  The final draw is kept in metadata for
    # traceability.  std_err stays the posterior standard deviation.
    posterior_mean = samples.mean(axis=0) if len(samples) else beta
    std_err = samples.std(axis=0, ddof=1) if len(samples) > 1 else _opg_se(frame, beta)
    diagnostics = chain_diagnostics(samples)
    diagnostics["proposal_symmetric"] = bool(getattr(prop, "symmetric", False))
    diagnostics["burn_in"] = int(burn_in)
    diagnostics["acceptance_retained"] = accepted_retained / max(len(retained), 1)
    return ChoiceEstimate("mh", frame.feature_names, posterior_mean, std_err,
                          frame.loglike(posterior_mean),
                          accepted / max(total, 1), diagnostics,
                          {"n_cases": frame.n_cases, "max_alternatives": frame.max_alternatives,
                           "final_draw": beta.tolist()})


def _refresh_frame(frame: ChoiceSetFrame, beta: np.ndarray, prior: HHTSCompetingPrior,
                   sample_size: int, rng: np.random.Generator) -> ChoiceSetFrame:
    rows = []
    for index in range(frame.n_cases):
        alternatives = list(frame.alt_ids[index])
        probability = prior.probabilities(alternatives, frame.x[index] @ beta, adapt=True)
        chosen_index = frame.chosen[index]
        n = min(max(2, int(sample_size)), len(alternatives))
        rest = [value for value in range(len(alternatives)) if value != chosen_index]
        take = min(n - 1, len(rest))
        picked = rng.choice(rest, size=take, replace=False,
                            p=probability[rest] / probability[rest].sum()) if take else []
        selected = [chosen_index, *[int(value) for value in np.asarray(picked).ravel()]]
        inclusion = 1.0 - np.power(1.0 - probability, n)
        rows.append((frame.x[index][selected], frame.alt_ids[index][selected],
                     -np.log(np.maximum(inclusion[selected], np.finfo(float).tiny)),
                     frame.case_ids[index], frame.weights[index]))
    return ChoiceSetFrame(tuple(row[0] for row in rows), tuple(0 for _ in rows),
                          tuple(row[2] for row in rows), tuple(row[3] for row in rows),
                          tuple(row[1] for row in rows), frame.feature_names,
                          tuple(row[4] for row in rows))


def _gibbs_estimate(frame: ChoiceSetFrame, seed: int, draws: int, burn_in: int,
                    initial: np.ndarray | None, prior: HHTSCompetingPrior,
                    set_size: int, inner_steps: int, prior_scale: float) -> ChoiceEstimate:
    rng = np.random.default_rng(seed)
    beta = np.zeros(frame.dimension) if initial is None else np.asarray(initial, dtype=float).copy()
    proposal = GaussianRandomWalkProposal(frame.dimension, burn_in=max(10, burn_in // 2), seed=seed + 1)
    retained, accepted, ess_history = [], 0, []
    current_frame = frame
    total = max(0, int(burn_in)) + max(1, int(draws))
    for iteration in range(total):
        current_frame = _refresh_frame(frame, beta, prior, set_size, rng)
        if prior.history:
            ess_history.append(prior.history[-1]["denominator_ess"])
        current = current_frame.loglike(beta) + _normal_logprior(beta, prior_scale)
        for _ in range(max(1, int(inner_steps))):
            candidate = proposal.propose(beta, rng=rng)
            score = current_frame.loglike(candidate) + _normal_logprior(candidate, prior_scale)
            if np.log(rng.random()) < min(0.0, score - current):
                beta, current = candidate, score
                accepted += 1
            proposal.update(beta)
        if iteration >= burn_in:
            retained.append(beta.copy())
    samples = np.asarray(retained, dtype=float)
    # Same posterior-mean rule as _mh_estimate: the endpoint draw is noise.
    posterior_mean = samples.mean(axis=0) if len(samples) else beta
    std_err = samples.std(axis=0, ddof=1) if len(samples) > 1 else _opg_se(current_frame, beta)
    diagnostics = chain_diagnostics(samples)
    diagnostics.update({"set_ess": ess_history, "prior_alpha": prior.alpha,
                        "prior_temperature": prior.temperature})
    return ChoiceEstimate("gibbs", frame.feature_names, posterior_mean, std_err,
                          current_frame.loglike(posterior_mean),
                          accepted / max(total * max(1, int(inner_steps)), 1), diagnostics,
                          {"n_cases": frame.n_cases, "max_alternatives": frame.max_alternatives,
                           "inner_steps": int(inner_steps), "mc_correction": "actual q inclusion probability",
                           "final_draw": beta.tolist()})


def _case_subsample(frame: ChoiceSetFrame, indices: np.ndarray, k: int,
                    rng: np.random.Generator) -> ChoiceSetFrame:
    x, chosen, offsets, ids, alts, weights = [], [], [], [], [], []
    for index in indices:
        available = np.arange(len(frame.x[index]))
        if len(available) > k:
            other = available[available != frame.chosen[index]]
            selected = np.asarray([frame.chosen[index], *rng.choice(other, size=k - 1, replace=False)])
        else:
            selected = available
        x.append(frame.x[index][selected])
        match = np.flatnonzero(selected == frame.chosen[index])
        chosen.append(int(match[0]) if match.size else int(frame.chosen[index]))
        offsets.append(frame.offsets[index][selected])
        ids.append(frame.case_ids[index])
        alts.append(frame.alt_ids[index][selected])
        weights.append(frame.weights[index])
    return ChoiceSetFrame(tuple(x), tuple(chosen), tuple(offsets), tuple(ids), tuple(alts),
                          frame.feature_names, tuple(weights))


def _sgd_estimate(frame: ChoiceSetFrame, seed: int, iterations: int, batch_size: int,
                  learning_rate: float, initial: np.ndarray | None, k_min: int,
                  k_max: int, target_noise: float) -> ChoiceEstimate:
    rng = np.random.default_rng(seed)
    beta = np.zeros(frame.dimension) if initial is None else np.asarray(initial, dtype=float).copy()
    moment = np.zeros_like(beta)
    velocity = np.zeros_like(beta)
    beta1, beta2 = 0.9, 0.999
    k = min(max(2, int(k_min)), max(2, frame.max_alternatives))
    noise_history = []
    for step in range(1, max(1, int(iterations)) + 1):
        batch = rng.choice(frame.n_cases, size=min(int(batch_size), frame.n_cases), replace=False)
        first = _case_subsample(frame, batch, k, rng)
        second = _case_subsample(frame, rng.choice(batch, size=len(batch), replace=True), k, rng)
        g1 = first.loglike_and_gradient(beta)[1] / max(first.n_cases, 1)
        g2 = second.loglike_and_gradient(beta)[1] / max(second.n_cases, 1)
        gradient = 0.5 * (g1 + g2)
        noise = float(np.linalg.norm(g1 - g2) / (np.linalg.norm(g1 + g2) + 1e-12))
        noise_history.append(noise)
        if noise > target_noise and k < k_max:
            k = min(k_max, k + 2)
        elif noise < target_noise * 0.25 and k > k_min:
            k = max(k_min, k - 1)
        moment = beta1 * moment + (1.0 - beta1) * gradient
        velocity = beta2 * velocity + (1.0 - beta2) * np.square(gradient)
        m_hat = moment / (1.0 - beta1 ** step)
        v_hat = velocity / (1.0 - beta2 ** step)
        beta += learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
    std_err = _opg_se(frame, beta)
    diagnostics = {"K_final": int(k), "K_bounds": (int(k_min), int(k_max)),
                   "gradient_noise": noise_history, "opg_information": "case score outer product"}
    return ChoiceEstimate("sgd", frame.feature_names, beta, std_err, frame.loglike(beta),
                          float("nan"), diagnostics,
                          {"n_cases": frame.n_cases, "max_alternatives": frame.max_alternatives,
                           "optimizer": "Adam"})


# ---------------------------------------------------------------------------
# Public dispatch
# ---------------------------------------------------------------------------


def estimate_dest_choice(data: pd.DataFrame | ChoiceSetFrame, method: str | None = None,
                          feature_cols: Sequence[str] | None = None,
                          prior: HHTSCompetingPrior | None = None,
                          seed: int = 42, **kwargs) -> ChoiceEstimate:
    """Estimate a sampled-alternative destination model.

    ``method`` is ``mh``, ``gibbs``, or ``sgd``; when omitted the stage
    environment variable is used. ``log_correction`` is included as an
    alternative-specific McFadden/Manski-Lerman offset.
    """
    selected = str(method or os.environ.get("STAGE5_DEST_ESTIMATOR", "mh")).strip().lower()
    if selected not in {"mh", "gibbs", "sgd"}:
        raise ValueError("method must be one of {'mh', 'gibbs', 'sgd'}")
    initial_raw = kwargs.get("initial")
    prior_scale = float(kwargs.get("prior_scale", 5.0))
    case_col = kwargs.get("case_col", "case_id")
    alt_col = kwargs.get("alt_col", "alt_id")
    chosen_col = kwargs.get("chosen_col", "chosen")
    offset_col = kwargs.get("offset_col", "log_correction")

    identification = None
    if isinstance(data, ChoiceSetFrame):
        frame = data
        if feature_cols is not None and tuple(map(str, feature_cols)) != frame.feature_names:
            raise ValueError("feature_cols do not match the supplied ChoiceSetFrame")
        feature_cols = list(frame.feature_names)
    else:
        if feature_cols is None:
            preferred = [column for column in
                         ("log_DIST_1", "DIST", "size_term", "logsum", "log_CRASH_1")
                         if column in data.columns]
            excluded = {case_col, alt_col, chosen_col, offset_col,
                        kwargs.get("q_col"), kwargs.get("weight_col"), "DTAZ", "segment"}
            inferred = [column for column in data.columns
                        if column not in excluded and pd.api.types.is_numeric_dtype(data[column])]
            feature_cols = preferred or inferred
        feature_cols = list(feature_cols)
        if not feature_cols:
            raise ValueError("at least one utility feature column is required")
        if kwargs.get("identify", False):
            try:
                identification = identify_weak_features(
                    data, feature_cols,
                    beta=(initial_raw if isinstance(initial_raw, dict) else None),
                    tol=float(kwargs.get("identify_tol", 1e-8)),
                    loading_threshold=float(kwargs.get("identify_loading", 0.5)),
                    case_col=case_col, alt_col=alt_col,
                    chosen_col=chosen_col, offset_col=offset_col,
                    max_drop=kwargs.get("max_drop"),
                    protected=kwargs.get("protected_features", ()))
                if identification.suggested_drop:
                    _drop = set(identification.suggested_drop)
                    feature_cols = [c for c in feature_cols if c not in _drop]
                    logger.info(
                        "estimate_dest_choice: identification dropped %d weak "
                        "feature(s): %s", len(_drop), sorted(_drop))
            except Exception as exc:  # noqa: BLE001 - never block estimation
                logger.warning("identify_weak_features failed: %r", exc)
        frame = ChoiceSetFrame.from_long(data, feature_cols=feature_cols,
                                         case_col=case_col, alt_col=alt_col,
                                         chosen_col=chosen_col,
                                         offset_col=offset_col,
                                         q_col=kwargs.get("q_col"),
                                         weight_col=kwargs.get("weight_col"))
    # initial may be a {feature_name: value} dict so identification-driven
    # feature drops (above) cannot misalign the starting vector.
    initial = initial_raw
    if isinstance(initial_raw, dict):
        initial = np.array([float(initial_raw.get(n, 0.0))
                            for n in frame.feature_names])

    def _finish(estimate: ChoiceEstimate) -> ChoiceEstimate:
        if identification is not None:
            estimate.metadata.setdefault("identification", identification.as_dict())
            estimate.metadata.setdefault("dropped_features",
                                         list(identification.suggested_drop))
        estimate.metadata.setdefault("feature_names", list(frame.feature_names))
        return estimate

    common = {"seed": seed, "initial": initial, "prior_scale": prior_scale}
    if selected == "mh":
        proposal = kwargs.get("proposal")
        if proposal is None and (kwargs.get("precondition") or kwargs.get("initial_cov") is not None):
            covariance = kwargs.get("initial_cov")
            if covariance is None:
                beta_vec = (np.zeros(frame.dimension) if initial is None
                            else np.asarray(initial, dtype=float))
                info, _, _ = frame.information(beta_vec)
                covariance = np.linalg.inv(
                    info + np.eye(frame.dimension) / (prior_scale ** 2))
            proposal = PreconditionedRandomWalkProposal(
                frame.dimension, covariance=covariance,
                burn_in=kwargs.get("burn_in", 500), seed=seed + 1,
                target_accept=float(kwargs.get("target_accept", 0.234)),
                adapt_scale=bool(kwargs.get("adapt_scale", True)))
        return _finish(_mh_estimate(
            frame, draws=kwargs.get("draws", 1000),
            burn_in=kwargs.get("burn_in", 500),
            proposal=proposal, **common))
    if selected == "gibbs":
        return _finish(_gibbs_estimate(
            frame, prior=prior or HHTSCompetingPrior(),
            set_size=kwargs.get("set_size", frame.max_alternatives),
            inner_steps=kwargs.get("inner_steps", 2),
            draws=kwargs.get("draws", 500), burn_in=kwargs.get("burn_in", 250),
            **common))
    return _finish(_sgd_estimate(
        frame, iterations=kwargs.get("iterations", 500),
        batch_size=kwargs.get("batch_size", 64),
        learning_rate=kwargs.get("learning_rate", 0.01),
        k_min=kwargs.get("k_min", 8), k_max=kwargs.get("k_max", 64),
        target_noise=kwargs.get("target_noise", 0.35),
        **{key: value for key, value in common.items() if key != "prior_scale"}))


def _weighted_frame(frame: "ChoiceSetFrame",
                    weights: np.ndarray) -> "ChoiceSetFrame":
    """Copy of ``frame`` with per-case weights (for class M-steps)."""
    return ChoiceSetFrame(
        frame.x, frame.chosen, frame.offsets, frame.case_ids, frame.alt_ids,
        frame.feature_names, tuple(float(w) for w in np.asarray(weights).ravel()))


def _fit_membership_gammas(case_X, resp, l2: float = 1.0, maxiter: int = 200,
                           standardize: bool = True):
    """Weighted multinomial-logit M-step for the class-membership equation.

    ``gammas`` has shape (C-1, K+1) with class 0 as the reference and an
    intercept column.  Rows are weighted by the EM responsibilities (soft
    labels), so the step maximises the expected membership log-likelihood;
    slopes carry an L2 penalty, intercepts do not.

    If ``standardize=True`` (default), covariates are standardized to mean=0,
    std=1 before fitting, and coefficients are transformed back to the original
    scale for the returned ``gammas``.
    """
    from scipy.optimize import minimize
    N = np.asarray(case_X).shape[0]
    X = np.asarray(case_X, dtype=float)
    if standardize:
        X_mean = X.mean(axis=0)
        X_std = X.std(axis=0, ddof=0)
        X_std = np.where(X_std > 1e-12, X_std, 1.0)
        Xa = np.column_stack([np.ones(N), (X - X_mean) / X_std])
    else:
        Xa = np.column_stack([np.ones(N), X])
    C = np.asarray(resp).shape[1]
    Ka = Xa.shape[1]
    if C < 2:
        return np.zeros((0, Ka))
    g0 = np.zeros((C - 1, Ka))
    w = np.clip(np.asarray(resp, dtype=float), 1e-12, None)

    def nll(gflat):
        G = gflat.reshape(C - 1, Ka)
        u = np.zeros((N, C))
        u[:, 1:] = Xa @ G.T
        m = u.max(axis=1, keepdims=True)
        e = np.exp(u - m)
        q = e / e.sum(axis=1, keepdims=True)
        ll = float(np.sum(w * np.log(np.clip(q, 1e-300, None))))
        reg = 0.5 * float(l2) * float(np.sum(G[:, 1:] ** 2))
        return -(ll - reg)

    res = minimize(nll, g0.ravel(), method="L-BFGS-B",
                   options={"maxiter": int(maxiter)})
    G = res.x.reshape(C - 1, Ka)
    # Transform back to original scale if standardized
    if standardize:
        # G has shape (C-1, Ka) where Ka = n_features + 1 (intercept)
        # G[:, 0] are intercepts, G[:, 1:] are slopes on standardized features
        G_out = G.copy()
        G_out[:, 1:] = G[:, 1:] / X_std
        # Intercept adjustment: intercept = intercept - sum(mean_k * slope_k / std_k)
        # For each class (row), compute dot product of (mean/std) with slopes
        G_out[:, 0] = G[:, 0] - np.sum((X_mean / X_std) * G[:, 1:], axis=1)
        return G_out
    return G


def _fit_frame_mnl(frame: "ChoiceSetFrame", x0, *, prior_scale: float = 5.0,
                   bounds: float = 15.0, maxiter: int = 500, tol: float = 1e-9,
                   grad_tol: float = 1e-6, retries: int = 2):
    """Weighted MNL fit on a (copied) frame: L-BFGS-B on the analytic gradient.

    Mirrors larch's ``minimize(logloss, jac=d_logloss, bounds=pbounds)`` with
    a weak N(0, prior_scale^2) ridge so unidentified directions are bounded.
    The Manski-Lerman offset travels inside the frame, so it is exact here.

    ``ftol`` alone is a relative decrease test, so L-BFGS-B can stop with a
    large gradient and still report success -- and can stop short of the
    optimum when it runs out of iterations. The fit is therefore re-started
    from its own solution while the gradient is too large, keeping the better
    objective value, and the returned result carries the evidence
    (``grad_inf``, ``grad_tol``, ``fit_message``) alongside ``success``, which
    is true when either scipy succeeded or the gradient shows a stationary
    point. The threshold is per observation, since the likelihood scales with
    the sample.
    """
    from scipy.optimize import minimize
    d = frame.dimension
    prior_prec = 1.0 / (float(prior_scale) ** 2)

    def nll(beta):
        ll, grad = frame.loglike_and_gradient(beta)
        total = ll - 0.5 * prior_prec * float(np.dot(beta, beta))
        g = grad - prior_prec * np.asarray(beta, dtype=float)
        return -total, -g

    try:
        g_tol = float(grad_tol) * max(int(frame.n_cases), 1)
    except Exception:
        g_tol = float(grad_tol)

    def _run(start, n_iter):
        # ftol is a relative-decrease test on an objective of order 1e3, so on
        # its own it stops while the gradient is still ~1e-2. Stop on the
        # gradient; ftol is only kept as a floating-point floor.
        return minimize(nll, np.asarray(start, dtype=float), jac=True,
                        method="L-BFGS-B",
                        bounds=[(-float(bounds), float(bounds))] * d,
                        options={"maxiter": int(n_iter),
                                 "ftol": min(float(tol), 1e-15),
                                 "gtol": g_tol})

    res = _run(x0, maxiter)
    left = int(retries)
    while left > 0:
        g = np.asarray(nll(np.asarray(res.x, dtype=float))[1], dtype=float)
        g_inf = float(np.max(np.abs(g))) if g.size else float("nan")
        if not np.isfinite(g_inf) or g_inf <= g_tol:
            break
        left -= 1
        try:
            retry = _run(res.x, max(2 * int(maxiter), int(maxiter)))
        except Exception:
            break
        if not np.isfinite(float(getattr(retry, "fun", np.inf))) \
                or float(retry.fun) > float(res.fun) - 1e-9:
            break                     # no progress: keep what we had
        res = retry

    try:
        g = np.asarray(nll(np.asarray(res.x, dtype=float))[1], dtype=float)
        g_inf = float(np.max(np.abs(g))) if g.size else float("nan")
    except Exception:
        g_inf = float("nan")
    res.grad_inf = g_inf
    res.grad_tol = g_tol
    res.fit_message = str(getattr(res, "message", "") or "")
    res.converged_evidence = bool(np.isfinite(g_inf) and g_inf <= g_tol)
    res.success = bool(getattr(res, "success", False) or res.converged_evidence)
    return np.asarray(res.x, dtype=float), float(-res.fun), res


def estimate_dest_choice_lc(
    data,
    feature_cols: Sequence[str] | None = None,
    n_classes: int = 2,
    *,
    group_col: str | None = None,
    maxiter: int = 100,
    tol: float = 1e-6,
    prior_scale: float = 5.0,
    bounds: float = 15.0,
    initial=None,
    seed: int = 42,
    n_init: int = 1,
    membership_vars: Sequence[str] | None = None,
    require_crash: bool = True,
    crash_tokens: Sequence[str] = ("crash",),
    perturb_sigma: float = 0.5,
    crash_init: Sequence[float] | None = None,
    membership_l2: float = 1.0,
    share_floor: float = 0.05,
    case_col: str = "case_id",
    alt_col: str = "alt_id",
    chosen_col: str = "chosen",
    offset_col: str = "log_correction",
    weight_col: str | None = None,
    q_col: str | None = None,
    **kwargs,
) -> dict:
    """Destination choice with behavioural groups (larch LatentClass analogue).

    Rows of the long sampled-choice frame belong to behavioural groups, and
    each group gets its own coefficient vector over the DESTINATION components
    (distance, size, agglomeration, accessibility, crash, visitability, ...).

    Two modes
    ---------
    ``group_col`` given : observed groups (e.g. car ownership / income /
        lifecycle segment).  One weighted MNL per observed group; class shares
        are the observed group shares.  No EM.
    ``group_col`` None  : latent classes fitted by EM - E-step responsibilities
        from class-specific choice probabilities, M-step a weighted MNL per
        class (analytic gradient, weak ridge), class shares updated as the mean
        responsibility, iterate to ``tol`` on the total log-likelihood.

    Returns a dict with per-class coefficient dicts, posterior std errors,
    shares, log-likelihood, BIC, convergence info and the per-case posterior
    class responsibilities.  The Manski-Lerman ``log_correction`` offset is
    carried inside ChoiceSetFrame, so sampling correction is exact.
    """
    case_col = kwargs.get("case_col", case_col)
    alt_col = kwargs.get("alt_col", alt_col)
    chosen_col = kwargs.get("chosen_col", chosen_col)
    offset_col = kwargs.get("offset_col", offset_col)
    memb_cols: list[str] = []
    case_X = None
    if isinstance(data, ChoiceSetFrame):
        frame = data
        names = list(frame.feature_names)
        case_groups = None
    else:
        if feature_cols is None:
            preferred = [c for c in ("log_DIST_1", "DIST", "size_term",
                                     "logsum", "log_CRASH_1") if c in data.columns]
            excluded = {case_col, alt_col, chosen_col, offset_col, q_col,
                        weight_col, group_col, "DTAZ", "segment"}
            inferred = [c for c in data.columns if c not in excluded
                        and pd.api.types.is_numeric_dtype(data[c])]
            feature_cols = preferred or inferred
        feature_cols = list(feature_cols)
        case_groups = None
        if group_col is not None:
            per_case = (data.groupby(case_col, sort=False)[group_col]
                        .first().astype(str))
            case_groups = per_case
        frame = ChoiceSetFrame.from_long(
            data, feature_cols, case_col=case_col, alt_col=alt_col,
            chosen_col=chosen_col, offset_col=offset_col, q_col=q_col,
            weight_col=weight_col)
        names = list(frame.feature_names)

        # ── Person-type membership covariates (case-level, aligned) ───────
        if membership_vars:
            _miss = [c for c in membership_vars if c not in data.columns]
            if _miss:
                raise KeyError(f"membership_vars missing from frame: {_miss}")
            _wanted = list(dict.fromkeys(membership_vars))
            _first = data.groupby(case_col, sort=False)[_wanted].first()
            _first.index = _first.index.astype(str)
            _aligned = _first.reindex([str(c) for c in frame.case_ids])
            _empty = [c for c in _wanted if _aligned[c].isna().all()]
            if _empty:
                raise ValueError(
                    f"membership covariates with no case-level values: {_empty}")
            case_X = np.nan_to_num(_aligned.to_numpy(dtype=float), nan=0.0)
            memb_cols = list(_wanted)

    if membership_vars and case_X is None:
        logger.warning("estimate_dest_choice_lc: membership_vars ignored when "
                       "data is a pre-built ChoiceSetFrame (needs the long frame)")

    # ── Guarantee a class-specific CRASH component ─────────────────────────
    # Every feature is class-specific in this estimator, so requiring a crash
    # feature in the design is sufficient for "at least one class-specific
    # component is crash-based"; the fit reports per-class crash coefficients
    # and the class gap below.
    crash_cols = [c for c in names
                  if any(t.lower() in str(c).lower() for t in crash_tokens)]
    if require_crash and not crash_cols:
        raise ValueError(
            "estimate_dest_choice_lc: no crash component in feature_cols "
            f"({list(names)}); add e.g. 'log_CRASH_1' / 'safety_x_crash' so at "
            "least one class-specific component is crash-based, or pass "
            "require_crash=False.")

    n_cases = frame.n_cases
    d = frame.dimension
    rng = np.random.default_rng(seed)

    if case_groups is not None:
        # Align groups to the frame's case order.
        labels = np.array([case_groups.get(str(c), case_groups.get(c, "0"))
                           for c in frame.case_ids], dtype=str)
        groups = sorted(set(labels.tolist()))
        betas, ses, shares = [], [], []
        for g in groups:
            w = (labels == g).astype(float)
            fw = _weighted_frame(frame, w)
            b0 = (np.zeros(d) if initial is None
                  else np.asarray(initial, dtype=float))
            beta, _, _ = _fit_frame_mnl(fw, b0, prior_scale=prior_scale,
                                        bounds=bounds)
            betas.append(beta)
            shares.append(float(w.mean()))
            info, _, _ = fw.information(beta)
            cov = np.linalg.pinv(info + np.eye(d) / (prior_scale ** 2))
            ses.append(np.sqrt(np.clip(np.diag(cov), 0.0, None)))
        fit_ll = float(sum(_weighted_frame(frame, (labels == g).astype(float))
                           .loglike(b) for g, b in zip(groups, betas)))
        return _lc_result("grouped", names, betas, ses, shares, fit_ll,
                          float("nan"), True, 0, frame, labels=groups,
                          bounds=float(bounds), share_floor=float(share_floor))

    # ── Latent classes: EM with weighted-MNL M-steps ──────────────────────
    # Class priors are either fixed shares or a person-type membership
    # equation; the metaheuristic perturbation is a multi-restart jitter of
    # BOTH the class-specific betas AND the membership gammas, with the first
    # crash coefficient anchored differently per class so one class can
    # become crash-defined.
    if initial is None:
        beta0, _, _ = _fit_frame_mnl(frame, np.zeros(d),
                                     prior_scale=prior_scale, bounds=bounds)
    else:
        beta0 = np.asarray(initial, dtype=float)

    def _case_log_prior(g):
        """Case-level class log-priors: fixed shares or membership equation."""
        if case_X is None:
            return np.log(np.clip(g, 1e-300, None))[None, :]
        u = np.zeros((case_X.shape[0], n_classes))
        Xa = np.column_stack([np.ones(case_X.shape[0]), case_X])
        u[:, 1:] = Xa @ np.asarray(g).T
        m = u.max(axis=1, keepdims=True)
        return u - m - np.log(np.exp(u - m).sum(axis=1, keepdims=True))

    crash_anchors = list(crash_init) if crash_init is not None else [0.0, -1.0]
    restart_lls: list[float] = []
    best = None
    for _start in range(max(1, int(n_init))):
        betas = []
        for c in range(n_classes):
            b = beta0.copy()
            if _start or c:
                b = b + rng.normal(0.0, float(perturb_sigma), d)
            if crash_cols:
                b[names.index(crash_cols[0])] += crash_anchors[c % len(crash_anchors)]
            betas.append(b)
        shares = np.full(n_classes, 1.0 / n_classes)
        gammas = (np.zeros((n_classes - 1, case_X.shape[1] + 1))
                  if case_X is not None else None)
        if _start and case_X is not None:
            # The header promises a jitter of "BOTH the class-specific betas AND
            # the membership gammas". Only the betas were ever jittered: every
            # restart began from a ZERO membership equation, i.e. uniform class
            # priors, so restarts differed solely in the choice coefficients and
            # the membership surface was effectively estimated once. Perturb it
            # too so a 3-class fit can leave the symmetric starting point.
            gammas = rng.normal(0.0, float(perturb_sigma), gammas.shape)
        prev_ll = -np.inf
        converged = False
        iterations = 0
        for iterations in range(1, int(maxiter) + 1):
            # E-step: class-specific choice ll + case-level class priors
            ll_nc = np.column_stack([frame.casewise_loglike(b) for b in betas])
            prior = _case_log_prior(gammas if case_X is not None else shares)
            llw = ll_nc + prior
            m = llw.max(axis=1, keepdims=True)
            # Observed-data mixture LL: log-sum-exp over classes, computed
            # BEFORE any responsibility clipping (clipping is an optimisation
            # device for the M-step, not part of the model).
            total_ll = float(m[:, 0].sum()
                             + np.log(np.exp(llw - m).sum(axis=1)).sum())
            p = np.exp(llw - m)
            p /= p.sum(axis=1, keepdims=True)
            if share_floor and float(share_floor) > 0:
                # Anti-collapse: no class may vanish (a 99/1 split makes every
                # membership slope unidentifiable and reports a degenerate
                # one-class model).
                p = np.clip(p, float(share_floor) / n_classes, None)
                p /= p.sum(axis=1, keepdims=True)
            new_shares = p.mean(axis=0)
            # M-step: weighted MNL per class + membership gammas.
            # Keep each fit's first-order optimality: the optimizer flag only
            # says the M-step stopped, the gradient says it stopped at an
            # optimum, and without it the reported class solution carries no
            # evidence about the M-steps at all.
            # NB: warm start from the previous iteration's betas, so build the
            # new vectors in a separate list rather than clearing `betas` first.
            _prev = betas
            betas = []
            mstep_grad = []
            for c in range(n_classes):
                _b, _, _r = _fit_frame_mnl(_weighted_frame(frame, p[:, c]),
                                           _prev[c], prior_scale=prior_scale,
                                           bounds=bounds)
                betas.append(_b)
                mstep_grad.append(float(getattr(_r, "grad_inf", float("nan"))))
            if case_X is not None:
                gammas = _fit_membership_gammas(case_X, p, l2=membership_l2, standardize=True)
            shares = new_shares
            if share_floor and float(share_floor) > 0:
                _coll = int(np.argmin(shares))
                if float(shares[_coll]) < 0.5 * float(share_floor):
                    # Re-seed the collapsed class so the next E-step can
                    # differentiate it. This used to overwrite the class with
                    # `beta0 + jitter`, where beta0 is the POOLED fit -- so a
                    # class that was genuinely small got reset to the common
                    # pooled surface on EVERY iteration it stayed small, could
                    # never differentiate itself, and EM stalled. Perturb the
                    # class's own current estimate instead: that is the
                    # "perturbation move, not a failure" the comment claims, and
                    # it preserves whatever separation the M-step had built.
                    _b = betas[_coll] + rng.normal(0.0, float(perturb_sigma), d)
                    if crash_cols:
                        _b[names.index(crash_cols[0])] += crash_anchors[
                            _coll % len(crash_anchors)]
                    betas[_coll] = _b
            if np.isfinite(prev_ll) and abs(total_ll - prev_ll) < tol * (1 + abs(prev_ll)):
                converged = True
                break
            prev_ll = total_ll
        ll_nc = np.column_stack([frame.casewise_loglike(b) for b in betas])
        prior = _case_log_prior(gammas if case_X is not None else shares)
        llw = ll_nc + prior
        m = llw.max(axis=1, keepdims=True)
        fit_ll = float(m[:, 0].sum()
                       + np.log(np.exp(llw - m).sum(axis=1)).sum())
        p = np.exp(llw - m)
        p /= p.sum(axis=1, keepdims=True)
        restart_lls.append(fit_ll)
        # Rank restarts by (converged, fit_ll), NOT by fit_ll alone. Picking
        # purely on log-likelihood let a restart that wandered without settling
        # beat one that had genuinely converged; the caller then rejected the
        # whole genome ("not converged"), discarding the only usable restart.
        # That is the mechanism behind the paper-arm runs reporting arm D as
        # NOT converged at full sample while the n=200 smoke did converge.
        _rank = (bool(converged), fit_ll)
        if best is None or _rank > (bool(best[4]), best[0]):
            best = (fit_ll, betas, shares, p, converged, iterations,
                    None if gammas is None else np.asarray(gammas).copy(),
                    mstep_grad)
    fit_ll, betas, shares, resp, converged, iterations, gammas, mstep_grad = best
    if case_X is None:
        # label switching only reorders the fixed-share solution; with a
        # membership equation the reference class structure must be kept.
        order = np.argsort(-np.asarray(shares))
        betas = [betas[i] for i in order]
        resp = np.asarray(resp)[:, order]
        mstep_grad = [mstep_grad[i] for i in order]
    # Derive the reported shares from the SAME responsibilities that ship with
    # the result. `shares` carried out of the EM loop was the mean of the
    # share_floor-CLIPPED responsibilities, while the returned `resp` is the
    # unclipped posterior, so resp.mean(axis=0) did not reproduce shares -- and
    # stage5_lc_genes' collapse gate reads `shares` while a consumer reading
    # `responsibilities` would compute something different.
    shares = np.asarray(resp).mean(axis=0)
    ses = []
    for c in range(n_classes):
        fw = _weighted_frame(frame, resp[:, c])
        info, _, _ = fw.information(betas[c])
        cov = np.linalg.pinv(info + np.eye(d) / (prior_scale ** 2))
        ses.append(np.sqrt(np.clip(np.diag(cov), 0.0, None)))
    return _lc_result("lc-em", names, betas, ses, shares, fit_ll, float("nan"),
                      converged, iterations, frame, responsibilities=resp,
                      membership_coefs=gammas, membership_vars=memb_cols,
                      crash_cols=crash_cols, restart_lls=restart_lls,
                      bounds=float(bounds), share_floor=float(share_floor),
                      mstep_grad_inf=mstep_grad,
                      mstep_grad_tol=1e-6 * frame.n_cases)


def _lc_result(method, names, betas, ses, shares, fit_ll, _unused, converged,
               iterations, frame, labels=None, responsibilities=None,
               membership_coefs=None, membership_vars=None, crash_cols=None,
               restart_lls=None, bounds=15.0, share_floor=0.05,
               mstep_grad_inf=None, mstep_grad_tol=None) -> dict:
    n_classes = len(betas)
    k_params = n_classes * frame.dimension + (n_classes - 1)
    if membership_vars:
        # Each non-reference class adds an intercept + one gamma per
        # membership covariate.
        k_params = (n_classes * frame.dimension
                    + (n_classes - 1) * (len(membership_vars) + 1))
    out = {
        "method": method,
        "n_classes": n_classes,
        "feature_names": list(names),
        "betas": [{str(n): float(v) for n, v in zip(names, b)} for b in betas],
        "std_err": [{str(n): float(v) for n, v in zip(names, s)} for s in ses],
        "shares": [float(s) for s in np.asarray(shares).ravel()],
        "loglike": float(fit_ll),
        "bic": float(-2.0 * fit_ll + k_params * np.log(max(frame.n_cases, 2))),
        "n_cases": int(frame.n_cases),
        "n_features": int(frame.dimension),
        "converged": bool(converged),
        "iterations": int(iterations),
    }
    if mstep_grad_inf is not None:
        _mg = [float(v) for v in mstep_grad_inf]
        _mt = None if mstep_grad_tol is None else float(mstep_grad_tol)
        out["mstep_grad_inf"] = _mg
        out["mstep_grad_tol"] = _mt
        out["mstep_stationary"] = [bool(_mt is not None and np.isfinite(v)
                                       and v <= _mt) for v in _mg]
    try:
        from .lc_rail_guard import lc_result_rail as _lc_rail
    except Exception:
        _lc_rail = None
    if _lc_rail is not None:
        _rf = _lc_rail(names, betas, ses, shares,
                       membership_coefs=membership_coefs,
                       bounds=float(bounds),
                       share_floor=float(share_floor),
                       method=method)
        out["rail"] = list(_rf["rail"])
        out["railed"] = bool(_rf["railed"])
        out["rail_warnings"] = list(_rf["warnings"])
        if _rf["railed"]:
            out["converged_by_optimizer"] = bool(out["converged"])
            out["converged"] = False
    if labels is not None:
        out["group_labels"] = list(labels)
    if responsibilities is not None:
        out["responsibilities"] = np.asarray(responsibilities)
    if restart_lls:
        out["restart_lls"] = [float(v) for v in restart_lls]
        out["restart_ll_span"] = float(max(restart_lls) - min(restart_lls))
    if membership_coefs is not None and membership_vars is not None:
        G = np.atleast_2d(np.asarray(membership_coefs, dtype=float))
        memb = {}
        for c in range(G.shape[0]):
            memb[f"g_intercept_c{c + 2}"] = float(G[c, 0])
            for k, var in enumerate(membership_vars):
                memb[f"g_{var}_c{c + 2}"] = float(G[c, k + 1])
        out["membership_coefs"] = memb
        out["membership_vars"] = list(membership_vars)
    if crash_cols:
        out["crash_cols"] = list(crash_cols)
        cc = crash_cols[0]
        vals = [b.get(cc) for b in out["betas"]]
        out["class_crash"] = [float(v) if v is not None else None for v in vals]
        finite = [v for v in out["class_crash"] if v is not None]
        out["crash_class_gap"] = (max(finite) - min(finite)) if finite else None
    return out


# ---------------------------------------------------------------------------
# Behavioural interactions: component x people-type
# ---------------------------------------------------------------------------


def add_actor_columns(data: pd.DataFrame, actor_defs: Mapping,
                      *, case_col: str = "case_id") -> pd.DataFrame:
    """Add behavioural "actor" columns to a long choice-set frame.

    ``actor_defs`` maps a new column name to one of:
      * an expression string over existing columns, e.g.
        ``"STUDYING > 0"``, ``"occp_group == 3"``, ``"incp >= 6"``,
        ``"age5p >= 9"``, ``"vehrd == 0"``;
      * a ``{case_id: value}`` mapping (person-level value broadcast to that
        case's alternatives);
      * a pandas Series / array aligned to ``data.index``.

    Expressions are evaluated with pandas ``eval`` (Python engine) and coerced
    to numeric, so both dummies (0/1) and continuous moderators (income, age)
    are supported.
    """
    out = data.copy()
    for name, spec in dict(actor_defs or {}).items():
        if isinstance(spec, str):
            values = out.eval(spec, engine="python")
        elif isinstance(spec, Mapping):
            values = out[case_col].map(spec)
        else:
            values = pd.Series(np.asarray(spec).ravel(), index=out.index)
        out[str(name)] = pd.to_numeric(values, errors="coerce").fillna(0.0).astype(float)
    return out


def add_interaction_columns(data: pd.DataFrame, interactions: Mapping,
                            *, actor_defs: Mapping | None = None,
                            case_col: str = "case_id"):
    """Add component x actor interaction columns (the "grouping" feature).

    ``interactions`` maps a destination component column to a list of actors::

        {"log_DIST_1": ["student", "senior"],      # distance effect for those groups
         "log_CRASH_1": ["occp_trades"],           # crash effect for trades workers
         "logsum": ["noveh"]}                      # accessibility for car-less people

    An actor may be an existing column, a column added via ``actor_defs``, or an
    expression string (e.g. ``"occp_group == 3"``).  Each interaction becomes a
    new column ``ix_<actor>__x__<component>`` and the base component stays in
    the model, so the interaction is a *deviation* for that group relative to
    everyone else.

    Returns ``(frame, new_feature_names, mapping)`` where ``mapping`` maps each
    new column to ``(component, actor)``.
    """
    out = data.copy()
    if actor_defs:
        out = add_actor_columns(out, actor_defs, case_col=case_col)
    mapping: dict[str, tuple[str, str]] = {}
    for component, actors in dict(interactions or {}).items():
        if component not in out.columns:
            raise KeyError(f"interaction component {component!r} not in frame")
        comp = pd.to_numeric(out[component], errors="coerce").fillna(0.0).astype(float)
        if isinstance(actors, str):
            actors = [actors]
        for actor in actors or []:
            name = str(actor)
            if name not in out.columns:
                try:
                    actor_vals = pd.to_numeric(out.eval(name, engine="python"),
                                               errors="coerce").fillna(0.0)
                except Exception as exc:  # noqa: BLE001
                    raise KeyError(
                        f"actor {name!r} is neither a frame column nor an "
                        f"evaluable expression: {exc}") from exc
            else:
                actor_vals = pd.to_numeric(out[name], errors="coerce").fillna(0.0)
            token = re.sub(r"[^0-9A-Za-z]+", "_", f"{name}_x_{component}").strip("_")
            column = f"ix_{token}"
            out[column] = (actor_vals * comp).astype(float)
            mapping[column] = (component, name)
    return out, list(mapping), mapping


def estimate_dest_choice_interactions(
    data: pd.DataFrame,
    base_features: Sequence[str],
    interactions: Mapping,
    *,
    actor_defs: Mapping | None = None,
    method: str | None = None,
    initial: Mapping | None = None,
    identify: bool = False,
    precondition: bool | None = None,
    target_accept: float = 0.234,
    case_col: str = "case_id",
    **kwargs,
):
    """Destination model with behavioural interactions as first-class features.

    Example::

        est = estimate_dest_choice_interactions(
            frame,
            base_features=["log_DIST_1", "DIST", "size_term", "logsum",
                           "log_CRASH_1"],
            interactions={"log_DIST_1": ["student", "senior"],
                          "log_CRASH_1": ["occp_trades"],
                          "logsum": ["noveh"]},
            actor_defs={"student": "STUDYING > 0",
                        "senior": "age5p >= 9",
                        "occp_trades": "occp_group == 4",
                        "noveh": "vehrd == 0"},
            method="mh", initial=pooled_coefs, precondition=True,
            draws=32000, burn_in=6400)
        # est.metadata["interactions"] maps each ix_* coefficient to its
        # (component, actor) pair; the coefficient is the group's DEVIATION
        # from the pooled effect, with posterior std errors in est.std_err_dict.

    Returns the :class:`ChoiceEstimate` of the augmented spec.  Everything else
    (identification, preconditioning, posterior mean/SE, draw controls) is the
    standard estimator behaviour.
    """
    augmented, interaction_features, mapping = add_interaction_columns(
        data, interactions, actor_defs=actor_defs, case_col=case_col)
    features = [c for c in base_features] + [
        c for c in interaction_features if c not in set(base_features)]
    init = dict(initial) if isinstance(initial, Mapping) else initial
    if isinstance(init, dict):
        for column in interaction_features:
            init.setdefault(column, 0.0)
    # The interactions were explicitly requested, so never let the
    # identification step silently drop them; it can still drop weak base
    # terms unless the caller adds its own protected list.
    protected = list(dict.fromkeys(
        list(kwargs.pop("protected_features", ()) or ())
        + list(interaction_features)))
    estimate = estimate_dest_choice(
        augmented, method=method, feature_cols=features, initial=init,
        identify=identify, precondition=precondition,
        target_accept=target_accept, case_col=case_col,
        protected_features=protected, **kwargs)
    estimate.metadata["interactions"] = {
        column: {"component": component, "actor": actor}
        for column, (component, actor) in mapping.items()}
    estimate.metadata["interaction_features"] = list(interaction_features)
    return estimate


def estimate_stage_choice(*args, **kwargs) -> ChoiceEstimate:
    """Stage-neutral alias for :func:`estimate_dest_choice`."""
    return estimate_dest_choice(*args, **kwargs)


__all__ = [
    "ChoiceEstimate", "ChoiceEstimateResult", "ChoiceSetFrame",
    "GaussianRandomWalkProposal", "PreconditionedRandomWalkProposal",
    "BlockRandomWalkProposal", "HHTSCompetingPrior", "chain_diagnostics",
    "effective_sample_size", "split_rhat", "r_hat",
    "IdentificationReport", "identify_weak_features",
    "add_actor_columns", "add_interaction_columns",
    "estimate_dest_choice", "estimate_dest_choice_lc",
    "estimate_dest_choice_interactions", "estimate_stage_choice",
]
