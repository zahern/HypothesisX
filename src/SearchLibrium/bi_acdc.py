"""Behaviourally Interacted ACDC destination-choice models (template).

BI-ACDC-CL  : Behaviourally Interacted Agglomeration and Competing Destinations
              Conditional Logit.
BI-ACDC-MXL : the random-coefficient (mixed logit) extension.

Utility for trip i and destination j::

    V_ij = alpha_j
         + beta_d ln(d_ij)
         + sum_g beta_g L_jg
         + sum_g (theta_g AC_ijg + phi_g AS_ijg)
         + sum_r sum_g gamma_rg Z_ir L_jg
         + sum_r delta_r Z_ir ln(d_ij)
         + sum_r sum_g (eta_rg Z_ir AC_ijg + kappa_rg Z_ir AS_ijg)

Individual characteristics Z_ir are constant within a choice set, so they enter
only through interactions with destination-varying terms. This module enforces
that rule, the interaction hierarchy and within-choice-set identification.

Status: reference implementation. Both model forms fit wide ``(N, J)``
designs and are used to validate the production estimators. Wiring into the
experiment capability table and production estimators is tracked in #57.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .spatial.acdc import expanded_acdc2, map_acdc2_to_alternatives

DIST = "ln_dist"
RANDOM_DISTRIBUTIONS = frozenset({"n", "ln"})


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
    random : mapping of coefficient name -> distribution (``"n"`` or
        ``"ln"``). Empty for BI-ACDC-CL.
    include_distance : include beta_d ln(d_ij).
    """

    landuse: tuple[str, ...] = ()
    acdc: tuple[str, ...] = ()
    interactions: tuple[tuple[str, str], ...] = ()
    random: Mapping[str, str] = field(default_factory=dict)
    include_distance: bool = True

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
        return len(self.coef_names) + len(self.random)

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
        self.X = build_design(data, self.spec, distance)
        n, j, _ = self.X.shape
        self.y = np.asarray(choice, dtype=int)
        self.av = np.ones((n, j), bool) if availability is None else np.asarray(availability, bool)
        if self.y.shape != (n,) or np.any(self.y < 0) or np.any(self.y >= j):
            raise ValueError("choice must hold one alternative index per case")
        if not self.av.any(axis=1).all():
            raise ValueError("each choice set needs an available alternative")
        if not self.av[np.arange(n), self.y].all():
            raise ValueError("chosen alternative is unavailable")
        self.ident_ = identification_report(self.X, self.spec.coef_names, self.av)
        if not self.ident_["identified"]:
            raise ValueError(f"specification not identified: {self.ident_}")

    def _logp(self, beta):
        v = np.where(self.av, self.X @ beta, -np.inf)
        return v - logsumexp(v, axis=1, keepdims=True)

    def loglike(self, beta) -> float:
        return float(self._logp(np.asarray(beta, float))[np.arange(len(self.y)), self.y].sum())

    def gradient(self, beta) -> np.ndarray:
        p = np.exp(self._logp(np.asarray(beta, float)))
        chosen = self.X[np.arange(len(self.y)), self.y]
        return (chosen - np.einsum("nj,njk->nk", p, self.X)).sum(axis=0)

    def fit(self, data, choice, availability=None, distance="distance", start=None):
        self._setup(data, choice, availability, distance)
        k = self.X.shape[2]
        res = minimize(lambda b: -self.loglike(b), np.zeros(k) if start is None else start,
                       jac=lambda b: -self.gradient(b), method="BFGS")
        self.result_ = {
            "model": self.spec.model_name, "coef": dict(zip(self.spec.coef_names, res.x)),
            "loglike": -res.fun, "success": bool(res.success), "n_params": k,
            "bic": 2 * res.fun + k * np.log(len(self.y)),
        }
        return self


class BIACDCMixedLogit(BIACDCConditionalLogit):
    """BI-ACDC-MXL: independent normal / lognormal random coefficients.

    Parameters are ordered [means of all coefficients | log-sd of random ones].
    Lognormal coefficients use mean/sd of the underlying normal. Cross-sectional
    draws; panel integration and correlated coefficients are follow-up work.
    """

    def __init__(self, spec: BIACDCSpec, n_draws: int = 200, seed: int = 12345):
        if not spec.random:
            raise ValueError("BIACDCMixedLogit requires random coefficients")
        self.spec, self.n_draws, self.seed, self.result_ = spec, n_draws, seed, None
        self.rand_idx = [spec.coef_names.index(c) for c in spec.random]
        self.rand_dist = list(spec.random.values())

    def _draws(self, n):
        rng = np.random.default_rng(self.seed)
        return rng.standard_normal((n, self.n_draws, len(self.rand_idx)))

    def _betas(self, theta):
        k = self.X.shape[2]
        mu, log_sd = theta[:k], theta[k:]
        b = np.broadcast_to(mu, (self.X.shape[0], self.n_draws, k)).copy()
        for r, (c, dist) in enumerate(zip(self.rand_idx, self.rand_dist)):
            val = mu[c] + np.exp(log_sd[r]) * self.eps[:, :, r]
            b[:, :, c] = np.exp(val) if dist == "ln" else val
        return b

    def loglike(self, theta) -> float:
        theta = np.asarray(theta, float)
        v = np.einsum("njk,nrk->nrj", self.X, self._betas(theta))
        v = np.where(self.av[:, None, :], v, -np.inf)
        logp = v - logsumexp(v, axis=2, keepdims=True)
        chosen = logp[np.arange(len(self.y)), :, self.y]
        return float((logsumexp(chosen, axis=1) - np.log(self.n_draws)).sum())

    def fit(self, data, choice, availability=None, distance="distance", start=None):
        self._setup(data, choice, availability, distance)
        self.eps = self._draws(self.X.shape[0])
        k, r = self.X.shape[2], len(self.rand_idx)
        x0 = np.r_[np.zeros(k), np.full(r, np.log(0.1))] if start is None else start
        res = minimize(lambda t: -self.loglike(t), x0, method="BFGS")
        names = list(self.spec.coef_names) + [f"sd_{self.spec.coef_names[c]}" for c in self.rand_idx]
        est = res.x.copy()
        est[k:] = np.exp(est[k:])
        self.result_ = {
            "model": self.spec.model_name, "coef": dict(zip(names, est)),
            "loglike": -res.fun, "success": bool(res.success), "n_params": k + r,
            "bic": 2 * res.fun + (k + r) * np.log(len(self.y)),
        }
        return self


def fitted_case_loglik(
    model: BIACDCConditionalLogit,
    data: Mapping[str, np.ndarray],
    choice: np.ndarray,
    availability: np.ndarray | None = None,
    distance: str = "distance",
) -> np.ndarray:
    """Return the per-case log likelihood of a fitted model on new data."""
    if model.result_ is None:
        raise RuntimeError("model has not been fitted")
    spec = model.spec
    X = build_design(data, spec, distance)
    n, j, k = X.shape
    y = np.asarray(choice, dtype=int)
    if y.shape != (n,) or np.any(y < 0) or np.any(y >= j):
        raise ValueError("choice must hold one alternative index per case")
    av = np.ones((n, j), bool) if availability is None else np.asarray(availability, bool)
    if av.shape != (n, j):
        raise ValueError("availability must have shape (N, J)")
    if not av.any(axis=1).all():
        raise ValueError("each choice set needs an available alternative")
    if not av[np.arange(n), y].all():
        raise ValueError("chosen alternative is unavailable")
    est = model.coeff_est
    if isinstance(model, BIACDCMixedLogit):
        if est.shape[0] != k + len(model.rand_idx):
            raise ValueError("fitted parameter count does not match the specification")
        mu, sd = est[:k], est[k:]
        rng = np.random.default_rng(model.seed)
        eps = rng.standard_normal((n, model.n_draws, len(model.rand_idx)))
        betas = np.broadcast_to(mu, (n, model.n_draws, k)).copy()
        for index, (coef_index, dist) in enumerate(zip(model.rand_idx, model.rand_dist)):
            val = mu[coef_index] + sd[index] * eps[:, :, index]
            betas[:, :, coef_index] = np.exp(val) if dist == "ln" else val
        v = np.einsum("njk,nrk->nrj", X, betas)
        v = np.where(av[:, None, :], v, -np.inf)
        logp = v - logsumexp(v, axis=2, keepdims=True)
        chosen = logp[np.arange(n), :, y]
        return logsumexp(chosen, axis=1) - np.log(model.n_draws)
    betas = est[:k]
    v = np.where(av, X @ betas, -np.inf)
    logp = v - logsumexp(v, axis=1, keepdims=True)
    return logp[np.arange(n), y]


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
):
    """Return a copy of ``frame`` with fold-local AC/AS columns.

    AC/AS values come from :func:`SearchLibrium.spatial.acdc.expanded_acdc2`
    on site-level attributes and site-to-site distances. They are mapped to
    each row's alternative id, so one call prepares the rows of one fold
    or split.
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

@dataclass(frozen=True)
class BIACDCSearchSpace:
    """Enumerates admissible BI-ACDC specifications under explicit constraints.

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

    def candidate_interactions(self, spec: BIACDCSpec) -> list[tuple[str, str]]:
        return [(z, t) for z in self.individual for t in spec.main_effects]

    def iter_specs(self, include_mixed: bool = False) -> Iterable[BIACDCSpec]:
        seen = set()
        for nl in range(self.min_landuse, len(self.landuse) + 1):
            for lu in combinations(self.landuse, nl):
                for na in range(len(self.acdc) + 1):
                    for ac in combinations(self.acdc, na):
                        base = BIACDCSpec(landuse=lu, acdc=ac)
                        pool = self.candidate_interactions(base)
                        for ni in range(self.min_interactions, self.max_interactions + 1):
                            for inter in combinations(pool, ni):
                                for rnd in self._random_options(base, include_mixed):
                                    spec = BIACDCSpec(landuse=lu, acdc=ac,
                                                      interactions=inter, random=rnd)
                                    if spec.n_params > self.max_params or spec.key() in seen:
                                        continue
                                    seen.add(spec.key())
                                    yield spec

    def _random_options(self, base, include_mixed):
        yield {}
        if include_mixed:
            for c in self.random_candidates:
                if c in base.main_effects:
                    yield {c: "n"}
