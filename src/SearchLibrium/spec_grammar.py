"""Delphos-style specification grammar, action masks and reward.

This module ports the reusable parts of the specification-search framework in
Nova, Hess & van Cranenburgh (2026, arXiv:2506.06410) into a form that the
SearchLibrium searches can call before a candidate is estimated:

* a term is a ``(variable, transformation, taste, interaction)`` tuple, which is
  the state representation used by Delphos;
* an action mask rejects infeasible or unidentified terms *before* the fit,
  rather than detecting them afterwards in the standard errors;
* a reward function combines fit, parsimony, convergence and behavioural-sign
  checks, following Delphos Eq. (12) and Table 1.

The mask rules encode the identification failures that a post-fit rail guard
can only diagnose: a person-level covariate entered as a generic term cancels
across alternatives, a Box-Cox transform of a non-positive variable is
undefined, and an alternative-specific taste needs a defined alternative set.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "Term",
    "SpecSpace",
    "sign_violations",
    "delphos_reward",
]

_TRANSFORMS = ("linear", "log", "boxcox")
_TASTES = ("generic", "specific")

# Random-parameter distributions, in SearchLibrium's own codes ("n" normal,
# "ln" log-normal, "tn" truncated normal, "u" uniform, "t" triangular).
# ``None`` means a fixed coefficient.  This is the extension both Delphos
# papers leave to future work: they stop at the MNL, so their term tuple has
# no taste distribution and the action space cannot express a random
# parameter at all.
_DISTRIBUTIONS = (None, "n", "ln", "tn", "u", "t")

_SIGN_OPS = {
    "<0": lambda v: v < 0,
    "<=0": lambda v: v <= 0,
    ">0": lambda v: v > 0,
    ">=0": lambda v: v >= 0,
    "!=0": lambda v: v != 0,
}


@dataclass(frozen=True)
class Term:
    """One utility term in the Delphos representation."""

    variable: str
    transform: str = "linear"
    taste: str = "generic"
    interaction: str | None = None
    distribution: str | None = None

    def __post_init__(self) -> None:
        if self.transform not in _TRANSFORMS:
            raise ValueError(f"unknown transform {self.transform!r}")
        if self.taste not in _TASTES:
            raise ValueError(f"unknown taste {self.taste!r}")
        if self.distribution not in _DISTRIBUTIONS:
            raise ValueError(f"unknown distribution {self.distribution!r}")

    @property
    def is_random(self) -> bool:
        """True when the coefficient is a random parameter."""
        return self.distribution is not None

    def key(self) -> tuple:
        return (
            self.variable,
            self.transform,
            self.taste,
            self.interaction,
            self.distribution,
        )

    def changed(self, **kwargs) -> "Term":
        return replace(self, **kwargs)

    def __str__(self) -> str:  # pragma: no cover - display helper
        bits = [self.variable, self.transform, self.taste]
        if self.interaction:
            bits.append(f"x{self.interaction}")
        if self.distribution:
            bits.append(f"~{self.distribution}")
        return ":".join(bits)


class SpecSpace:
    """The modelling space and its feasibility mask.

    Parameters
    ----------
    attributes
        Attributes that vary across alternatives (travel time, cost, ...).
    covariates
        Person- or case-level variables.  These only identify a choice model
        through an interaction with an alternative or an attribute.
    alternatives
        Optional alternative names.  Alternative-specific tastes are only
        feasible when this is supplied.
    transformations, tastes
        The Delphos action lists.  Box-Cox is only offered for attributes
        listed in ``positive``.
    positive
        Attributes known to be strictly positive, so ``boxcox`` is defined.
    """

    def __init__(
        self,
        attributes: Iterable[str],
        covariates: Iterable[str] = (),
        alternatives: Sequence[str] | None = None,
        transformations: Sequence[str] = ("linear", "log"),
        tastes: Sequence[str] = ("generic",),
        positive: Iterable[str] = (),
        distributions: Sequence[str | None] = (None,),
    ) -> None:
        self.attributes = tuple(dict.fromkeys(attributes))
        self.covariates = tuple(dict.fromkeys(covariates))
        overlap = set(self.attributes) & set(self.covariates)
        if overlap:
            raise ValueError(
                f"variable(s) listed as both attribute and covariate: "
                f"{sorted(overlap)}"
            )
        self.alternatives = tuple(alternatives) if alternatives else None
        self.transformations = tuple(transformations)
        self.tastes = tuple(tastes)
        self.positive = set(positive)
        self.distributions = tuple(distributions)
        if not self.distributions:
            raise ValueError("at least one distribution option is required")
        for d in self.distributions:
            if d not in _DISTRIBUTIONS:
                raise ValueError(f"unknown distribution {d!r}")
        for t in self.transformations:
            if t not in _TRANSFORMS:
                raise ValueError(f"unknown transform {t!r}")
        for t in self.tastes:
            if t not in _TASTES:
                raise ValueError(f"unknown taste {t!r}")

    # ------------------------------------------------------------------
    # candidate terms
    # ------------------------------------------------------------------
    def terms(self) -> list[Term]:
        """All candidate terms in a fixed order (the action space)."""
        out: list[Term] = []
        for var in self.attributes + self.covariates:
            for tr in self.transformations:
                for ta in self.tastes:
                    if ta == "specific" and not self.alternatives:
                        continue
                    for dist in self.distributions:
                        out.append(Term(var, tr, ta, None, dist))
                    for cov in list(self.covariates) + list(self.alternatives or ()):
                        if cov == var:
                            continue
                        for dist in self.distributions:
                            out.append(Term(var, tr, ta, cov, dist))
        return out

    def varies_within_case(self, variable: str) -> bool:
        """Whether a variable differs across alternatives by itself."""
        return variable in self.attributes

    # ------------------------------------------------------------------
    # feasibility / masking
    # ------------------------------------------------------------------
    def feasible(
        self,
        state: Sequence[Term],
        term: Term,
        *,
        varies_within_case: Mapping[str, bool] | None = None,
    ) -> tuple[bool, str]:
        """Return ``(ok, reason)`` for adding ``term`` to ``state``."""
        present = {t.key() for t in state}
        if term.key() in present:
            return False, "term already present"

        # Terms that differ only in their distribution share one design
        # column, so they cannot coexist: change the distribution of the
        # existing term instead of adding a second copy of it.
        base = (term.variable, term.transform, term.taste, term.interaction)
        if any(
            (t.variable, t.transform, t.taste, t.interaction) == base
            for t in state
        ):
            return False, "term with the same components is already present"

        def varies(var: str) -> bool:
            if self.alternatives and var in self.alternatives:
                return True
            if varies_within_case is not None and var in varies_within_case:
                return bool(varies_within_case[var])
            return self.varies_within_case(var)

        if term.variable not in self.attributes + self.covariates:
            return False, f"unknown variable {term.variable!r}"
        allowed_interactions = set(self.covariates)
        if self.alternatives:
            allowed_interactions.update(self.alternatives)
        if (term.interaction is not None
                and term.interaction not in allowed_interactions):
            return False, f"interaction {term.interaction!r} is not a covariate"

        # A term that is constant across alternatives cancels in the logit.
        # It is only identified through an interaction with an alternative-
        # varying variable (or an alternative-specific constant).
        if not varies(term.variable) and term.interaction is None:
            return False, (
                f"{term.variable!r} does not vary across alternatives; "
                "enter it as an interaction, not a generic term"
            )
        if (term.interaction is not None
                and not varies(term.interaction)
                and not varies(term.variable)):
            return False, (
                "interaction has no alternative-varying component and cancels"
            )

        if term.transform == "boxcox" and term.variable not in self.positive:
            return False, (
                f"boxcox is undefined for non-positive {term.variable!r}"
            )
        if term.taste == "specific" and not self.alternatives:
            return False, "alternative-specific taste needs an alternative set"
        if term.distribution not in self.distributions:
            return False, (
                f"distribution {term.distribution!r} is not offered by this space"
            )
        return True, ""

    def mask(
        self,
        state: Sequence[Term],
        *,
        varies_within_case: Mapping[str, bool] | None = None,
    ) -> np.ndarray:
        """Boolean mask over :meth:`terms` for one add-action step."""
        return np.array(
            [self.feasible(state, t, varies_within_case=varies_within_case)[0]
             for t in self.terms()],
            dtype=bool,
        )

    def add(
        self,
        state: Sequence[Term],
        term: Term,
        *,
        varies_within_case: Mapping[str, bool] | None = None,
    ) -> list[Term]:
        ok, reason = self.feasible(state, term,
                                   varies_within_case=varies_within_case)
        if not ok:
            raise ValueError(reason)
        return list(state) + [term]

    def change(
        self,
        state: Sequence[Term],
        old: Term,
        new: Term,
        *,
        varies_within_case: Mapping[str, bool] | None = None,
    ) -> list[Term]:
        """Replace ``old`` with ``new``: the Delphos ``change`` action.

        ``new`` is checked against the state *without* the old term, so a term
        may change into a configuration that only becomes feasible once it
        leaves its slot, and can never duplicate a surviving term.
        """
        state = list(state)
        if old not in state:
            raise ValueError(f"cannot change {old!r}: it is not in the state")
        if new == old:
            raise ValueError("a change must alter at least one term component")
        rest = [t for t in state if t != old]
        ok, reason = self.feasible(rest, new,
                                   varies_within_case=varies_within_case)
        if not ok:
            raise ValueError(reason)
        return rest + [new]

    def variants(
        self,
        state: Sequence[Term],
        term: Term,
        *,
        varies_within_case: Mapping[str, bool] | None = None,
    ) -> list[Term]:
        """Feasible single-term ``change`` targets for ``term`` in ``state``."""
        if term not in state:
            raise ValueError(f"cannot vary {term!r}: it is not in the state")
        rest = [t for t in state if t != term]
        covs: list[str | None] = [None]
        covs += list(self.covariates) + list(self.alternatives or ())
        out: list[Term] = []
        for tr in self.transformations:
            for ta in self.tastes:
                for cov in covs:
                    if cov == term.variable:
                        continue
                    for dist in self.distributions:
                        cand = Term(term.variable, tr, ta, cov, dist)
                        if cand == term:
                            continue
                        if self.feasible(rest, cand,
                                         varies_within_case=varies_within_case)[0]:
                            out.append(cand)
        return out

    # ------------------------------------------------------------------
    # state encoding
    # ------------------------------------------------------------------
    def encode(self, state: Sequence[Term]) -> np.ndarray:
        """Multi-hot encoding of a state, in the fixed action order."""
        index = {t.key(): i for i, t in enumerate(self.terms())}
        vec = np.zeros(len(index), dtype=np.int8)
        for t in state:
            i = index.get(t.key())
            if i is not None:
                vec[i] = 1
        return vec

    def decode(self, vector: Sequence[int]) -> list[Term]:
        """Inverse of :meth:`encode`."""
        terms = self.terms()
        if len(vector) != len(terms):
            raise ValueError("vector length does not match the action space")
        return [t for t, v in zip(terms, vector) if int(v)]


# ---------------------------------------------------------------------------
# reward
# ---------------------------------------------------------------------------
def sign_violations(
    coefficients: Mapping[str, float],
    expected: Mapping[str, str],
) -> list[str]:
    """Return a human-readable list of behavioural-sign violations.

    ``expected`` maps a coefficient name to one of ``"<0"``, ``"<=0"``,
    ``">0"``, ``">=0"`` or ``"!=0"``.  Names also match by prefix, so
    ``b_crash`` covers ``b_crash_c1`` and ``b_crash_c2``.
    """
    out: list[str] = []
    for name, op in expected.items():
        if op not in _SIGN_OPS:
            raise ValueError(f"unknown sign operator {op!r}")
        test = _SIGN_OPS[op]
        matched = False
        for key, value in coefficients.items():
            if str(key) == str(name) or str(key).startswith(str(name)):
                matched = True
                try:
                    v = float(value)
                except Exception:
                    out.append(f"{key} is not numeric ({value!r})")
                    continue
                if not np.isfinite(v) or not test(v):
                    out.append(f"{key}={v:.6g} violates {op}")
        if not matched:
            out.append(f"{name} is absent")
    return out


def delphos_reward(
    log_likelihood: float,
    null_log_likelihood: float,
    n_obs: int,
    n_params: int,
    *,
    n_alternatives: int | None = None,
    converged: bool = True,
    behavioural_ok: bool = True,
    metric: str = "bic",
    weights: Mapping[str, float] | None = None,
    invalid_reward: float | None = None,
) -> float:
    """Scaled specification reward, following Delphos Eq. (12) and Table 1.

    A non-converged fit, a behavioural violation or a missing log-likelihood
    returns ``invalid_reward``.  Otherwise the reward is the per-observation
    improvement over the null model, optionally penalised for the number of
    parameters.

    Parameters
    ----------
    metric
        ``"ll"``, ``"aic"``, ``"bic"``, ``"r2"``, ``"adj_r2"`` or ``"tanh"``.
        ``"bic"`` matches the significance-constrained total-BIC criterion
        already in use.  ``"tanh"`` is the form the reference Delphos
        implementation returns -- ``tanh`` of the per-observation improvement
        over the null model -- which bounds the reward to (-1, 1) and keeps
        Q-learning targets on a fixed scale.  Unlike the penalised metrics it
        is not clipped at zero, so a model worse than the null scores negative
        and stays ordered below a model that merely matches it.
    weights
        Optional ``{metric: weight}`` mixture.  When supplied, ``metric`` is
        ignored and the weighted sum is returned.
    invalid_reward
        Reward returned for a non-converged fit or a behavioural violation.
        Defaults to ``-1.0`` when ``metric="tanh"`` (the reference
        implementation's floor, and a stronger signal than a zero reward, which
        is indistinguishable from a model that merely matches the null) and to
        ``0.0`` otherwise, so the metric's own scale is never violated.
    """
    if invalid_reward is None:
        invalid_reward = -1.0 if metric == "tanh" else 0.0
    if not converged or not behavioural_ok:
        return float(invalid_reward)
    n = max(int(n_obs), 1)
    k = max(int(n_params), 0)
    ll = float(log_likelihood)
    ll0 = float(null_log_likelihood)
    if not np.isfinite(ll) or not np.isfinite(ll0):
        return float(invalid_reward)

    improvement = (ll - ll0) / n
    base = max(0.0, improvement)
    if n_alternatives is not None and n_alternatives > 1:
        base = min(base, float(np.log(n_alternatives)))
    aic = max(0.0, base - k / n)
    bic = max(0.0, base - k * np.log(max(n, 2)) / (2.0 * n))
    r2 = 0.0 if ll0 == 0 else max(0.0, 1.0 - ll / ll0)
    adj_r2 = 0.0 if ll0 == 0 else max(0.0, 1.0 - (ll - k) / ll0)

    table = {
        "ll": base,
        "aic": aic,
        "bic": bic,
        "r2": r2,
        "adj_r2": adj_r2,
        # bounded form used by the reference Delphos implementation; applied
        # to the unclipped improvement so worse-than-null models score below it
        "tanh": float(np.tanh(improvement)),
    }
    if weights:
        total = 0.0
        for name, w in weights.items():
            if name not in table:
                raise ValueError(f"unknown reward metric {name!r}")
            total += float(w) * table[name]
        return float(total)
    if metric not in table:
        raise ValueError(f"unknown reward metric {metric!r}")
    return float(table[metric])
