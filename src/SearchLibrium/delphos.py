"""Delphos-style specification search, wired into SearchLibrium's estimators.

This ports the framework of Nova, Hess & van Cranenburgh (2026,
arXiv:2506.06410) and its multitask extension (arXiv:2609.18441v1) into
SearchLibrium.  The reusable pieces are:

* **terms** -- a utility specification is a set of ``Term`` objects
  ``(variable, transform, taste, interaction, distribution)`` built from
  :mod:`SearchLibrium.spec_grammar`, so the same state carries both the
  MNL decisions the papers search over and the random-parameter decision they
  leave to future work;
* **actions** -- ``add`` a term, ``change`` one component of a term, or
  ``terminate``, with every action masked through the grammar's identification
  rules before it is offered;
* **environment** -- :class:`SpecEnvironment` turns a state into a design
  matrix, fits it with :class:`~SearchLibrium.multinomial_logit.MultinomialLogit`
  or :class:`~SearchLibrium.MixedLogit.MixedLogit`, and returns the Delphos
  reward (fit improvement over the null model, net of parsimony, hard-gated on
  convergence and behavioural signs);
* **search** -- :class:`DelphosSearch` runs episodes against the environment
  with a pluggable policy.  :class:`LinearQPolicy` is the bundled learner: a
  linear Monte-Carlo Q-learner over the masked action space, with no new
  dependencies.  It is deliberately *not* the papers' DeepSet-Q network; the
  policy interface is where such a network would be plugged in, and the state,
  action and reward definitions it needs are all implemented here.

Fits are plain maximum likelihood (``l1_penalty`` and ``l2_penalty`` are set to
zero), so ``loglik`` and ``bic`` are unpenalised values.

Three components follow the reference implementation (``gnova3/Delphos``, which
carries no licence, so the ideas are reimplemented rather than copied):

* a bounded ``"tanh"`` reward and a configurable floor for invalid fits, so
  Q-learning targets stay on a fixed scale and a failed fit is distinguishable
  from a model that merely matches the null;
* a cache keyed by specification signature, so a budget counts distinct
  specifications rather than episodes;
* a free-parameter ceiling, above which a specification is recorded as skipped
  instead of being estimated.

Example
-------
>>> from SearchLibrium import load_travel_mode_data
>>> from SearchLibrium.delphos import DelphosSearch, SpecEnvironment
>>> df = load_travel_mode_data()
>>> env = SpecEnvironment(
...     df, attributes=["wait", "gcost"], covariates=["income"],
...     alternatives=["air", "train", "bus", "car"], base_alt="car",
...     model="auto", n_draws=100,
... )
>>> result = DelphosSearch(env, max_terms=4).run(episodes=15)
>>> best = result.best()
>>> [str(t) for t in best.terms], round(best.reward, 5), best.converged
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

try:  # pragma: no cover - package import
    from .MixedLogit import MixedLogit
    from .multinomial_logit import MultinomialLogit
    from .spec_grammar import SpecSpace, Term, delphos_reward, sign_violations
except ImportError:  # pragma: no cover - flat import when run from source
    from MixedLogit import MixedLogit
    from multinomial_logit import MultinomialLogit
    from spec_grammar import SpecSpace, Term, delphos_reward, sign_violations

__all__ = [
    "SpecEstimate",
    "SpecEnvironment",
    "SpecJournal",
    "DelphosSearch",
    "RandomPolicy",
    "LinearQPolicy",
]

_CHOSEN = ("yes", "1", 1, True)


# ---------------------------------------------------------------------------
# one estimated candidate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpecEstimate:
    """The outcome of submitting one specification to the environment."""

    terms: tuple[Term, ...]
    model: str
    loglik: float
    null_loglik: float
    n_obs: int
    n_params: int
    bic: float
    aic: float
    reward: float
    converged: bool
    coefficients: Mapping[str, float] = field(default_factory=dict)
    stderrs: Mapping[str, float] = field(default_factory=dict)
    pvalues: Mapping[str, float] = field(default_factory=dict)
    violations: tuple[str, ...] = ()
    seconds: float = 0.0
    error: str | None = None
    skipped: bool = False

    @property
    def key(self) -> tuple:
        # a specification is a set of terms: two orderings are the same model
        return tuple(sorted((t.key() for t in self.terms), key=repr))

    def describe(self) -> str:  # pragma: no cover - display helper
        terms = ", ".join(str(t) for t in self.terms)
        return (
            f"{self.model} k={self.n_params} ll={self.loglik:.3f} "
            f"bic={self.bic:.3f} reward={self.reward:.6f} "
            f"conv={self.converged} [{terms}]"
        )


# ---------------------------------------------------------------------------
# estimation environment
# ---------------------------------------------------------------------------
class SpecEnvironment:
    """Estimate a Delphos specification and score it with the Delphos reward.

    Parameters
    ----------
    df
        Long-format data, one row per alternative per choice situation.
    attributes, covariates, alternatives, base_alt
        The modelling space.  ``positive`` lists the attributes for which a
        Box-Cox transform is defined.  ``covariates`` are constant within a choice
        situation and are only identified through an interaction; alternative
        labels may also be used as interactions, giving alternative-specific
        coefficients.
    space
        Pre-built :class:`SpecSpace`; when omitted it is constructed from the
        arguments above.
    model
        ``"mnl"``, ``"mxl"`` or ``"auto"`` (default).  ``"auto"`` fits a mixed
        logit as soon as the specification contains a random parameter.
    n_draws, maxiter, ftol, gtol
        Estimation settings.  ``n_draws`` is ignored by the MNL.
    metric
        Reward variant passed to :func:`delphos_reward` (``"bic"`` default).
        ``"tanh"`` gives the bounded, reference-implementation reward.
    invalid_reward
        Reward assigned to a non-converged fit, a behavioural violation or a
        skipped specification.  Defaults to the metric's floor: ``-1.0`` for
        ``metric="tanh"`` (the reference implementation's value), ``0.0``
        otherwise.
    max_free_parameters
        Skip a specification whose design has more free parameters than this,
        without spending a fit on it, and record it as
        :attr:`SpecEstimate.skipped`.  ``None`` disables the ceiling.
    use_cache
        Reuse the outcome of an identical earlier specification, keyed on the
        specification's terms in any order.  ``cache_hits`` counts the fits
        saved and ``n_fits`` the submissions actually estimated.  The cache
        assumes the environment is not modified after construction -- data,
        space, estimator settings and Box-Cox lambdas are all fixed at that
        point -- so it has no invalidation step.
    expected_signs
        ``{variable: "<0"}`` behavioural expectations.  A specification whose
        coefficients violate one is gated to zero reward, as in the papers.
    boxcox_lambdas
        Grid profiled once per Box-Cox variable *when the environment is
        built*; the lambda with the best univariate BIC is frozen into the
        column.  ``profile_fits`` records how many fits the profile spent, so
        they can be excluded from a fit budget.  (Estimating lambda jointly
        through ``transvars`` is singular for these designs.)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        attributes: Iterable[str] | None = None,
        covariates: Iterable[str] = (),
        *,
        space: SpecSpace | None = None,
        positive: Iterable[str] = (),
        transformations: Sequence[str] = ("linear", "log"),
        tastes: Sequence[str] = ("generic",),
        distributions: Sequence[str | None] = (None, "n", "ln"),
        alternatives: Sequence[str] | None = None,
        base_alt: str | None = None,
        id_col: str = "individual",
        alt_col: str = "mode",
        choice_col: str = "choice",
        panel_col: str | None = None,
        chosen_values: Sequence = _CHOSEN,
        include_ascs: bool = True,
        model: str = "auto",
        n_draws: int = 200,
        maxiter: int = 500,
        ftol: float = 1e-8,
        gtol: float = 1e-6,
        metric: str = "bic",
        invalid_reward: float | None = None,
        max_free_parameters: int | None = None,
        use_cache: bool = True,
        expected_signs: Mapping[str, str] | None = None,
        boxcox_lambdas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
        seed: int = 0,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.alt = self.df[alt_col].astype(str).to_numpy()
        self.ids = self.df[id_col].to_numpy()
        self.panel = self.df[panel_col].to_numpy() if panel_col else self.ids
        self.y = self._choice_vector(choice_col, chosen_values)
        self.alternatives = list(
            dict.fromkeys(alternatives or self.alt.tolist())
        )
        if len(self.alternatives) < 2:
            raise ValueError("at least two alternatives are required")
        self.base_alt = base_alt or self.alternatives[-1]
        if self.base_alt not in self.alternatives:
            raise ValueError(f"base_alt {self.base_alt!r} is not an alternative")
        self.include_ascs = bool(include_ascs)
        self.model = model
        self.n_draws = int(n_draws)
        self.maxiter = int(maxiter)
        self.ftol = float(ftol)
        self.gtol = float(gtol)
        self.metric = metric
        self.expected_signs = dict(expected_signs or {})
        self.boxcox_lambdas = tuple(float(v) for v in boxcox_lambdas)
        self.seed = int(seed)
        self.invalid_reward = float(
            (-1.0 if metric == "tanh" else 0.0)
            if invalid_reward is None else invalid_reward
        )
        self.max_free_parameters = (
            None if max_free_parameters is None else int(max_free_parameters)
        )
        self.use_cache = bool(use_cache)

        if space is None:
            space = SpecSpace(
                attributes=attributes or (),
                covariates=covariates,
                alternatives=self.alternatives,
                positive=positive,
                transformations=transformations,
                tastes=tastes,
                distributions=distributions,
            )
        self.space = space

        sizes = self.df.groupby(id_col).size().to_numpy(float)
        self.n_obs = int(sizes.size)
        self.null_loglik = float(-np.sum(np.log(sizes)))

        self._col_cache: dict[tuple, list[tuple[str, np.ndarray]]] = {}
        self._bc_lambda: dict[str, float | None] = {}
        self.profile_fits = 0
        self._cache: dict[tuple, SpecEstimate] = {}
        self.cache_hits = 0
        self.n_fits = 0
        self._profile_boxcox()

    # -- data helpers ------------------------------------------------------
    def _choice_vector(self, choice_col: str, chosen_values: Sequence) -> np.ndarray:
        raw = self.df[choice_col].to_numpy()
        if np.issubdtype(raw.dtype, np.number):
            return (raw != 0).astype(int)
        return np.isin(raw.astype(str), [str(v) for v in chosen_values]).astype(int)

    def _power(self, x: np.ndarray, lam: float) -> np.ndarray:
        if lam == 0.0:
            if np.any(x <= 0):
                raise ValueError("boxcox with lambda=0 needs strictly positive data")
            return np.log(x)
        return (np.power(x, lam) - 1.0) / lam

    def _covariate_values(self, name: str) -> np.ndarray:
        if name in self.alternatives:
            return (self.alt == name).astype(float)
        return self.df[name].to_numpy(float)

    def _profile_boxcox(self) -> None:
        """Profile every Box-Cox lambda once, at construction time.

        Profiling inside :meth:`estimate` would charge up to one fit per grid
        value to a single submitted specification, so a candidate that includes
        a Box-Cox term would cost five fits while its neighbours cost one.  The
        fits are spent here instead and counted in :attr:`profile_fits`, which
        keeps each submission a one-fit event for budget comparisons.
        """
        if "boxcox" not in self.space.transformations:
            return
        for variable in self.space.positive:
            x = self.df[variable].to_numpy(float)
            best: tuple[float | None, float] = (None, np.inf)
            for lam in self.boxcox_lambdas:
                try:
                    col = self._power(x, lam)
                except Exception:
                    continue
                self.profile_fits += 1
                try:
                    m = self._fit_mnl(np.column_stack([col]),
                                      [f"bc[{variable}]"])
                except Exception:
                    continue
                bic = float(getattr(m, "bic", np.inf))
                if np.isfinite(bic) and bic < best[1]:
                    best = (lam, bic)
            self._bc_lambda[variable] = best[0]

    def boxcox_lambda(self, variable: str) -> float:
        """Frozen Box-Cox lambda, profiled when the environment was built."""
        if variable not in self._bc_lambda:
            raise KeyError(
                f"no Box-Cox lambda for {variable!r}: list it in positive= "
                "when constructing the environment"
            )
        lam = self._bc_lambda[variable]
        if lam is None:
            raise ValueError(f"no admissible Box-Cox lambda for {variable!r}")
        return lam

    def _term_columns(self, term: Term) -> list[tuple[str, np.ndarray]]:
        key = term.key()
        if key in self._col_cache:
            return self._col_cache[key]

        x = self.df[term.variable].to_numpy(float)
        if term.transform == "log":
            x = np.log1p(x)
            label = f"log.{term.variable}"
        elif term.transform == "boxcox":
            lam = self.boxcox_lambda(term.variable)
            x = self._power(x, lam)
            label = f"bc.{term.variable}({lam:g})"
        else:
            label = term.variable

        if term.interaction:
            if term.transform == "boxcox":
                raise ValueError(
                    "boxcox cannot be combined with an interaction: the "
                    "profile-free lambda applies to the base variable only"
                )
            x = x * self._covariate_values(term.interaction)
            label = f"{label}:{term.interaction}"

        if term.taste == "generic":
            out = [(label, x)]
        else:
            out = [
                (f"{label}[{a}]", x * (self.alt == a))
                for a in self.alternatives
                if a != self.base_alt
            ]
        self._col_cache[key] = out
        return out

    def _design(
        self, state: Sequence[Term]
    ) -> tuple[list[str], list[np.ndarray], dict[str, str], dict[str, Term]]:
        names: list[str] = []
        cols: list[np.ndarray] = []
        randvars: dict[str, str] = {}
        origin: dict[str, Term] = {}
        if self.include_ascs:
            for a in self.alternatives:
                if a == self.base_alt:
                    continue
                names.append(f"asc[{a}]")
                cols.append((self.alt == a).astype(float))
        for term in state:
            for name, values in self._term_columns(term):
                if name in names:
                    raise ValueError(f"duplicate design column {name!r}")
                names.append(name)
                cols.append(values)
                origin[name] = term
                if term.distribution:
                    randvars[name] = term.distribution
        if not names:
            raise ValueError("the specification is empty")
        return names, cols, randvars, origin

    # -- estimation --------------------------------------------------------
    def _fit_mnl(self, X: np.ndarray, names: list[str]):
        model = MultinomialLogit()
        model.setup(
            X=X, y=self.y, varnames=names, alts=self.alt, ids=self.ids,
            isvars=[], transvars=[], fit_intercept=False,
            maxiter=self.maxiter, ftol=self.ftol, gtol=self.gtol,
            l1_penalty=0.0, l2_penalty=0.0,
        )
        model.fit()
        return model

    def _fit(self, X: np.ndarray, names: list[str], randvars: Mapping[str, str]):
        use_mxl = self.model == "mxl" or (self.model == "auto" and bool(randvars))
        if use_mxl and not randvars:
            raise ValueError("a mixed logit needs at least one random parameter")
        if self.model == "mnl" and randvars:
            raise ValueError(
                "random parameters need model='mxl' or model='auto'"
            )
        if not use_mxl:
            return self._fit_mnl(X, names)
        model = MixedLogit()
        model.setup(
            X=X, y=self.y, varnames=names, alts=self.alt, ids=self.ids,
            isvars=[], transvars=[], randvars=dict(randvars),
            panels=self.panel, n_draws=self.n_draws, fit_intercept=False,
            maxiter=self.maxiter, ftol=self.ftol, gtol=self.gtol,
            l1_penalty=0.0, reg_penalty=0.0, sd_penalty=0.0,
            draw_seed=self.seed,
        )
        model.fit()
        return model

    def estimate(self, state: Sequence[Term]) -> SpecEstimate:
        """Fit ``state`` unless an identical specification was already fitted.

        The same specification can be reached by many different action
        sequences, so without the cache a search budget would scale with the
        number of episodes rather than with the number of distinct
        specifications.
        """
        key = tuple(sorted((t.key() for t in state), key=repr))
        if self.use_cache:
            cached = self._cache.get(key)
            if cached is not None:
                self.cache_hits += 1
                return cached
        estimate = self._estimate_uncached(state)
        if self.use_cache:
            self._cache[key] = estimate
        return estimate

    def _invalid_estimate(
        self,
        state: Sequence[Term],
        *,
        error: str,
        n_params: int = 0,
        model: str = "mnl",
        skipped: bool = False,
        seconds: float = 0.0,
    ) -> SpecEstimate:
        """The outcome for a specification that was not, or could not be, fitted.

        The rejected-by-ceiling and raised-an-exception paths share this
        constructor so they cannot drift apart; one of them forgetting the
        reward floor is exactly the asymmetry that makes a journal report
        nonsense.
        """
        return SpecEstimate(
            terms=tuple(state), model=model, loglik=float("nan"),
            null_loglik=self.null_loglik, n_obs=self.n_obs, n_params=n_params,
            bic=float("nan"), aic=float("nan"), reward=self.invalid_reward,
            converged=False, error=error, skipped=skipped, seconds=seconds,
        )

    def _estimate_uncached(self, state: Sequence[Term]) -> SpecEstimate:
        """Fit ``state`` and return its metrics and reward."""
        state = list(state)
        start = time.time()
        try:
            names, cols, randvars, origin = self._design(state)
            model_name = ("mixed_logit"
                          if (self.model != "mnl" and randvars) else "mnl")
            if (self.max_free_parameters is not None
                    and len(names) > self.max_free_parameters):
                return self._invalid_estimate(
                    state, n_params=len(names), model=model_name, skipped=True,
                    error=(f"skipped: {len(names)} free parameters exceed the "
                           f"limit of {self.max_free_parameters}"),
                    seconds=time.time() - start,
                )
            X = np.column_stack(cols).astype(float)
            self.n_fits += 1
            model = self._fit(X, names, randvars)
        except Exception as exc:
            return self._invalid_estimate(
                state, error=f"{type(exc).__name__}: {exc}",
                seconds=time.time() - start,
            )

        coeffs = dict(zip(getattr(model, "coeff_names", []),
                          np.asarray(getattr(model, "coeff_est", []), float)))
        ses = dict(zip(getattr(model, "coeff_names", []),
                       np.asarray(getattr(model, "stderr", []), float)))
        pvals = dict(zip(getattr(model, "coeff_names", []),
                         np.asarray(getattr(model, "pvalues", []), float)))
        k = len(coeffs)
        loglik = float(getattr(model, "loglik", float("nan")))
        bic = float(getattr(model, "bic", float("nan")))
        aic = float(getattr(model, "aic", float("nan")))
        converged = bool(getattr(model, "converged", False))

        violations: list[str] = []
        if self.expected_signs:
            expected = {}
            for name, term in origin.items():
                op = self.expected_signs.get(term.variable)
                if op is not None:
                    expected[name] = op
            violations = sign_violations(coeffs, expected)

        reward = delphos_reward(
            loglik, self.null_loglik, self.n_obs, k,
            converged=converged, behavioural_ok=not violations,
            metric=self.metric, invalid_reward=self.invalid_reward,
        )
        return SpecEstimate(
            terms=tuple(state),
            model=model_name,
            loglik=loglik, null_loglik=self.null_loglik, n_obs=self.n_obs,
            n_params=k, bic=bic, aic=aic, reward=reward, converged=converged,
            coefficients=coeffs, stderrs=ses, pvalues=pvals,
            violations=tuple(violations), seconds=time.time() - start,
        )

    # -- action space ------------------------------------------------------
    def feasible(self, state: Sequence[Term], term: Term) -> tuple[bool, str]:
        """Grammar feasibility plus the rules that depend on the data.

        The grammar is data-blind, so it cannot know that a log transform of a
        variable with negative values is undefined, or that Box-Cox is being
        combined with an interaction the profiled lambda cannot reach.
        """
        ok, reason = self.space.feasible(state, term)
        if not ok:
            return ok, reason
        if term.transform == "log":
            values = self.df[term.variable].to_numpy(float)
            if np.any(values <= -1):
                return False, f"log is undefined for negative {term.variable!r}"
        if term.transform == "boxcox" and term.interaction:
            return False, "boxcox cannot be combined with an interaction"
        return True, ""

    def actions(self, state: Sequence[Term]) -> list[tuple]:
        """Masked actions for ``state``: adds, changes, then terminate."""
        state = list(state)
        adds = [
            ("add", term)
            for term in self.space.terms()
            if self.feasible(state, term)[0]
        ]
        changes: list[tuple] = []
        for term in state:
            for new in self.space.variants(state, term):
                if self.feasible([t for t in state if t != term], new)[0]:
                    changes.append(("change", term, new))
        return adds + changes + [("terminate",)]

    def apply(self, state: Sequence[Term], action: tuple) -> list[Term]:
        if action[0] == "add":
            return self.space.add(state, action[1])
        if action[0] == "change":
            return self.space.change(state, action[1], action[2])
        raise ValueError(f"{action[0]!r} does not produce a new state")


# ---------------------------------------------------------------------------
# journal of attempted specifications
# ---------------------------------------------------------------------------
@dataclass
class SpecJournal:
    """Every distinct specification the search submitted, and its outcome."""

    estimates: list[SpecEstimate] = field(default_factory=list)
    seen: set = field(default_factory=set)
    duplicates: int = 0

    def add(self, est: SpecEstimate) -> bool:
        if est.key in self.seen:
            self.duplicates += 1
            return False
        self.seen.add(est.key)
        self.estimates.append(est)
        return True

    def best(self) -> SpecEstimate | None:
        ok = [e for e in self.estimates if e.converged]
        if not ok:
            return None
        return max(ok, key=lambda e: (e.reward, -e.n_params))

    def pareto(self) -> list[SpecEstimate]:
        """Converged specifications not dominated on (reward up, params down)."""
        pts = [e for e in self.estimates if e.converged]
        out = []
        for a in pts:
            dominated = any(
                b is not a
                and b.reward >= a.reward
                and b.n_params <= a.n_params
                and (b.reward > a.reward or b.n_params < a.n_params)
                for b in pts
            )
            if not dominated:
                out.append(a)
        return sorted(out, key=lambda e: (-e.reward, e.n_params))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "terms": "; ".join(str(t) for t in e.terms),
                    "model": e.model,
                    "k": e.n_params,
                    "loglik": e.loglik,
                    "bic": e.bic,
                    "reward": e.reward,
                    "converged": e.converged,
                    "skipped": e.skipped,
                    "error": e.error,
                }
                for e in self.estimates
            ]
        )


# ---------------------------------------------------------------------------
# policies
# ---------------------------------------------------------------------------
class RandomPolicy:
    """Uniform exploration over the masked action space (baseline)."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def choose(self, state: Sequence[Term], actions: list[tuple], space=None) -> int:
        return int(self.rng.integers(len(actions)))

    def learn(self, trajectory, reward: float, space=None) -> None:
        return None


class LinearQPolicy:
    """Linear Monte-Carlo Q-learner over the masked action space.

    Each action is mapped to the term it targets (``add`` and ``change``) or to
    the terminate row, and its value is ``w[row] · [state multi-hot, 1]``.  That
    is the same state/action/reward contract the papers' DeepSet-Q consumes,
    without the neural encoder; swap in such an encoder by implementing
    ``choose``/``learn``.
    """

    def __init__(
        self,
        n_terms: int,
        term_index: Mapping[tuple, int] | None = None,
        *,
        alpha: float = 0.15,
        gamma: float = 0.9,
        epsilon: float = 0.3,
        min_epsilon: float = 0.02,
        decay: float = 0.995,
        seed: int = 0,
    ) -> None:
        self.n_terms = int(n_terms)
        self.index = dict(term_index or {})
        self.w = np.zeros((self.n_terms + 1, self.n_terms + 1), float)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.min_epsilon = float(min_epsilon)
        self.decay = float(decay)
        self.rng = np.random.default_rng(seed)

    def features(self, state: Sequence[Term], space: SpecSpace) -> np.ndarray:
        vec = np.zeros(self.n_terms + 1, float)
        vec[-1] = 1.0  # bias
        for term in state:
            i = self.index.get(term.key())
            if i is not None:
                vec[i] = 1.0
        return vec

    def _row(self, action: tuple) -> int:
        if action[0] == "terminate":
            return self.n_terms
        target = action[1] if action[0] == "add" else action[2]
        i = self.index.get(target.key())
        return self.n_terms if i is None else i

    def values(self, state, actions, space) -> np.ndarray:
        f = self.features(state, space)
        return np.array([float(self.w[self._row(a)] @ f) for a in actions])

    def choose(self, state, actions, space) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(actions)))
        return int(np.argmax(self.values(state, actions, space)))

    def learn(self, trajectory, reward: float, space) -> None:
        """Every-visit Monte-Carlo update of the visited action rows."""
        n = len(trajectory)
        for t, (state, action) in enumerate(trajectory):
            target = (self.gamma ** (n - 1 - t)) * float(reward)
            f = self.features(state, space)
            row = self._row(action)
            self.w[row] += self.alpha * (target - float(self.w[row] @ f)) * f
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay)


# ---------------------------------------------------------------------------
# the search driver
# ---------------------------------------------------------------------------
class DelphosSearch:
    """Run Delphos episodes against a :class:`SpecEnvironment`.

    Each episode starts from the null specification and applies masked
    ``add``/``change`` actions until ``terminate`` (or ``max_steps``), then
    submits the state for estimation.  The reward feeds the policy.
    """

    def __init__(
        self,
        env: SpecEnvironment,
        policy=None,
        *,
        max_terms: int = 8,
        max_steps: int = 12,
        seed: int = 0,
        verbose: bool = False,
    ) -> None:
        self.env = env
        self.max_terms = int(max_terms)
        self.max_steps = int(max_steps)
        self.verbose = verbose
        self.journal = SpecJournal()
        if policy is None:
            policy = LinearQPolicy(
                len(env.space.terms()),
                term_index={t.key(): i for i, t in enumerate(env.space.terms())},
                seed=seed,
            )
        self.policy = policy

    def _episode(self) -> tuple[list[Term], list[tuple]]:
        state: list[Term] = []
        trajectory: list[tuple] = []
        for _ in range(self.max_steps):
            actions = self.env.actions(state)
            if not actions:
                break
            idx = self.policy.choose(state, actions, self.env.space)
            action = actions[min(idx, len(actions) - 1)]
            trajectory.append((list(state), action))
            if action[0] == "terminate":
                break
            state = self.env.apply(state, action)
            if len(state) >= self.max_terms:
                trajectory.append((list(state), ("terminate",)))
                break
        return state, trajectory

    def run(self, episodes: int = 30) -> SpecJournal:
        for ep in range(int(episodes)):
            state, trajectory = self._episode()
            est = self.env.estimate(state)
            self.journal.add(est)
            self.policy.learn(trajectory, est.reward, self.env.space)
            if self.verbose:
                print(f"[episode {ep}] {est.describe()}")
        return self.journal
