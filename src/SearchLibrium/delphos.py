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
  matrix, fits it with the selected estimator family (MNL, mixed logit,
  random regret, mixed random regret, ordered logit/probit, latent class, or
  the Larch wrappers), and returns the Delphos reward (fit improvement over
  the null model, net of parsimony, hard-gated on convergence and behavioural
  signs);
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
    from ._choice_model import ranking_measures
    from .MixedLogit import MixedLogit
    from .multinomial_logit import MultinomialLogit
    from .spec_grammar import SpecSpace, Term, delphos_reward, sign_violations
except ImportError:  # pragma: no cover - flat import when run from source
    from _choice_model import ranking_measures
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

# Model names accepted by SpecEnvironment.  The aliases keep the old
# mnl/mxl/auto spelling while allowing the term grammar to drive the other
# estimators that SearchLibrium already provides.
_MODEL_ALIASES = {
    "auto": "auto",
    "mnl": "mnl",
    "multinomial": "mnl",
    "multinomial_logit": "mnl",
    "mxl": "mxl",
    "mixed_logit": "mxl",
    "random_regret": "random_regret",
    "rrm": "random_regret",
    "mixed_random_regret": "mixed_random_regret",
    "mixed_rrm": "mixed_random_regret",
    "ordered_logit": "ordered_logit",
    "ordered_probit": "ordered_probit",
    "latent_class": "latent_class",
    "lc": "latent_class",
    "larch_mnl": "larch_mnl",
    "larch_mixed": "larch_mixed",
    "larch_latent_class": "larch_latent_class",
}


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
    # Number of choice situations the BIC penalty was formed on.  A plain logit
    # and a mixed logit on the same rows must report the same base, otherwise
    # their BICs are not comparable; see ``n_obs`` for the frame's trip count.
    n_bic: int = 0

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
def _estimated_parameters(names: Sequence[str],
                          randvars: Mapping[str, str]) -> int:
    """Parameters a specification estimates: one per column, one SD per random."""
    return len(names) + len(randvars)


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
        Estimator family: ``"mnl"``, ``"mxl"``, ``"random_regret"``,
        ``"mixed_random_regret"``, ``"ordered_logit"``, ``"ordered_probit"``,
        ``"latent_class"``, ``"larch_mnl"``, ``"larch_mixed"``,
        ``"larch_latent_class"``, or ``"auto"`` (default).  ``"auto"`` fits a
        mixed logit as soon as the specification contains a random parameter
        and a plain logit otherwise.  Model-specific options (``n_classes``,
        ``class_params_spec``, ``member_params_spec``, ``membership_vars``,
        ``corvars``, ...) are passed through ``model_kwargs``.
    model_kwargs
        Constructor/setup options for the selected non-MNL estimator.  For
        latent class this is where the class and membership specifications
        live; for Larch it can carry ``corvars``/``engine`` settings.  Random
        terms are rejected for estimators that cannot integrate them (latent
        class, ordered logit, fixed random regret).
    n_draws, maxiter, ftol, gtol
        Estimation settings.  ``n_draws`` is ignored by the MNL.
    sd_starts
        Starting values for the random-coefficient standard deviations.  A
        mixed logit is refitted from each value and the best likelihood is
        kept, because the simulated likelihood has local optima and a cold
        start can settle well short of the best fit.  ``(0.1,)`` -- the
        estimator's own default -- costs one optimisation per specification.
        The draws are identical across starts and across specifications, since
        ``draw_seed`` is the environment ``seed``, so starts differ only in
        where they begin and every specification is scored on the same draws.
    metric
        Reward variant passed to :func:`delphos_reward` (``"bic"`` default).
        ``"tanh"`` gives the bounded, reference-implementation reward.
    invalid_reward
        Reward assigned to a non-converged fit, a behavioural violation or a
        skipped specification.  Defaults to the metric's floor: ``-1.0`` for
        ``metric="tanh"`` (the reference implementation's value), ``0.0``
        otherwise.
    pval_penalty
        Log-likelihood penalty per coefficient with p above the estimator's
        threshold (0.05), handed to the estimator after it is set up.  The
        estimator's own default is 5.  It is charged to the reward only;
        ``loglik``, ``aic`` and ``bic`` never contain it.  ``0.0`` makes the
        reward pure likelihood -- the quantity a specification search should
        maximise -- while ``None`` keeps the estimator default and so leaves
        earlier searches reproducible.
    structural
        Variables every specification must contain, typically the alternative
        specific constants.  Episodes start from these terms and no ``change``
        action may replace them, so the search spends its budget on the
        remaining attributes instead of being free to drop the constants.
        A ``(variable, distribution)`` pair declares a *random* structural term:
        ``[("asc_transit", "n")]`` holds a normally distributed constant.  This
        is how a published model with random alternative specific constants is
        expressed, and it matters because a random parameter costs two
        parameters: a search that has to discover the randomness late, near a
        parameter ceiling, will not afford it.
    max_free_parameters
        Skip a specification that would estimate more parameters than this,
        without spending a fit on it, and record it as
        :attr:`SpecEstimate.skipped`.  The count is the number of estimated
        parameters -- one per design column plus one per random parameter --
        not the number of design columns, because a random coefficient costs
        a mean and a standard deviation.  ``None`` disables the ceiling.

        This is a parameter budget and is deliberately independent of the
        search's ``max_terms`` term budget: which one binds depends on how many
        terms the episode makes random, so neither can be derived from the
        other in advance.  ``actions`` stops offering growth the moment the
        tighter budget is reached, so an episode is never submitted over it.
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
        model_kwargs: Mapping | None = None,
        n_draws: int = 200,
        sd_starts: Sequence[float] = (0.1,),
        maxiter: int = 500,
        ftol: float = 1e-8,
        gtol: float = 1e-6,
        metric: str = "bic",
        invalid_reward: float | None = None,
        pval_penalty: float | None = None,
        structural: Iterable[str | tuple[str, str | None]] = (),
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
        key = str(model).lower()
        if key not in _MODEL_ALIASES:
            raise ValueError(
                f"unknown model {model!r}; choose one of "
                f"{sorted(set(_MODEL_ALIASES.values()))}")
        self.model = _MODEL_ALIASES[key]
        self.model_kwargs = dict(model_kwargs or {})
        self.n_draws = int(n_draws)
        self.sd_starts = tuple(float(v) for v in sd_starts) or (0.1,)
        self.optimisations = 0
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

        self.pval_penalty = (
            None if pval_penalty is None else float(pval_penalty)
        )
        declared: dict[str, str | None] = {}
        for item in structural:
            if isinstance(item, str):
                name, distribution = item, None
            else:
                name = str(item[0])
                distribution = item[1] if len(item) > 1 else None
            distribution = None if distribution is None else str(distribution)
            if name in declared and declared[name] != distribution:
                raise ValueError(
                    f"structural variable {name!r} declared with two "
                    "different distributions"
                )
            declared[name] = distribution
        self.structural = tuple(declared)
        self._structural_dist = declared
        known = {t.variable for t in self.space.terms()}
        unknown = [v for v in self.structural if v not in known]
        if unknown:
            raise ValueError(
                f"structural variables are not in the specification space: {unknown}"
            )
        unsupported = [d for d in declared.values()
                       if d is not None and d not in self.space.distributions]
        if unsupported:
            raise ValueError(
                f"distribution {unsupported[0]!r} is not offered by the space"
            )
        self._structural_set = frozenset(self.structural)

        sizes = self.df.groupby(id_col).size().to_numpy(float)
        self.n_obs = int(sizes.size)
        self.null_loglik = float(-np.sum(np.log(sizes)))

        self._col_cache: dict[tuple, list[tuple[str, np.ndarray]]] = {}
        self._param_cache: dict[tuple, int] = {}
        if self.max_free_parameters is not None and self.structural:
            # A structural start that is already over budget cannot produce a
            # single admissible episode, so fail here instead of skipping every
            # state for the length of the run.
            start = self.free_parameters(self.structural_terms)
            if start is not None and start > self.max_free_parameters:
                raise ValueError(
                    f"structural terms alone estimate {start} parameters, above "
                    f"max_free_parameters={self.max_free_parameters}"
                )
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
    def _setup_mnl(self, X: np.ndarray, names: list[str]):
        """A plain logit on this frame, set up but not estimated."""
        model = MultinomialLogit()
        model.setup(
            X=X, y=self.y, varnames=names, alts=self.alt, ids=self.ids,
            isvars=[], transvars=[], fit_intercept=False,
            maxiter=self.maxiter, ftol=self.ftol, gtol=self.gtol,
            l1_penalty=0.0, l2_penalty=0.0,
        )
        if self.pval_penalty is not None:
            model.pval_penalty = self.pval_penalty
        return model

    def _fit_mnl(self, X: np.ndarray, names: list[str]):
        model = self._setup_mnl(X, names)
        model.fit()
        self.optimisations += 1
        return model

    def _setup_mxl(self, X: np.ndarray, names: list[str],
                   randvars: Mapping[str, str], start: float):
        """A mixed logit on this frame, set up but not estimated."""
        model = MixedLogit()
        model.setup(
            X=X, y=self.y, varnames=names, alts=self.alt, ids=self.ids,
            isvars=[], transvars=[], randvars=dict(randvars),
            panels=self.panel, n_draws=self.n_draws, fit_intercept=False,
            maxiter=self.maxiter, ftol=self.ftol, gtol=self.gtol,
            l1_penalty=0.0, reg_penalty=0.0, sd_penalty=0.0,
            draw_seed=self.seed, random_sd_start=start,
        )
        if self.pval_penalty is not None:
            model.pval_penalty = self.pval_penalty
        return model

    def _model_kind(self, randvars: Mapping[str, str]) -> str:
        """Resolve ``model='auto'`` and reject incompatible random terms."""
        kind = self.model
        if kind == "auto":
            kind = "mxl" if randvars else "mnl"
        if kind in {"mnl", "random_regret", "ordered_logit",
                    "ordered_probit", "latent_class", "larch_mnl",
                    "larch_latent_class"} and randvars:
            raise ValueError(
                f"random parameters need a mixed model; model={kind!r} "
                "does not accept them (use mixed_logit, "
                "mixed_random_regret, larch_mixed or auto)")
        if kind in {"mxl", "mixed_random_regret", "larch_mixed"} and not randvars:
            raise ValueError(
                f"model={kind!r} needs at least one random parameter")
        return kind

    @staticmethod
    def _model_label(kind: str) -> str:
        return {
            "mnl": "mnl",
            "mxl": "mixed_logit",
            "random_regret": "random_regret",
            "mixed_random_regret": "mixed_random_regret",
            "ordered_logit": "ordered_logit",
            "ordered_probit": "ordered_probit",
            "latent_class": "latent_class",
            "larch_mnl": "larch_mnl",
            "larch_mixed": "larch_mixed",
            "larch_latent_class": "larch_latent_class",
        }.get(kind, kind)

    def _parameter_count(self, names: Sequence[str],
                         randvars: Mapping[str, str]) -> int | None:
        """Estimated parameter count for the budget and the reward."""
        try:
            kind = self._model_kind(randvars)
        except ValueError:
            return None
        k = len(names)
        if kind in {"mnl", "random_regret", "larch_mnl"}:
            return k
        if kind in {"mxl", "mixed_random_regret", "larch_mixed"}:
            return k + len(randvars)
        if kind in {"ordered_logit", "ordered_probit"}:
            return k + max(len(self.alternatives) - 1, 0)
        if kind == "latent_class":
            n_classes = max(int(self.model_kwargs.get("n_classes", 2)), 1)
            specs = self.model_kwargs.get("class_params_spec")
            member = self.model_kwargs.get("member_params_spec")
            n_member = 0
            if member is not None:
                if hasattr(member, "flat"):
                    raw = list(member.flat)
                else:
                    raw = []
                    for block in member:
                        raw.extend(block if isinstance(
                            block, (list, tuple, set, np.ndarray)) else [block])
                n_member = len({str(v) for v in raw})
            base = (sum(len(list(s or ())) for s in specs)
                    if specs is not None else n_classes * k)
            return base + max(n_classes - 1, 0) + (
                max(n_classes - 1, 0) * n_member)
        if kind == "larch_latent_class":
            n_classes = max(int(self.model_kwargs.get("n_classes", 2)), 1)
            specs = self.model_kwargs.get("class_params_spec")
            base = (sum(len(list(s or ())) for s in specs)
                    if specs is not None else n_classes * k)
            member = self.model_kwargs.get("member_params_spec")
            n_member = (len({str(v) for v in member.flat})
                        if hasattr(member, "flat") else 0)
            return base + max(n_classes - 1, 0) + (
                max(n_classes - 1, 0) * n_member)
        return None

    def _fit_random_regret(self, X: np.ndarray, names: list[str]):
        try:
            from .rrm import RandomRegret
        except ImportError:
            from rrm import RandomRegret
        model = RandomRegret()
        model.setup(
            X=X, y=self.y, varnames=names, alts=self.alt, ids=self.ids,
            isvars=[], transvars=[], maxiter=self.maxiter,
            engine=self.model_kwargs.get("engine"),
            reg_penalty=float(self.model_kwargs.get("reg_penalty", 0.0)),
            l1_penalty=float(self.model_kwargs.get("l1_penalty", 0.0)))
        if self.pval_penalty is not None:
            model.pval_penalty = self.pval_penalty
        model.fit()
        return model

    def _fit_mixed_random_regret(self, X: np.ndarray, names: list[str],
                                 randvars: Mapping[str, str]):
        try:
            from .mixedrrm import MixedRandomRegret
        except ImportError:
            from mixedrrm import MixedRandomRegret
        model = MixedRandomRegret(
            distributions=list(dict.fromkeys(randvars.values())))
        model.setup(
            X=X, y=self.y, varnames=names, alts=self.alt, ids=self.ids,
            isvars=[], transvars=[], randvars=dict(randvars),
            panels=None, maxiter=self.maxiter,
            engine=self.model_kwargs.get("engine"),
            reg_penalty=float(self.model_kwargs.get("reg_penalty", 0.0)),
            sd_penalty=float(self.model_kwargs.get("sd_penalty", 0.0)))
        if self.pval_penalty is not None:
            model.pval_penalty = self.pval_penalty
        model.fit(n_draws=self.n_draws)
        return model

    def _fit_ordered(self, X: np.ndarray, names: list[str], kind: str):
        try:
            from .ordered_logit import OrderedLogitLong
        except ImportError:
            from ordered_logit import OrderedLogitLong
        model = OrderedLogitLong(
            _jax=bool(self.model_kwargs.get("_jax", False)),
            X=X, y=self.y, ids=self.ids, varnames=names,
            J=len(self.alternatives), fit_intercept=False,
            maxiter=self.maxiter,
            distr="probit" if kind == "ordered_probit" else "logit")
        if self.pval_penalty is not None:
            model.pval_penalty = self.pval_penalty
        model.fit(method=self.model_kwargs.get("ordered_method", "BFGS"))
        # OrderedLogitLong stores labels but not coeff_names.
        model.coeff_names = list(model.labels)
        return model

    def _fit_latent_class(self, X: np.ndarray, names: list[str]):
        try:
            from .latent_class import LatentClassMixedLogit
        except ImportError:
            from latent_class import LatentClassMixedLogit
        n_classes = max(int(self.model_kwargs.get("n_classes", 2)), 1)
        specs = self.model_kwargs.get("class_params_spec")
        if specs is None:
            specs = [list(names) for _ in range(n_classes)]
        member = self.model_kwargs.get("member_params_spec")
        model = LatentClassMixedLogit(
            n_classes=n_classes,
            maxiter=int(self.model_kwargs.get("maxiter", self.maxiter)),
            class_maxiter=int(self.model_kwargs.get(
                "class_maxiter", self.maxiter)),
            random_state=int(self.model_kwargs.get("random_state", self.seed)),
            n_init=int(self.model_kwargs.get("n_init", 1)),
            optimise_membership=bool(
                self.model_kwargs.get("optimise_membership", False)),
        )
        model.setup(
            X=X, y=self.y, varnames=names, ids=self.ids, alts=self.alt,
            panels=self.panel, class_params_spec=specs,
            member_params_spec=member,
            membership_vars=self.model_kwargs.get("membership_vars"),
            fit_intercept=False)
        if self.pval_penalty is not None:
            model.pval_penalty = self.pval_penalty
        model.fit()
        return model

    def _fit_larch(self, X: np.ndarray, names: list[str], kind: str,
                   randvars: Mapping[str, str], maxiter=None):
        try:
            from .larch_models import (LarchMNL, LarchMixedLogit,
                                       LarchLatentClass)
        except ImportError:
            from larch_models import (LarchMNL, LarchMixedLogit,
                                      LarchLatentClass)
        if kind == "larch_mnl":
            model = LarchMNL()
        elif kind == "larch_mixed":
            model = LarchMixedLogit()
        else:
            model = LarchLatentClass()
        kwargs = dict(
            X=X, y=self.y, varnames=names, alts=self.alt, ids=self.ids,
            isvars=[], randvars=dict(randvars), fit_intercept=False,
            maxiter=self.maxiter if maxiter is None else maxiter,
            ftol=self.ftol, gtol=self.gtol,
            n_draws=self.n_draws,
            corvars=list(self.model_kwargs.get("corvars", [])),
        )
        if kind == "larch_latent_class":
            n_classes = max(int(self.model_kwargs.get("n_classes", 2)), 1)
            kwargs.update(
                class_params_spec=self.model_kwargs.get(
                    "class_params_spec", [list(names) for _ in range(n_classes)]),
                member_params_spec=self.model_kwargs.get("member_params_spec"),
                num_classes=n_classes,
            )
        model.setup(**kwargs)
        if self.pval_penalty is not None:
            model.pval_penalty = self.pval_penalty
        model.fit()
        return model

    def loglik_at(self, state: Sequence[Term], coefficients: Mapping[str, float]) -> dict:
        """Log-likelihood of ``state`` on this frame at fixed coefficients.

        Scores a specification estimated *elsewhere* -- a training winner -- on
        this environment's frame without estimating it again.  That is the
        out-of-sample number: the fitted model is asked how well it predicts
        choices it was not fitted to.

        Re-estimating the winner on a small held-out sample answers a different
        question -- whether that sample can identify the specification -- and a
        k above what 223 trips can pin down reports unidentified coefficients as
        a fit.  :meth:`estimate` remains available for that diagnostic; this is
        what a generalisation claim should rest on.

        The likelihood is the same pure one ``estimate`` forms: no
        per-insignificance penalty and no regularisation, since those are
        applied after estimation, not inside the likelihood.

        ``coefficients`` must be the full fitted mapping, including the
        ``sd.<variable>`` entries for random terms.  A random parameter is not
        scored at its mean: the likelihood integrates over the coefficient's
        distribution, and for one-sided distributions (``ln``, ``tn``) the
        mean parameter is a latent location, not ``E[beta]``.  Passing only
        mean coefficients therefore raises rather than silently producing a
        plug-in prediction.
        """
        state = list(state)
        names, cols, randvars, origin = self._design(state)
        X = np.column_stack(cols).astype(float)
        kind = self._model_kind(randvars)

        if kind in {"mnl", "mxl"}:
            model = (self._setup_mxl(X, names, randvars, self.sd_starts[0])
                     if kind == "mxl" else self._setup_mnl(X, names))
            known = {str(name) for name in model.Xnames}
            missing = sorted(known.difference(str(k) for k in coefficients))
            if missing:
                raise ValueError(
                    "the supplied estimate has no coefficient for "
                    + ", ".join(missing))
            betas = np.array(
                [float(coefficients[str(name)]) for name in model.Xnames],
                dtype=float)
            if kind == "mxl":
                model.align_random_distributions_to_means(
                    betas[model.Kf:model.Kf + model.Kr])
                draws, drawstrans = model.generate_draws(
                    model.N, model.n_draws, model.halton)
                objective = model.get_loglik_gradient(
                    betas, model.X, model.y, model.panel_info, draws,
                    drawstrans, model.weights, model.avail,
                    model.batch_size)[0]
                loglik = -float(objective)
            else:
                p = model.compute_probabilities(betas, model.X, model.avail)
                chosen = np.clip(np.sum(model.y * p, axis=1), 1e-300, None)
                loglik = float(np.sum(np.log(chosen)))
            k = int(betas.size)
            model_name = self._model_label(kind)
        elif kind == "random_regret":
            try:
                from .rrm import RandomRegret
            except ImportError:
                from rrm import RandomRegret
            model = RandomRegret()
            model.setup(X=X, y=self.y, varnames=names, alts=self.alt,
                        ids=self.ids, isvars=[], transvars=[],
                        maxiter=self.maxiter)
            known = [str(v) for v in model.coeff_names]
            missing = [n for n in known if n not in coefficients]
            if missing:
                raise ValueError(
                    "the supplied estimate has no coefficient for "
                    + ", ".join(missing))
            beta = np.array([float(coefficients[n]) for n in known])
            loglik = float(model.get_loglike(beta))
            k = int(beta.size)
            model_name = "random_regret"
        elif kind == "mixed_random_regret":
            try:
                from .mixedrrm import MixedRandomRegret
            except ImportError:
                from mixedrrm import MixedRandomRegret
            model = MixedRandomRegret(
                distributions=list(dict.fromkeys(randvars.values())))
            model.setup(X=X, y=self.y, varnames=names, alts=self.alt,
                        ids=self.ids, isvars=[], transvars=[],
                        randvars=dict(randvars), panels=None,
                        maxiter=self.maxiter)
            model.n_draws = int(self.n_draws)
            known = ([model._attr_names[i] for i in model.fixed_idx]
                     + [model._attr_names[i] for i in model.rand_idx]
                     + ["sd." + model._attr_names[i] for i in model.rand_idx])
            missing = [n for n in known if n not in coefficients]
            if missing:
                raise ValueError(
                    "the supplied estimate has no coefficient for "
                    + ", ".join(missing))
            theta = np.array([float(coefficients[n]) for n in known])
            # ``sd.`` names report the standard deviation itself; the engine
            # takes its log, as MixedLogit does.
            theta[model.Kf + model.Kr:] = np.log(theta[model.Kf + model.Kr:])
            loglik = -float(model._neg_ll_numpy(theta))
            k = int(theta.size)
            model_name = "mixed_random_regret"
        elif kind in {"ordered_logit", "ordered_probit"}:
            try:
                from .ordered_logit import OrderedLogitLong
            except ImportError:
                from ordered_logit import OrderedLogitLong
            model = OrderedLogitLong(
                _jax=bool(self.model_kwargs.get("_jax", False)),
                X=X, y=self.y, ids=self.ids, varnames=names,
                J=len(self.alternatives), fit_intercept=False,
                maxiter=self.maxiter,
                distr="probit" if kind == "ordered_probit" else "logit")
            known = [str(v) for v in model.labels]
            missing = [n for n in known if n not in coefficients]
            if missing:
                raise ValueError(
                    "the supplied estimate has no coefficient for "
                    + ", ".join(missing))
            params = np.array([float(coefficients[n]) for n in known])
            loglik = float(model.evaluate(params, minimize=False))
            k = int(params.size)
            model_name = self._model_label(kind)
        elif kind == "latent_class":
            try:
                from .latent_class import LatentClassMixedLogit
            except ImportError:
                from latent_class import LatentClassMixedLogit
            n_classes = max(int(self.model_kwargs.get("n_classes", 2)), 2)
            specs = self.model_kwargs.get("class_params_spec")
            if specs is None:
                specs = [list(names) for _ in range(n_classes)]
            model = LatentClassMixedLogit(
                n_classes=n_classes,
                maxiter=int(self.model_kwargs.get("maxiter", self.maxiter)),
                class_maxiter=int(self.model_kwargs.get(
                    "class_maxiter", self.maxiter)),
                n_init=1,
                optimise_membership=bool(
                    self.model_kwargs.get("optimise_membership", False)))
            model.setup(
                X=X, y=self.y, varnames=names, ids=self.ids, alts=self.alt,
                panels=self.panel, class_params_spec=specs,
                member_params_spec=self.model_kwargs.get("member_params_spec"),
                membership_vars=self.model_kwargs.get("membership_vars"),
                fit_intercept=False)
            beta_blocks = []
            for c, spec in enumerate(specs, start=1):
                beta_blocks.append(np.array([
                    float(coefficients.get(
                        f"class_{c}_{v}",
                        coefficients.get(f"class_{c - 1}_{v}", 0.0)))
                    for v in spec], dtype=float))
            beta_flat = (np.concatenate(beta_blocks)
                         if beta_blocks else np.array([]))
            pis = np.ones(n_classes, dtype=float) / n_classes
            for c in range(1, n_classes):
                if f"pi_{c}" in coefficients:
                    pis[c - 1] = float(coefficients[f"pi_{c}"])
            pis = np.clip(pis, 1e-12, None)
            pis /= pis.sum()
            phi = (np.log(pis[:-1] / pis[-1])
                   if n_classes > 1 else np.array([]))
            n_gamma = ((n_classes - 1) * int(getattr(model, "K_membership", 0))
                       if getattr(model, "_has_membership", False)
                       and model.optimise_membership else 0)
            gamma_flat = np.zeros(n_gamma, dtype=float)
            if n_gamma:
                mem_vars = list(getattr(model, "membership_vars", []) or [])
                if not mem_vars:
                    mem_vars = [f"mem_{k}" for k in
                                range(int(getattr(model, "K_membership", 0)))]
                for c in range(1, n_classes):
                    for k, var in enumerate(mem_vars):
                        pos = (c - 1) * len(mem_vars) + k
                        if pos >= n_gamma:
                            break
                        for key in (f"gamma_class_{c}_{var}",
                                    f"gamma_{c}_{var}",
                                    f"LCM{c}_{var}"):
                            if key in coefficients:
                                gamma_flat[pos] = float(coefficients[key])
                                break
            params = np.concatenate([phi, beta_flat, gamma_flat])
            loglik = float(model._full_loglik(params))
            k = int(params.size)
            model_name = "latent_class"
        elif kind.startswith("larch_"):
            model = self._fit_larch(X, names, kind, randvars, maxiter=0)
            larch_model = getattr(model, "_larch_model", None)
            if larch_model is None:
                raise RuntimeError(
                    "Larch could not construct a model for fixed-coefficient "
                    "scoring (see the fit diagnostics).")
            values = []
            missing = []
            for raw in [str(n) for n in larch_model.pnames]:
                display = model._display_name(raw)
                if display in coefficients:
                    values.append(float(coefficients[display]))
                elif raw in coefficients:
                    values.append(float(coefficients[raw]))
                else:
                    missing.append(display)
            if missing:
                raise ValueError(
                    "the supplied estimate has no coefficient for "
                    + ", ".join(missing))
            larch_model.pvals = np.asarray(values, dtype=float)
            loglik = float(larch_model.loglike(values))
            k = len(values)
            model_name = self._model_label(kind)
        else:
            raise NotImplementedError(
                f"loglik_at does not support model={kind!r}.")

        return dict(ll=loglik, k=k, model=model_name,
                    n_trips=int(self.n_obs),
                    terms=[str(t) for t in state])

    def _fit(self, X: np.ndarray, names: list[str],
             randvars: Mapping[str, str]):
        kind = self._model_kind(randvars)
        if kind == "mnl":
            return self._fit_mnl(X, names)
        if kind == "random_regret":
            self.optimisations += 1
            return self._fit_random_regret(X, names)
        if kind == "mixed_random_regret":
            self.optimisations += 1
            return self._fit_mixed_random_regret(X, names, randvars)
        if kind in {"ordered_logit", "ordered_probit"}:
            self.optimisations += 1
            return self._fit_ordered(X, names, kind)
        if kind == "latent_class":
            self.optimisations += 1
            return self._fit_latent_class(X, names)
        if kind in {"larch_mnl", "larch_mixed", "larch_latent_class"}:
            self.optimisations += 1
            return self._fit_larch(X, names, kind, randvars)
        if kind != "mxl":
            raise ValueError(f"unsupported model {kind!r}")
        # One optimisation per starting value; the draws are shared because
        # draw_seed is the environment seed, so the only difference between
        # starts is where the random-coefficient standard deviations begin.
        best = None
        for start in self.sd_starts:
            model = self._setup_mxl(X, names, randvars, start)
            model.fit()
            self.optimisations += 1
            if best is None or ranking_measures(model)[2] > ranking_measures(best)[2]:
                best = model
        return best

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
            kind = self._model_kind(randvars)
            model_name = self._model_label(kind)
            missing = [v for v in self.structural
                       if v not in {t.variable for t in state}]
            if missing:
                return self._invalid_estimate(
                    state, model=model_name,
                    error=f"missing structural term(s): {', '.join(missing)}",
                    seconds=time.time() - start,
                )
            n_free = self._parameter_count(names, randvars)
            if (self.max_free_parameters is not None
                    and n_free is not None
                    and n_free > self.max_free_parameters):
                return self._invalid_estimate(
                    state, n_params=n_free, model=model_name, skipped=True,
                    error=(f"skipped: {n_free} estimated parameters exceed the "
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
        if model_name == "latent_class":
            try:
                probs = np.asarray(getattr(model, "class_probs", []),
                                   dtype=float).ravel()
                for i, p in enumerate(probs[:-1]):
                    coeffs[f"pi_{i + 1}"] = float(p)
            except Exception:
                pass
            try:
                for n, v in zip(getattr(model, "gamma_names", []),
                                getattr(model, "gamma_params", [])):
                    coeffs[str(n)] = float(v)
            except Exception:
                pass
        k = int(getattr(model, "num_params", len(coeffs)) or len(coeffs))
        loglik = float(getattr(model, "loglik", float("nan")))
        bic = float(getattr(model, "bic", float("nan")))
        aic = float(getattr(model, "aic", float("nan")))
        n_bic = int(getattr(model, "n_bic", 0) or self.n_obs)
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
            float(ranking_measures(model)[2]), self.null_loglik, self.n_obs, k,
            converged=converged, behavioural_ok=not violations,
            metric=self.metric, invalid_reward=self.invalid_reward,
        )
        return SpecEstimate(
            terms=tuple(state),
            model=model_name,
            loglik=loglik, null_loglik=self.null_loglik, n_obs=self.n_obs,
            n_params=k, n_bic=n_bic, bic=bic, aic=aic, reward=reward,
            converged=converged,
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

    @property
    def structural_terms(self) -> list[Term]:
        """The fixed part of every specification, as terms.

        Carries each term's declared distribution, so a structural random
        constant keeps its standard deviation from the first step.
        """
        return [Term(v, distribution=self._structural_dist.get(v))
                for v in self.structural]

    def free_parameters(self, state: Sequence[Term]) -> int | None:
        """Estimated parameters for ``state``: one per design column plus one
        standard deviation per random parameter.

        ``None`` when the design cannot be built, which is a different thing
        from a specification that is merely over budget.  The count is cached
        per specification because ``actions`` asks for it once per candidate.
        """
        key = tuple(sorted((t.key() for t in state), key=repr))
        if key in self._param_cache:
            return self._param_cache[key]
        try:
            names, _cols, randvars, _origin = self._design(list(state))
            value = self._parameter_count(names, randvars)
        except Exception:
            value = None
        self._param_cache[key] = value
        return value

    def _within_ceiling(self, state: Sequence[Term]) -> bool:
        """Would ``state`` fit inside ``max_free_parameters``?"""
        if self.max_free_parameters is None:
            return True
        n_free = self.free_parameters(state)
        return n_free is None or n_free <= self.max_free_parameters

    def actions(self, state: Sequence[Term]) -> list[tuple]:
        """Masked actions for ``state``: adds, changes, then terminate.

        When a parameter ceiling is set, an action that would push the
        specification over it is never offered: the estimator would only skip
        the resulting state, which wastes the episode and teaches the policy
        nothing.
        """
        state = list(state)
        adds = [
            ("add", term)
            for term in self.space.terms()
            if self.feasible(state, term)[0]
        ]
        changes: list[tuple] = []
        for term in state:
            if term.variable in self._structural_set:
                continue
            for new in self.space.variants(state, term):
                if self.feasible([t for t in state if t != term], new)[0]:
                    changes.append(("change", term, new))
        if self.max_free_parameters is not None:
            # Only build the candidate states when a ceiling actually filters
            # them, so the no-ceiling action space is the one it always was.
            adds = [a for a in adds
                    if self._within_ceiling(self.space.add(state, a[1]))]
            changes = [c for c in changes
                       if self._within_ceiling(self.space.change(state, c[1], c[2]))]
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

    Each episode starts from the environment's structural terms (the null
    specification when none are declared) and applies masked ``add``/``change``
    actions until ``terminate`` (or ``max_steps``), then submits the state for
    estimation.  The reward feeds the policy.

    ``max_terms`` is a budget on terms, not on parameters.  When the
    environment also sets ``max_free_parameters``, the action mask stops growth
    at the tighter of the two, so an episode ends below ``max_terms`` as soon
    as the parameter budget is exhausted -- which a random parameter does
    twice as fast, since it costs a mean and a standard deviation.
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
        if self.max_terms < len(env.structural_terms):
            raise ValueError(
                f"max_terms={self.max_terms} is below the "
                f"{len(env.structural_terms)} structural terms every episode "
                "starts from"
            )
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
        state: list[Term] = self.env.structural_terms
        trajectory: list[tuple] = []
        for _ in range(self.max_steps):
            actions = self.env.actions(state)
            if len(state) >= self.max_terms:
                actions = [a for a in actions if a[0] != "add"]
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
