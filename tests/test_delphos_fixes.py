"""Tests for the three specification-search options added to ``SpecEnvironment``.

Each behaviour used to be replicated in a harness layer outside the package:
the reward was computed from a log-likelihood the estimator had already
penalised by five per insignificant coefficient, the search had no way to hold
the constants structural, and ``max_free_parameters`` counted design columns
rather than estimated parameters.  They are options here, the defaults keep the
earlier behaviour, and these tests pin both.
"""
import numpy as np
import pandas as pd
import pytest

from SearchLibrium.delphos import DelphosSearch, SpecEnvironment
from SearchLibrium.spec_grammar import Term


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def _synthetic(n_obs=200, seed=7):
    rng = np.random.default_rng(seed)
    alts = ["a", "b", "c"]
    rows = []
    for obs in range(n_obs):
        income = rng.normal(0, 1)
        # independent of the choice, so its coefficient is insignificant and
        # the estimator's p-value penalty has something to bite on
        noise = rng.normal(0, 1)
        time = rng.uniform(1, 10, size=3)
        cost = rng.uniform(0.5, 5, size=3)
        utility = -1.0 * time - 0.8 * cost
        chosen = int(np.argmax(utility + rng.gumbel(size=3)))
        for j, alt in enumerate(alts):
            rows.append(
                dict(id=obs, alt=alt, choice=int(j == chosen),
                     time=time[j], cost=cost[j], income=income, noise=noise)
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def data():
    return _synthetic()


def _env(data, **overrides):
    options = dict(
        attributes=["time", "cost", "noise"],
        alternatives=["a", "b", "c"],
        base_alt="c",
        id_col="id",
        alt_col="alt",
        choice_col="choice",
        model="auto",
        n_draws=64,
        maxiter=300,
        seed=3,
    )
    options.update(overrides)
    return SpecEnvironment(data, **options)


def _has(terms, variable):
    return any(t.variable == variable for t in terms)


# ---------------------------------------------------------------------------
# fix 1: unpenalised reward
# ---------------------------------------------------------------------------
def test_default_keeps_the_estimator_penalty(data):
    """A default environment still scores the penalised log-likelihood."""
    penalised = _env(data).estimate([Term("noise")])
    pure = _env(data, pval_penalty=0.0).estimate([Term("noise")])

    insignificant = sum(p > 0.05 for p in pure.pvalues.values())
    assert insignificant >= 1, "the noise column should not be significant"

    # five per insignificant coefficient, and BIC/AIC carry it twice
    assert pure.loglik == pytest.approx(
        penalised.loglik + 5.0 * insignificant, rel=1e-9)
    assert pure.bic == pytest.approx(
        penalised.bic - 10.0 * insignificant, rel=1e-9)
    assert pure.aic == pytest.approx(
        penalised.aic - 10.0 * insignificant, rel=1e-9)


def test_unpenalised_reward_never_scores_below_the_penalised_one(data):
    penalised = _env(data).estimate([Term("cost")])
    pure = _env(data, pval_penalty=0.0).estimate([Term("cost")])
    assert pure.loglik >= penalised.loglik - 1e-9
    assert pure.reward >= penalised.reward - 1e-12


def test_pval_penalty_reaches_a_mixed_logit(data):
    """The option is applied to the mixed logit too, not only the MNL."""
    penalised = _env(data).estimate([Term("time"), Term("cost", distribution="n")])
    pure = _env(data, pval_penalty=0.0).estimate(
        [Term("time"), Term("cost", distribution="n")])
    assert pure.model == "mixed_logit"
    insignificant = sum(p > 0.05 for p in pure.pvalues.values())
    assert pure.loglik == pytest.approx(
        penalised.loglik + 5.0 * insignificant, rel=1e-9)


# ---------------------------------------------------------------------------
# fix 2: structural constants
# ---------------------------------------------------------------------------
def test_structural_terms_are_the_episode_start(data):
    env = _env(data, structural=["cost"])
    assert [t.key() for t in env.structural_terms] == [Term("cost").key()]

    search = DelphosSearch(env, max_terms=3, max_steps=4, seed=1)
    journal = search.run(6)
    assert journal.estimates
    assert all(_has(est.terms, "cost") for est in journal.estimates)


def test_structural_terms_cannot_be_replaced(data):
    env = _env(data, structural=["cost"])
    actions = env.actions([Term("cost"), Term("time")])
    assert actions, "the state still has room to grow"
    assert not [
        a for a in actions
        if a[0] == "change" and a[1].variable == "cost"
    ]
    # other terms stay editable
    assert [a for a in actions if a[0] == "change" and a[1].variable == "time"]


def test_a_specification_without_the_structural_term_is_not_estimated(data):
    env = _env(data, structural=["cost"], invalid_reward=-1.0)
    outcome = env.estimate([Term("time")])
    assert not outcome.converged and not outcome.skipped
    assert outcome.error.startswith("missing structural term")
    assert outcome.reward == -1.0
    assert env.n_fits == 0


def test_structural_variable_must_exist_in_the_space(data):
    with pytest.raises(ValueError, match="not in the specification space"):
        _env(data, structural=["not_a_column"])


def test_no_structural_terms_means_the_null_start_is_unchanged(data):
    env = _env(data)
    assert env.structural == ()
    assert env.structural_terms == []
    search = DelphosSearch(env, max_terms=2, max_steps=3, seed=2)
    state, _ = search._episode()
    assert len(state) <= 2


# ---------------------------------------------------------------------------
# fix 3: the ceiling counts estimated parameters
# ---------------------------------------------------------------------------
def test_ceiling_counts_the_random_parameter(data):
    env = _env(data, include_ascs=False, max_free_parameters=2,
               invalid_reward=-1.0)
    # two design columns plus one standard deviation is three parameters
    outcome = env.estimate([Term("time"), Term("cost", distribution="n")])
    assert outcome.skipped and not outcome.converged
    assert outcome.n_params == 3
    assert "estimated parameters" in outcome.error
    assert env.n_fits == 0


def test_ceiling_still_admits_the_same_columns_without_the_random_parameter(data):
    env = _env(data, include_ascs=False, max_free_parameters=2,
               invalid_reward=-1.0)
    outcome = env.estimate([Term("time"), Term("cost")])
    assert not outcome.skipped
    assert env.n_fits == 1


# ---------------------------------------------------------------------------
# the action space respects the ceiling, so episodes are not spent on states
# the estimator would only skip
# ---------------------------------------------------------------------------
def test_ceiling_hides_actions_it_would_skip(data):
    env = _env(data, include_ascs=False, max_free_parameters=2)
    actions = env.actions([Term("time")])
    adds = {a[1].key() for a in actions if a[0] == "add"}
    # one more fixed column fits exactly; a random parameter would cost two
    assert Term("cost").key() in adds
    assert Term("cost", distribution="n").key() not in adds
    assert ("terminate",) in actions
    assert env.n_fits == 0, "asking for actions must not fit anything"


def test_the_default_action_space_does_no_ceiling_work(data):
    """With no ceiling, `actions` must not build candidate states or count."""
    env = _env(data, include_ascs=False)
    actions = env.actions([Term("time")])
    assert actions
    assert env._param_cache == {}


def test_without_a_ceiling_the_random_action_is_still_offered(data):
    env = _env(data, include_ascs=False)
    adds = {a[1].key() for a in env.actions([Term("time")]) if a[0] == "add"}
    assert Term("cost", distribution="n").key() in adds


def test_free_parameters_counts_the_standard_deviation(data):
    env = _env(data, include_ascs=False)
    assert env.free_parameters([Term("time"), Term("cost")]) == 2
    assert env.free_parameters(
        [Term("time"), Term("cost", distribution="n")]) == 3
    assert env.free_parameters([]) is None, "an empty design is not a specification"


def test_episode_stops_at_the_parameter_budget_before_max_terms(data):
    """The tighter budget wins, so the episode lands on a feasible state."""
    env = _env(data, include_ascs=False, max_free_parameters=2)
    search = DelphosSearch(env, max_terms=5, max_steps=8, seed=3)
    for _ in range(3):
        state, _trajectory = search._episode()
        assert env.free_parameters(state) <= 2
        assert len(state) <= 5


def test_scores_are_reproducible_and_share_their_draws(data):
    spec = [Term("time"), Term("cost", distribution="n")]
    first = _env(data, include_ascs=False).estimate(spec)
    second = _env(data, include_ascs=False).estimate(spec)
    assert first.loglik == second.loglik

    # estimating something else first must not move the draws
    env = _env(data, include_ascs=False)
    env.estimate([Term("time")])
    assert env.estimate(spec).loglik == first.loglik


def test_multi_start_costs_one_optimisation_per_start_and_keeps_the_best(data):
    spec = [Term("time"), Term("cost", distribution="n")]
    single_env = _env(data, include_ascs=False)
    single = single_env.estimate(spec)
    multi_env = _env(data, include_ascs=False, sd_starts=(0.1, 2.0, 5.0))
    multi = multi_env.estimate(spec)
    assert single_env.optimisations == 1
    assert multi_env.optimisations == 3
    assert multi.loglik >= single.loglik - 1e-9


def test_structural_terms_can_declare_a_distribution(data):
    env = _env(data, include_ascs=False, structural=[("cost", "n")])
    terms = env.structural_terms
    assert len(terms) == 1
    assert terms[0].variable == "cost" and terms[0].is_random
    assert env.free_parameters(terms) == 2, "one column plus one standard deviation"


def test_conflicting_structural_distributions_are_rejected(data):
    with pytest.raises(ValueError, match="two different distributions"):
        _env(data, structural=[("cost", "n"), ("cost", "ln")])


def test_a_run_carries_the_declared_random_constant(data):
    env = _env(data, include_ascs=False, structural=[("cost", "n")],
               max_free_parameters=4)
    journal = DelphosSearch(env, max_terms=3, max_steps=3, seed=1).run(4)
    assert journal.estimates
    assert all(
        any(t.variable == "cost" and t.is_random for t in est.terms)
        for est in journal.estimates
    )


def test_structural_start_above_the_ceiling_is_rejected(data):
    with pytest.raises(ValueError, match="above max_free_parameters"):
        _env(data, structural=["cost", "time"], include_ascs=False,
             max_free_parameters=1)


def test_max_terms_below_the_structural_terms_is_rejected(data):
    env = _env(data, structural=["cost"], include_ascs=False)
    with pytest.raises(ValueError, match="below the 1 structural"):
        DelphosSearch(env, max_terms=0)


def test_search_with_a_ceiling_never_submits_a_skipped_state(data):
    env = _env(data, include_ascs=False, max_free_parameters=3,
               invalid_reward=-1.0)
    journal = DelphosSearch(env, max_terms=4, max_steps=6, seed=5).run(8)
    assert journal.estimates
    assert not any(est.skipped for est in journal.estimates)
