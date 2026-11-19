"""Tests for the Delphos-style environment and search in SearchLibrium."""
import numpy as np
import pandas as pd
import pytest

from SearchLibrium.delphos import (
    DelphosSearch,
    LinearQPolicy,
    RandomPolicy,
    SpecEnvironment,
    SpecJournal,
)
from SearchLibrium.spec_grammar import SpecSpace, Term


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def _synthetic(n_obs=150, seed=7):
    rng = np.random.default_rng(seed)
    alts = ["a", "b", "c"]
    rows = []
    for obs in range(n_obs):
        income = rng.normal(0, 1)
        time = rng.uniform(1, 10, size=3)
        cost = rng.uniform(0.5, 5, size=3)
        utility = -1.0 * time - 0.8 * cost
        chosen = int(np.argmax(utility + rng.gumbel(size=3)))
        for j, alt in enumerate(alts):
            rows.append(
                dict(id=obs, alt=alt, choice=int(j == chosen),
                     time=time[j], cost=cost[j], income=income)
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def data():
    return _synthetic()


@pytest.fixture(scope="module")
def env(data):
    return SpecEnvironment(
        data,
        attributes=["time", "cost"],
        covariates=["income"],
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


# ---------------------------------------------------------------------------
# grammar additions
# ---------------------------------------------------------------------------
def test_distribution_is_part_of_the_term_state():
    fixed = Term("time")
    normal = Term("time", distribution="n")
    assert fixed.key() != normal.key()
    assert not fixed.is_random and normal.is_random

    space = SpecSpace(["time"], distributions=(None, "n"))
    vec = space.encode([normal])
    assert space.decode(vec) == [normal]
    assert int(vec.sum()) == 1


def test_unknown_distribution_is_rejected():
    with pytest.raises(ValueError):
        Term("time", distribution="gaussian")


def test_mask_rejects_distribution_outside_the_space():
    space = SpecSpace(["time"], distributions=(None,))
    ok, reason = space.feasible([], Term("time", distribution="n"))
    assert not ok and "not offered" in reason


def test_change_action_swaps_a_component():
    space = SpecSpace(["time"], transformations=("linear", "log"))
    state = [Term("time")]
    new_state = space.change(state, Term("time"), Term("time", transform="log"))
    assert new_state == [Term("time", transform="log")]

    with pytest.raises(ValueError):
        space.change(state, Term("time"), Term("time"))  # duplicate of itself
    with pytest.raises(ValueError):
        space.change([], Term("time"), Term("time"))


def test_variants_exclude_the_current_term_and_stay_feasible():
    space = SpecSpace(["time"], ["income"], transformations=("linear", "log"),
                      distributions=(None, "n"))
    state = [Term("time")]
    options = space.variants(state, Term("time"))
    assert Term("time") not in options
    assert Term("time", transform="log") in options
    assert Term("time", distribution="n") in options
    assert all(space.feasible([], t)[0] for t in options)


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------
def test_estimate_fits_an_unpenalised_mnl(env):
    est = env.estimate([Term("time"), Term("cost")])
    assert est.converged and est.error is None
    assert est.model == "mnl"
    assert est.n_params == 4  # two slopes plus two alternative-specific constants
    assert est.coefficients["time"] < 0 and est.coefficients["cost"] < 0
    assert est.loglik > est.null_loglik  # better than equal shares
    assert est.bic == pytest.approx(-2 * est.loglik + est.n_params * np.log(est.n_obs),
                                    rel=1e-9)
    assert 0.0 < est.reward < np.log(3)


def test_random_parameter_switches_to_mixed_logit(env):
    est = env.estimate([Term("time"), Term("cost", distribution="n")])
    assert est.model == "mixed_logit"
    assert est.converged and est.error is None
    assert "sd.cost" in est.coefficients
    assert est.n_params == 5


def test_mnl_mode_refuses_random_parameters(data):
    env = SpecEnvironment(
        data, attributes=["time"], covariates=["income"],
        alternatives=["a", "b", "c"], base_alt="c",
        id_col="id", alt_col="alt", choice_col="choice", model="mnl",
    )
    est = env.estimate([Term("time", distribution="n")])
    assert not est.converged and "random parameters need" in (est.error or "")


def test_boxcox_lambdas_are_profiled_at_construction(data):
    env = SpecEnvironment(
        data, attributes=["time", "cost"], alternatives=["a", "b", "c"],
        base_alt="c", id_col="id", alt_col="alt", choice_col="choice",
        positive=["time", "cost"], transformations=("linear", "boxcox"),
        distributions=(None,), maxiter=300,
    )
    # the grid ran when the environment was built, not on first use
    assert set(env._bc_lambda) == {"time", "cost"}
    assert env.profile_fits == 2 * len(env.boxcox_lambdas)

    lam = env.boxcox_lambda("cost")
    assert lam in env.boxcox_lambdas

    before = env.profile_fits
    est = env.estimate([Term("cost", transform="boxcox")])
    assert est.converged
    assert any(name.startswith("bc.cost") for name in est.coefficients)
    assert env.profile_fits == before  # a submission spends no profile fits


def test_boxcox_lambda_outside_the_profiled_set_raises(env):
    with pytest.raises(KeyError):
        env.boxcox_lambda("time")


def test_behavioural_violation_gates_the_reward(data):
    env = SpecEnvironment(
        data, attributes=["time"], alternatives=["a", "b", "c"], base_alt="c",
        id_col="id", alt_col="alt", choice_col="choice",
        expected_signs={"time": ">0"}, maxiter=300,
    )
    est = env.estimate([Term("time")])
    assert est.violations
    assert est.reward == 0.0


def test_actions_are_masked_and_end_with_terminate(env):
    actions = env.actions([])
    assert actions[-1] == ("terminate",)
    names = [a for a in actions if a[0] == "add"]
    assert all(env.space.feasible([], a[1])[0] for a in names)

    state = [Term("time")]
    actions = env.actions(state)
    assert ("add", Term("time")) not in actions
    assert any(a[0] == "change" and a[1] == Term("time") for a in actions)


def test_empty_specification_is_an_error_when_no_constants_are_fitted(data):
    env = SpecEnvironment(
        data, attributes=["time"], alternatives=["a", "b", "c"], base_alt="c",
        id_col="id", alt_col="alt", choice_col="choice", include_ascs=False,
    )
    est = env.estimate([])
    assert not est.converged and "empty" in (est.error or "")


def test_constant_only_specification_is_estimable(env):
    est = env.estimate([])
    assert est.converged and est.n_params == 2


# ---------------------------------------------------------------------------
# journal and search
# ---------------------------------------------------------------------------
def _estimate(env, terms, reward):
    est = env.estimate(terms)
    return est.__class__(**{**est.__dict__, "reward": reward})


def test_journal_keeps_one_entry_per_specification(env):
    journal = SpecJournal()
    est = env.estimate([Term("time")])
    assert journal.add(est) is True
    assert journal.add(est) is False
    assert journal.duplicates == 1
    assert len(journal.estimates) == 1


def test_pareto_front_drops_dominated_specifications(env):
    journal = SpecJournal()
    journal.add(_estimate(env, [Term("time")], 0.10))
    journal.add(_estimate(env, [Term("time"), Term("cost")], 0.05))
    best = journal.pareto()
    assert len(best) == 1  # the one-term spec has higher reward at lower k


def test_search_finds_a_converged_model(env):
    search = DelphosSearch(env, max_terms=3, max_steps=4, seed=5)
    journal = search.run(episodes=6)
    best = journal.best()
    assert best is not None and best.converged
    assert best.reward > 0
    assert len(best.terms) <= 3
    assert journal.frame().shape[0] == len(journal.estimates)


def test_random_policy_needs_no_training(env):
    search = DelphosSearch(env, policy=RandomPolicy(seed=1), max_terms=2,
                           max_steps=3, seed=1)
    journal = search.run(episodes=3)
    assert journal.frame().shape[0] >= 1


def test_linear_q_policy_ranks_actions_and_learns(env):
    space = env.space
    policy = LinearQPolicy(len(space.terms()),
                           {t.key(): i for i, t in enumerate(space.terms())},
                           epsilon=0.0, seed=2)
    actions = env.actions([])
    values = policy.values([], actions, space)
    assert values.shape == (len(actions),)
    before = policy.w.copy()
    policy.learn([([], actions[0])], 1.0, space)
    assert not np.allclose(before, policy.w)


# ---------------------------------------------------------------------------
# components ported from the reference implementation
# ---------------------------------------------------------------------------
def test_tanh_reward_is_bounded_and_fails_to_the_floor():
    from SearchLibrium.spec_grammar import delphos_reward

    weak = delphos_reward(-220.0, -300.0, 200, 5, metric="tanh")
    strong = delphos_reward(-190.0, -300.0, 200, 5, metric="tanh")
    assert -1.0 < weak < strong < 1.0
    assert delphos_reward(-220.0, -300.0, 200, 5, converged=False,
                          metric="tanh", invalid_reward=-1.0) == -1.0


def test_identical_specifications_are_estimated_once(data):
    fresh = SpecEnvironment(
        data, attributes=["time", "cost"], alternatives=["a", "b", "c"],
        base_alt="c", id_col="id", alt_col="alt", choice_col="choice",
    )
    first = fresh.estimate([Term("time"), Term("cost")])
    second = fresh.estimate([Term("cost"), Term("time")])
    assert second is first
    assert fresh.n_fits == 1
    assert fresh.cache_hits == 1


def test_parameter_ceiling_skips_without_fitting(data):
    limited = SpecEnvironment(
        data, attributes=["time", "cost"], alternatives=["a", "b", "c"],
        base_alt="c", id_col="id", alt_col="alt", choice_col="choice",
        max_free_parameters=1, invalid_reward=-1.0,
    )
    outcome = limited.estimate([Term("time")])
    assert outcome.skipped and not outcome.converged
    assert limited.n_fits == 0
    assert outcome.error.startswith("skipped")
    assert outcome.reward == -1.0
    # the requested size is recorded even though no fit was spent
    assert outcome.n_params == int(outcome.error.split()[1])
    assert outcome.n_params > 1
    # and the journal frame reports it rather than a zero
    frame = SpecJournal()
    frame.add(outcome)
    row = frame.frame().iloc[0]
    assert row["skipped"] and row["k"] == outcome.n_params


def test_tanh_metric_floors_invalid_fits_at_minus_one():
    from SearchLibrium.spec_grammar import delphos_reward

    assert delphos_reward(-220.0, -300.0, 200, 5, metric="tanh",
                          converged=False) == -1.0
    assert delphos_reward(-220.0, -300.0, 200, 5, converged=False) == 0.0
    assert delphos_reward(-220.0, -300.0, 200, 5, metric="tanh",
                          converged=False, invalid_reward=-0.5) == -0.5


def test_environment_derives_its_reward_floor_from_the_metric(data):
    def build(**kwargs):
        return SpecEnvironment(
            data, attributes=["time", "cost"], alternatives=["a", "b", "c"],
            base_alt="c", id_col="id", alt_col="alt", choice_col="choice",
            **kwargs,
        )

    assert build(metric="tanh").invalid_reward == -1.0
    assert build().invalid_reward == 0.0
    assert build(metric="tanh", invalid_reward=-0.25).invalid_reward == -0.25


def test_invalid_specification_uses_the_reward_floor(data):
    env = SpecEnvironment(
        data, attributes=["time", "cost"], alternatives=["a", "b", "c"],
        base_alt="c", id_col="id", alt_col="alt", choice_col="choice",
        model="mnl", metric="tanh",
    )
    # a random parameter cannot be fitted by the MNL, so estimation raises
    outcome = env.estimate([Term("time", distribution="n")])
    assert outcome.error and not outcome.converged
    assert outcome.reward == -1.0


def test_tanh_reward_stays_ordered_below_the_null():
    from SearchLibrium.spec_grammar import delphos_reward

    worse = delphos_reward(-320.0, -300.0, 200, 5, metric="tanh")
    equal = delphos_reward(-300.0, -300.0, 200, 5, metric="tanh")
    better = delphos_reward(-280.0, -300.0, 200, 5, metric="tanh")
    assert -1.0 < worse < equal == 0.0 < better < 1.0
    # a missing log-likelihood is an invalid fit, not a null-equivalent one
    assert delphos_reward(float("nan"), -300.0, 200, 5, metric="tanh") == -1.0


def test_skipped_specifications_are_not_candidates(data):
    env = SpecEnvironment(
        data, attributes=["time", "cost"], alternatives=["a", "b", "c"],
        base_alt="c", id_col="id", alt_col="alt", choice_col="choice",
        max_free_parameters=1, metric="tanh",
    )
    journal = SpecJournal()
    journal.add(env.estimate([Term("time")]))
    assert journal.best() is None
    assert journal.pareto() == []
    assert bool(journal.frame().iloc[0]["skipped"])


def test_repeated_mixed_logit_fit_is_reproducible(data):
    """Scrambled Sobol draws must be seeded, or the reward is draw noise."""
    env = SpecEnvironment(
        data, attributes=["time", "cost"], covariates=["income"],
        alternatives=["a", "b", "c"], base_alt="c", id_col="id",
        alt_col="alt", choice_col="choice", model="mxl",
        n_draws=16, maxiter=200, seed=5, use_cache=False,
    )
    spec = [Term("time", distribution="n"), Term("cost")]
    first, second = env.estimate(spec), env.estimate(spec)
    assert first.loglik == second.loglik


def test_a_stationary_fit_is_not_scored_invalid():
    from SearchLibrium import load_travel_mode_data

    df = load_travel_mode_data()
    env = SpecEnvironment(
        df, attributes=["wait", "vcost", "travel", "gcost"],
        covariates=["income"], alternatives=["air", "train", "bus", "car"],
        base_alt="car", model="mnl", metric="tanh", use_cache=False,
    )
    linear = env.estimate([Term("wait"), Term("gcost")])
    logged = env.estimate([Term("wait"), Term("gcost", transform="log")])
    assert logged.loglik > linear.loglik
    # SLSQP reports success=False here even though the gradient is 1.7e-6
    assert logged.converged, "a stationary fit must not be scored as invalid"
    assert logged.reward > linear.reward
