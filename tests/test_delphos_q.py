"""Tests for the DeepSet-Q policy and multitask trainer."""
import numpy as np
import pandas as pd
import pytest

from SearchLibrium.delphos import SpecEnvironment
from SearchLibrium.delphos_q import (
    BoundQPolicy,
    DeepSetQPolicy,
    DomainCatalogue,
    MultiTaskDelphos,
    Task,
)
from SearchLibrium.spec_grammar import Term


def _synthetic(n_obs=80, seed=11, scale=1.0):
    rng = np.random.default_rng(seed)
    rows = []
    for obs in range(n_obs):
        time = rng.uniform(1, 10, size=3)
        cost = rng.uniform(0.5, 5, size=3)
        utility = -1.0 * scale * time - 0.8 * cost
        chosen = int(np.argmax(utility + rng.gumbel(size=3)))
        for j, alt in enumerate(("a", "b", "c")):
            rows.append(
                dict(id=obs, alt=alt, choice=int(j == chosen),
                     time=time[j], cost=cost[j], income=rng.normal())
            )
    return pd.DataFrame(rows)


def _env(data, model="mnl"):
    return SpecEnvironment(
        data, attributes=["time", "cost"], covariates=["income"],
        alternatives=["a", "b", "c"], base_alt="c",
        id_col="id", alt_col="alt", choice_col="choice",
        transformations=("linear", "log"), distributions=(None, "n"),
        model=model, n_draws=32, maxiter=200,
    )


@pytest.fixture(scope="module")
def env_a():
    return _env(_synthetic(seed=11))


@pytest.fixture(scope="module")
def env_b():
    return _env(_synthetic(seed=12, scale=0.4))


@pytest.fixture(scope="module")
def catalogue(env_a, env_b):
    return DomainCatalogue.from_environments([env_a, env_b])


@pytest.fixture(scope="module")
def policy(catalogue):
    return DeepSetQPolicy(catalogue, emb=6, hidden=16, seed=2)


def test_catalogue_covers_both_environments(catalogue, env_a, env_b):
    assert "time" in catalogue.attributes and "cost" in catalogue.attributes
    assert "n" in catalogue.distributions and "fixed" in catalogue.distributions
    ctx_a = Task(env_a).context(catalogue)
    ctx_b = Task(env_b).context(catalogue)
    assert ctx_a.shape == ctx_b.shape == (catalogue.context_size(),)
    assert np.array_equal(ctx_a, ctx_b)  # same modelling space, different data


def test_context_marks_availability(catalogue):
    data = _synthetic()
    narrow = SpecEnvironment(
        data, attributes=["time"], alternatives=["a", "b", "c"], base_alt="c",
        id_col="id", alt_col="alt", choice_col="choice",
        transformations=("linear",), tastes=("generic",),
        distributions=(None,), maxiter=100,
    )
    wide = _env(data)
    c1 = Task(narrow).context(catalogue)
    c2 = Task(wide).context(catalogue)
    assert c1.sum() < c2.sum()
    assert c1[-1] == c2[-1]  # same number of observations


def test_q_is_invariant_to_term_order(policy, env_a):
    state = [Term("time"), Term("cost", transform="log")]
    actions = env_a.actions(state)
    q1 = policy.q_values(Task(env_a), state, actions)
    q2 = policy.q_values(Task(env_a), list(reversed(state)), actions)
    assert np.allclose(q1, q2, atol=1e-6)


def test_q_moves_when_the_specification_changes(policy, env_a):
    task = Task(env_a)
    actions = env_a.actions([])
    q_empty = policy.q_values(task, [], actions)
    q_one = policy.q_values(task, [Term("time")], actions)
    assert not np.allclose(q_empty, q_one)


def test_choose_returns_a_valid_action(policy, env_a):
    policy.epsilon = 0.0
    actions = env_a.actions([])
    idx = policy.choose(Task(env_a), [], actions)
    assert 0 <= idx < len(actions)
    assert policy.choose(Task(env_a), [], actions) == idx  # greedy is deterministic


def test_update_reduces_the_loss_on_a_fixed_batch(policy, env_a):
    task = Task(env_a)
    state = [Term("time"), Term("cost")]
    traj = [([], ("add", Term("time"))), (state, ("terminate",))]
    rows = policy.rows_for_episode(task, traj, reward=0.4)
    first = policy.update(rows, repeat=1)
    for _ in range(29):
        last = policy.update(rows, repeat=1)
    assert np.isfinite(first)
    assert last < first


def test_bound_policy_drives_delphos_search(env_a, policy):
    from SearchLibrium.delphos import DelphosSearch

    bound = BoundQPolicy(policy, Task(env_a), batch_size=4)
    journal = DelphosSearch(env_a, policy=bound, max_terms=2, max_steps=3).run(2)
    # a greedy policy can repeat a specification, which the journal deduplicates
    assert len(journal.estimates) + journal.duplicates == 2
    assert any(e.converged for e in journal.estimates)


def test_multitask_training_populates_each_journal(env_a, env_b):
    trainer = MultiTaskDelphos([env_a, env_b], max_terms=2, max_steps=3,
                               batch_size=4, seed=1)
    journals = trainer.fit(episodes_per_task=2)
    assert set(journals) == {0, 1}
    assert all(len(j.estimates) == 2 for j in journals.values())
    assert len(trainer.buffer) >= 4
    assert trainer.policy.history  # at least one optimiser step ran


def test_trained_policy_transfers_to_unseen_data(env_a, env_b):
    trainer = MultiTaskDelphos([env_a, env_b], max_terms=2, max_steps=3,
                               batch_size=4, seed=3)
    trainer.fit(episodes_per_task=2)
    unseen = _env(_synthetic(seed=99, scale=1.6))
    journal = trainer.evaluate(unseen, episodes=1)[0]
    assert len(journal.estimates) == 1
    assert journal.estimates[0].error is None


def test_attribute_groups_share_embeddings_between_datasets():
    data = _synthetic()
    other = data.rename(columns={"time": "travel_time"})
    env_a = _env(data)
    env_b = SpecEnvironment(
        other, attributes=["travel_time", "cost"], covariates=["income"],
        alternatives=["a", "b", "c"], base_alt="c",
        id_col="id", alt_col="alt", choice_col="choice",
        transformations=("linear", "log"), distributions=(None, "n"),
        maxiter=100,
    )
    groups = {1: {"travel_time": "time"}}
    catalogue = DomainCatalogue.from_environments([env_a, env_b], groups)
    assert "travel_time" not in catalogue.attributes
    task_b = Task(env_b, groups[1])
    vec = task_b.env and catalogue.term_vector(Term("travel_time"), groups[1])
    assert vec[0] == catalogue.attr_index["time"]
