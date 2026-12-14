"""SpecEnvironment must dispatch the model families, not silently fit MNL."""
import numpy as np
import pandas as pd
import pytest

from SearchLibrium.delphos import SpecEnvironment
from SearchLibrium.spec_grammar import Term


def _frame(n_obs=70, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for obs in range(n_obs):
        time = rng.uniform(1, 10, size=3)
        cost = rng.uniform(0.5, 5, size=3)
        utility = -time - 0.8 * cost
        chosen = int(np.argmax(utility + rng.gumbel(size=3)))
        for j, alt in enumerate(("a", "b", "c")):
            rows.append(dict(id=obs, alt=alt, choice=int(j == chosen),
                             time=time[j], cost=cost[j]))
    return pd.DataFrame(rows)


def _env(model, **kwargs):
    return SpecEnvironment(
        _frame(), attributes=["time", "cost"],
        alternatives=["a", "b", "c"], base_alt="c",
        id_col="id", alt_col="alt", choice_col="choice",
        model=model, n_draws=16, maxiter=120, seed=4,
        pval_penalty=0.0, **kwargs)


@pytest.mark.parametrize(
    "model,state,expected",
    [
        ("mnl", [Term("time"), Term("cost")], "mnl"),
        ("random_regret", [Term("time"), Term("cost")], "random_regret"),
        ("mixed_random_regret",
         [Term("time"), Term("cost", distribution="n")],
         "mixed_random_regret"),
        ("ordered_logit", [Term("time"), Term("cost")], "ordered_logit"),
        ("latent_class", [Term("time"), Term("cost")], "latent_class"),
    ],
)
def test_estimator_dispatch(model, state, expected):
    env = _env(model, model_kwargs={"n_classes": 2, "n_init": 1})
    est = env.estimate(state)
    assert est.model == expected
    assert np.isfinite(est.loglik) or not est.converged
    assert est.error is None


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        _env("not-a-model")


@pytest.mark.parametrize("model", ["random_regret", "ordered_logit",
                                  "mixed_random_regret"])
def test_loglik_at_reproduces_fit_for_non_mnl(model):
    cost = (Term("cost", distribution="n")
            if model == "mixed_random_regret" else Term("cost"))
    state = [Term("time"), cost]
    env = _env(model)
    est = env.estimate(state)
    assert est.converged and est.error is None
    scored = env.loglik_at(state, est.coefficients)
    assert scored["ll"] == pytest.approx(est.loglik, rel=1e-9, abs=1e-7)


def test_random_parameters_are_rejected_for_deterministic_models():
    env = _env("random_regret")
    est = env.estimate([Term("time"), Term("cost", distribution="n")])
    assert not est.converged
    assert est.error and "random parameters need" in est.error
