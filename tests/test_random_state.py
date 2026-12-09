"""Issue #5: ``Parameters(random_state=...)`` owns every algorithmic draw.

Three contracts are tested here:

1. a supplied ``random_state`` is stored and seeds the search's own random
   source (``Parameters.generator``), and a random-source keyword under any
   other name raises instead of being silently swallowed -- the failure mode
   that made ``Parameters(random_state=42)`` a no-op;
2. every algorithm draws from ``param.generator`` only. Each one is run twice
   end to end at one seed but with the process-wide ``np.random`` stream seeded
   differently, and must produce the same specification and objectives while
   leaving that stream exactly where the caller left it;
3. the seed a run used is recorded on the solver (``run_metadata``) and on the
   returned solution (``best["random_state"]``).
"""

import importlib
import inspect
import re

import numpy as np
import pytest

from SearchLibrium import (Parameters, call_harmony_pbil, call_sapbil,
                           call_siman, load_travel_mode_data)
from SearchLibrium.call_meta import call_threshold


def _travel_mode_parameters(random_state=None, **kwargs):
    df = load_travel_mode_data()
    options = dict(
        criterions=[("bic", -1)],
        df=df,
        varnames=["gcost", "wait", "income"],
        asvarnames=["gcost", "wait"],
        isvarnames=["income"],
        choice_set=sorted(df["mode"].unique()),
        choices=(df["choice"] == "yes").astype(int).values,
        alt_var=df["mode"].values,
        choice_id=df["individual"].values,
        ind_id=df["individual"].values,
        base_alt="car",
        models=["multinomial"],
        allow_random=False,
        p_val=0.05,
        random_state=random_state,
    )
    options.update(kwargs)
    return Parameters(**options)


def _draws(params, n=25):
    return [float(params.generator.rand()) for _ in range(n)]


def test_same_random_state_gives_the_same_draws():
    first = _draws(_travel_mode_parameters(random_state=11))
    second = _draws(_travel_mode_parameters(random_state=11))
    assert first == second


def test_different_random_state_gives_different_draws():
    first = _draws(_travel_mode_parameters(random_state=11))
    other = _draws(_travel_mode_parameters(random_state=12))
    assert first != other


def test_random_state_is_recorded_on_the_parameters():
    params = _travel_mode_parameters(random_state=7)
    assert params.random_state == 7


def test_a_numpy_generator_is_accepted():
    a = _travel_mode_parameters(random_state=np.random.default_rng(3))
    b = _travel_mode_parameters(random_state=np.random.default_rng(3))

    # The legacy call surface must survive on top of a modern generator.
    assert a.generator.randint(0, 100) == b.generator.randint(0, 100)
    assert a.generator.choice(["x", "y", "z"]) == b.generator.choice(
        ["x", "y", "z"])
    assert a.generator.rand() == b.generator.rand()


def test_random_state_accepts_a_randomstate_instance():
    a = _travel_mode_parameters(random_state=np.random.RandomState(5))
    b = _travel_mode_parameters(random_state=np.random.RandomState(5))
    assert _draws(a, 5) == _draws(b, 5)


def test_unconsumed_random_source_keywords_raise():
    """A seed passed under any other name must not be silently dropped."""
    with pytest.raises(TypeError, match="random_state"):
        Parameters([], None, [], seed=42)


def test_unconsumed_keyword_error_names_every_offender():
    with pytest.raises(TypeError) as excinfo:
        Parameters([], None, [], seed=42, rng=object())
    message = str(excinfo.value)
    assert "seed" in message and "rng" in message


def test_nonsense_random_state_raises():
    with pytest.raises(TypeError, match="random_state"):
        _travel_mode_parameters(random_state="forty-two")


def test_validation_split_is_drawn_from_the_passed_source():
    """The train/test split is a draw, so it must not touch the global stream."""
    import pandas as pd

    from SearchLibrium.search import setup_df

    df = pd.DataFrame({"id": np.repeat(np.arange(40), 3)})
    ids = df["id"].values

    def once(global_seed, seed):
        np.random.seed(global_seed)
        _, test_df, _, _ = setup_df(df, ids, 0.5,
                                    rng=np.random.RandomState(seed))
        untouched = np.random.rand() == np.random.RandomState(global_seed).rand()
        return list(test_df.index), untouched

    first, first_ok = once(1, 7)
    second, second_ok = once(2, 7)
    other, _ = once(1, 8)

    assert first_ok and second_ok, (
        "the validation split used the process-wide np.random stream"
    )
    assert first == second
    assert first != other

    # No implicit fallback to the global stream.
    with pytest.raises(ValueError, match="rng"):
        setup_df(df, ids, 0.5)


def test_parameters_split_uses_its_own_generator(monkeypatch):
    """``Parameters`` must hand the split its own source, not ``np.random``."""
    import SearchLibrium.search as search_mod

    seen = {}
    real_setup = search_mod.setup_df

    def spy(df, ind_id, val_share, rng=None):
        seen["rng"] = rng
        return real_setup(df.reset_index(drop=True), ind_id, val_share, rng=rng)

    monkeypatch.setattr(search_mod, "setup_df", spy)
    params = _travel_mode_parameters(
        random_state=21, criterions=[("mae", -1)], val_share=0.5)
    assert seen["rng"] is params.generator


def test_differential_evolution_warm_start_uses_the_model_seed(monkeypatch):
    """A latent-class DE warm start must replay from ``random_state``."""
    from SearchLibrium import latent_class as lc

    seen = []

    class _Result:
        x = np.array([0.1, 0.2])
        fun = 0.5
        success = True
        nit = 1

    def fake_de(func, bounds, popsize, maxiter, tol, seed, polish):
        seen.append(seed)
        return _Result()

    monkeypatch.setattr(lc, "differential_evolution", fake_de)

    model = object.__new__(lc.LatentClassMixedLogit)
    model.random_state = 17
    model._jax_enabled = False
    model._Ks = [2]
    model.n_classes = 2

    model._de_warm_start()
    model._de_warm_start(seed=99)
    assert seen == [17, 99]


def test_choice_set_sampling_needs_an_explicit_source():
    """A choice-set sample must not come from a private unseeded stream."""
    import pandas as pd

    from SearchLibrium.mh_choice_estimator import HHTSCompetingPrior

    prior = HHTSCompetingPrior({"A": 0.5, "B": 0.5})
    observations = pd.DataFrame({"DTAZ": ["A"], "ptour_id": [1]})

    with pytest.raises(ValueError, match="rng"):
        prior.sample_choice_sets(observations, ["A", "B"], 2)


def test_ml_membership_discovery_repeats_at_the_same_seed():
    import pandas as pd

    from SearchLibrium.lc_ml import discover_membership

    rng = np.random.default_rng(0)
    posterior = rng.dirichlet([1.0, 1.0], size=120)
    persons = pd.DataFrame(rng.normal(size=(120, 3)), columns=["z1", "z2", "z3"])

    def once(global_seed):
        np.random.seed(global_seed)
        disc = discover_membership(
            posterior=posterior, person_frame=persons,
            candidate_vars=["z1", "z2", "z3"], top_k=2, cv=2,
            n_estimators=20, importance_repeats=2, random_state=7,
            n_jobs=1)
        untouched = np.random.rand() == np.random.RandomState(global_seed).rand()
        return disc.importance, untouched

    first, first_ok = once(1)
    second, second_ok = once(2)
    assert first_ok and second_ok, (
        "the ML membership stage drew from the process-wide np.random stream"
    )
    assert list(first["variable"]) == list(second["variable"])
    assert np.allclose(first["importance_mean"], second["importance_mean"])
    assert np.allclose(first["importance_std"], second["importance_std"])


def test_initial_specification_follows_the_seed():
    """Building the starting model draws from the seed, not the global stream."""
    from SearchLibrium.search import Search

    def once(global_seed):
        solver = Search(_travel_mode_parameters(random_state=5))
        np.random.seed(global_seed)
        sol = dict(solver.generate_solution())
        untouched = np.random.rand() == np.random.RandomState(global_seed).rand()
        sol.pop("sol_num", None)   # bookkeeping counter, not a draw
        return sol, untouched

    first, first_ok = once(1)
    second, second_ok = once(2)
    assert first_ok and second_ok, (
        "initial specification generation used the process-wide np.random stream"
    )
    assert first == second


def test_latent_class_starting_specification_follows_the_seed():
    from SearchLibrium.search import Search

    def once(global_seed):
        params = _travel_mode_parameters(
            random_state=5, latent_class=True, num_classes=2,
            models=["multinomial"], optimise_class=True,
            asvarnames=["gcost", "wait", "income"], isvarnames=[])
        solver = Search(params)
        np.random.seed(global_seed)
        sol = dict(solver.generate_solution())
        untouched = np.random.rand() == np.random.RandomState(global_seed).rand()
        return sol.get("class_params_spec"), untouched

    first, first_ok = once(1)
    second, second_ok = once(2)
    assert first_ok and second_ok, (
        "latent-class starting specs used the process-wide np.random stream"
    )
    assert first is not None
    assert first == second


def _bandit_solver(random_state):
    from SearchLibrium.banditsa import BanditSA

    params = _travel_mode_parameters(random_state=random_state)
    solver = BanditSA(params, None, ctrl=(0.5, 0.05, 2, 2), idnum=1)
    solver.run_search = lambda: None
    return solver


def test_run_leaves_the_global_numpy_stream_alone():
    """No algorithm may consume or reseed the process-wide ``np.random`` stream.

    While the algorithms drew from that stream, reproducing a run meant
    seeding it from ``Search.run``. They now own their randomness, so the
    stream must be exactly where the caller left it.
    """
    solver = _bandit_solver(random_state=1234)   # building may draw
    np.random.seed(999)
    solver.run()

    assert np.random.rand() == np.random.RandomState(999).rand()


def test_bandit_uses_the_parameters_generator():
    """Arm selection must draw from the run's seeded source, not a fresh rng."""
    solver = _bandit_solver(random_state=7)
    assert solver.bandit.rng is solver.param.generator


def test_bandit_arms_repeat_at_the_same_seed():
    first, second = _bandit_solver(random_state=7), _bandit_solver(random_state=7)
    arms = [s.bandit.select_arm([0, 1, 2, 3]) for s in (first, second)
            for _ in range(10)]
    assert arms[:10] == arms[10:]


def test_shuffled_halton_draws_repeat_at_the_same_seed():
    from SearchLibrium.Halton import Halton

    def once(global_seed):
        np.random.seed(global_seed)
        draws = Halton(seed=5, shuffled=True).generate_draws(4, 8, 2)
        untouched = np.random.rand() == np.random.RandomState(global_seed).rand()
        return draws, untouched

    first, first_ok = once(1)
    second, second_ok = once(2)
    assert first_ok and second_ok, (
        "shuffled Halton draws used the process-wide np.random stream"
    )
    assert np.array_equal(first, second)


def test_uniform_draws_repeat_at_the_same_seed():
    from SearchLibrium.Halton import Draws

    def once(global_seed):
        np.random.seed(global_seed)
        draws = Draws(k=2, halton_opts={"seed": 11}).generate_draws(
            4, 8, halton=False)
        untouched = np.random.rand() == np.random.RandomState(global_seed).rand()
        return draws, untouched

    first, first_ok = once(1)
    second, second_ok = once(2)
    assert first_ok and second_ok, (
        "uniform draws used the process-wide np.random stream"
    )
    assert np.array_equal(first, second)


def test_uniform_draws_without_a_seed_raise():
    from SearchLibrium.Halton import Draws

    with pytest.raises(ValueError, match="seed"):
        Draws(k=2).generate_draws(4, 8, halton=False)


def test_sobol_draws_use_an_explicit_source():
    from SearchLibrium.Halton import Draws

    np.random.seed(3)
    draws = Draws(k=2, halton_opts={"seed": 9}).generate_draws(4, 8)
    assert np.random.rand() == np.random.RandomState(3).rand()
    assert draws.shape == (4, 2, 8)


def test_mixed_logit_uniform_draws_are_seeded_and_ignore_the_global_stream():
    from SearchLibrium.mixed_logit import MixedLogit as LegacyMixedLogit
    from SearchLibrium.MixedLogit import MixedLogit

    def once(cls, global_seed):
        model = cls.__new__(cls)
        model.draw_seed = 5
        np.random.seed(global_seed)
        draws = model.get_random_draws(3, 4, 2)
        untouched = np.random.rand() == np.random.RandomState(global_seed).rand()
        return draws, untouched

    for cls in (LegacyMixedLogit, MixedLogit):
        first, first_ok = once(cls, 1)
        second, second_ok = once(cls, 2)
        assert first_ok and second_ok, (
            f"{cls.__module__} drew from the process-wide np.random stream"
        )
        assert np.array_equal(first, second)

        # Successive calls still advance the model's own stream.
        model = cls.__new__(cls)
        model.draw_seed = 5
        assert not np.array_equal(model.get_random_draws(3, 4, 2),
                                  model.get_random_draws(3, 4, 2))


def test_behier_randvar_removal_uses_the_parameters_generator():
    from SearchLibrium.BEHier import _remove_insig_randvars

    params = _travel_mode_parameters(random_state=8)
    params.ps_randvars = {}
    params.ps_corvars = ["x"]

    np.random.seed(3)
    kept = _remove_insig_randvars(["sd.x"], {}, ["x"], params)
    assert np.random.rand() == np.random.RandomState(3).rand(), (
        "the randvar removal drew from the process-wide np.random stream"
    )
    assert kept == {"x": "x"}


def test_bootstrap_se_resampling_needs_an_explicit_source():
    from SearchLibrium.multinomial_logit import MultinomialLogit

    model = MultinomialLogit.__new__(MultinomialLogit)
    with pytest.raises(ValueError, match="bootstrap_rng"):
        model._bootstrap_random_source()

    params = _travel_mode_parameters(random_state=3)
    model.bootstrap_rng = params.generator
    assert model._bootstrap_random_source() is params.generator

    model.bootstrap_rng = 99
    assert isinstance(model._bootstrap_random_source(), np.random.Generator)


def test_run_metadata_records_the_seed():
    solver = _bandit_solver(random_state=1234)
    solver.run()

    assert solver.run_metadata == {"random_state": 1234}


def test_a_generator_is_recorded_as_having_no_reproducible_seed():
    """A live generator cannot be replayed from a number, so do not fake one."""
    solver = _bandit_solver(random_state=np.random.default_rng(3))
    solver.run()

    assert solver.run_metadata == {"random_state": None}


# ── end-to-end: one run per algorithm, replayed under a different global seed ─

_SEED = 2024


def _run_twice(tmp_path, monkeypatch, call, params_kwargs=None, **kwargs):
    """Run ``call`` twice at ``_SEED``, seeding the global stream differently.

    The global stream is seeded *after* the problem is built (construction may
    draw from it), so if a run reproduces under two different global seeds its
    only source of randomness is ``Parameters``.
    """
    params_kwargs = params_kwargs or {}

    def once(name, global_seed):
        run_dir = tmp_path / name
        run_dir.mkdir()
        monkeypatch.chdir(run_dir)
        params = _travel_mode_parameters(random_state=_SEED, **params_kwargs)
        np.random.seed(global_seed)
        best = call(params, **kwargs)
        untouched = np.random.rand() == np.random.RandomState(global_seed).rand()
        return best, untouched

    first, first_untouched = once("a", 1)
    second, second_untouched = once("b", 2)
    assert first_untouched and second_untouched, (
        "the run drew from the process-wide np.random stream"
    )
    return first, second


def _assert_same_run(first, second):
    assert first is not None and second is not None
    # A run that failed to fit would reproduce an ``inf`` objective exactly,
    # so a finite value is what makes the comparison mean something.
    assert np.all(np.isfinite(np.asarray(first["obj"], dtype=float)))
    assert np.all(np.isfinite(np.asarray(second["obj"], dtype=float)))
    assert first["random_state"] == _SEED
    assert second["random_state"] == _SEED
    assert list(first["asvars"]) == list(second["asvars"])
    assert list(first["isvars"]) == list(second["isvars"])
    assert np.allclose(np.asarray(first["obj"], dtype=float),
                       np.asarray(second["obj"], dtype=float),
                       rtol=1e-9, atol=1e-9)


def test_siman_with_the_same_seed_repeats(tmp_path, monkeypatch):
    _assert_same_run(*_run_twice(
        tmp_path, monkeypatch, call_siman, ctrl=(20.0, 0.001, 3, 2)))


def test_threshold_with_the_same_seed_repeats(tmp_path, monkeypatch):
    _assert_same_run(*_run_twice(
        tmp_path, monkeypatch, call_threshold, ctrl=(20.0, 3, 2)))


def test_sapbil_with_the_same_seed_repeats(tmp_path, monkeypatch):
    _assert_same_run(*_run_twice(
        tmp_path, monkeypatch, call_sapbil, ctrl=(20.0, 0.001, 3, 2)))


def test_hspbil_with_the_same_seed_repeats(tmp_path, monkeypatch):
    _assert_same_run(*_run_twice(
        tmp_path, monkeypatch, call_harmony_pbil, ctrl=(3, 4)))


def test_ordered_logit_with_the_same_seed_repeats(tmp_path, monkeypatch):
    """The ordered-logit objective reads no global stream either."""
    _assert_same_run(*_run_twice(
        tmp_path, monkeypatch, call_siman, ctrl=(20.0, 0.001, 3, 2),
        params_kwargs={"models": ["ordered_logit"]}))


# ── different seeds must steer the run, not be aliased to one draw stream ──


def _multi_optimum_parameters(random_state):
    """Travel mode with ``gcost`` copied into a second column.

    The two columns hold identical values, so a specification using one has an
    exactly equally good twin using the other: the problem has more than one
    optimum, and a run that ignored its seed could only ever find one of them.
    """
    df = load_travel_mode_data()
    df = df.assign(gcost_copy=df["gcost"])
    return _travel_mode_parameters(
        df=df, random_state=random_state,
        asvarnames=["gcost", "wait", "gcost_copy"])


def test_the_multi_optimum_problem_really_has_two_optima():
    params = _multi_optimum_parameters(random_state=0)
    assert np.array_equal(params.df["gcost"].to_numpy(),
                          params.df["gcost_copy"].to_numpy())
    # Both twins sit in the search space, so both can be chosen.
    assert "gcost" in params.asvarnames and "gcost_copy" in params.asvarnames


def _bandit_arm_trace(random_state):
    """Arms the search actually tried, in order, on the multi-optimum problem."""
    from SearchLibrium.banditsa import BanditSA

    solver = BanditSA(_multi_optimum_parameters(random_state), None,
                      ctrl=(0.5, 0.05, 4, 3), idnum=1)
    np.random.seed(random_state)   # the global stream must not matter
    solver.run()
    return [row["arm"] for row in solver.bandit_history], solver.best_sol


def test_different_seeds_take_different_paths():
    """Two seeds must not replay one another on a problem with several optima.

    The bandit arm trace is the search's own decision sequence (every arm is a
    perturbation the run actually applied), so equal traces would mean the seed
    was ignored. Two eleven-step sequences cannot match by accident.
    """
    first_trace, first_best = _bandit_arm_trace(11)
    second_trace, second_best = _bandit_arm_trace(12)

    assert first_best is not None and second_best is not None
    assert first_trace and second_trace
    assert first_trace != second_trace


# ── source guard: a new global draw would bypass the seed entirely ───────────

_CONVERTED_MODULES = ("siman", "threshold", "sapbil", "hspbil", "ordered_logit",
                      "banditsa", "Halton", "multinomial_logit", "mixed_logit",
                      "MixedLogit", "MixedLogitGSE", "BEHier", "search",
                      "multinomial_nested", "latent_class", "lc_ml",
                      "hybrid_choice", "mdcev", "mixed_nested", "delphos",
                      "delphos_q", "rrm", "sparseea_agds",
                      "mh_choice_estimator", "misc")
# ``self.np`` is the module-level numpy (or jnp) handle some estimators keep;
# a draw through it is just as global as ``np.random``.
_GLOBAL_DRAW = re.compile(
    r"(?:np|self\.np)\.random\.(rand|randn|randint|random|random_sample|choice|"
    r"uniform|shuffle|normal|permutation)\s*\("
)
# A bare default_rng() is an unseeded private stream: reproducible only by luck.
_UNSEEDED_SOURCE = re.compile(r"np\.random\.default_rng\(\s*\)")


def test_converted_algorithms_do_not_draw_from_the_global_stream():
    """Guards the bridge removal: a global draw would silently ignore the seed."""
    offenders = {}
    for name in _CONVERTED_MODULES:
        source = inspect.getsource(importlib.import_module(f"SearchLibrium.{name}"))
        found = [m.group(0) for m in _GLOBAL_DRAW.finditer(source)]
        found += [m.group(0) for m in _UNSEEDED_SOURCE.finditer(source)]
        if found:
            offenders[name] = sorted(set(found))
    assert not offenders, f"still drawing from np.random: {offenders}"
