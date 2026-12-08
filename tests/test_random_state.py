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


def _run_twice(tmp_path, monkeypatch, call, **kwargs):
    """Run ``call`` twice at ``_SEED``, seeding the global stream differently.

    The global stream is seeded *after* the problem is built (construction may
    draw from it), so if a run reproduces under two different global seeds its
    only source of randomness is ``Parameters``.
    """
    def once(name, global_seed):
        run_dir = tmp_path / name
        run_dir.mkdir()
        monkeypatch.chdir(run_dir)
        params = _travel_mode_parameters(random_state=_SEED)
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


# ── source guard: a new global draw would bypass the seed entirely ───────────

_CONVERTED_MODULES = ("siman", "threshold", "sapbil", "hspbil", "ordered_logit",
                      "banditsa", "Halton", "multinomial_logit")
_GLOBAL_DRAW = re.compile(
    r"np\.random\.(rand|randn|randint|random|random_sample|choice|uniform|"
    r"shuffle|normal|permutation)\s*\("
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
