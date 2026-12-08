"""Issue #5, first slice: ``Parameters(random_state=...)`` owns the randomness.

Two contracts are tested here:

1. a supplied ``random_state`` is stored and seeds the search's own random
   source (``Parameters.generator``), which the search helpers, harmony search
   and AGDS already draw from;
2. a random-source keyword that would otherwise be swallowed raises instead of
   being silently ignored -- the failure mode that made
   ``Parameters(random_state=42)`` a no-op.

Every algorithm now draws from ``param.generator`` -- either directly or
through the search helpers -- so the module-level ``np.random`` stream is no
longer part of a run: a run must leave it untouched, and the seed it used is
recorded on the solver (``run_metadata``) and on the returned solution
(``best["random_state"]``).
"""

import importlib
import inspect
import re

import numpy as np
import pytest

from SearchLibrium import Parameters, call_siman, load_travel_mode_data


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


def test_run_metadata_records_the_seed():
    solver = _bandit_solver(random_state=1234)
    solver.run()

    assert solver.run_metadata == {"random_state": 1234}


def test_a_generator_is_recorded_as_having_no_reproducible_seed():
    """A live generator cannot be replayed from a number, so do not fake one."""
    solver = _bandit_solver(random_state=np.random.default_rng(3))
    solver.run()

    assert solver.run_metadata == {"random_state": None}


def test_search_with_the_same_seed_repeats(tmp_path, monkeypatch):
    """Two runs at one seed agree.

    Necessary but not sufficient: this toy problem converges to a single
    optimum whatever the stream, so this guards against reintroducing
    nondeterminism rather than proving that different seeds diverge.
    """
    def run(name):
        run_dir = tmp_path / name
        run_dir.mkdir()
        monkeypatch.chdir(run_dir)
        params = _travel_mode_parameters(random_state=2024)
        return call_siman(params, ctrl=(20.0, 0.001, 3, 2))

    first = run("a")
    second = run("b")

    assert first is not None and second is not None
    assert first["random_state"] == 2024
    assert second["random_state"] == 2024
    assert first["asvars"] == second["asvars"]
    assert first["isvars"] == second["isvars"]
    assert np.isclose(first["bic"], second["bic"], rtol=1e-9, atol=1e-9)


_CONVERTED_MODULES = ("siman", "threshold", "sapbil", "hspbil", "ordered_logit")
_GLOBAL_DRAW = re.compile(
    r"np\.random\.(rand|randn|randint|random|random_sample|choice|uniform|"
    r"shuffle|normal|permutation)\s*\("
)


def test_converted_algorithms_do_not_draw_from_the_global_stream():
    """Guards the bridge removal: a global draw would silently ignore the seed."""
    offenders = {}
    for name in _CONVERTED_MODULES:
        source = inspect.getsource(importlib.import_module(f"SearchLibrium.{name}"))
        found = sorted(set(_GLOBAL_DRAW.findall(source)))
        if found:
            offenders[name] = found
    assert not offenders, f"still drawing from np.random: {offenders}"
