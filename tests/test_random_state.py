"""Issue #5, first slice: ``Parameters(random_state=...)`` owns the randomness.

Two contracts are tested here:

1. a supplied ``random_state`` is stored and seeds the search's own random
   source (``Parameters.generator``), which the search helpers, harmony search
   and AGDS already draw from;
2. a random-source keyword that would otherwise be swallowed raises instead of
   being silently ignored -- the failure mode that made
   ``Parameters(random_state=42)`` a no-op.

The end-to-end test additionally pins the legacy ``np.random`` bridge that
``Search.run`` applies for the algorithms not yet converted to
``param.generator``.
"""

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


def test_run_seeds_the_legacy_global_stream_before_searching():
    """The bridge has to fire before the search body runs, not after.

    ``siman``/``threshold``/``sapbil`` still draw from ``np.random``, so a run
    is only reproducible if that stream is reseeded from ``random_state``. This
    asserts the seeding happens first, without depending on what the search
    then does with it.
    """
    from SearchLibrium.banditsa import BanditSA

    params = _travel_mode_parameters(random_state=1234)
    solver = BanditSA(params, None, ctrl=(0.5, 0.05, 2, 2), idnum=1)

    observed = {}

    def fake_run_search():
        observed["draw"] = np.random.rand()

    solver.run_search = fake_run_search
    np.random.seed(999)          # a deliberately different stream
    solver.run()

    assert observed["draw"] == np.random.RandomState(1234).rand()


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
    assert first["asvars"] == second["asvars"]
    assert first["isvars"] == second["isvars"]
    assert np.isclose(first["bic"], second["bic"], rtol=1e-9, atol=1e-9)
