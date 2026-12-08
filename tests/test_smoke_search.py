"""End-to-end smoke test: bundled data -> Parameters -> short SA search.

This is the CI gate for the search core. It deliberately uses the dataset that
ships with the package (no downloads) and a tiny control schedule, so the whole
hot path -- specification generation, constraint repair, estimation,
significance-aware backward elimination, caching and Pareto bookkeeping -- runs
in seconds.
"""

import numpy as np
import pytest

from SearchLibrium import (Parameters, call_harmony, call_siman,
                           load_travel_mode_data)
from SearchLibrium.harmony import HarmonySearch


def _travel_mode_parameters(models=("multinomial",), **extra):
    df = load_travel_mode_data()
    return Parameters(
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
        models=list(models),
        allow_random=False,
        p_val=0.05,
        **extra,
    )


def test_search_converges_on_bundled_data(tmp_path, monkeypatch):
    # The search writes its run directory and logs relative to the cwd.
    monkeypatch.chdir(tmp_path)
    # Tiny schedule: a handful of evaluations is enough to walk the whole
    # pipeline (generate -> constrain -> estimate -> rank) in seconds.
    best = call_siman(_travel_mode_parameters(), ctrl=(50.0, 0.001, 3, 2))

    assert best is not None
    assert bool(best["converged"]) is True
    assert np.isfinite(best["bic"])
    assert best["asvars"] or best["isvars"]

    model = best["model"]
    assert len(model.coeff_names) == len(model.coeff_est)


def test_parameters_rejects_extra_positional_arguments():
    """A stray positional argument must fail, not be silently ignored."""
    with pytest.raises(TypeError, match="positional"):
        Parameters([], None, [], "stray")


def test_parameters_rejects_unknown_keyword_arguments():
    """A mistyped keyword must fail, not be swallowed and silently ignored."""
    with pytest.raises(TypeError, match="model"):
        _travel_mode_parameters(model=["multinomial"])


def test_parameters_accepts_documented_optional_keywords():
    params = _travel_mode_parameters(halton_opts={"use_sobol": False})

    assert params.halton_opts == {"use_sobol": False}


def test_harmony_layers_control_kwargs_over_ctrl(tmp_path, monkeypatch):
    """A control kwarg must layer over ctrl, not reset max_mem/maxiter to defaults."""
    monkeypatch.chdir(tmp_path)  # the constructor opens its log files in the cwd
    solver = HarmonySearch(_travel_mode_parameters(), ctrl=(3, 4),
                           generate_plots=True)
    try:
        assert (solver.max_mem, solver.maxiter) == (3, 4)
        assert solver.generate_plots is True
    finally:
        solver.close_files()


def test_harmony_runs_with_ctrl_and_generate_plots(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    best = call_harmony(_travel_mode_parameters(), ctrl=(3, 4),
                        generate_plots=True)

    assert best is not None
    assert np.isfinite(best["bic"])
    assert best["asvars"] or best["isvars"]


def test_unsupported_model_fails_loudly():
    """ordered_probit has no estimator; it must not silently become an MNL."""
    with pytest.raises(ValueError, match="ordered_probit"):
        _travel_mode_parameters(models=("ordered_probit",))
