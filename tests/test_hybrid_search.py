"""The specification search generates, fits and ranks hybrid choice (ICLV) models."""
import numpy as np
import pandas as pd
import pytest

from SearchLibrium.banditsa import BanditSA
from SearchLibrium.call_meta import call_banditsa, call_siman
from SearchLibrium.search import ModelRegistry, Parameters
from SearchLibrium.siman import SA


def _iclv_frame(n=300, j=3, seed=11):
    """Long-format choice data with an indicator battery for one attitude."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    eta = 0.6 * z + rng.standard_normal(n)
    i1 = 1.0 + 1.0 * eta + 0.5 * rng.standard_normal(n)
    i2 = -0.5 + 0.8 * eta + 0.5 * rng.standard_normal(n)

    alts = np.array(["car", "bus", "bike"])
    cost = rng.uniform(0.5, 5.0, size=(n, j))
    loadings = np.array([1.0, 0.5, 0.0])      # car, bus, bike (base)
    asc = np.array([0.6, 0.1, 0.0])
    V = -0.7 * cost + loadings[None, :] * eta[:, None] + asc[None, :]
    V = V + rng.gumbel(size=(n, j))
    chosen = V.argmax(axis=1)

    return pd.DataFrame({
        "CHID": np.repeat(np.arange(n), j),
        "ID": np.repeat(np.arange(n), j),
        "alt": np.tile(alts, n),
        "choice": (np.arange(n * j) % j == np.repeat(chosen, j)).astype(int),
        "cost": cost.reshape(-1),
        "z": np.repeat(z, j),
        "i1": np.repeat(i1, j),
        "i2": np.repeat(i2, j),
    })


def _params(df, **kwargs):
    options = dict(hybrid_draws=24, maxiter=200)
    options.update(kwargs)
    return Parameters(
        criterions=[("bic", -1)], df=df,
        varnames=["cost"], asvarnames=["cost"], isvarnames=[],
        choice_set=["bike", "bus", "car"], choices=df["choice"].values,
        alt_var=df["alt"].values, choice_id=df["CHID"].values,
        ind_id=df["ID"].values, base_alt="bike",
        models=["multinomial", "hybrid_choice"],
        hybrid_spec={"att": {"indicators": ["i1", "i2"], "structural": ["z"]}},
        p_val=0.05, auto_as_is=False, verbose=False,
        **options)


def _solver(params):
    return SA(params, None, ctrl=(1.0, 0.1, 2, 4), idnum=1)


def _hybrid_solution(solver):
    sol = solver.generate_solution()
    sol["model_n"] = "hybrid_choice"
    sol["randvars"] = {}
    sol = solver.align_model_with_solution(sol)
    # deterministic genome so assertions do not depend on the random seed
    sol["latent_spec"] = {"att": {"indicators": ["i1", "i2"],
                                  "structural": ["z"]}}
    sol["hybrid_lvs"] = ["att"]
    return sol


def test_hybrid_choice_is_registered_and_needs_a_latent_spec():
    assert "hybrid_choice" in ModelRegistry().get_models()
    df = _iclv_frame(n=60)
    with pytest.raises(ValueError):
        Parameters(
            criterions=[("bic", -1)], df=df, varnames=["cost"],
            asvarnames=["cost"], isvarnames=["z"],
            choice_set=["bike", "bus", "car"], choices=df["choice"].values,
            alt_var=df["alt"].values, choice_id=df["CHID"].values,
            models=["hybrid_choice"])


def test_search_generates_and_fits_a_hybrid_candidate():
    df = _iclv_frame()
    solver = _solver(_params(df))
    sol = _hybrid_solution(solver)

    assert sol["latent_spec"]["att"]["indicators"]
    assert sol["hybrid_lvs"], "at least one latent variable must enter utility"

    fitted, converged = solver.evaluate_solution(sol, track_best=False)
    assert converged
    assert fitted["model_n"] == "hybrid_choice"
    assert np.isfinite(fitted["bic"]) and np.isfinite(fitted["loglik"])
    model = fitted["model"]
    names = [str(n) for n in model.coeff_names]
    assert "beta_att_car" in names
    assert "gamma_att_z" in names
    assert fitted["bic"] > 0


def test_hybrid_perturbations_keep_the_genome_valid():
    df = _iclv_frame()
    solver = _solver(_params(df))
    sol = _hybrid_solution(solver)
    pool = solver.param.avail_hybrid_indicators["att"]
    zpool = set(solver.param.avail_hybrid_structural["att"])

    for _ in range(40):
        for move in (solver.perturb_hybrid_indicator,
                     solver.perturb_hybrid_structural,
                     solver.perturb_hybrid_lv):
            sol = move(sol)
        spec = sol["latent_spec"]["att"]
        assert spec["indicators"], "a latent variable always keeps an indicator"
        assert set(spec["indicators"]) <= set(pool)
        assert set(spec["structural"]) <= zpool
        assert sol["hybrid_lvs"], "utility keeps at least one latent variable"
        assert set(sol["hybrid_lvs"]) <= set(sol["latent_spec"])


def test_simulated_annealing_runs_with_hybrid_choice_in_the_model_menu():
    df = _iclv_frame()
    params = _params(df)
    solver = _solver(params)
    seed = _hybrid_solution(solver)
    seed, ok = solver.evaluate_solution(seed, track_best=False)
    assert ok

    best = call_siman(params, init_sol=seed, ctrl=(0.5, 0.05, 2, 3),
                      calibrate_tI=False, id_num=42)

    assert best is not None
    assert np.isfinite(best["bic"])
    assert best["model"] is not None
    assert solver.explored_specs


def test_bandit_annealing_exposes_the_hybrid_arms():
    df = _iclv_frame(n=100)
    params = _params(df, hybrid_draws=8, maxiter=120)
    solver = BanditSA(params, None, ctrl=(0.5, 0.05, 2, 2), idnum=7)

    names = [name for name, _ in solver._actions]
    assert names[-3:] == ["hyb_indicator", "hyb_structural", "hyb_lv"]

    sol = _hybrid_solution(solver)
    hybrid_arms = {len(names) - 3, len(names) - 2, len(names) - 1}
    assert hybrid_arms <= set(solver._available_arm_indices(sol))

    # without a latent-variable design the moves would be no-ops
    plain = solver.generate_solution()
    plain["latent_spec"] = {}
    assert not hybrid_arms & set(solver._available_arm_indices(plain))


def test_bandit_annealing_does_not_offer_hybrid_arms_without_a_spec():
    df = _iclv_frame(n=60)
    params = Parameters(
        criterions=[("bic", -1)], df=df,
        varnames=["cost"], asvarnames=["cost"], isvarnames=[],
        choice_set=["bike", "bus", "car"], choices=df["choice"].values,
        alt_var=df["alt"].values, choice_id=df["CHID"].values,
        ind_id=df["ID"].values, base_alt="bike",
        models=["multinomial"], p_val=0.05, auto_as_is=False, verbose=False)
    solver = BanditSA(params, None, ctrl=(0.5, 0.05, 2, 2), idnum=8)
    sol = solver.generate_solution()

    names = [name for name, _ in solver._actions]
    hybrid_arms = {len(names) - 3, len(names) - 2, len(names) - 1}
    assert not hybrid_arms & set(solver._available_arm_indices(sol))


def test_bandit_annealing_runs_with_hybrid_choice_in_the_model_menu():
    df = _iclv_frame(n=100)
    params = _params(df, hybrid_draws=8, maxiter=120)

    best = call_banditsa(params, ctrl=(0.5, 0.05, 2, 2), id_num=43)

    assert best is not None
    assert np.isfinite(best["bic"])
