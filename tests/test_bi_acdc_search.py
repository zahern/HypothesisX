"""The BI-ACDC search reaches and selects the full utility: distance, land use,
AC/AS accessibility and traveller interactions (#57)."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from SearchLibrium.bi_acdc import (
    BIACDCSearchSpace, BIACDCSpec, build_design, prepare_acdc2_frame)
from SearchLibrium.experiment import Experiment
from SearchLibrium.experiment_config import ExperimentConfig
from SearchLibrium.spatial.acdc import expanded_acdc2

LANDUSE = ("retail", "recreation", "education")
TRUTH = BIACDCSpec(
    landuse=("retail", "recreation"), acdc=("retail",),
    interactions=(("income", "retail"), ("age", "ln_dist"),
                  ("income", "AS_retail")))
# AC/AS vary by only 0.05-0.1 within a choice set, so these coefficients give
# them about the same weight in utility as the land-use terms.
BETA = dict(zip(TRUTH.coef_names, [-1.2, 0.8, 0.6, 8.0, -8.0, 0.5, -0.5, 8.0]))
WEAK = {**BETA, "AC_retail": 1.5, "AS_retail": -1.2, "incomexAS_retail": 1.2}


def _destination_data(seed, people=350, cases=3, sites=24, sd_dist=0.0,
                      beta=BETA):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 10, (sites, 2))
    ids = np.arange(100, 100 + sites)
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    B = rng.gamma(2, 0.5, (sites, 3)) * (rng.random((sites, 3)) > 0.4)
    feats = expanded_acdc2(B, D, attribute_names=LANDUSE).to_dict()
    n = people * cases
    person = np.repeat(np.arange(people), cases)
    origin = rng.uniform(0, 10, (n, 2))
    z = {v: rng.normal(size=people)[person] for v in ("income", "age", "noise")}
    dest = {"distance": np.linalg.norm(origin[:, None] - xy[None], axis=-1) + 0.1}
    for g, name in enumerate(LANDUSE):
        dest[name] = np.tile(B[:, g], (n, 1))
    acas = {k: np.tile(v, (n, 1)) for k, v in feats.items()}
    v = build_design({**dest, **acas, **z}, TRUTH) @ np.array(list(beta.values()))
    v += sd_dist * rng.normal(size=people)[person][:, None] * np.log(dest["distance"])
    choice = (v + rng.gumbel(size=v.shape)).argmax(axis=1)
    frame = pd.DataFrame({
        "respondent_id": np.repeat(person, sites),
        "choice_id": np.repeat(np.arange(n), sites), "alt": np.tile(ids, n),
        "choice": (np.arange(sites) == choice[:, None]).ravel().astype(int),
        **{k: a.ravel() for k, a in dest.items()},
        **{k: np.repeat(a, sites) for k, a in z.items()}})
    return (frame, pd.DataFrame(B, columns=list(LANDUSE), index=ids),
            pd.DataFrame(D, index=ids, columns=ids))


def _experiment(tmp_path, data, **kw):
    args = dict(
        name="dest", model_family="bi_acdc_cl", choice_id_column="choice_id",
        optimizer="bfgs", validation_method="grouped_holdout",
        validation_fraction=0.15, test_fraction=0.05, random_seed=3,
        selection_objective="bic", output_dir=str(tmp_path))
    args.update(kw)
    frame, sites, distances = data
    return Experiment(ExperimentConfig(**args), frame, site_attributes=sites,
                      site_distances=distances)


def _space(**kw):
    args = dict(landuse=LANDUSE, acdc=LANDUSE,
                individual=("income", "age", "noise"), max_interactions=5)
    args.update(kw)
    return BIACDCSearchSpace(**args)


def _reachable(space, start, target):
    """Follow ``neighbours`` greedily by structural distance to ``target``."""
    spec = start
    for _ in range(30):
        if spec.key() == target.key():
            return True
        def gap(s):
            return (len(set(s.coef_names) ^ set(target.coef_names))
                    + len(set(s.random.items()) ^ set(target.random.items()))
                    + (s.correlated != target.correlated))
        best = min(space.neighbours(spec, include_mixed=True), key=gap)
        if gap(best) >= gap(spec):
            return False
        spec = best
    return False


# -- the space ---------------------------------------------------------------

def test_acdc_terms_come_with_their_own_land_use():
    """AS_g is non-zero only where L_g is, so without L_g it absorbs its effect."""
    specs = list(_space(max_interactions=1).iter_specs())
    assert any(s.acdc for s in specs)
    assert all(set(s.acdc) <= set(s.landuse) for s in specs)
    loose = _space(max_interactions=1, require_landuse_main=False)
    assert any(not set(s.acdc) <= set(s.landuse) for s in loose.iter_specs())


def test_minimum_coverage_of_each_block():
    space = _space(min_acdc=1, max_interactions=3, individual=("income",),
                   min_block_interactions={"distance": 1, "landuse": 1, "acdc": 1})
    specs = list(itertools.islice(space.iter_specs(), 500))
    assert specs
    for s in specs:
        targets = [t for _, t in s.interactions]
        assert s.acdc and "ln_dist" in targets
        assert any(t in LANDUSE for t in targets)
        assert any(t.startswith(("AC_", "AS_")) for t in targets)
        assert space.shortfall(s) == 0
    assert space.shortfall(BIACDCSpec()) > 0


@pytest.mark.parametrize("kw", [
    {"min_block_interactions": {"price": 1}},
    {"min_block_interactions": {"acdc": 9}},
    {"min_acdc": 7},
    {"min_acdc": -1},
])
def test_impossible_coverage_is_rejected(kw):
    with pytest.raises(ValueError):
        _space(**kw)


def test_mixed_candidates_do_not_need_to_be_listed():
    """``include_mixed`` used to add nothing unless candidates were named."""
    mixed = [s for s in itertools.islice(
        _space(max_interactions=0).iter_specs(include_mixed=True), 3000) if s.random]
    assert {"ln_dist", "retail", "AS_retail"} <= {n for s in mixed for n in s.random}


def test_every_block_is_reachable_by_single_moves():
    target = BIACDCSpec(
        landuse=TRUTH.landuse, acdc=TRUTH.acdc, interactions=TRUTH.interactions,
        random={"ln_dist": "n", "retail": "ln"}, correlated=True)
    space = _space()
    assert _reachable(space, BIACDCSpec(), target)
    full = BIACDCSpec(landuse=LANDUSE, acdc=LANDUSE)
    assert _reachable(space, full, target)


def test_neighbours_respect_the_limits():
    space = _space(max_interactions=2, max_params=9, max_random=1)
    for start in (BIACDCSpec(), BIACDCSpec(landuse=LANDUSE, acdc=("retail",),
                  interactions=(("income", "retail"), ("age", "AC_retail")))):
        moves = space.neighbours(start, include_mixed=True)
        keys = [s.key() for s in moves]
        assert moves and len(set(keys)) == len(keys) and start.key() not in keys
        for s in moves:
            assert s.n_params <= 9 and len(s.interactions) <= 2
            assert len(s.random) <= 1 and set(s.acdc) <= set(s.landuse)


# -- the search --------------------------------------------------------------

@pytest.mark.parametrize("seed", [
    0, pytest.param(1, marks=pytest.mark.slow),
    pytest.param(2, marks=pytest.mark.slow)])
def test_search_finds_the_true_functional_form(tmp_path, seed):
    result = _experiment(tmp_path, _destination_data(seed)).search_space(_space())
    best = result.best
    spec = best.config.bi_acdc_spec()
    assert set(TRUTH.coef_names) <= set(spec.coef_names)
    assert len(set(spec.coef_names) - set(TRUTH.coef_names)) <= 1
    model = best.result.model
    est = dict(zip(model.coeff_names, model.coeff_est))
    se = dict(zip(model.coeff_names, model.stderr))
    for name, truth in BETA.items():
        assert abs(est[name] - truth) < 3.5 * se[name], (name, est[name], truth)
    assert len(result.candidates) < 600


def test_search_never_scores_worse_than_the_true_form(tmp_path):
    """With weak AC/AS effects BIC prefers a smaller model than the truth."""
    exp = _experiment(tmp_path, _destination_data(0, people=200, beta=WEAK))
    space = _space()
    truth = exp.search_candidates([space.to_config(exp.config, TRUTH, "truth")])
    found = exp.search_space(space, max_candidates=600)
    assert found.best.selection_score <= truth.best.selection_score


def test_search_matches_exhaustive_enumeration(tmp_path):
    data = _destination_data(4, people=150, sites=15)
    space = _space(landuse=LANDUSE[:2], acdc=LANDUSE[:1],
                   individual=("income",), max_interactions=2)
    exp = _experiment(tmp_path, data)
    found = exp.search_space(space)
    everything = exp.search_candidates(
        [space.to_config(exp.config, s, name=f"all_{i}")
         for i, s in enumerate(space.iter_specs())])
    assert found.best.selection_score == pytest.approx(
        everything.best.selection_score, abs=1e-3)
    assert len(found.candidates) < len(everything.candidates)


def test_search_is_reproducible_and_saved(tmp_path):
    data = _destination_data(5, people=100, sites=12)
    runs = [_experiment(tmp_path, data).search_space(_space(max_interactions=1))
            for _ in range(2)]
    assert [c.name for c in runs[0].candidates] == [c.name for c in runs[1].candidates]
    assert runs[0].best.selection_score == runs[1].best.selection_score
    history = json.loads((tmp_path / "dest_search_history.json").read_text())
    assert history["best"]["name"] == runs[1].best.name
    assert len(history["candidates"]) == len(runs[1].candidates)


def test_required_blocks_are_in_the_selected_model(tmp_path):
    space = _space(min_block_interactions={"acdc": 1}, individual=("noise",),
                   max_interactions=1)
    best = _experiment(
        tmp_path, _destination_data(6, people=100, sites=12)).search_space(space).best
    assert space.shortfall(best.config.bi_acdc_spec()) == 0


def test_search_stops_at_the_candidate_budget(tmp_path):
    result = _experiment(tmp_path, _destination_data(7, people=60, sites=12)
                         ).search_space(_space(), max_candidates=12)
    assert len(result.candidates) == 12


def test_search_adds_random_taste_when_supported(tmp_path):
    data = _destination_data(8, people=250, cases=4, sites=12, sd_dist=0.9)
    space = _space(landuse=LANDUSE[:2], acdc=LANDUSE[:1], individual=("income",),
                   max_interactions=1, max_random=1, random_distributions=("n",),
                   random_candidates=("ln_dist", "recreation"))
    result = _experiment(
        tmp_path, data, random_draws=50,
        selection_objective="validation_loglikelihood", validation_fraction=0.3,
        panel_integration=False).search_space(space, include_mixed=True)
    assert any(c.config.model_family == "bi_acdc_mxl" for c in result.candidates)
    assert result.best.config.random_coefficients == {"ln_dist": "n"}


def test_search_space_needs_a_bi_acdc_experiment(tmp_path):
    exp = _experiment(tmp_path, _destination_data(0, people=20, sites=8),
                      model_family="mnl", utility_variables=("retail",),
                      backend="numpy")
    with pytest.raises(ValueError, match="BI-ACDC"):
        exp.search_space(_space())


def test_land_use_present_everywhere_is_reported():
    """AC_g is all zero when every site has land use g above the threshold."""
    sites = pd.DataFrame({"retail": [1.0, 2.0, 3.0]}, index=[0, 1, 2])
    D = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], float)
    frame = pd.DataFrame({"alt": [0, 1, 2]})
    args = dict(alternative_column="alt", attribute_names=["retail"],
                site_attributes=sites, distances=D)
    with pytest.warns(RuntimeWarning, match="AC_retail.*substitute_threshold"):
        prepare_acdc2_frame(frame, **args)
    prepared = prepare_acdc2_frame(frame, substitute_threshold=1.5, **args)
    assert prepared["AC_retail"].any() and prepared["AS_retail"].any()
