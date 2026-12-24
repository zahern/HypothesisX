"""Pre-estimation checks on choice data.

Every case here is a mistake that a rank check does not see: the model
converges and prints a table, and the table is misread.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from SearchLibrium import bi_acdc
from SearchLibrium.choice_checks import (
    check_choice_data,
    check_terms,
    duplicate_alternatives,
)
from SearchLibrium.search import Search
from SearchLibrium.spatial.acdc import expanded_acdc2, pool_acdc2

N, J = 40, 12


def kinds(findings):
    return {f.kind for f in findings}


def tiled(site_values):
    """One value per alternative, repeated for every case: shape (N, J)."""
    return np.tile(np.asarray(site_values, float), (N, 1))


@pytest.fixture
def rng():
    return np.random.default_rng(11)


# -- a total next to one of its own parts -----------------------------------

def test_total_next_to_its_component_is_reported_as_a_difference(rng):
    total = rng.uniform(1, 2, J)
    component = np.where(np.arange(J) % 3 == 0, total, 0.0)
    X = np.stack([tiled(total), tiled(component)], axis=-1)
    found = [f for f in check_terms(X, ["total", "AS"]) if f.kind == "component"]
    assert [f.terms for f in found] == [("total", "AS")]
    assert "difference" in found[0].message


def test_complement_and_component_are_not_reported(rng):
    total = rng.uniform(1, 2, J)
    has = np.arange(J) % 3 == 0
    X = np.stack([tiled(total * ~has), tiled(total * has)], axis=-1)
    assert check_terms(X, ["AC", "AS"]) == []


def test_interaction_with_a_traveller_group_is_not_a_component(rng):
    """Distance and shopping x distance is an ordinary specification."""
    distance = rng.uniform(1, 2, (N, J))
    shopping = (np.arange(N) % 2)[:, None]
    X = np.stack([distance, distance * shopping], axis=-1)
    assert check_terms(X, ["dist", "shop_x_dist"]) == []


# -- measures that are the same variable ------------------------------------

def test_interchangeable_measures_are_reported_although_rank_is_full(rng):
    centrality = rng.normal(size=J)
    names = ["retail", "food", "distance"]
    X = np.stack([tiled(centrality), tiled(centrality + 0.02 * rng.normal(size=J)),
                  rng.normal(size=(N, J))], axis=-1)
    assert bi_acdc.identification_report(X, names)["identified"]
    found = check_terms(X, names)
    assert kinds(found) == {"interchangeable"}
    assert found[0].terms == ("retail", "food")


def test_correlation_is_measured_within_choice_sets(rng):
    """Case-level spread is invisible to a choice model and must not count."""
    level = 100 * rng.normal(size=(N, 1))
    X = np.stack([level + rng.normal(size=(N, J)),
                  level + rng.normal(size=(N, J))], axis=-1)
    assert check_terms(X, ["a", "b"]) == []


def test_unavailable_alternatives_are_ignored(rng):
    a = rng.normal(size=(N, J))
    b = a + 0.01 * rng.normal(size=(N, J))
    b[:, -1] = 50 * rng.normal(size=N)
    available = np.ones((N, J), bool)
    available[:, -1] = False
    X = np.stack([a, b], axis=-1)
    assert check_terms(X, ["a", "b"]) == []
    assert kinds(check_terms(X, ["a", "b"], available)) == {"interchangeable"}


def test_a_term_without_variation_in_any_choice_set_is_reported(rng):
    X = np.stack([rng.normal(size=(N, J)),
                  np.repeat(rng.normal(size=(N, 1)), J, axis=1)], axis=-1)
    found = check_terms(X, ["dist", "age"])
    assert [(f.kind, f.terms) for f in found] == [("no_variation", ("age",))]


# -- one place listed twice --------------------------------------------------

def line(positions):
    p = np.asarray(positions, float)
    return np.abs(p[:, None] - p[None, :])


@pytest.mark.parametrize("name", ["Port Hill", "SAINT  MARKS", "St Marks Clinic"])
def test_one_place_under_two_names_is_reported(name):
    names = [name, "Port Hill City", "St Marks", "Lowfield", "Northam", "Easton"]
    near = 0.1 if name == "Port Hill" else 5.1
    found = duplicate_alternatives(names, line([near, 0, 5, 10, 15, 20]))
    assert len(found) == 1 and name in found[0].terms


def test_similar_names_far_apart_are_different_places():
    names = ["Easton", "Easton Park", "Lowfield", "Northam"]
    assert duplicate_alternatives(names, line([0, 40, 1, 41])) == []


# -- whole data frame --------------------------------------------------------

@pytest.fixture
def frame(rng):
    data = pd.DataFrame({
        "trip": np.repeat(np.arange(N), J), "zone": np.tile(np.arange(J), N),
        "distance": rng.uniform(1, 9, N * J),
        "shops": np.tile(rng.uniform(1, 9, J), N)})
    pick = np.minimum(rng.geometric(0.25, N) - 1, J - 1)
    data["chosen"] = (data["zone"] == pick[data["trip"]]).astype(int)
    data["person"] = data["trip"] // 2
    data["age"] = 20 + data["person"]
    return data


ROLES = dict(case="trip", alternative="zone", choice="chosen")


def test_clean_data_has_no_findings(frame):
    assert check_choice_data(frame, ["distance", "shops"], person="person",
                             person_columns=["age"], **ROLES) == []


def test_attraction_counted_from_the_choices_is_reported(frame):
    counts = frame.groupby("zone")["chosen"].sum()
    frame["trips_here"] = np.log1p(frame["zone"].map(counts))
    found = check_choice_data(frame, ["distance", "trips_here"], **ROLES)
    assert [(f.kind, f.terms) for f in found] == [("outcome_derived", ("trips_here",))]


def test_person_ids_that_mix_people_are_reported(frame):
    frame["person"] = (frame["trip"] + 1) // 2
    found = check_choice_data(frame, ["distance"], person="person",
                              person_columns=["age"], **ROLES)
    assert [(f.kind, f.terms) for f in found] == [("mixed_people", ("age",))]


def test_each_case_needs_exactly_one_choice(frame):
    frame.loc[0:J - 1, "chosen"] = 0
    with pytest.raises(ValueError, match="exactly one chosen"):
        check_choice_data(frame, ["distance"], **ROLES)


def test_row_order_does_not_matter(frame):
    frame["copy"] = frame["distance"] * 2
    shuffled = frame.sample(frac=1, random_state=1)
    assert kinds(check_choice_data(shuffled, ["distance", "copy"], **ROLES)) \
        == {"interchangeable"}


def test_blank_values_of_unavailable_alternatives_do_not_hide_a_problem(rng):
    x = rng.normal(size=(N, J))
    X = np.stack([x, x + 1e-6 * rng.normal(size=x.shape)], axis=-1)
    available = np.ones((N, J), bool)
    available[:, -1] = False
    X[~available] = np.nan
    assert kinds(check_terms(X, ["a", "b"], available)) == {"interchangeable"}


def test_missing_values_are_refused_instead_of_passing_unchecked(frame):
    frame["copy"] = frame["distance"]
    frame.loc[3, "copy"] = np.nan
    with pytest.raises(ValueError, match="copy"):
        check_choice_data(frame, ["distance", "copy"], **ROLES)


def test_missing_ids_are_refused(frame):
    frame["trip"] = frame["trip"].astype(float)
    frame.loc[0, "trip"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        check_choice_data(frame, ["distance"], **ROLES)


def test_a_few_alternatives_cannot_show_that_a_measure_is_outcome_derived():
    """Three modes share a ranking by chance one time in six."""
    chosen = np.repeat([0, 1, 2], [10, 20, 30])
    data = pd.DataFrame({"trip": np.repeat(np.arange(60), 3),
                         "zone": np.tile([0, 1, 2], 60)})
    data["chosen"] = (data["zone"] == chosen[data["trip"]]).astype(int)
    data["comfort"] = data["zone"].map({0: 0.1, 1: 0.5, 2: 0.7})
    assert check_choice_data(data, ["comfort"], **ROLES) == []


def test_thinning_large_data_does_not_invent_a_constant_term(frame):
    frame["rare"] = ((frame["trip"] == 1) & (frame["zone"] == 2)).astype(float)
    assert check_choice_data(frame, ["distance", "rare"], max_cells=N * J // 2,
                             **ROLES) == []


# -- one AC and one AS -------------------------------------------------------

@pytest.fixture
def sites(rng):
    xy = rng.uniform(0, 20, (J, 2))
    distance = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    present = np.stack([np.arange(J) % 2, np.arange(J) % 3 == 0], axis=1).astype(float)
    return present, distance


def test_pooled_terms_sum_the_classes(sites):
    features = expanded_acdc2(*sites, attribute_names=["retail", "food"])
    pooled = pool_acdc2(features)
    assert pooled.feature_names == ("AC_all", "AS_all")
    np.testing.assert_allclose(pooled.as_matrix().sum(1),
                               features.accessibility.sum(1))
    np.testing.assert_allclose(pooled.substitute[:, 0], features.substitute.sum(1))


def _prepare(present, distance, ids=None, **options):
    ids = [f"zone {i}x" for i in range(J)] if ids is None else ids
    table = pd.DataFrame(present, columns=["retail", "food"], index=ids)
    return bi_acdc.prepare_acdc2_frame(
        pd.DataFrame({"zone": ids}), alternative_column="zone",
        attribute_names=["retail", "food"], site_attributes=table,
        distances=distance, **options)


def test_classes_with_the_same_geography_warn_and_point_to_pooling(sites):
    present, distance = sites
    present = np.column_stack([present[:, 0], present[:, 0]])
    with pytest.warns(RuntimeWarning, match="pool=True"):
        _prepare(present, distance)


def test_pooled_frame_is_quiet_and_fits_with_one_pair_of_terms(sites, rng):
    present, distance = sites
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prepared = _prepare(np.column_stack([present[:, 0]] * 2), distance, pool=True)
    assert [c for c in prepared if c != "zone"] == ["AC_all", "AS_all"]
    data = {"distance": rng.uniform(1, 9, (N, J)),
            **{c: tiled(prepared[c]) for c in ("AC_all", "AS_all")}}
    model = bi_acdc.BIACDCConditionalLogit(bi_acdc.BIACDCSpec(acdc=("all",)))
    model.fit(data, rng.integers(0, J, N))
    assert list(model.result_["coef"]) == ["ln_dist", "AC_all", "AS_all"]


def test_duplicate_sites_warn(sites):
    present, distance = sites
    distance = distance.copy()
    distance[0], distance[:, 0] = distance[1], distance[:, 1]
    distance[0, 0], distance[0, 1], distance[1, 0] = 0.0, 1e-3, 1e-3
    ids = ["Easton", "Easton City"] + [f"zone {i}x" for i in range(J - 2)]
    with pytest.warns(RuntimeWarning, match="Easton City"):
        _prepare(present, distance, ids=ids, pool=True)


def test_fit_warns_about_interchangeable_terms(rng):
    size = rng.uniform(1, 2, J)
    data = {"distance": rng.uniform(1, 9, (N, J)), "shops": tiled(size),
            "cafes": tiled(size + 0.01 * rng.normal(size=J))}
    model = bi_acdc.BIACDCConditionalLogit(
        bi_acdc.BIACDCSpec(landuse=("shops", "cafes")))
    with pytest.warns(RuntimeWarning, match="shops.*cafes"):
        model.fit(data, rng.integers(0, J, N))


# -- search ------------------------------------------------------------------

def test_search_keeps_one_of_a_group_of_interchangeable_variables(rng):
    """Each has a high VIF because of the others; dropping all loses the effect."""
    from types import SimpleNamespace
    base = rng.normal(size=500)
    df = pd.DataFrame({f"a{i}": base + 0.01 * rng.normal(size=500) for i in range(4)})
    df["cost"] = rng.normal(size=500)
    search = Search.__new__(Search)
    search.param = SimpleNamespace(df=df, varnames=list(df), ps_asvars=[], ps_isvars=[])
    search._get_forced_vars = lambda: []
    search._precompute_correlations()
    kept = search.remove_collinear_vars(list(df))
    assert "cost" in kept and len(kept) == 2
    assert search.remove_collinear_vars(["cost", "a0", "cost"]) == ["cost", "a0", "cost"]


@pytest.mark.parametrize("coding", ["indicator", "label"])
def test_search_warns_about_misleading_candidates_at_the_start(frame, caplog, coding):
    from SearchLibrium.search import Parameters
    frame["chosen_zone"] = frame["trip"].map(
        frame[frame["chosen"] == 1].set_index("trip")["zone"])
    counts = frame.groupby("zone")["chosen"].sum()
    frame["trips_here"] = np.log1p(frame["zone"].map(counts))
    frame["shops_centre"] = frame["shops"] * (frame["zone"] % 3 == 0)
    names = ["distance", "shops", "shops_centre", "trips_here"]
    param = Parameters(
        criterions=[["bic", -1]], df=frame, varnames=names + ["age"],
        asvarnames=names, isvarnames=["age"], choice_id=frame["trip"], ind_id=frame["person"],
        alt_var=frame["zone"], choice_set=sorted(frame["zone"].unique()),
        choices=frame["chosen" if coding == "indicator" else "chosen_zone"],
        models=["multinomial"])
    with caplog.at_level("WARNING"):
        Search(param)
    text = caplog.text
    assert "shops_centre is part of shops" in text
    assert "trips_here ranks the alternatives" in text
    # Individual-specific variables are constant within a choice set by design.
    assert "age does not vary" not in text


def test_search_ignores_the_values_of_unavailable_alternatives(frame, caplog):
    """A shared filler such as 999 would make unrelated terms look alike."""
    from SearchLibrium.search import Parameters
    rng = np.random.default_rng(3)
    frame["cost"] = rng.uniform(1, 9, len(frame))
    available = ((frame["chosen"] == 1) | (rng.random(len(frame)) < 0.7)).astype(int)
    names = ["distance", "cost"]
    frame.loc[available == 0, names] = 999.0
    param = Parameters(
        criterions=[["bic", -1]], df=frame, varnames=names, asvarnames=names,
        isvarnames=[], choice_id=frame["trip"], ind_id=frame["person"],
        alt_var=frame["zone"], choice_set=sorted(frame["zone"].unique()),
        choices=frame["chosen"], avail=available.to_numpy(), models=["multinomial"])
    with caplog.at_level("INFO"):
        Search(param)
    assert "[ChoiceCheck]" not in caplog.text
