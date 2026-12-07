"""Focused tests for MNLAdapter.setup_with_acdc2."""
import numpy as np
import pytest


def _inputs():
    X = np.array([
        [[1.0], [2.0], [3.0]],
        [[1.5], [2.5], [3.5]],
    ])
    choice = np.array([0, 2])
    alternatives = np.array([[10, 20, 30], [10, 20, 30]])
    attributes = np.array([
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ])
    distances = np.array([
        [0.0, 2.0, 4.0],
        [2.0, 0.0, 5.0],
        [4.0, 5.0, 0.0],
    ])
    return X, choice, alternatives, attributes, distances


def test_setup_with_acdc2_appends_features_in_documented_order(mnl_adapter):
    X, y, alts, attrs, distances = _inputs()
    model, augmented, names = mnl_adapter.setup_with_acdc2(
        X, y, alts, attrs, distances,
        site_ids=[10, 20, 30],
        attribute_names=["surf", "estuary", "patrolled"],
        exclude_attributes=["estuary"],
        base_varnames=["travel_cost"],
    )
    assert model is mnl_adapter.model
    assert augmented.shape == (2, 3, 5)
    assert names == (
        "travel_cost", "AC_surf", "AC_patrolled",
        "AS_surf", "AS_patrolled",
    )
    np.testing.assert_allclose(augmented[..., 0], X[..., 0])


def test_setup_with_acdc2_matches_direct_feature_mapping(mnl_adapter):
    X, y, alts, attrs, distances = _inputs()
    _, augmented, _ = mnl_adapter.setup_with_acdc2(
        X, y, alts, attrs, distances,
        site_ids=[10, 20, 30],
        attribute_names=["surf", "estuary", "patrolled"],
        exclude_attributes=["estuary"],
        base_varnames=["travel_cost"],
    )
    expected = mnl_adapter.acdc2_features.as_matrix()
    np.testing.assert_allclose(augmented[0, :, 1:], expected)
    np.testing.assert_allclose(augmented[1, :, 1:], expected)


def test_setup_with_acdc2_accepts_long_alternative_ids(mnl_adapter):
    X, y, alts, attrs, distances = _inputs()
    _, augmented_matrix, _ = mnl_adapter.setup_with_acdc2(
        X, y, alts, attrs, distances, site_ids=[10, 20, 30],
        attribute_names=["surf", "estuary", "patrolled"],
        exclude_attributes=["estuary"], base_varnames=["cost"])
    second = type(mnl_adapter)()
    _, augmented_long, _ = second.setup_with_acdc2(
        X, y, alts.reshape(-1), attrs, distances, site_ids=[10, 20, 30],
        attribute_names=["surf", "estuary", "patrolled"],
        exclude_attributes=["estuary"], base_varnames=["cost"])
    np.testing.assert_allclose(augmented_long, augmented_matrix)


def test_setup_with_acdc2_maps_reordered_alternatives_by_id(mnl_adapter):
    X, y, _, attrs, distances = _inputs()
    alts = np.array([[30, 10, 20], [20, 30, 10]])
    _, augmented, _ = mnl_adapter.setup_with_acdc2(
        X, y, alts, attrs, distances, site_ids=[10, 20, 30],
        attribute_names=["surf", "estuary", "patrolled"],
        exclude_attributes=["estuary"], base_varnames=["cost"])
    f = mnl_adapter.acdc2_features.as_matrix()
    np.testing.assert_allclose(augmented[0, :, 1:], f[[2, 0, 1]])
    np.testing.assert_allclose(augmented[1, :, 1:], f[[1, 2, 0]])


def test_setup_with_acdc2_preserves_availability(mnl_adapter):
    X, y, alts, attrs, distances = _inputs()
    availability = np.array([[True, False, True], [True, True, False]])
    model, _, _ = mnl_adapter.setup_with_acdc2(
        X, y, alts, attrs, distances, site_ids=[10, 20, 30],
        attribute_names=["surf", "estuary", "patrolled"],
        exclude_attributes=["estuary"], availability=availability,
        base_varnames=["cost"])
    np.testing.assert_array_equal(np.asarray(model.avail).reshape(2, 3), availability)


def test_setup_with_acdc2_supports_no_base_features(mnl_adapter):
    _, y, alts, attrs, distances = _inputs()
    X = np.zeros((2, 3, 0))
    _, augmented, names = mnl_adapter.setup_with_acdc2(
        X, y, alts, attrs[:, :1], distances, site_ids=[10, 20, 30],
        attribute_names=["surf"], base_varnames=[])
    assert augmented.shape == (2, 3, 2)
    assert names == ("AC_surf", "AS_surf")


def test_setup_with_acdc2_passes_threshold_and_distance_power(mnl_adapter):
    X, y, alts, attrs, distances = _inputs()
    attrs[:, 0] = [0.2, 1.0, 0.0]
    mnl_adapter.setup_with_acdc2(
        X, y, alts, attrs[:, :1], distances, site_ids=[10, 20, 30],
        attribute_names=["surf"], base_varnames=["cost"],
        substitute_threshold=0.5, distance_power=2.0)
    features = mnl_adapter.acdc2_features
    assert features.substitute[0, 0] == 0.0
    assert features.complement[0, 0] == pytest.approx(features.accessibility[0, 0])
    expected = ((1.0 / 2.0**2) + (0.0 / 4.0**2)) / 2.0
    assert features.accessibility[0, 0] == pytest.approx(expected)


@pytest.mark.parametrize("bad_shape", [(2, 3), (2, 3, 1, 1)])
def test_setup_with_acdc2_rejects_noncanonical_X(mnl_adapter, bad_shape):
    _, y, alts, attrs, distances = _inputs()
    X = np.zeros(bad_shape)
    with pytest.raises(ValueError, match="X must have shape"):
        mnl_adapter.setup_with_acdc2(
            X, y, alts, attrs, distances,
            site_ids=[10, 20, 30],
            attribute_names=["surf", "estuary", "patrolled"])


def test_setup_with_acdc2_rejects_bad_alternative_shape(mnl_adapter):
    X, y, _, attrs, distances = _inputs()
    with pytest.raises(ValueError, match="alternative_ids"):
        mnl_adapter.setup_with_acdc2(
            X, y, np.array([10, 20, 30]), attrs, distances,
            site_ids=[10, 20, 30],
            attribute_names=["surf", "estuary", "patrolled"],
            base_varnames=["cost"])


def test_setup_with_acdc2_rejects_unknown_alternative(mnl_adapter):
    X, y, alts, attrs, distances = _inputs()
    alts[1, 2] = 999
    with pytest.raises(ValueError, match="absent"):
        mnl_adapter.setup_with_acdc2(
            X, y, alts, attrs, distances,
            site_ids=[10, 20, 30],
            attribute_names=["surf", "estuary", "patrolled"],
            base_varnames=["cost"])


def test_setup_with_acdc2_rejects_base_varname_mismatch(mnl_adapter):
    X, y, alts, attrs, distances = _inputs()
    with pytest.raises(ValueError, match="base_varnames"):
        mnl_adapter.setup_with_acdc2(
            X, y, alts, attrs, distances,
            site_ids=[10, 20, 30],
            attribute_names=["surf", "estuary", "patrolled"],
            base_varnames=["cost", "extra"])


def test_setup_with_acdc2_excluded_attribute_does_not_appear(mnl_adapter):
    X, y, alts, attrs, distances = _inputs()
    _, _, names = mnl_adapter.setup_with_acdc2(
        X, y, alts, attrs, distances,
        site_ids=[10, 20, 30],
        attribute_names=["surf", "estuary", "patrolled"],
        exclude_attributes=["estuary"], base_varnames=["cost"])
    assert all("estuary" not in name for name in names)


def test_setup_with_acdc2_configures_finite_mnl_probabilities(mnl_adapter):
    X, y, alts, attrs, distances = _inputs()
    _, _, names = mnl_adapter.setup_with_acdc2(
        X, y, alts, attrs, distances,
        site_ids=[10, 20, 30],
        attribute_names=["surf", "estuary", "patrolled"],
        exclude_attributes=["estuary"], base_varnames=["cost"])
    probabilities = mnl_adapter.probabilities(np.zeros(len(names)))
    assert probabilities.shape == (2, 3)
    assert np.all(np.isfinite(probabilities))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
