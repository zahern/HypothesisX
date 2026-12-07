import numpy as np

def test_mnl_adapter_appends_acdc2_features(mnl_adapter):
    X = np.array([
        [[1.0], [2.0], [3.0]],
        [[1.5], [2.5], [3.5]],
        [[0.5], [1.5], [2.5]],
        [[2.0], [1.0], [0.5]],
    ])
    choice = np.array([0, 1, 2, 0])
    alternatives = np.tile([10, 20, 30], (4, 1))
    site_attributes = np.array([
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ])
    distances = np.array([
        [0.0, 2.0, 4.0],
        [2.0, 0.0, 5.0],
        [4.0, 5.0, 0.0],
    ])
    model, X_augmented, names = mnl_adapter.setup_with_acdc2(
        X, choice, alternatives, site_attributes, distances,
        site_ids=[10, 20, 30],
        attribute_names=["surf", "estuary", "patrolled"],
        exclude_attributes=["estuary"],
        base_varnames=["travel_cost"],
    )
    assert model is not None
    assert X_augmented.shape == (4, 3, 5)
    assert names == (
        "travel_cost", "AC_surf", "AC_patrolled",
        "AS_surf", "AS_patrolled",
    )
    assert "AC_estuary" not in names
    assert "AS_estuary" not in names
    np.testing.assert_allclose(X_augmented[0, :, 1:], X_augmented[1, :, 1:])


def test_acdc2_augmented_mnl_probabilities_sum_to_one(mnl_adapter):
    X = np.zeros((3, 3, 0), dtype=float)
    choice = np.array([0, 1, 2])
    alternatives = np.tile([101, 205, 900], (3, 1))
    attributes = np.array([[1.0], [0.0], [1.0]])
    distances = np.array([
        [0.0, 2.0, 4.0],
        [2.0, 0.0, 5.0],
        [4.0, 5.0, 0.0],
    ])
    _, _, names = mnl_adapter.setup_with_acdc2(
        X, choice, alternatives, attributes, distances,
        site_ids=[101, 205, 900], attribute_names=["surf"],
        base_varnames=[])
    probabilities = mnl_adapter.probabilities(np.array([0.3, -0.2]))
    assert names == ("AC_surf", "AS_surf")
    assert probabilities.shape == (3, 3)
    assert np.all(np.isfinite(probabilities))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)


def test_acdc2_mapping_follows_alternative_ids(mnl_adapter):
    X = np.zeros((1, 3, 0), dtype=float)
    choice = np.array([0])
    alternatives = np.array([[900, 101, 205]])
    attributes = np.array([[1.0], [0.0], [1.0]])
    distances = np.array([[0,2,4],[2,0,5],[4,5,0]], dtype=float)
    _, augmented, _ = mnl_adapter.setup_with_acdc2(
        X, choice, alternatives, attributes, distances,
        site_ids=[101, 205, 900], attribute_names=["surf"],
        base_varnames=[])
    expected = mnl_adapter.acdc2_features.as_matrix()[[2, 0, 1]]
    np.testing.assert_allclose(augmented[0], expected)
