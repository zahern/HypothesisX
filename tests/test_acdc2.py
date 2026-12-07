import numpy as np
import pytest
from SearchLibrium.spatial.acdc import expanded_acdc2, map_acdc2_to_alternatives, select_acdc2_attributes


@pytest.fixture
def example():
    b = np.array([[1.0], [0.0], [1.0]])
    d = np.array([[0.0, 2.0, 4.0], [2.0, 0.0, 5.0], [4.0, 5.0, 0.0]])
    return b, d


def test_matches_hand_calculation(example):
    b, d = example
    out = expanded_acdc2(b, d, attribute_names=["surf"])
    np.testing.assert_allclose(out.accessibility[:, 0], [0.125, 0.35, 0.125], atol=1e-12)
    np.testing.assert_allclose(out.complement[:, 0], [0.0, 0.35, 0.0], atol=1e-12)
    np.testing.assert_allclose(out.substitute[:, 0], [0.125, 0.0, 0.125], atol=1e-12)


def test_ac_and_as_partition_accessibility(example):
    out = expanded_acdc2(*example)
    np.testing.assert_allclose(out.complement + out.substitute, out.accessibility, atol=1e-12)
    assert not np.any((out.complement > 0) & (out.substitute > 0))


def test_uses_fixed_k_minus_one_denominator():
    b = np.array([[0.0], [1.0], [0.0], [0.0]])
    d = np.array([[0,2,3,4],[2,0,5,6],[3,5,0,7],[4,6,7,0]], dtype=float)
    assert expanded_acdc2(b, d).complement[0, 0] == pytest.approx((1 / 2) / 3)


def test_self_attribute_is_excluded():
    b = np.array([[1e12], [1.0], [0.0]])
    d = np.array([[0,2,4],[2,0,5],[4,5,0]], dtype=float)
    assert expanded_acdc2(b, d).accessibility[0, 0] == pytest.approx((1 / 2) / 2)


def test_attribute_magnitude_is_retained():
    b = np.array([[0.0], [2.0], [4.0]])
    d = np.array([[0,2,4],[2,0,5],[4,5,0]], dtype=float)
    assert expanded_acdc2(b, d).complement[0, 0] == pytest.approx((2 / 2 + 4 / 4) / 2)


def test_mapping_uses_site_ids(example):
    b, d = example
    out = expanded_acdc2(b, d, attribute_names=["surf"], site_ids=[101,205,900])
    matrix, names = map_acdc2_to_alternatives(out, [900,101,205])
    np.testing.assert_allclose(matrix, out.as_matrix()[[2,0,1]])
    assert names == ("AC_surf", "AS_surf")


def test_estuary_can_be_excluded():
    b = np.array([[1,0,1],[0,1,0],[1,1,1]], dtype=float)
    selected, names = select_acdc2_attributes(b, ["surf","estuary","patrolled"], exclude=["estuary"])
    assert names == ("surf", "patrolled")
    np.testing.assert_array_equal(selected, b[:, [0,2]])


@pytest.mark.parametrize("d", [
    np.array([[0,0],[1,0]], dtype=float),
    np.array([[0,-1],[1,0]], dtype=float),
    np.array([[0,np.nan],[1,0]], dtype=float),
])
def test_invalid_distances_raise(d):
    with pytest.raises(ValueError):
        expanded_acdc2(np.array([[1.0],[0.0]]), d)


def test_negative_attributes_raise():
    with pytest.raises(ValueError, match="non-negative"):
        expanded_acdc2(np.array([[1.0],[-1.0]]), np.array([[0,1],[1,0]], dtype=float))


@pytest.mark.parametrize(
    ("diagonal", "message"),
    [
        (np.nan, "diagonal distances must be finite"),
        (np.inf, "diagonal distances must be finite"),
        (-1.0, "diagonal distances cannot be negative"),
    ],
)
def test_invalid_diagonal_distances_raise(diagonal, message):
    distances = np.array([[diagonal, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match=message):
        expanded_acdc2(np.array([[1.0], [0.0]]), distances)
