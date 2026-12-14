"""ACDC2 estimability, recovery and MNL integration tests (issue #11).

The expanded ACDC2 variables (accessibility split into AC and AS columns) must
be *fittable*, not only constructible.  These tests cover:

* a multi-attribute hand calculation of the accessibility, the fixed ``K - 1``
  denominator and the AC/AS partition,
* identification diagnostics on the utility differences rather than on the raw
  design, including a design whose raw columns have full rank while the
  differences do not,
* a synthetic destination-choice dataset with known AC/AS coefficients, fitted
  by an unpenalised multinomial logit on several seeds: parameter recovery,
  convergence, finite covariance and predicted probabilities,
* the integration gap between the production API and the test-only adapter.

Recovery is not checked on one lucky seed.  Ten seeds are fitted and the
errors are pooled, so a design that recovers only on some seeds fails here.

The gap: ``src/SearchLibrium/spatial/acdc.py`` builds the variables and can
diagnose identification, but no production model has a ``setup_with_acdc2``
method.  ``tests/p0_adapters.py`` provides one.  The last test pins that fact,
so the two sides cannot drift apart unnoticed.
"""
import numpy as np
import pytest

from SearchLibrium.multinomial_logit import MultinomialLogit
from SearchLibrium.spatial.acdc import (expanded_acdc2, identified_design_diagnostics,
                                        map_acdc2_to_alternatives,
                                        select_acdc2_attributes)
from tests.p0_adapters import MNLAdapter

# ---------------------------------------------------------------------------
# Hand calculation
# ---------------------------------------------------------------------------


def test_multi_attribute_accessibility_and_partition_match_hand_calculation():
    attributes = np.array([[2.0, 0.0], [0.0, 1.0], [1.0, 2.0]])
    distances = np.array([[0.0, 2.0, 4.0], [2.0, 0.0, 5.0], [4.0, 5.0, 0.0]])
    out = expanded_acdc2(attributes, distances, attribute_names=["surf", "patrolled"])

    # A_jg = sum_{k != j} B_kg / d_jk / (K - 1) with K - 1 = 2 fixed.
    np.testing.assert_allclose(
        out.accessibility,
        np.array([[0.125, 0.50], [0.600, 0.20], [0.250, 0.10]]),
        atol=1e-12,
    )
    # A site with the attribute keeps it as a substitute (AS); a site without
    # it gets the complement (AC).  The two columns never overlap.
    np.testing.assert_allclose(
        out.complement, np.array([[0.0, 0.5], [0.6, 0.0], [0.0, 0.0]]), atol=1e-12
    )
    np.testing.assert_allclose(
        out.substitute, np.array([[0.125, 0.0], [0.0, 0.2], [0.25, 0.1]]), atol=1e-12
    )
    np.testing.assert_allclose(out.complement + out.substitute, out.accessibility, atol=1e-12)
    assert out.feature_names == ("AC_surf", "AC_patrolled", "AS_surf", "AS_patrolled")


# ---------------------------------------------------------------------------
# Identification diagnostics
# ---------------------------------------------------------------------------


def test_raw_full_rank_design_can_still_be_unidentified():
    # Column 1 is constant across the alternatives of each case: the raw design
    # has two independent columns, but MNL identifies only differences, so the
    # column carries no information and the differenced design has rank 1.
    design = np.zeros((2, 3, 2))
    design[:, :, 0] = np.array([[1.0, 2.0, 4.0], [0.5, 1.5, 3.5]])
    design[:, :, 1] = np.array([[3.0, 3.0, 3.0], [7.0, 7.0, 7.0]])

    assert np.linalg.matrix_rank(design.reshape(-1, 2)) == 2
    diagnostics = identified_design_diagnostics(design, raise_on_singular=False)
    assert diagnostics["rank"] == 1
    assert diagnostics["num_columns"] == 2
    assert diagnostics["identified"] is False
    with pytest.raises(ValueError, match="not identified"):
        identified_design_diagnostics(design)


def test_identified_acdc2_design_is_full_rank_and_well_conditioned():
    data = _destination_data(0, cases=500)
    diagnostics = identified_design_diagnostics(data["design"])
    assert diagnostics["rank"] == diagnostics["num_columns"] == 5
    assert diagnostics["identified"] is True
    assert diagnostics["condition_number"] < 50.0


# ---------------------------------------------------------------------------
# Synthetic recovery
# ---------------------------------------------------------------------------

# U_ij = B_cost * cost_ij + B_ac * AC_ij + B_as * AS_ij + Gumbel noise.
TRUE_BETAS = np.array([-0.8, 2.0, -1.5, -2.0, 1.5])
BETA_NAMES = ("cost", "AC_surf", "AC_patrolled", "AS_surf", "AS_patrolled")

# The design is fitted on every seed below, never on a chosen one.
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
CASES = 24000
SITES = 30
LEVELS = 5

# Bounds measured on the design below (ten seeds, 24000 cases): the largest
# per-seed error is about 0.29, the pooled mean absolute error about 0.06 and
# the largest signed bias about 0.05.  The absolute bound is loose on purpose;
# the standard-error check and the pooled bounds carry the statistical weight.
RECOVERY_TOL = 0.35
POOLED_MEAN_TOL = 0.10
BIAS_TOL = 0.08


def _destination_data(seed=0, cases=CASES, sites=SITES, levels=LEVELS):
    """Synthetic destination choice with known AC/AS coefficients.

    Each attribute level appears the same number of times across the sites, so
    neither the AC nor the AS mask is dominated by one level, and the sites sit
    at random positions, so accessibility is not tied to the mask.
    """
    rng = np.random.default_rng(seed)
    coordinates = rng.uniform(0.0, 8.0, size=(sites, 2))
    distances = np.sqrt(
        ((coordinates[:, None, :] - coordinates[None, :, :]) ** 2).sum(axis=-1)
    )
    distances[distances < 1e-9] = 1.0
    attributes = np.empty((sites, 2))
    for g in range(2):
        attributes[:, g] = rng.permutation(np.arange(sites) % levels).astype(float)
    features = expanded_acdc2(
        attributes, distances, attribute_names=["surf", "patrolled"]
    )
    feature_matrix = features.as_matrix()

    # Travel cost has a site component and a person-specific scale, which is
    # what identifies the cost coefficient.
    home_distance = np.sqrt(((coordinates - coordinates[0]) ** 2).sum(axis=-1))
    home_distance[home_distance < 1e-9] = 0.6
    person_scale = np.exp(rng.normal(0.0, 0.3, size=(cases, 1)))
    cost = 0.4 * home_distance[None, :] * person_scale
    utility = (
        TRUE_BETAS[0] * cost
        + TRUE_BETAS[1] * feature_matrix[None, :, 0]
        + TRUE_BETAS[2] * feature_matrix[None, :, 1]
        + TRUE_BETAS[3] * feature_matrix[None, :, 2]
        + TRUE_BETAS[4] * feature_matrix[None, :, 3]
        + rng.gumbel(size=(cases, sites))
    )
    choice = utility.argmax(axis=1)
    design = np.concatenate(
        (cost[:, :, None], np.broadcast_to(feature_matrix, (cases, sites, 4))), axis=2
    )
    return {
        "cost": cost[:, :, None],
        "choice": choice,
        "alternative_ids": np.tile(features.site_ids, (cases, 1)),
        "attributes": attributes,
        "distances": distances,
        "site_ids": features.site_ids,
        "design": design,
    }


def _fit_seed(seed):
    """Fit the unpenalised MNL on one seed and return the design and estimates."""
    data = _destination_data(seed)
    adapter = MNLAdapter()
    model, augmented, varnames = adapter.setup_with_acdc2(
        data["cost"], data["choice"], data["alternative_ids"],
        data["attributes"], data["distances"],
        site_ids=data["site_ids"],
        attribute_names=["surf", "patrolled"],
        base_varnames=["cost"],
    )
    assert varnames == BETA_NAMES
    np.testing.assert_allclose(augmented, data["design"], atol=1e-12)

    model.fit()

    estimates = np.asarray(model.coeff_est, dtype=float)
    stderr = np.asarray(model.stderr, dtype=float)
    assert model.converged is True, f"seed {seed}: MNL did not converge"
    assert np.all(np.isfinite(estimates)), f"seed {seed}: non-finite estimates"
    # Finite, positive covariance diagonal: inference is available for the
    # recovered coefficients.
    assert np.all(np.isfinite(stderr)), f"seed {seed}: non-finite standard errors"
    assert np.all(stderr > 0.0), f"seed {seed}: non-positive standard errors"
    return data, adapter, model, estimates, stderr


def test_unpenalised_mnl_recovers_known_acdc2_coefficients() -> None:
    errors = []
    for seed in SEEDS:
        data, adapter, model, estimates, stderr = _fit_seed(seed)
        deviation = estimates - TRUE_BETAS
        error = np.abs(deviation)
        # Every estimate lies within three standard errors of the true value:
        # the design is identified, not merely the point estimate close by luck.
        assert np.all(error <= 3.0 * stderr), (
            f"seed {seed}: errors {np.round(error, 3)} exceed three standard "
            f"errors {np.round(stderr, 3)}"
        )
        assert error.max() <= RECOVERY_TOL, (
            f"seed {seed}: largest error {error.max():.3f} above {RECOVERY_TOL}"
        )
        errors.append(deviation)

        if seed == SEEDS[0]:
            probabilities = adapter.probabilities(estimates)
            assert probabilities.shape == (data["choice"].size, data["site_ids"].size)
            assert np.all(np.isfinite(probabilities))
            assert np.all(probabilities >= 0.0)
            np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-10)

    errors = np.asarray(errors)  # (seeds, coefficients)
    pooled_mean = float(np.mean(np.abs(errors)))
    assert pooled_mean <= POOLED_MEAN_TOL, (
        f"pooled mean absolute error {pooled_mean:.3f} above {POOLED_MEAN_TOL} "
        f"over {len(SEEDS)} seeds"
    )
    # No systematic offset: the mean deviation per coefficient is small, so the
    # design recovers the coefficients on average and not only on some seeds.
    bias = np.abs(errors.mean(axis=0))
    worst = int(np.argmax(bias))
    assert bias[worst] <= BIAS_TOL, (
        f"mean deviation of {BETA_NAMES[worst]} over {len(SEEDS)} seeds is "
        f"{bias[worst]:.3f}, above {BIAS_TOL}"
    )


def test_invalid_choice_set_design_fails_before_estimation():
    # Zero accessibility for every site: the AC/AS columns are all zero, so the
    # differenced design has rank 1 while the raw design has five columns.
    attributes = np.zeros((3, 2))
    distances = np.array([[0.0, 2.0, 4.0], [2.0, 0.0, 5.0], [4.0, 5.0, 0.0]])
    features = expanded_acdc2(attributes, distances, attribute_names=["surf", "patrolled"])
    matrix, names = map_acdc2_to_alternatives(features, features.site_ids)
    design = np.broadcast_to(matrix, (4, 3, len(names))).copy()
    assert not np.any(design)
    with pytest.raises(ValueError, match="not identified"):
        identified_design_diagnostics(design)


# ---------------------------------------------------------------------------
# Integration gap
# ---------------------------------------------------------------------------


def test_production_api_has_no_setup_with_acdc2():
    """The ACDC2 setup exists only in the test adapter, not in the package.

    If this test starts failing, the production API gained (or lost) an ACDC2
    entry point: update this file, the adapter and the README together.
    """
    assert not hasattr(MultinomialLogit, "setup_with_acdc2")
    assert hasattr(MNLAdapter, "setup_with_acdc2")
    assert select_acdc2_attributes(np.ones((3, 2)), ["surf", "patrolled"], exclude=["surf"])[1] == (
        "patrolled",
    )
    assert not hasattr(MultinomialLogit, "acdc2_features")
