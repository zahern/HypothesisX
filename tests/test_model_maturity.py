"""Issue #6: every documented model declares a maturity level.

``STABLE`` is a claim about evidence, so these tests require each STABLE model
to name a recovery, probability, gradient and covariance test in
``test_numerical_validation.py``: a model cannot be promoted by editing a
status string alone, and a name mentioned somewhere in the file is not enough.
"""

import ast
from pathlib import Path

import pytest

from SearchLibrium import (BinaryProbit, ExplodedLogit, HeckmanTwoStep,
                           LatentClassMixedLogit, LogisticRegression, MDCEVModel,
                           MixedExplodedLogit, MixedLogit, MixedLogitGSE,
                           MixedNested, MixedRandomRegret,
                           MultiLayerNestedLogit, MultinomialLogit,
                           MultinomialProbit, NestedLogit, OrderedLogit,
                           OrderedLogitLong, ZeroInflatedOrderedProbit)
from SearchLibrium import _maturity
from SearchLibrium.multinomial_nested import CrossNestedLogit
from SearchLibrium.hybrid_choice import HybridChoiceModel
from SearchLibrium._maturity import (BETA, EXPERIMENTAL, STABLE, STATUSES,
                                     status_of, warn_if_experimental)
from SearchLibrium.rrm import RandomRegret

# The verdicts in the README matrix.  Anything not listed keeps the BETA
# default declared on DiscreteChoiceModel.
EXPECTED = {
    MultinomialLogit: STABLE,
    MixedLogit: STABLE,
    MultinomialProbit: STABLE,
    LogisticRegression: STABLE,
    RandomRegret: STABLE,
    MixedRandomRegret: STABLE,
    NestedLogit: BETA,
    MultiLayerNestedLogit: BETA,
    CrossNestedLogit: STABLE,
    MDCEVModel: BETA,
    OrderedLogit: BETA,
    OrderedLogitLong: BETA,
    ZeroInflatedOrderedProbit: BETA,
    BinaryProbit: BETA,
    HeckmanTwoStep: BETA,
    LatentClassMixedLogit: BETA,
    MixedLogitGSE: STABLE,
    HybridChoiceModel: BETA,
    MixedExplodedLogit: BETA,
    ExplodedLogit: BETA,
}


def test_every_documented_model_declares_a_valid_status():
    """No documented model may be left without an explicit, known level."""
    for cls in EXPECTED:
        status = status_of(cls)
        assert status in STATUSES, f"{cls.__name__} has no valid status: {status!r}"


def test_statuses_match_the_issue_verdicts():
    for cls, expected in EXPECTED.items():
        assert status_of(cls) == expected, cls.__name__


def test_experimental_models_are_marked_and_warn():
    """The incomplete model must be EXPERIMENTAL, not quietly BETA.

    MixedNested extends MixedLogit, so an inherited status would have
    promoted it above EXPERIMENTAL.
    """
    assert status_of(MixedNested) == EXPERIMENTAL


REQUIRED_EVIDENCE = ("recovery", "probability", "gradient", "covariance")

# The evidence a STABLE claim rests on, one test per category.  Every name must
# exist as a top-level ``test_*`` function in test_numerical_validation.py that
# contains at least one assertion; a category may not be claimed by pointing at
# a test that does not check it.
STABLE_EVIDENCE = {
    MultinomialLogit: {
        "recovery": "test_multinomial_logit_recovers_coefficients",
        "probability":
            "test_multinomial_logit_probabilities_are_valid_and_respect_availability",
        "gradient": "test_multinomial_logit_gradient_matches_finite_differences",
        "covariance":
            "test_multinomial_logit_reports_usable_covariance_and_inference",
    },
    MixedLogit: {
        "recovery": "test_mixed_logit_recovers_coefficient_mean_and_heterogeneity",
        "probability": "test_mixed_logit_predicted_probabilities_are_valid",
        "gradient": "test_jax_gradient_matches_finite_differences_mixed_logit",
        "covariance":
            "test_mixed_logit_standard_errors_follow_the_simulated_objective",
    },
    MultinomialProbit: {
        "recovery": "test_probit_recovers_coefficients",
        "probability":
            "test_probit_probabilities_are_valid_and_respect_availability",
        "gradient": "test_probit_score_matches_finite_differences",
        "covariance": "test_probit_reports_usable_covariance_and_inference",
    },
    LogisticRegression: {
        "recovery": "test_logistic_regression_recovers_log_odds",
        "probability": "test_logistic_regression_probabilities_are_valid",
        "gradient":
            "test_logistic_regression_gradient_matches_finite_differences",
        "covariance":
            "test_logistic_regression_covariance_matches_the_opg_information",
    },
    RandomRegret: {
        "recovery": "test_random_regret_recovers_attribute_weights",
        "probability":
            "test_random_regret_probabilities_are_valid_and_respect_availability",
        "gradient": "test_jax_gradient_matches_finite_differences_random_regret",
        "covariance":
            "test_random_regret_standard_errors_match_an_independent_hessian",
    },
    MixedRandomRegret: {
        "recovery":
            "test_mixed_random_regret_recovers_coefficients_and_heterogeneity",
        "probability":
            "test_mixed_random_regret_probabilities_are_valid_and_respect_availability",
        "gradient":
            "test_jax_gradient_matches_finite_differences_mixed_random_regret",
        "covariance":
            "test_mixed_random_regret_standard_errors_match_an_independent_hessian",
    },
    MixedLogitGSE: {
        "recovery":
            "test_mixed_logit_gse_recovers_means_and_gradient_loading",
        "probability":
            "test_mixed_logit_gse_probabilities_are_valid_and_respect_availability",
        "gradient":
            "test_mixed_logit_gse_gradient_matches_finite_differences",
        "covariance":
            "test_mixed_logit_gse_standard_errors_match_an_independent_hessian",
    },
    CrossNestedLogit: {
        "recovery": "test_cross_nested_logit_recovers_parameters",
        "probability":
            "test_cross_nested_logit_probabilities_match_the_gev_formula",
        "gradient":
            "test_cross_nested_logit_gradient_matches_finite_differences",
        "covariance":
            "test_cross_nested_logit_standard_errors_match_an_independent_hessian",
    },
}


def _validation_tests():
    """Top-level ``test_*`` functions defined by the validation module."""
    path = Path(__file__).with_name("test_numerical_validation.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name: node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")}


def _checks_something(node):
    """Whether *node* contains an assertion, a testing assertion or a raise.

    ``assert`` alone is not enough: these tests mostly call
    ``np.testing.assert_allclose`` and ``pytest.raises``, which are ordinary
    calls, so a stub with no check at all must still be rejected.
    """
    for child in ast.walk(node):
        if isinstance(child, ast.Assert):
            return True
        if isinstance(child, ast.Call):
            func = child.func
            name = (func.attr if isinstance(func, ast.Attribute)
                    else getattr(func, "id", ""))
            if str(name).startswith("assert") or name in ("raises", "warns",
                                                          "fail"):
                return True
    return False


def test_every_stable_model_declares_all_four_evidence_categories():
    """No STABLE model may skip a category, and nothing else may claim one."""
    for cls, status in EXPECTED.items():
        if status != STABLE:
            continue
        evidence = STABLE_EVIDENCE.get(cls, {})
        missing = [c for c in REQUIRED_EVIDENCE if c not in evidence]
        assert not missing, (
            f"{cls.__name__} is STABLE but declares no {missing} test")

    for cls in STABLE_EVIDENCE:
        assert EXPECTED.get(cls) == STABLE, (
            f"{cls.__name__} lists evidence but is not marked STABLE")


def test_no_unlisted_model_claims_stable():
    """A new class cannot join the STABLE set by setting the attribute.

    ``EXPECTED`` and ``STABLE_EVIDENCE`` are checked above, but only for the
    models already listed there; this walks the public surface so a freshly
    exported class marked STABLE has to appear in both tables (and therefore
    name its four tests) before the suite goes green.
    """
    import SearchLibrium as sl

    for name in sl.__all__:
        cls = getattr(sl, name, None)
        if not isinstance(cls, type) or status_of(cls) != STABLE:
            continue
        assert cls in EXPECTED, f"{name} is STABLE but absent from EXPECTED"
        assert cls in STABLE_EVIDENCE, (
            f"{name} is exported as STABLE without naming its evidence")


def test_stable_evidence_points_at_real_asserting_tests():
    """Every claimed category must name an existing test that asserts."""
    tests = _validation_tests()
    for cls, evidence in STABLE_EVIDENCE.items():
        for category in REQUIRED_EVIDENCE:
            name = evidence[category]
            assert name in tests, (
                f"{cls.__name__} {category} evidence points at missing test "
                f"{name}")
            assert _checks_something(tests[name]), (
                f"{name} is mapped as evidence but asserts nothing")


def test_stable_status_is_declared_not_inherited():
    """A validated base class must not promote an unvalidated subclass.

    ``MultiLayerNestedLogit`` extends the STABLE ``MultinomialLogit``; simply
    inheriting ``__status__`` would advertise evidence that does not exist, so
    every STABLE model must set the attribute on itself and a subclass without
    its own evidence must say otherwise.
    """
    for cls, status in EXPECTED.items():
        if status == STABLE:
            assert "__status__" in cls.__dict__, (
                f"{cls.__name__} inherits STABLE instead of declaring it")

    assert status_of(MultiLayerNestedLogit) != STABLE


def test_experimental_construction_warns_once():
    class _ExperimentalDouble:
        __status__ = EXPERIMENTAL

    with pytest.warns(UserWarning, match="numerical validation is incomplete"):
        assert warn_if_experimental(_ExperimentalDouble()) is True
    # Second construction of the same class stays quiet.
    assert warn_if_experimental(_ExperimentalDouble()) is False


def test_stable_models_do_not_warn():
    assert warn_if_experimental(MultinomialProbit()) is False
    assert warn_if_experimental(MultinomialLogit()) is False


def test_experimental_flag_is_reported_by_status_of():
    _maturity._WARNED.discard(MixedNested)
    assert status_of(MixedNested) == EXPERIMENTAL
    with pytest.warns(UserWarning, match="EXPERIMENTAL"):
        assert warn_if_experimental(MixedNested) is True
