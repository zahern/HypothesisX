"""Issue #6: every documented model declares a maturity level.

``STABLE`` is a claim about evidence, so these tests also require each STABLE
model to be named in ``test_numerical_validation.py``: a model cannot be
promoted by editing a status string alone.
"""

from pathlib import Path

import pytest

from SearchLibrium import (BinaryProbit, ExplodedLogit, HeckmanTwoStep,
                           LatentClassMixedLogit, LogisticRegression, MDCEVModel,
                           MixedExplodedLogit, MixedLogit, MixedLogitGSE,
                           MixedNested, MultiLayerNestedLogit,
                           MultinomialLogit, MultinomialProbit,
                           NestedLogit, OrderedLogit, OrderedLogitLong,
                           ZeroInflatedOrderedProbit)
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
    NestedLogit: BETA,
    MultiLayerNestedLogit: BETA,
    MDCEVModel: BETA,
    OrderedLogit: BETA,
    OrderedLogitLong: BETA,
    ZeroInflatedOrderedProbit: BETA,
    BinaryProbit: BETA,
    HeckmanTwoStep: BETA,
    LatentClassMixedLogit: BETA,
    MixedLogitGSE: BETA,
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
    """The incomplete models must be EXPERIMENTAL, not quietly BETA.

    In particular the subclasses that inherit a STABLE model override it:
    MixedRandomRegret extends RandomRegret and MixedNested extends MixedLogit,
    so an inherited status would have promoted them.
    """
    from SearchLibrium import MixedRandomRegret

    for cls in (MixedRandomRegret, MixedNested):
        assert status_of(cls) == EXPERIMENTAL, cls.__name__


def test_stable_status_requires_coverage_in_the_validation_suite():
    """A STABLE model must be exercised by the numerical validation module."""
    source = Path(__file__).with_name("test_numerical_validation.py").read_text(
        encoding="utf-8")
    for cls, status in EXPECTED.items():
        if status == STABLE:
            assert cls.__name__ in source, (
                f"{cls.__name__} is marked STABLE but no numerical validation "
                "test names it")


def test_stable_status_is_declared_not_inherited():
    """A validated base class must not promote an unvalidated subclass.

    ``MultiLayerNestedLogit`` and ``CrossNestedLogit`` extend the STABLE
    ``MultinomialLogit``; simply inheriting ``__status__`` would advertise
    evidence that does not exist, so every STABLE model must set the attribute
    on itself and every such subclass must say otherwise.
    """
    for cls, status in EXPECTED.items():
        if status == STABLE:
            assert "__status__" in cls.__dict__, (
                f"{cls.__name__} inherits STABLE instead of declaring it")

    for cls in (MultiLayerNestedLogit, CrossNestedLogit):
        assert status_of(cls) != STABLE, cls.__name__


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
