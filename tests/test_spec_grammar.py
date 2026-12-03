"""Tests for the Delphos-style specification grammar and reward."""
import numpy as np
import pytest

from SearchLibrium.spec_grammar import (
    SpecSpace,
    Term,
    delphos_reward,
    sign_violations,
)


def test_person_covariate_generic_is_masked():
    space = SpecSpace(["TIME"], ["INCOME"])
    ok, reason = space.feasible([], Term("INCOME"))
    assert not ok
    assert "does not vary" in reason


def test_covariate_interaction_is_feasible():
    space = SpecSpace(["TIME"], ["INCOME"])
    ok, _ = space.feasible([], Term("TIME", interaction="INCOME"))
    assert ok


def test_alternative_interaction_is_feasible():
    space = SpecSpace(["TIME"], ["INCOME"], alternatives=["DA", "PT"])
    ok, _ = space.feasible([], Term("INCOME", interaction="PT"))
    assert ok


def test_two_constant_variables_cannot_interact():
    space = SpecSpace(["TIME"], ["INCOME", "AGE"])
    ok, reason = space.feasible([], Term("INCOME", interaction="AGE"))
    assert not ok
    assert "cancels" in reason


def test_duplicate_term_is_masked():
    space = SpecSpace(["TIME"])
    term = Term("TIME")
    ok, reason = space.feasible([term], term)
    assert not ok
    assert "already present" in reason


def test_duplicate_term_is_masked_across_distributions():
    """A term differing from one in the state only by its distribution reuses
    the same design column, so the duplicate guard must reject it (0.0.275)."""
    space = SpecSpace(["TIME"], distributions=(None, "n", "ln"))
    for existing, candidate in (
        (Term("TIME"), Term("TIME", distribution="n")),
        (Term("TIME", distribution="n"), Term("TIME", distribution="ln")),
        (Term("TIME", distribution="n"), Term("TIME")),
    ):
        ok, reason = space.feasible([existing], candidate)
        assert not ok, f"{candidate} admitted alongside {existing}"
        assert reason == "term with the same components is already present"


def test_boxcox_needs_positive_attribute():
    space = SpecSpace(["TIME"], transformations=("linear", "boxcox"))
    ok, reason = space.feasible([], Term("TIME", transform="boxcox"))
    assert not ok
    assert "boxcox" in reason

    space = SpecSpace(["TIME"], transformations=("linear", "boxcox"),
                      positive=["TIME"])
    ok, _ = space.feasible([], Term("TIME", transform="boxcox"))
    assert ok


def test_encode_decode_round_trip():
    space = SpecSpace(["TIME"], ["INCOME"])
    term = Term("TIME", transform="log", interaction="INCOME")
    vec = space.encode([term])
    assert int(vec.sum()) == 1
    assert space.decode(vec) == [term]


def test_mask_matches_feasible():
    space = SpecSpace(["TIME"], ["INCOME"])
    mask = space.mask([])
    agree = [
        space.feasible([], t)[0] == bool(m) for t, m in zip(space.terms(), mask)
    ]
    assert all(agree)
    assert mask.any()


def test_sign_violations_include_prefix_matches():
    coefs = {"b_time": -1.2, "b_crash_c1": -0.9, "b_crash_c2": 0.8}
    violations = sign_violations(coefs, {"b_time": "<0", "b_crash": "<=0"})
    assert len(violations) == 1
    assert "b_crash_c2" in violations[0]


def test_reward_hard_gates():
    assert delphos_reward(-100, -120, 100, 5, converged=False) == 0.0
    assert delphos_reward(-100, -120, 100, 5, behavioural_ok=False) == 0.0
    assert delphos_reward(float("nan"), -120, 100, 5) == 0.0


def test_bic_reward_penalises_parameters():
    r_small = delphos_reward(-100, -120, 100, 4)
    r_large = delphos_reward(-100, -120, 100, 8)
    assert 0 < r_large < r_small


def test_reward_weights():
    mixed = delphos_reward(
        -100, -120, 100, 4,
        weights={"ll": 1.0, "bic": 1.0},
    )
    ll_only = delphos_reward(-100, -120, 100, 4, metric="ll")
    assert mixed > ll_only
