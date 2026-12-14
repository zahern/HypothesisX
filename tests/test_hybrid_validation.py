"""Input validation for the hybrid choice model (issue #12).

Every check must fire at setup, before the optimiser runs, so no invalid
model can report a successful fit.
"""
import numpy as np
import pandas as pd
import pytest

from SearchLibrium.hybrid_choice import HybridChoiceModel
from tests.test_hybrid_choice import _iclv_data, _ordinal_fixture


def _frame(n=60, seed=3):
    """One construct, two Gaussian indicators, plus a second battery."""
    X, y, ids, alts, case_frame, truth = _iclv_data(n=n)
    rng = np.random.default_rng(seed)
    frame = dict(case_frame)
    frame["i3"] = 0.4 + 1.1 * truth["z"] + 0.7 * rng.standard_normal(n)
    return X, y, ids, alts, frame


def _setup(**over):
    X, y, ids, alts, frame = _frame()
    kwargs = dict(
        X=X, y=y, varnames=["cost"], alts=alts, ids=ids,
        latent_spec={"att": {"indicators": ["i1", "i2"], "structural": ["z"]}},
        choice_lvs=["att"], case_ids=np.unique(ids), case_frame=frame,
        n_draws=8, draw_seed=0,
    )
    kwargs.update(over)
    model = HybridChoiceModel(_jax=False)
    model.setup(**kwargs)
    return model


def test_a_valid_sample_still_sets_up():
    model = _setup()

    assert model.n_cases == 60
    assert model._blocks["onehot"].shape == (60, 3)
    assert model._blocks["onehot"].sum() == 60.0


def test_a_repeated_case_alternative_row_is_rejected():
    X, y, ids, alts, frame = _frame()

    with pytest.raises(ValueError, match="duplicate case-alternative"):
        _setup(X=np.vstack([X, X[:3]]), y=np.concatenate([y, y[:3]]),
               ids=np.concatenate([ids, ids[:3]]),
               alts=np.concatenate([alts, alts[:3]]))


def test_two_chosen_rows_in_one_case_are_rejected():
    _, y, *_ = _frame()
    y = y.copy()
    y[:3] = 1.0

    with pytest.raises(ValueError, match="more than one chosen"):
        _setup(y=y)


def test_a_case_with_no_chosen_row_is_rejected():
    _, y, *_ = _frame()
    y = y.copy()
    y[:3] = 0.0

    with pytest.raises(ValueError, match="no chosen alternative"):
        _setup(y=y)
    # The old path dropped the case and kept n_cases at the full count, so a
    # silent drop must not come back.
    model = _setup()
    assert model.n_cases == model._blocks["onehot"].shape[0]


def test_a_choice_that_is_not_zero_or_one_is_rejected():
    _, y, *_ = _frame()
    y = y.copy()
    y[0] = 0.5

    with pytest.raises(ValueError, match="0 \\(not chosen\\)"):
        _setup(y=y)


def test_a_chosen_alternative_that_is_unavailable_is_rejected():
    _, y, *_ = _frame()
    avail = np.ones(y.size)
    avail[int(np.flatnonzero(y[:3])[0])] = 0.0

    with pytest.raises(ValueError, match="not available"):
        _setup(avail=avail)


def test_a_case_with_no_available_alternative_is_rejected():
    # Without the empty-set check this case has a constant probability, so the
    # run reports a fit that says nothing about the data.
    _, y, *_ = _frame()
    avail = np.ones(y.size)
    avail[:3] = 0.0                      # case 0 loses every alternative

    with pytest.raises(ValueError, match="no available alternative"):
        _setup(avail=avail)


def test_a_non_finite_availability_flag_is_rejected():
    # NaN compares False, so it would read as "unavailable" and silently
    # shrink the choice set.
    _, y, *_ = _frame()
    avail = np.ones(y.size)
    avail[0] = np.nan

    with pytest.raises(ValueError, match="avail must hold only finite"):
        _setup(avail=avail)


def test_availability_of_the_wrong_length_is_rejected():
    with pytest.raises(ValueError, match="one entry per row"):
        _setup(avail=np.ones(5))


def test_a_valid_availability_mask_still_sets_up():
    _, y, *_ = _frame()
    model = _setup(avail=np.ones(y.size))

    assert model._blocks["avail"].all()


@pytest.mark.parametrize("column, value, word", [
    ("i1", np.nan, "indicator"),
    ("z", np.inf, "covariate"),
])
def test_a_non_finite_case_column_is_rejected(column, value, word):
    X, y, ids, alts, frame = _frame()
    frame = dict(frame)
    frame[column] = frame[column].copy()
    frame[column][4] = value

    with pytest.raises(ValueError, match=word):
        _setup(case_frame=frame)


def test_a_missing_case_id_is_rejected():
    X, y, ids, alts, frame = _frame()
    ids = ids.copy().astype(float)
    ids[0] = np.nan

    with pytest.raises(ValueError, match="case ids must be finite"):
        _setup(ids=ids)


def test_case_ids_of_the_wrong_length_are_rejected():
    _, _, ids, *_ = _frame()

    with pytest.raises(ValueError, match="one entry per long-format row"):
        _setup(ids=ids[:-1])


def test_case_ids_that_miss_the_case_frame_index_are_rejected():
    # A DataFrame is aligned by case id, so ids outside its index leave rows
    # empty and must not fall back to reading the frame in row order.
    X, y, ids, alts, frame = _frame()
    df = pd.DataFrame(frame, index=np.arange(60))

    with pytest.raises(ValueError, match="do not match the case_frame index"):
        _setup(case_frame=df, case_ids=np.arange(60) + 500)


def test_a_missing_case_frame_is_rejected():
    with pytest.raises(ValueError, match="needs case_frame"):
        _setup(case_frame=None)


def test_a_dict_case_frame_must_match_the_case_order():
    # A dict is read in the order given, so a permuted case_ids list would
    # line every respondent up with the wrong row.
    X, y, ids, alts, frame = _frame()

    with pytest.raises(ValueError, match="case_ids must match"):
        _setup(case_ids=np.asarray(np.unique(ids))[::-1])


def test_a_case_column_of_the_wrong_length_is_rejected():
    X, y, ids, alts, frame = _frame()
    frame = dict(frame)
    frame["i1"] = frame["i1"][:-1]

    with pytest.raises(ValueError, match="values for 60 cases"):
        _setup(case_frame=frame)


def test_a_missing_case_frame_column_is_named():
    # A dict frame used to fail with a bare KeyError that named no column.
    X, y, ids, alts, frame = _frame()
    frame = {k: frame[k] for k in ("z", "i1")}

    with pytest.raises(ValueError, match=r"missing \['i2'\]"):
        _setup(case_frame=frame)


def test_an_indicator_shared_by_two_constructs_is_rejected():
    spec = {
        "att": {"indicators": ["i1", "i2"], "structural": ["z"]},
        "env": {"indicators": ["i1", "i3"], "structural": ["z"]},
    }

    with pytest.raises(ValueError, match="cross-loadings"):
        _setup(latent_spec=spec)


def test_a_non_finite_ordinal_indicator_is_rejected():
    X, y, ids, alts, frame, _ = _ordinal_fixture(n=30)
    frame = dict(frame)
    frame["lik"] = frame["lik"].copy()
    frame["lik"][2] = np.nan
    spec = {"att": {"indicators": ["lik"], "structural": ["z"],
                     "ordinal": {"lik": 3}}}

    with pytest.raises(ValueError, match="indicator 'lik' is not finite"):
        HybridChoiceModel(_jax=False).setup(
            X=X, y=y, varnames=["cost"], alts=alts, ids=ids,
            latent_spec=spec, choice_lvs=["att"], case_ids=np.unique(ids),
            case_frame=frame, n_draws=8)


def test_a_non_integer_ordinal_code_is_rejected():
    # A category carried as 1.5 would index nothing and only fail inside the
    # measurement kernel.
    X, y, ids, alts, frame, _ = _ordinal_fixture(n=30)
    frame = dict(frame)
    frame["lik"] = frame["lik"] + 0.25
    spec = {"att": {"indicators": ["lik"], "structural": ["z"],
                     "ordinal": {"lik": 3}}}

    with pytest.raises(ValueError, match="must hold integer"):
        HybridChoiceModel(_jax=False).setup(
            X=X, y=y, varnames=["cost"], alts=alts, ids=ids,
            latent_spec=spec, choice_lvs=["att"], case_ids=np.unique(ids),
            case_frame=frame, n_draws=8)


def test_an_unknown_indicator_distribution_is_rejected():
    spec = {"att": {"indicators": ["i1", "i2"], "structural": ["z"],
                     "distr": "cloglog"}}

    with pytest.raises(ValueError, match="distr must be"):
        _setup(latent_spec=spec)
