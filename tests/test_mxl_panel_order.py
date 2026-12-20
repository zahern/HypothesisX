"""The panel likelihood must not depend on the order of the tasks inside a
panel or on the numeric value of the panel labels.

The draw bank is indexed by the slot a panel takes in the rows, so a change in
either used to hand a person a different quasi-random block.  The same rows
then fit to a different likelihood.
"""
import numpy as np
import pytest

from SearchLibrium import MixedLogit

J, PERIODS, PEOPLE = 3, 3, 40
SITS = PERIODS * PEOPLE


def _panel(shuffle=False, label_offset=0, reverse_alts=False):
    rng = np.random.default_rng(5)
    X = np.column_stack([rng.normal(size=SITS * J),
                         rng.uniform(0.5, 5.0, size=SITS * J)])
    y = np.zeros(SITS * J, dtype=int)
    y[np.arange(SITS) * J + rng.integers(J, size=SITS)] = 1
    if shuffle:
        order = np.array([2, 0, 1])          # task order inside every panel
        idx = (np.arange(PEOPLE)[:, None] * PERIODS + order).ravel()
        X = X.reshape(SITS, J, 2)[idx].reshape(-1, 2)
        y = y.reshape(SITS, J)[idx].ravel()

    alts = np.tile(["a", "b", "c"], SITS)
    if reverse_alts:
        # Reverse the alternative rows inside every choice task, moving the
        # labels with them so each row still describes the same alternative.
        X = X.reshape(SITS, J, 2)[:, ::-1, :].reshape(-1, 2)
        y = y.reshape(SITS, J)[:, ::-1].ravel()
        alts = alts.reshape(SITS, J)[:, ::-1].ravel()

    model = MixedLogit()
    model.setup(X=X, y=y, varnames=["x1", "cost"],
                alts=alts, isvars=[],
                randvars={"cost": "n"},
                ids=np.repeat(np.arange(SITS), J),
                panels=np.repeat(np.arange(PEOPLE), PERIODS * J) + label_offset,
                n_draws=64, maxiter=50, reg_penalty=0.0, l1_penalty=0.0,
                sd_penalty=0.0)
    model.draws, model.drawstrans = model.generate_draws(
        model.N, model.n_draws, model.halton)
    return model


def _theta(model):
    n = (model.Kf + model.Kr + model.Kchol + model.Kbw
         + 2 * model.Kftrans + 3 * model.Krtrans)
    return np.linspace(-0.2, 0.2, n)


def test_the_panel_likelihood_does_not_depend_on_the_task_order():
    base = _panel()
    shuffled = _panel(shuffle=True)

    # The rows really moved, so a constant value would mean the likelihood
    # ignores the data.
    assert not np.array_equal(base.X, shuffled.X)
    theta = _theta(base)
    ll_base = base._get_loglik_gradient(theta)[0]
    ll_other = shuffled._get_loglik_gradient(theta)[0]

    assert np.isfinite(ll_base)
    assert ll_other == pytest.approx(ll_base, rel=1e-12)


def test_the_panel_likelihood_does_not_depend_on_the_panel_labels():
    base = _panel()
    relabelled = _panel(label_offset=100)

    theta = _theta(base)
    assert relabelled._get_loglik_gradient(theta)[0] == pytest.approx(
        base._get_loglik_gradient(theta)[0], rel=1e-12)


def test_the_panel_likelihood_does_not_depend_on_row_order_within_choice_sets():
    """Reversing the alternatives inside every task, with their labels, changes nothing.

    The rows carry the same alternatives and choices in a different order;
    only positional indexing of the alternatives could make the likelihood or
    score move.
    """
    base = _panel()
    reversed_rows = _panel(reverse_alts=True)
    assert not np.array_equal(base.X, reversed_rows.X)

    theta = _theta(base)
    ll_base, grad_base = base._get_loglik_gradient(theta)
    ll_reversed, grad_reversed = reversed_rows._get_loglik_gradient(theta)
    assert np.isfinite(ll_base)
    assert ll_reversed == pytest.approx(ll_base, rel=1e-12)
    np.testing.assert_allclose(grad_reversed, grad_base,
                               rtol=1e-10, atol=1e-12)
