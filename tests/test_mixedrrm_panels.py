"""Mixed RRM has no panel integration, so shared panel ids must be refused.

Accepting the ids and dropping them reported a cross-sectional fit as if it
were a panel fit.
"""
import numpy as np
import pytest

from SearchLibrium.mixedrrm import MixedRandomRegret

X = np.tile(np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]), (4, 1))
Y = np.array([1.0, 0.0, 0.0,
              0.0, 1.0, 0.0,
              0.0, 0.0, 1.0,
              1.0, 0.0, 0.0])
ALTS = np.tile([0, 1, 2], 4)
IDS = np.repeat([0, 1, 2, 3], 3)


def _setup(panels):
    model = MixedRandomRegret()
    model.setup(X=X, y=Y, varnames=["x1", "x2"], alts=ALTS, ids=IDS,
                panels=panels, isvars=[], transvars=[],
                randvars={"x2": "n"}, maxiter=5,
                reg_penalty=0.0, sd_penalty=0.0)
    return model


def test_shared_panel_ids_are_rejected_instead_of_ignored():
    panels = np.repeat([0, 0, 1, 1], 3)  # two situations per panel

    with pytest.raises(ValueError, match="does not integrate over panels"):
        _setup(panels)

    # the message says how many panels would have lost their structure
    with pytest.raises(ValueError, match="2 panel\\(s\\)"):
        _setup(panels)


def test_one_panel_per_situation_is_accepted():
    # Nothing is lost here: each panel holds exactly one situation.
    model = _setup(np.repeat([0, 1, 2, 3], 3))

    assert model.N == 4
    assert list(model.y) == [0, 1, 2, 0]


def test_a_panel_id_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="one id per situation or one per row"):
        _setup(np.array([0, 1, 2]))
