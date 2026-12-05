"""Panel reshaping must place each panel's rows in that panel's own slot.

``MixedLogit.reshape`` maps the long-format rows of ``weights`` and ``avail``
onto ``(N, P, J)``.  It advanced the read cursor by the number of periods
instead of the number of rows, so every panel after the first read from the
preceding panel and the trailing panels read zeros.
"""

import numpy as np

from SearchLibrium import MixedLogit


def _model(n_people, periods, n_alts):
    m = MixedLogit()
    m.N, m.P, m.J = n_people, periods, n_alts
    return m


def test_reshape_balanced_panels_keep_their_rows():
    m = _model(3, 3, 2)
    panels = np.repeat([10, 11, 12], 6)  # 3 periods x 2 alternatives each
    rows = np.arange(18.0)

    out = m.reshape(rows, panels)

    assert out.shape == (3, 3, 2)
    np.testing.assert_array_equal(out[0], [[0, 1], [2, 3], [4, 5]])
    np.testing.assert_array_equal(out[1], [[6, 7], [8, 9], [10, 11]])
    np.testing.assert_array_equal(out[2], [[12, 13], [14, 15], [16, 17]])
    assert out.sum() == rows.sum()


def test_reshape_unbalanced_panels_pad_without_stealing_rows():
    m = _model(3, 3, 2)
    panels = np.repeat([10, 11, 12], [4, 6, 2])  # 2, 3 and 1 periods
    rows = np.arange(12.0)

    out = m.reshape(rows, panels)

    np.testing.assert_array_equal(out[0], [[0, 1], [2, 3], [0, 0]])
    np.testing.assert_array_equal(out[1], [[4, 5], [6, 7], [8, 9]])
    np.testing.assert_array_equal(out[2], [[10, 11], [0, 0], [0, 0]])
    assert out.sum() == rows.sum()
