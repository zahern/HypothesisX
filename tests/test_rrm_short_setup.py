"""The short-format RRM must keep unchosen alternatives."""
import pandas as pd

from SearchLibrium.rrm import RandomRegret


def test_short_setup_counts_all_alternatives_not_only_chosen_ones():
    df = pd.DataFrame({
        "time_1": [1.0, 2.0, 3.0],
        "time_2": [2.0, 1.0, 2.0],
        "time_3": [3.0, 3.0, 1.0],
        # alternative 3 is never chosen
        "choice": [1, 2, 1],
    })
    model = RandomRegret()
    model.setup_short(df=df, normalize=False)

    assert model.nb_alt == 3
    assert model.X.shape == (3, 3, 1)
    assert model.prob.shape == (3, 3)
