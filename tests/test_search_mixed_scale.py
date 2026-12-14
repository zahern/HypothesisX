"""The search stores a solution on the scale its names report.

``Search.evaluate_mixed_rrm`` stores a frozen parameter vector next to
``coeff_names``.  For a mixed model those names report the standard
deviation, while the optimizer vector carries its log.  The stored vector
must match the names, or a saved solution is misread by one ``exp``.
"""

import numpy as np

from SearchLibrium import Parameters, load_travel_mode_data
from SearchLibrium.mixedrrm import MixedRandomRegret
from SearchLibrium.search import Search


def _parameters():
    df = load_travel_mode_data()
    return Parameters(
        criterions=[("bic", -1)],
        df=df,
        varnames=["gcost", "wait", "income"],
        asvarnames=["gcost"],
        isvarnames=["income"],
        choice_set=sorted(df["mode"].unique()),
        choices=(df["choice"] == "yes").astype(int).values,
        alt_var=df["mode"].values,
        choice_id=df["individual"].values,
        ind_id=df["individual"].values,
        base_alt="car",
        models=["multinomial"],
        allow_random=True,
        p_val=0.05,
        random_state=3,
    )


def test_the_solution_coefficients_use_the_scale_of_their_names(
        tmp_path, monkeypatch):
    # The search writes its run directory and logs relative to the cwd.
    monkeypatch.chdir(tmp_path)
    solver = Search(_parameters())
    state = {"state": [], "asvars": ["gcost"], "isvars": ["income"],
             "randvars": {"gcost": "n"}, "corvars": [], "bcvars": []}

    sol = solver.evaluate_mixed_rrm(state)[-1]
    model = sol["model"]
    assert isinstance(model, MixedRandomRegret), model
    names = [str(n) for n in model.coeff_names]
    sd_rows = [i for i, n in enumerate(names) if n.startswith("sd.")]
    assert sd_rows, names

    coeff = np.asarray(sol["coeff"], dtype=float)
    assert coeff.shape == np.asarray(model.coeff_est).shape
    # Same numbers as the report, so a reader of either gets one answer.
    assert np.allclose(coeff, model.coeff_est)
    # And on the sd rows that is the standard deviation, not its log.
    assert np.allclose(coeff[sd_rows],
                       np.exp(np.asarray(model.beta, dtype=float)[sd_rows]))
    assert np.all(coeff[sd_rows] > 0)
