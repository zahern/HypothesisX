"""A collinear design must score as unidentified, not as perfectly significant.

The estimator turns coefficients into z-values by dividing by their standard
errors.  When the Hessian is singular the optimiser returns no standard errors,
they stay at zero, that division gives a huge z-value and the p-value rounds to
zero -- so a significance-based criterion, the (nsig, bic) ordering the AGDS
search uses in particular, prefers a degenerate design over a sound one.

The singular path is reproduced exactly: ``post_process`` is called with a
result that carries no standard errors and no Hessian, which is what a
rank-deficient design produces.
"""
import numpy as np
import pandas as pd

from SearchLibrium.multinomial_logit import MultinomialLogit


def _panel(n_obs=150, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for obs in range(n_obs):
        covariate = rng.normal(0, 1)
        time = rng.uniform(1, 10, size=3)
        chosen = int(np.argmax(-1.0 * time + rng.gumbel(size=3)))
        for j, alt in enumerate(("a", "b", "c")):
            rows.append(dict(id=obs, alt=alt, choice=int(j == chosen),
                             time=time[j], covariate=covariate))
    return pd.DataFrame(rows)


def _fitted(df, columns, varnames):
    model = MultinomialLogit()
    model.setup(X=df[columns].to_numpy(float),
                y=df["choice"].to_numpy(float),
                varnames=list(varnames),
                alts=df["alt"].to_numpy(),
                ids=df["id"].to_numpy(),
                isvars=[], transvars=[], fit_intercept=False, maxiter=200)
    model.fit()
    return model


def test_collinear_design_scores_as_unidentified_not_perfect():
    df = _panel()
    df["covariate_scaled"] = 2.0 * df["covariate"]
    names = ["covariate", "covariate_scaled"]
    model = _fitted(df, names, names)

    # A rank-deficient design yields no standard errors and no inverse Hessian.
    result = {"x": np.array([0.4, -0.3]), "fun": 120.0, "nit": 4, "success": True}
    model.post_process(result, names, sample_size=450, hess_inv=None)

    stderr = np.asarray(model.stderr, dtype=float)
    assert np.all(stderr == 0.0), "the singular fit should report no standard error"
    assert np.all(np.asarray(model.pvalues, dtype=float) == 1.0)
    assert model.num_of_exceeding_pvalues(model.pvalues, 0.05) == len(names)


def test_non_finite_standard_errors_are_unidentified_too():
    df = _panel()
    names = ["covariate", "time"]
    model = _fitted(df, names, names)

    result = {"x": np.array([0.4, -0.5]), "fun": 120.0, "nit": 4, "success": True,
              "stderr": np.array([np.nan, 0.2])}
    model.post_process(result, names, sample_size=450, hess_inv=None)

    pvalues = np.asarray(model.pvalues, dtype=float)
    assert pvalues[0] == 1.0, "a non-finite standard error is unidentified"
    assert pvalues[1] < 0.05, "the identified coefficient keeps its p-value"


def test_identified_specification_keeps_its_pvalues():
    df = _panel()
    model = _fitted(df, ["time"], ["time"])

    stderr = np.asarray(model.stderr, dtype=float)
    pvalues = np.asarray(model.pvalues, dtype=float)
    assert np.all(np.isfinite(stderr)) and np.all(stderr > 0)
    assert np.all(pvalues < 0.05)


def test_hessian_flag_selects_the_real_hessian():
    """``return_hess=True`` must install the Hessian, not the dummy."""
    df = _panel()
    model = MultinomialLogit()
    setup = dict(X=df[["time"]].to_numpy(float),
                 y=df["choice"].to_numpy(float),
                 varnames=["time"], alts=df["alt"].to_numpy(),
                 ids=df["id"].to_numpy(), isvars=[], transvars=[],
                 fit_intercept=False)
    model.setup(**setup, return_hess=True)
    assert model.function_hessian.__func__ is type(model).compute_hessian_inverse
    model.setup(**setup, return_hess=False)
    assert (model.function_hessian.__func__
            is type(model).compute_hessian_inverse_dummy)
