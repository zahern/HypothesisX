"""One-off fitted comparison of the hybrid choice (ICLV) model with Biogeme 3.3.

``tests/test_hybrid_benchmark.py`` pins the ICLV *likelihood* to Biogeme and
runs in CI.  This script does the next step by hand: it generates one dataset,
fits the same two-indicator model with :class:`HybridChoiceModel` and with
Biogeme 3.3 on the same latent draws, and compares the fitted estimates and
the standard errors.  It is a benchmark, not a test: it is not collected by
pytest and no CI job runs it.

The numbers quoted in the README status table and the ``HybridChoiceModel``
docstring come from this script (estimates within about 1e-5, classical
standard errors within about 3e-4 relative, robust errors within about 6e-4).
Biogeme reports a classical and a robust (sandwich) error for each parameter;
the model keeps the classical ones in ``stderr`` and the robust ones in
``robust_se``, so both columns are compared here.

Run from the repository root:

    python benchmarks/bench_iclv_biogeme_fit.py

It needs Biogeme 3.3 (``pip install 'SearchLibrium[biogeme]'``) and takes a
few minutes, mostly inside Biogeme's optimiser.

The model:

    structural:  eta = 0.5 z + zeta,              zeta ~ N(0, 1)
    ordinal:     lik follows an ordered probit with cuts (-0.6, 0.8)
    continuous:  item = 1.0 + 0.9 eta + N(0, 0.7^2)
    utility:     U_a = -0.9 cost_a,  U_b = -0.9 cost_b + 0.2 + 0.8 eta

Both estimations fix ``Var(zeta) = 1`` and read the same draws, so the
parameter vectors are directly comparable.
"""
from __future__ import annotations

import os
import sys
import tempfile
from contextlib import contextmanager

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if os.path.abspath(SRC) not in sys.path:
    sys.path.insert(0, os.path.abspath(SRC))

from SearchLibrium.hybrid_choice import (HybridChoiceModel,  # noqa: E402
                                         _hybrid_negloglik)

N_CASES, N_ALTS = 400, 2
N_DRAWS = 64
SEED = 7

TRUTH = {"gamma_att_z": 0.5, "lambda_att_lik": 1.1, "tau_att_lik_1": -0.6,
         "tau_att_lik_2": 1.4, "alpha_att_item": 1.0, "lambda_att_item": 0.9,
         "sigma_att_item": float(np.log(0.7)), "beta_att_b": 0.8,
         "B_cost": -0.9, "ASC_b": 0.2}

#: tolerances that make the script fail when the two implementations drift
TOL_ESTIMATE = 1e-3
TOL_CLASSICAL_SE = 1e-2
TOL_ROBUST_SE = 1e-2


def make_data(seed=SEED):
    """One synthetic dataset: cost, a 3-category item, a continuous item, z."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(N_CASES)
    eta = TRUTH["gamma_att_z"] * z + rng.standard_normal(N_CASES)
    tau1 = TRUTH["tau_att_lik_1"]
    tau2 = tau1 + TRUTH["tau_att_lik_2"]
    lik = np.digitize(TRUTH["lambda_att_lik"] * eta + rng.standard_normal(N_CASES),
                      (tau1, tau2)).astype(float)
    item = (TRUTH["alpha_att_item"] + TRUTH["lambda_att_item"] * eta
            + np.exp(TRUTH["sigma_att_item"]) * rng.standard_normal(N_CASES))
    cost = rng.uniform(0.5, 5.0, size=(N_CASES, N_ALTS))
    V = TRUTH["B_cost"] * cost + TRUTH["beta_att_b"] * eta[:, None] * np.array([0.0, 1.0])
    V[:, 1] += TRUTH["ASC_b"]
    chosen = (V + rng.gumbel(size=V.shape)).argmax(axis=1)
    return {"z": z, "lik": lik, "item": item, "cost": cost, "chosen": chosen}


def fit_ours(data):
    """Fit the ICLV with SearchLibrium's numeric-gradient path."""
    model = HybridChoiceModel(_jax=False)
    model.setup(
        X=data["cost"].reshape(-1, 1), varnames=["cost"],
        y=np.eye(N_ALTS)[data["chosen"]].ravel(),
        alts=np.tile(["a", "b"], N_CASES),
        ids=np.repeat(np.arange(N_CASES), N_ALTS),
        latent_spec={"att": {"indicators": ["lik", "item"], "structural": ["z"],
                             "ordinal": {"lik": 3}, "distr": "probit"}},
        choice_lvs=["att"], case_ids=np.arange(N_CASES),
        case_frame={"z": data["z"], "lik": data["lik"], "item": data["item"]},
        fit_intercept=True, n_draws=N_DRAWS, draw_seed=0,
        maxiter=4000, ftol=1e-10, gtol=1e-8,
    )
    model.fit()
    return model


@contextmanager
def _biogeme_scratch():
    """Run Biogeme in a temporary directory.

    Biogeme reads ``biogeme.toml`` from the working directory and writes its
    report files there.  When the file is missing it tries to write a default
    one, which fails on some tomlkit versions because a generated comment
    holds a line break, so the script writes a stub itself.  A scratch
    directory keeps those files out of the repository.
    """
    previous = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="iclv_biogeme_") as tmp:
        with open(os.path.join(tmp, "biogeme.toml"), "w", encoding="utf-8") as fh:
            fh.write("# Biogeme 3.3 defaults\n")
        os.chdir(tmp)
        try:
            yield
        finally:
            os.chdir(previous)


def fit_biogeme(data, model):
    """Fit the same model with Biogeme 3.3, on the model's own draws."""
    try:
        from biogeme import database as bdb
        from biogeme import distributions as dist
        from biogeme import expressions as bex
        from biogeme import models as bmodels
        from biogeme.biogeme import BIOGEME
    except ImportError as exc:  # pragma: no cover - depends on install
        raise SystemExit(
            "Biogeme 3.3 is needed for this benchmark: "
            "pip install 'SearchLibrium[biogeme]' (%s)" % exc)

    import pandas as pd

    draws = model._blocks["zeta"].shape[0]
    start = dict(zip([str(n) for n in model.coeff_names],
                     np.asarray(model._x0, dtype=float)))

    columns = {"cost_a": data["cost"][:, 0], "cost_b": data["cost"][:, 1],
               "choice": data["chosen"].astype(float), "lik": data["lik"],
               "item": data["item"], "z": data["z"]}
    for r in range(draws):
        columns["zeta_%d" % r] = model._blocks["zeta"][r, 0]
    database = bdb.Database("iclv_fit_gap", pd.DataFrame(columns))

    def beta(name, lower=None, upper=None):
        return bex.Beta(name, start[name], lower, upper, 0)

    gamma = beta("gamma_att_z")
    lam = beta("lambda_att_lik")
    tau1 = beta("tau_att_lik_1")
    gap = beta("tau_att_lik_2", 1e-6, None)
    alpha_i = beta("alpha_att_item")
    lam_i = beta("lambda_att_item")
    sig_i = beta("sigma_att_item", -6.0, 6.0)
    beta_b = beta("beta_att_b")
    b_cost = beta("B_cost")
    asc_b = beta("ASC_b")

    choice = bex.Variable("choice")
    lik = bex.Variable("lik")
    cont = bex.Variable("item")
    cost_a = bex.Variable("cost_a")
    cost_b = bex.Variable("cost_b")
    z = bex.Variable("z")

    per_draw = []
    for r in range(draws):
        eta_r = gamma * z + bex.Variable("zeta_%d" % r)
        V = {0: b_cost * cost_a, 1: b_cost * cost_b + asc_b + beta_b * eta_r}
        p_choice = bmodels.logit(V, {0: 1, 1: 1}, choice)
        probs = bmodels.ordered_probit_from_thresholds(
            lam * eta_r, 1.0, [0, 1, 2], [tau1, tau1 + gap])
        p_ord = sum((lik == k) * probs[k] for k in (0, 1, 2))
        log_gauss = dist.normal_logpdf(cont, alpha_i + lam_i * eta_r,
                                       bex.exp(sig_i))
        per_draw.append(p_choice * p_ord * bex.exp(log_gauss))

    mean_over_draws = bex.MultipleSum(dict(enumerate(per_draw))) / float(draws)
    with _biogeme_scratch():
        bio = BIOGEME(database, bex.log(mean_over_draws))
        bio.model_name = "iclv_fit_gap"
        return bio.estimate()


def _standard_errors(res):
    """Biogeme's estimates, classical errors and robust errors, by name.

    Both variance-covariance matrices are ordered like ``res.beta_names``.
    """
    order = list(res.beta_names)
    classical = np.sqrt(np.diag(res.rao_cramer_variance_covariance_matrix))
    robust = np.sqrt(np.diag(res.robust_variance_covariance_matrix))
    return (res.get_beta_values(), dict(zip(order, classical)),
            dict(zip(order, robust)))


def main():
    data = make_data()
    print("chosen share b: %.3f" % data["chosen"].mean())
    print("lik shares:", np.bincount(data["lik"].astype(int)) / N_CASES)

    model = fit_ours(data)
    names = [str(n) for n in model.coeff_names]
    ours_est = np.asarray(model.coeff_est, dtype=float)
    ours_se = np.asarray(model.stderr, dtype=float)
    ours_robust = np.asarray(model.robust_se, dtype=float)
    print("\nours: converged=%s joint_loglik=%.6f iters=%d"
          % (model.converged, model.joint_loglik, model.total_iter))

    res = fit_biogeme(data, model)
    bio_est, bio_classical, bio_robust = _standard_errors(res)

    print("\n%-18s %8s %10s %10s %9s | %9s %9s | %9s %9s"
          % ("param", "truth", "ours", "biogeme", "diff",
             "se_ours", "se_bio", "rob_ours", "rob_bio"))
    max_est, max_se, max_rob = 0.0, 0.0, 0.0
    for i, name in enumerate(names):
        diff = ours_est[i] - float(bio_est[name])
        print("%-18s %8.4f %10.6f %10.6f %9.2e | %9.5f %9.5f | %9.5f %9.5f"
              % (name, TRUTH[name], ours_est[i], float(bio_est[name]), diff,
                 ours_se[i], bio_classical[name],
                 ours_robust[i], bio_robust[name]))
        max_est = max(max_est, abs(diff))
        max_se = max(max_se, abs(ours_se[i] / bio_classical[name] - 1.0))
        max_rob = max(max_rob, abs(ours_robust[i] / bio_robust[name] - 1.0))

    bio_vec = np.array([float(bio_est[n]) for n in names])
    ll_at_bio = -float(_hybrid_negloglik(bio_vec, model._blocks, model._layout, np))

    print("\nmax |estimate diff|                       = %.2e" % max_est)
    print("max |SE ratio - 1| vs classical errors   = %.2e" % max_se)
    print("max |robust SE ratio - 1|                = %.2e" % max_rob)
    print("ours joint LL at our estimate            = %.6f" % model.joint_loglik)
    print("ours joint LL at biogeme estimate        = %.6f" % ll_at_bio)
    print("biogeme final loglikelihood              = %.6f" % res.final_loglikelihood)

    ok = (max_est < TOL_ESTIMATE and max_se < TOL_CLASSICAL_SE
          and max_rob < TOL_ROBUST_SE)
    print("\n%s" % ("OK: estimates, classical errors and robust errors agree"
                    if ok else "DRIFT: estimates or standard errors moved"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
