"""Independent reference calculators and model builders for issue #25.

The frozen numbers live in ``tests/reference_baselines.json``.  The functions
here never call the kernels they check: each one is a small, direct
implementation of the probability or log-likelihood formula from the model
documentation.  The test module asserts that these independent values equal
the frozen JSON numbers before it compares any backend against them.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

REFERENCE_PATH = Path(__file__).with_name("reference_baselines.json")
_LOG_2PI = math.log(2.0 * math.pi)

# ---------------------------------------------------------------------------
# Inputs and explicit shared draws
# ---------------------------------------------------------------------------
# MNL: three cases, three alternatives, two attributes.  Case 1 has an
# unavailable alternative (index 2).  Utilities are small integers so every
# probability can be checked by hand from the softmax formula.
MNL_X = np.array([
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
    [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
])
MNL_Y = np.array([
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
])
MNL_AVAIL = np.array([
    [1.0, 1.0, 1.0],
    [1.0, 1.0, 0.0],
    [1.0, 1.0, 1.0],
])
MNL_BETA = np.array([1.0, -0.5])

# RRM: two cases, three alternatives, two attributes.  Case 1 masks
# alternative 2, so the mask must remove it both from the choice set and from
# every available alternative's regret sum.
RRM_X = np.array([
    [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
])
RRM_CHOSEN = np.array([1, 0])
RRM_AVAIL = np.array([
    [1.0, 1.0, 1.0],
    [1.0, 1.0, 0.0],
])
RRM_BETA = np.array([1.0, 0.5])

# Mixed RRM: same design, all alternatives available, one fixed attribute and
# one normal random attribute.  The draws are explicit and shared, so the
# simulated likelihood does not depend on the Halton generator.
MRRM_X = RRM_X.copy()
MRRM_CHOSEN = RRM_CHOSEN.copy()
MRRM_AVAIL = np.ones((2, 3), dtype=float)
MRRM_MASKED_AVAIL = RRM_AVAIL.copy()   # case 1 masks alternative 2
MRRM_THETA = np.array([0.5, -0.3, 0.0])          # [fixed x1 | mu x2 | log-sd x2]
MRRM_ETA = np.array([[[0.0, 1.0]], [[-1.0, 0.5]]])
MRRM_UNI = np.array([[[0.25, 0.75]], [[0.25, 0.75]]])

# Mixed logit panel: two people, two periods, two alternatives.  One fixed
# attribute (x1) and one random normal coefficient on cost.
MXL_X1 = np.array([[[0.0, 1.0], [0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0]]])
MXL_COST = np.array([[[1.0, 2.0], [2.0, 1.0]], [[1.0, 3.0], [2.0, 1.0]]])
MXL_CHOSEN = np.array([[1, 0], [1, 0]])
MXL_THETA = np.array([0.4, -0.7, 0.6])           # [fixed x1 | mu cost | sd cost]
MXL_DRAWS = np.array([[[-0.5, 1.0]], [[0.25, -1.25]]])

# Hybrid choice: two cases, two alternatives, one latent variable with two
# Gaussian indicators.  The latent draws are explicit and shared.
HYB_COST = np.array([[1.0, 2.0], [0.5, 3.0]])
HYB_CHOSEN = np.array([[0.0, 1.0], [1.0, 0.0]])
HYB_Z = np.array([0.0, 1.0])
HYB_I1 = np.array([1.0, 2.0])
HYB_I2 = np.array([0.0, -1.0])
HYB_ZETA = np.array([[-1.0], [0.0], [1.0], [2.0]])
HYB_PARAM_NAMES = (
    "gamma_att_z", "alpha_att_i1", "alpha_att_i2",
    "lambda_att_i1", "lambda_att_i2",
    "sigma_att_i1", "sigma_att_i2", "beta_att_b", "B_cost",
)
HYB_PARAMS = np.array([
    0.8, 0.5, -0.25, 1.0, 0.6,
    math.log(0.5), math.log(0.8), 1.0, -0.7,
])


def load_reference():
    """Return the frozen reference numbers as plain Python objects."""
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Independent formulas
# ---------------------------------------------------------------------------
def _softmax_logits(logits, allowed):
    masked = np.where(allowed, logits, -np.inf)
    top = np.max(masked)
    exp = np.exp(masked - top)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def mnl_reference(X=MNL_X, y=MNL_Y, avail=MNL_AVAIL, beta=MNL_BETA):
    """Softmax probabilities and their first two derivatives by hand."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    avail = np.asarray(avail, dtype=bool)
    beta = np.asarray(beta, dtype=float)
    n, j, k = X.shape
    probs = np.zeros((n, j))
    negll = 0.0
    grad_nll = np.zeros(k)
    information = np.zeros((k, k))
    for case in range(n):
        utility = X[case] @ beta
        p = _softmax_logits(utility, avail[case])
        probs[case] = p
        chosen = int(np.argmax(y[case]))
        # log P = u_chosen - logsumexp(u over available)
        logsumexp = np.log(np.sum(np.exp(np.where(avail[case], utility, -np.inf)
                                         - np.max(np.where(avail[case], utility, -np.inf))))) \
            + np.max(np.where(avail[case], utility, -np.inf))
        negll -= utility[chosen] - logsumexp
        # d(-log P)/d beta = sum_j (p_j - y_j) x_j
        grad_nll += np.sum((p - y[case])[:, None] * X[case], axis=0)
        centered = X[case] - np.sum(p[:, None] * X[case], axis=0)[None, :]
        information += np.sum(
            p[:, None, None] * centered[:, :, None] * centered[:, None, :],
            axis=0,
        )
    return {
        "probabilities": probs,
        "log_likelihood": -negll,
        "negative_log_likelihood": negll,
        "gradient_nll": grad_nll,
        "expected_information": information,
        "covariance": np.linalg.inv(information),
    }


def rrm_reference(X=RRM_X, chosen=RRM_CHOSEN, avail=RRM_AVAIL, beta=RRM_BETA):
    """Classic RRM probabilities, likelihood and gradient by hand."""
    X = np.asarray(X, dtype=float)
    avail = np.asarray(avail, dtype=bool)
    beta = np.asarray(beta, dtype=float)
    chosen = np.asarray(chosen, dtype=int)
    n, j, m = X.shape
    probs = np.zeros((n, j))
    negll = 0.0
    grad_nll = np.zeros(m)
    for case in range(n):
        regrets = np.zeros(j)
        regret_grad = np.zeros((j, m))
        for i in range(j):
            if not avail[case, i]:
                continue
            for alt in range(j):
                if alt == i or not avail[case, alt]:
                    continue
                diff = X[case, alt] - X[case, i]
                z = beta * diff
                regrets[i] += np.sum(np.logaddexp(0.0, z))
                regret_grad[i] += diff / (1.0 + np.exp(-z))
        p = _softmax_logits(-regrets, avail[case])
        probs[case] = p
        negll -= np.log(p[chosen[case]])
        grad_nll += regret_grad[chosen[case]] - np.sum(
            p[:, None] * regret_grad, axis=0)
    return {
        "probabilities": probs,
        "log_likelihood": -negll,
        "negative_log_likelihood": negll,
        "gradient_nll": grad_nll,
    }


def _mrrm_theta_value(theta, eta, uni, n, r):
    """Beta vector for one draw of the one-normal-random-attribute fixture."""
    del uni  # the fixture uses only the normal distribution
    theta = np.asarray(theta, dtype=float)
    fixed = theta[0]
    mu = theta[1]
    sd = np.exp(theta[2])
    return np.array([fixed, mu + sd * eta[n, 0, r]])


def mixed_rrm_reference(X=MRRM_X, chosen=MRRM_CHOSEN, avail=MRRM_AVAIL,
                        theta=MRRM_THETA, eta=MRRM_ETA, uni=MRRM_UNI):
    """Simulated mixed-RRM likelihood and gradient by hand.

    The derivative uses the draw-average rule:
    d p_ir / d beta_m = p_ir (E_r[dR_m] - dR_i,m), and the chain rule from
    beta to theta for the normal coefficient.
    """
    X = np.asarray(X, dtype=float)
    avail = np.asarray(avail, dtype=bool)
    theta = np.asarray(theta, dtype=float)
    chosen = np.asarray(chosen, dtype=int)
    n, j, m = X.shape
    r_count = eta.shape[2]
    probs = np.zeros((n, j))
    negll = 0.0
    grad_nll = np.zeros(theta.size)
    for case in range(n):
        dp_dtheta = np.zeros((j, theta.size))
        p_case = np.zeros(j)
        for r in range(r_count):
            beta_vec = _mrrm_theta_value(theta, eta, uni, case, r)
            regrets = np.zeros(j)
            dr_dbeta = np.zeros((j, m))
            for i in range(j):
                if not avail[case, i]:
                    continue
                for alt in range(j):
                    if alt == i or not avail[case, alt]:
                        continue
                    diff = X[case, alt] - X[case, i]
                    z = beta_vec * diff
                    regrets[i] += np.sum(np.logaddexp(0.0, z))
                    dr_dbeta[i] += diff / (1.0 + np.exp(-z))
            p = _softmax_logits(-regrets, avail[case])
            p_case += p / r_count
            expected_dr = np.sum(p[:, None] * dr_dbeta, axis=0)
            dp_dbeta = p[:, None] * (expected_dr[None, :] - dr_dbeta)
            # theta = [fixed, mu, log-sd]; the draw enters only through beta_2.
            sd = np.exp(theta[2])
            dp_dtheta[:, 0] += (dp_dbeta[:, 0] / r_count)
            dp_dtheta[:, 1] += (dp_dbeta[:, 1] / r_count)
            dp_dtheta[:, 2] += (dp_dbeta[:, 1] * sd * eta[case, 0, r] / r_count)
        probs[case] = p_case
        chosen_alt = chosen[case]
        negll -= np.log(p_case[chosen_alt])
        grad_nll -= dp_dtheta[chosen_alt] / p_case[chosen_alt]
    return {
        "probabilities": probs,
        "log_likelihood": -negll,
        "negative_log_likelihood": negll,
        "gradient_nll": grad_nll,
    }


def mixed_rrm_masked_reference():
    """Same Mixed RRM fixture with alternative 2 masked in the second case."""
    return mixed_rrm_reference(avail=MRRM_MASKED_AVAIL)


def mixed_logit_panel_reference(x1=MXL_X1, cost=MXL_COST, chosen=MXL_CHOSEN,
                                draws=MXL_DRAWS, theta=MXL_THETA):
    """Panel mixed-logit likelihood; FIML integrates each person's draws."""
    x1 = np.asarray(x1, dtype=float)
    cost = np.asarray(cost, dtype=float)
    chosen = np.asarray(chosen, dtype=int)
    draws = np.asarray(draws, dtype=float)
    theta = np.asarray(theta, dtype=float)
    people, periods, _ = cost.shape
    n_draws = draws.shape[2]

    def per_person_loglik(th):
        total = 0.0
        for person in range(people):
            log_draw = np.empty(n_draws)
            for r in range(n_draws):
                beta_cost = th[1] + th[2] * draws[person, 0, r]
                product = 0.0
                for t in range(periods):
                    utility = th[0] * x1[person, t] + beta_cost * cost[person, t]
                    p = _softmax_logits(utility, np.ones(utility.size, dtype=bool))
                    product += np.log(p[chosen[person, t]])
                log_draw[r] = product
            top = np.max(log_draw)
            total += top + np.log(np.sum(np.exp(log_draw - top))) - np.log(n_draws)
        return total

    negll = -per_person_loglik(theta)
    # Independent central-difference gradient of this hand-written objective.
    eps = 1e-6 * np.maximum(1.0, np.abs(theta))
    grad_nll = np.zeros_like(theta)
    for k in range(theta.size):
        up = theta.copy()
        down = theta.copy()
        up[k] += eps[k]
        down[k] -= eps[k]
        grad_nll[k] = (-per_person_loglik(up) + per_person_loglik(down)) / (2.0 * eps[k])
    return {
        "log_likelihood": -negll,
        "negative_log_likelihood": negll,
        "gradient_nll": grad_nll,
    }


def _hybrid_negloglik_at(x, cost=HYB_COST, chosen=HYB_CHOSEN, z=HYB_Z,
                         i1=HYB_I1, i2=HYB_I2, zeta=HYB_ZETA):
    params = dict(zip(HYB_PARAM_NAMES, np.asarray(x, dtype=float)))
    n_cases = cost.shape[0]
    n_draws = zeta.shape[0]
    log_meas = np.empty((n_cases, n_draws))
    log_choice = np.empty((n_cases, n_draws))
    for case in range(n_cases):
        for r in range(n_draws):
            eta = params["gamma_att_z"] * z[case] + zeta[r, 0]
            mu1 = params["alpha_att_i1"] + params["lambda_att_i1"] * eta
            mu2 = params["alpha_att_i2"] + params["lambda_att_i2"] * eta
            sd1 = math.exp(params["sigma_att_i1"])
            sd2 = math.exp(params["sigma_att_i2"])
            r1 = (i1[case] - mu1) / sd1
            r2 = (i2[case] - mu2) / sd2
            log_meas[case, r] = (
                -0.5 * r1 * r1 - math.log(sd1) - 0.5 * _LOG_2PI
                - 0.5 * r2 * r2 - math.log(sd2) - 0.5 * _LOG_2PI
            )
            v_a = params["B_cost"] * cost[case, 0]
            v_b = (params["B_cost"] * cost[case, 1]
                   + params["beta_att_b"] * eta)
            # Base alternative is "a" (index 0); chosen is one-hot.
            log_choice[case, r] = (
                v_a - np.logaddexp(v_a, v_b)
                if chosen[case, 0] > 0.5
                else v_b - np.logaddexp(v_a, v_b)
            )
    joint = log_meas + log_choice
    total = 0.0
    for case in range(n_cases):
        top = np.max(joint[case])
        total += top + np.log(np.sum(np.exp(joint[case] - top))) - math.log(n_draws)
    return -total


def hybrid_reference(x=HYB_PARAMS):
    """Hybrid choice negative log-likelihood and its numeric derivative."""
    x = np.asarray(x, dtype=float)
    negll = _hybrid_negloglik_at(x)
    eps = 1e-6 * np.maximum(1.0, np.abs(x))
    grad_nll = np.zeros_like(x)
    for k in range(x.size):
        up = x.copy()
        down = x.copy()
        up[k] += eps[k]
        down[k] -= eps[k]
        grad_nll[k] = (_hybrid_negloglik_at(up) - _hybrid_negloglik_at(down)) / (2.0 * eps[k])
    return {
        "log_likelihood": -negll,
        "negative_log_likelihood": negll,
        "gradient_nll": grad_nll,
    }


# ---------------------------------------------------------------------------
# Model builders.  These only feed the fixtures to the production kernels;
# every expected number comes from the independent functions above.
# ---------------------------------------------------------------------------
def build_mnl():
    from SearchLibrium import MultinomialLogit

    n, j, k = MNL_X.shape
    model = MultinomialLogit(_jax=False)
    model.setup(
        X=MNL_X.reshape(-1, k), y=MNL_Y.ravel(), varnames=["x1", "x2"],
        alts=np.tile(np.arange(j), n), ids=np.repeat(np.arange(n), j),
        avail=MNL_AVAIL.ravel(), isvars=[], transvars=[],
        fit_intercept=False, l1_penalty=0.0, l2_penalty=0.0,
        return_grad=True, return_hess=True,
    )
    return model


def build_rrm():
    from SearchLibrium.rrm import RandomRegret

    n, j, k = RRM_X.shape
    model = RandomRegret()
    model.setup(
        X=RRM_X.reshape(-1, k), y=np.eye(j)[RRM_CHOSEN].ravel(),
        varnames=["x1", "x2"], alts=np.tile(np.arange(j), n),
        ids=np.repeat(np.arange(n), j), avail=RRM_AVAIL.ravel(),
        isvars=[], transvars=[], fit_intercept=False,
        l1_penalty=0.0, l2_penalty=0.0,
    )
    return model


def build_mixed_rrm(avail=MRRM_AVAIL):
    from SearchLibrium.mixedrrm import MixedRandomRegret

    n, j, k = MRRM_X.shape
    model = MixedRandomRegret()
    model.setup(
        X=MRRM_X.reshape(-1, k), y=np.eye(j)[MRRM_CHOSEN].ravel(),
        varnames=["x1", "x2"], alts=np.tile(np.arange(j), n),
        ids=np.repeat(np.arange(n), j), avail=np.asarray(avail).ravel(),
        isvars=[], transvars=[], randvars={"x2": "n"},
        maxiter=5, reg_penalty=0.0, sd_penalty=0.0,
    )
    model.n_draws = MRRM_ETA.shape[2]
    # Explicit shared draws, not the Halton sequence.
    model._halton_draws = lambda n_draws: (MRRM_ETA.copy(), MRRM_UNI.copy())
    return model


def build_mixed_logit_panel():
    from SearchLibrium import MixedLogit

    people, periods, j = MXL_COST.shape
    sits = people * periods
    X = np.column_stack([MXL_X1.ravel(), MXL_COST.ravel()])
    y = np.eye(j)[MXL_CHOSEN.ravel()].ravel()
    model = MixedLogit(_jax=False)
    model.setup(
        X=X, y=y, varnames=["x1", "cost"],
        alts=np.tile(["a", "b"], sits), isvars=[],
        randvars={"cost": "n"},
        ids=np.repeat(np.arange(sits), j),
        panels=np.repeat(np.arange(people), periods * j),
        n_draws=MXL_DRAWS.shape[2], maxiter=5,
        reg_penalty=0.0, l1_penalty=0.0, sd_penalty=0.0,
        mnl_init=False,
    )
    model.draws, model.drawstrans = model.generate_draws(
        model.N, model.n_draws, model.halton)
    model.draws = MXL_DRAWS.copy()
    return model


def build_hybrid(_jax=False):
    from SearchLibrium.hybrid_choice import HybridChoiceModel

    people, j = HYB_COST.shape
    model = HybridChoiceModel(_jax=_jax)
    model.setup(
        X=HYB_COST.reshape(-1, 1), y=HYB_CHOSEN.ravel(),
        varnames=["cost"], alts=np.tile(["a", "b"], people),
        ids=np.repeat(np.arange(people), j),
        latent_spec={"att": {"indicators": ["i1", "i2"], "structural": ["z"]}},
        choice_lvs=["att"], case_ids=np.arange(people),
        case_frame={"z": HYB_Z, "i1": HYB_I1, "i2": HYB_I2},
        fit_intercept=False, n_draws=HYB_ZETA.shape[0], draw_seed=0,
    )
    model._blocks["zeta"] = HYB_ZETA.copy()
    return model
