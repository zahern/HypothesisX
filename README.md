# SearchLibrium

[![PyPI version](https://img.shields.io/pypi/v/SearchLibrium.svg)](https://pypi.org/project/SearchLibrium/)
[![Python](https://img.shields.io/pypi/pyversions/SearchLibrium.svg)](https://pypi.org/project/SearchLibrium/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/zahern/HypothesisX/actions/workflows/ci.yml/badge.svg)](https://github.com/zahern/HypothesisX/actions/workflows/ci.yml)
[![GitHub](https://img.shields.io/badge/GitHub-HypothesisX-lightgrey?logo=github)](https://github.com/zahern/HypothesisX)

**SearchLibrium automatically finds the best discrete choice model specification for your data.**

Give it a long-format choice dataset and a pool of candidate variables. It searches over
model specifications — which variables to include, which are individual-specific, whether
parameters should be random (and with which distribution), which variables to Box–Cox
transform, and even which model class to use — and returns the best **converged,
all-statistically-significant** model according to your chosen criterion (BIC, AIC,
log-likelihood, MAE, or a multi-objective combination).

Under the hood it uses metaheuristic optimisation (Simulated Annealing, Bandit-guided SA,
Harmony Search, SA+PBIL, HS+PBIL and parallel variants) driving fast maximum-likelihood
estimation of each candidate model.

---

## Table of contents

1. [Installation](#install)
2. [60-second quick start](#quick-start)
3. [Preparing your own data](#data-format)
4. [The `Parameters` object](#the-parameters-object)
5. [Running a search](#running-a-search)
6. [Model types](#model-types)
7. [Standalone model fitting (no search)](#standalone-model-fitting-no-search)
8. [Multi-objective search](#multi-objective-search-bic--mae)
9. [Constraints on the specification](#constraints)
10. [Interpreting results](#interpreting-the-dashboard)
11. [Output files](#output-files)
12. [Bundled datasets](#bundled-datasets)
13. [CLI](#cli)
14. [Differential Evolution warm start](#differential-evolution-warm-start)
15. [ML-guided latent classes](#ml-guided-latent-classes)
16. [LLM-assisted experiment setup](#llm-assisted-experiment-setup)
17. [Checking a specification before estimation](#checking-a-specification-before-estimation)
18. [Troubleshooting & FAQ](#troubleshooting--faq)
19. [License](#license) / [Citation](#citation)

---

## Install

```bash
pip install SearchLibrium --upgrade
```

**Requirements:** Python ≥ 3.9, numpy ≥ 2.0, scipy ≥ 1.10, pandas ≥ 2.0, scikit-learn ≥ 1.3.1.
JAX (used for accelerated estimation) is installed automatically.

### Backend compatibility and reference baselines

`tests/test_backend_reference_baselines.py` checks the native MNL, RRM, mixed RRM,
hybrid choice and panel mixed-logit kernels against the frozen numbers in
`tests/reference_baselines.json`. Those numbers are first checked against the
independent hand formulas in `tests/reference_baselines.py`. The fixtures use
explicit shared draws, and the JAX checks run in float64.

| Component | Supported / tested | Notes |
| --- | --- | --- |
| Python | package declares ≥ 3.9; CI tests 3.10, 3.11 and 3.12 | Reference tests run on all three; the full suite runs on 3.12. |
| NumPy | ≥ 2.0, < 3 | Tested with NumPy 2.x (2.2.6 locally). |
| SciPy | ≥ 1.10 | Tested with 1.15.3 locally. |
| JAX / jaxlib | ≥ 0.4.30 | Tested with 0.6.2 locally; reference and parity tests enable `jax_enable_x64`. |
| Numba | optional | Tested with 0.62.0 locally; `SL_ENGINE=numba` uses it where a Numba port exists. |
| Larch | optional `larch>=6.0,<6.1` | Dedicated CI job pins `larch==6.0.46` on Python 3.12 and fails on skips. |
| Biogeme | optional `biogeme>=3.3,<3.4` | Dedicated hybrid parity job on Python 3.12; fails on skips. |

Larch model families available to the search (`models=[...]`):

| Search model | Engine | Notes |
| --- | --- | --- |
| `larch_mnl` | Numba or JAX | Checked against the native MNL in `tests/test_larch_search.py`. |
| `larch_nested` | Numba or JAX | Needs `nests`. |
| `larch_mixed` | JAX only | Distributions `n`, `ln`, `nln`, `tn`, `u`, `t`; correlated Normal blocks; panels from `ind_id`; random individual-specific variables. Larch's Numba engine ignores mixtures, so it is never used here. `n`, `u`, `t` and `nln` are checked against the native mixed logit. |
| `larch_latent_class` | JAX | Fixed coefficients within each class. |

- Compiled likelihoods and seeded draws are shared between Larch candidates
  (`SearchLibrium.larch_cache`). A candidate with the same number of coefficients,
  mixing distributions and data size as an earlier one skips JAX compilation. Only
  executables and read-only draws are shared, never a model or its data. Nested
  and latent-class models are not shared. `larch_cache.info()` reports hits,
  `larch_cache.clear()` empties it, `larch_opts={"reuse": False}` turns it off.
- A Larch nest needs at least two alternatives; a one-member nest gets no nest
  parameter, because it is not identified.
- Larch `tn` truncates at zero on the side of the coefficient's sign; the native
  mixed logit always uses `max(b, 0)`, so the two differ for negative coefficients.
- Panel `larch_mixed` ignores case weights and warns. Unknown distributions and
  non-Normal correlated coefficients fail with a `RuntimeWarning` giving the reason.
- The native search applies `l1_penalty=0.1` and `l2_penalty=0.5` by default and
  Larch does not. Set both to 0 before ranking native against Larch candidates.
- `asc_ind` adds constants to Larch models only; `'intercept'` in `isvars` adds
  them to both.

Unsupported or partial combinations:

- `SL_ENGINE=numba` covers MixedLogit, RandomRegret and MixedRandomRegret only.
  MNL, probit, hybrid choice and other families have no Numba port, and unknown
  engine names behave the same way: the SciPy/NumPy path runs.
- A missing JAX install raises `ImportWarning` when JAX is requested and falls
  back to NumPy/SciPy. JAX is a required dependency in `pyproject.toml`.
- The JAX RRM kernel has no availability argument. Masked RRM is checked on the
  NumPy and Numba paths; JAX RRM is checked on an all-available design.
- Mixed RRM does not integrate over panels; shared panel ids raise `ValueError`.
  Unavailable alternatives are excluded from the choice set and from pairwise
  regret sums in NumPy, JAX and Numba. Both all-available and masked Mixed RRM
  baselines are frozen.
- Mixed RRM rejects Box-Cox `transvars`; supported distributions are normal,
  log-normal, truncated-normal, uniform and triangular.
- Hybrid choice has NumPy/SciPy and JAX kernels only; Biogeme parity is a
  separate optional CI job.

Test markers: `backend` selects the frozen reference baseline tests; `slow`
selects long-running numerical checks. Push CI skips `slow` tests and the
nightly workflow runs them. CI fails if either marker collects zero tests.

<details>
<summary>Install inside a Jupyter notebook</summary>

```python
import sys, subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "SearchLibrium", "--upgrade"])

from SearchLibrium import Parameters, call_siman   # then import as usual
```

</details>

Importing SearchLibrium is silent — nothing is printed until *you* run something.

---

## Quick start

This example is fully self-contained: it uses a dataset that ships with the package, so it
works offline (including HPC compute nodes without internet access).

```python
import numpy as np
from SearchLibrium import Parameters, call_siman, load_travel_mode_data

df = load_travel_mode_data()          # mode choice: air / train / bus / car

params = Parameters(
    criterions=[("bic", -1)],         # minimise BIC ("sign" -1 = minimise, +1 = maximise)
    df=df,
    varnames=["gcost", "wait", "income"],   # ALL candidate variables
    asvarnames=["gcost", "wait"],           # alternative-specific candidates
    isvarnames=["income"],                  # individual-specific candidates
    choice_set=sorted(df["mode"].unique()), # list of alternative labels
    choices=(df["choice"] == "yes").astype(int).values,  # 1 if chosen, else 0
    alt_var=df["mode"].values,              # alternative label of each row
    choice_id=df["individual"].values,      # observation id of each row
    ind_id=df["individual"].values,         # individual id (for panel/mixed models)
    base_alt="car",                         # reference alternative (ASCs/dummies)
    models=["multinomial"],                 # model classes to consider
    p_val=0.05,                             # significance threshold
)

best = call_siman(params)                 # run the search (hyperparameters auto-set)
```

That's it — a run dashboard is printed when the search finishes, and `best` is a
dictionary-like `Solution` object:

```python
best["asvars"]      # e.g. ['gcost', 'wait']     – included alternative-specific vars
best["isvars"]      # e.g. ['income']            – included individual-specific vars
best["randvars"]    # e.g. {'gcost': 'n'}        – random parameters + distributions
best["bcvars"]      # Box–Cox transformed variables
best["bic"]         # what the search ranked on: bic / aic / loglik / mae
best["converged"]   # True
model = best["model"]                     # the fitted model object itself
list(zip(model.coeff_names, model.coeff_est, model.pvalues))   # coefficients & p-values
```

---

## Data format

Your dataframe must be in **long format** — one row per alternative per observation:

| custom_id | alt   | choice | TIME | COST | ... |
| --------- | ----- | ------ | ---- | ---- | --- |
| 1         | car   | 1      | 35   | 12   | ... |
| 1         | train | 0      | 60   | 8    | ... |
| 1         | bus   | 0      | 55   | 5    | ... |
| 2         | car   | 0      | 40   | 14   | ... |

Column roles passed to `Parameters`:

| Argument | Meaning |
| -------- | ------- |
| `choices` | 1/0 array — was this alternative chosen for this observation? |
| `alt_var` | Alternative label of each row (any hashable: `"car"`, `2`, ...) |
| `choice_id` | Observation index of each row; every observation must contain **all** alternatives exactly once |
| `ind_id` | Individual/panel id of each row — same as `choice_id` unless you have repeated observations per individual (required for mixed models) |
| `varnames` / `asvarnames` / `isvarnames` | Candidate columns. `asvarnames` vary across alternatives within an observation (e.g. travel time); `isvarnames` are constant within an observation (e.g. income, age). Any variable may appear in both pools — the search decides where it belongs. |

> Tip: missing values are filled with 0 by default. Pass `fill_na=False` to handle them yourself.

---

## The `Parameters` object

```python
from SearchLibrium import Parameters
```

### Core arguments

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `criterions` | list of `(name, sign)` | required | Objectives: `"bic"`, `"aic"`, `"loglik"`, `"mae"`. Sign `-1` = minimise, `+1` = maximise. One entry = single-objective; two+ = multi-objective (Pareto). |
| `df` | DataFrame | required | Long-format training data. |
| `df_test` | DataFrame | `None` | Hold-out data. **Required for MAE**; if omitted while MAE is an objective, a validation split (`val_share`) is carved out of `df` automatically. |
| `varnames` | list of str | required | All candidate variable column names. |
| `asvarnames` / `isvarnames` | list of str | `[]` | Candidate alternative-specific / individual-specific variables. |
| `choice_set` | list | required | The alternatives (labels), e.g. `["car", "bus", "train"]`. |
| `base_alt` | label | first alt | Reference alternative for dummy-coding of individual-specific vars and ASCs. |
| `models` | list of str | all | Model classes to search over — see [Model types](#model-types). |

### Search behaviour

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `p_val` | float | `0.05` | Significance threshold — variables with p > `p_val` are removed by backward elimination at every evaluation. Accepted solutions are all-significant. |
| `allow_random` | bool | `False` | Allow random (mixed) parameters. Required for mixed models. |
| `allow_bcvars` | bool | `False` | Allow Box–Cox transformations of continuous variables. |
| `allow_corvars` | bool | `False` | Allow correlated random parameters (Cholesky). |
| `n_draws` | int | `1000` | Halton draws used by mixed-model simulation. |
| `maxiter` | int | `2000` | Maximum MLE iterations per model evaluation. |
| `ftol` / `gtol` | float | `1e-6` | Solver tolerances. |
| `distr` | list of str | `["n","ln","tn","u","t"]` | Distribution codes the search may draw from (see table below). |
| `val_share` | float | `0.25` | Validation share when `Parameters` splits data internally. |

### Differential Evolution warm start

| Parameter | Type | Default | Description |
| --------- | ---- | ------- | ----------- |
| `de_init` | bool | `False` | Run a global Differential Evolution pass before gradient MLE (helps multimodal likelihoods, latent classes). |
| `de_popsize` / `de_maxiter` / `de_tol` / `de_polish` | | `4` / `3` / `0.5` / `False` | DE tuning; `de_polish` runs an L-BFGS-B pass after DE. |

DE adds ~ `de_popsize × de_maxiter` evaluations before every fit — keep off for quick runs;
turn on for latent-class or heavily random-parameter problems.

### Random parameter distributions

| Code | Distribution |
| ---- | ------------ |
| `"n"` | Normal: `mean + sd * z` |
| `"ln"` | Log-normal: `exp(mean + sd * z)`; `E[beta] = exp(mean + sd²/2)` |
| `"t"` | Triangular |
| `"tn"` | Folded normal: `abs(mean + sd * z)` (one-sided at zero) |
| `"u"` | Uniform on `[mean - sd, mean + sd]` |
| `"f"` | Fixed (no randomness — used to pin pre-specified parameters) |

The reported random-coefficient `mean` is the mean of the *latent* normal, not
`E[beta]`, for the one-sided distributions. Predictions must integrate the
choice probability over the random coefficient (the mixed-logit estimators do
this by averaging over draws); plugging the mean coefficient into a single
logit is not the same model. A negative log-normal is represented internally
as `"nln"` (`-exp(mean + sd * z)`) and is swapped automatically when the
coefficient's sign requires it.

---

## Running a search

All algorithms share one interface through `call_search`; hyperparameters are estimated
from problem size automatically when `ctrl` is omitted:

```python
from SearchLibrium import (call_search, estimate_ctrl)

best = call_search(params)                        # Simulated Annealing (default)
best = call_search(params, algorithm="hs")        # Harmony Search
best = call_search(params, algorithm="sapbil")    # SA + PBIL
best = call_search(params, algorithm="banditsa")  # Bandit-guided SA
best = call_search(params, algorithm="hspbil")    # HS + PBIL

ctrl = estimate_ctrl(params, algorithm="sa")      # inspect auto hyperparameters
print(ctrl)
```

### Algorithm reference

| Function | `algorithm=` | Population-based | Key idea |
| -------- | ------------ | :---: | -------- |
| `call_siman` | `"sa"` | | Metropolis acceptance with temperature cooling |
| `call_banditsa` | `"banditsa"` | | Thompson sampling picks perturbation moves that historically pay off |
| `call_sapbil` | `"sapbil"` | ✓ | Probability matrix over decisions learns from accepted solutions |
| `call_harmony` | `"hs"` | ✓ | Memory-based improvisation with pitch adjustment |
| `call_harmony_pbil` | `"hspbil"` | ✓ | Harmony Search guided by a PBIL probability matrix |
| `call_parsa` | — | ✓ | Several independent SA solvers in parallel (`nthrds=4`) |
| `call_parcopsa` | — | ✓ | Parallel SA with periodic best-solution sharing (`nthrds=8`) |

### Random seeds and reproducibility

Pass the seed to `Parameters`, not to the algorithm call. Every search
algorithm reads it from there.

```python
import numpy as np

params = Parameters(..., random_state=42)                          # int seed
params = Parameters(..., random_state=np.random.default_rng(42))    # numpy Generator
best = call_siman(params)                                          # no seed here
```

`random_state` accepts `None`, an int, a `np.random.RandomState` or a
`np.random.Generator`. A bool or a string raises `TypeError`. A mistyped
keyword such as `seed=42` or `rng=42` also raises `TypeError`, so a seed can
no longer be dropped without a message.

#### What replays from `random_state`

| Part | Own random source | Replays from `random_state` |
| ---- | ----------------- | :---: |
| SA, Threshold Accepting, SA+PBIL, Harmony Search, HS+PBIL | `params.generator` | yes |
| Bandit SA (which perturbation move to try) | `params.generator` | yes |
| First specification, perturbation moves, acceptance draws | `params.generator` | yes |
| Train/test split (a `mae` objective) | `params.generator` | yes |
| Latent-class starting class/membership specs | `params.generator` | yes |
| Halton / Sobol draw banks for mixed models | `draw_seed` (default `0`) | no — separate seed |
| A run built with `random_state=None` | the `Parameters` object's own `np.random.RandomState()` | no — different every run |

Two runs with the same `random_state` give the same specification and the same
objective values. Two runs with different seeds take different paths. A search
never draws from the process-wide `np.random` stream, so seeding that stream
does not change a run, and a run leaves the stream as it found it. CI checks
both: a source guard over the algorithm, search and model modules, and
repeat-run tests.

#### Seeds that belong to the model, not to the search

Draw banks keep their own seeds. Set them on the object that uses them:

```python
params = Parameters(..., random_state=42, halton_opts={"seed": 7})  # Halton/Sobol bank
params = Parameters(..., random_state=42, hybrid_draw_seed=7)        # ICLV hybrid draws

model.setup(..., draw_seed=7)              # draw bank for one MixedLogit fit
```

Without `seed` or `rng`, a shuffled draw bank raises `ValueError` instead of
drawing from the global stream.

A nested-logit fit takes `random_state` in `model.setup(...)` for its starting
betas. A search passes `params.random_state` there for you.

#### What gets recorded

Every run writes the seed to `solver.run_metadata` and to
`best["random_state"]`. An int seed is recorded as that int. A
`np.random.RandomState` or `np.random.Generator` is recorded as `None`, because
a live generator cannot be replayed from a number.

### Control tuples (`ctrl`)

**SA** — `(tI, tF, max_temp_steps, max_iter)`:

| Element | Meaning |
| ------- | ------- |
| `tI` | Initial temperature — higher = more exploration early |
| `tF` | Final temperature — lower = more exploitation late |
| `max_temp_steps` | Number of cooling steps |
| `max_iter` | Model evaluations per temperature step |

```python
best = call_siman(params, ctrl=(1000, 0.001, 100, 20))
```

**HS** — `(max_mem, maxiter, max_harm, min_harm, max_pitch, min_pitch)`:

```python
best = call_harmony(params, ctrl=(20, 400, 0.9, 0.6, 0.85, 0.3))
```

Complexity buckets used by `estimate_ctrl` (SA):

| Complexity (`n_vars × n_alts × n_models`) | tI | temp steps | iter/step | HS memory | HS iters |
| ---------- | ----- | -------- | ------------ | ------ | -------- |
| < 50 | 500 | 50 | 10 | 10 | 100 |
| 50–200 | 1 000 | 100 | 15 | 15 | 300 |
| 200–600 | 2 000 | 150 | 20 | 20 | 500 |
| > 600 | 5 000 | 250 | 30 | 25 | 800 |

---

## Model types

Pass any subset to `models=[...]`. All are estimated by JAX-accelerated MLE.

| Name | Model | Notes |
| ---- | ----- | ----- |
| `"multinomial"` | Multinomial Logit (MNL) | Workhorse; fastest. |
| `"mixed_logit"` | Mixed Logit | Random parameters via Halton-draw simulation; set `allow_random=True`. |
| `"random_regret"` | Random Regret Minimisation (RRM) | Regret-based behavioural model. |
| `"mixed_random_regret"` | Mixed RRM | RRM with random parameters. |
| `"nested_logit"` | Nested Logit | Requires `nests={...}` and `lambdas={...}` kwargs. |
| `"mixed_nested"` | Mixed Nested Logit | Nested structure + random parameters. Not yet usable: setup and estimation are incomplete. |
| `"ordered_logit"` | Ordered Logit | For ordinal responses. |
| `"hybrid_choice"` | Hybrid Choice (ICLV) | Structural equations drive latent variables that enter utility; needs `hybrid_spec={latent: {"indicators": [...], "structural": [...]}}`. |

Example — nested logit search:

```python
nests   = {"PublicTransport": ["train", "bus"], "Private": ["car"]}
lambdas = {"PublicTransport": 0.8, "Private": 1.0}

params = Parameters(
    criterions=[("bic", -1)],
    df=df, varnames=varnames, asvarnames=varnames,
    choice_set=choice_set, choices=choices, alt_var=alt_var,
    choice_id=choice_id, base_alt="car",
    models=["nested_logit"],
    nests=nests, lambdas=lambdas,
    p_val=0.05,
)
best = call_siman(params)
```

Per-model search recipes (identical shape, different `models=` entries):

```python
# Mixed logit — remember allow_random=True
params = Parameters(..., models=["mixed_logit"], allow_random=True, n_draws=500)

# Random regret minimisation
params = Parameters(..., models=["random_regret"])

# Mixed RRM
params = Parameters(..., models=["mixed_random_regret"], allow_random=True, n_draws=500)
```

---

### Model maturity

Each model declares a maturity level. A level is a statement about numerical
evidence, not about how long the code has existed or whether it imports.

| Status | Meaning |
| ------ | ------- |
| `STABLE` | Covered by `tests/test_numerical_validation.py`: synthetic parameter recovery, probability invariants, gradient/finite-difference agreement and covariance/inference checks all pass. `tests/test_model_maturity.py` requires each STABLE model to name one test per category and fails the suite if one is missing. |
| `BETA` | Implemented and importable, but the validation above is incomplete. |
| `EXPERIMENTAL` | Known-incomplete; constructing the model emits a warning that numerical validation is incomplete. |

The status is on the class itself (`Model.__status__`):

| Model | Status |
| ----- | ------ |
| `MultinomialLogit` | `STABLE` |
| `MixedLogit` | `STABLE` |
| `MultinomialProbit` | `STABLE` |
| `LogisticRegression` | `STABLE` |
| `RandomRegret` | `STABLE` |
| `NestedLogit` | `BETA` |
| `MultiLayerNestedLogit` | `BETA` — each alternative belongs to exactly one nest of the tree. Recovery, likelihood and gradient checks against an independent formula, with and without availability, are in `tests/test_nested_and_gse_fits.py`. |
| `CrossNestedLogit` | `STABLE` — recovery, probability/availability, gradient and standard-error checks are in `tests/test_numerical_validation.py`; probabilities, estimates and standard errors match Larch in `tests/test_larch_recovery.py`. Import it from `SearchLibrium.multinomial_nested`. |
| `OrderedLogit` / `OrderedLogitLong` | `BETA` |
| `BinaryProbit` / `HeckmanTwoStep` | `BETA` |
| `LatentClassMixedLogit` | `BETA` |
| `ZeroInflatedOrderedProbit` (`"zero_inflated_probit"`) | `BETA` — joint participation/activity MLE with its own tests in `tests/test_zero_inflated_ordered_probit.py`, including finite/non-negative/sum-to-one probabilities and a hand-checked structural-zero mixture; no covariance validation yet. |
| `MixedLogitGSE` | `STABLE` — recovery of fixed coefficients, random means and gradient loadings (including random-gamma loadings and tau), probability/availability invariants, gradient/finite-difference agreement and covariance against an independent scalar-likelihood Hessian are validated in `tests/test_numerical_validation.py`. |
| `HybridChoiceModel` (`"hybrid_choice"`) | `BETA` — recovery, gradient, inference and prediction tests exist in `tests/test_hybrid_choice.py`, its likelihood is checked against Biogeme 3.3 and an exact integral in `tests/test_hybrid_benchmark.py`, and a one-off fitted comparison with Biogeme 3.3 on a two-indicator model with shared draws matched the estimates to about 1e-5 and the classical standard errors to about 3e-4 relative (`benchmarks/bench_iclv_biogeme_fit.py` reproduces it). The same run matched Biogeme's robust (sandwich) errors to about 6e-4 relative; `robust_se` and `cov_params(robust=True)` hold them and `stderr` stays classical. Its limitations are documented under Known limitations and it is not in the cross-model validation suite. |
| `MDCEVModel` | `BETA` — translated-utility allocator (moment fit plus JAX MLE); not in the cross-model validation suite. |
| `MixedRandomRegret` | `STABLE` — NumPy, JAX and Numba likelihoods match frozen references with and without availability masks; recovery within fixed tolerances, probability and availability invariants, distribution support and NumPy/JAX parity, gradient/finite-difference agreement, covariance/inference against an independent Hessian and deterministic-draw tests are in place. |
| `MixedNested` | `EXPERIMENTAL` — setup and estimation are incomplete. |
| `ExplodedLogit` | `BETA` — exploded-choice construction, parameter recovery, gradient/ﬁnite-difference agreement, covariance/inference and conditional probability invariants are validated in `tests/test_numerical_validation.py`, and `fit` reports convergence honestly; no public probability or prediction API. |
| `MixedExplodedLogit` | `BETA` — rewritten simulated rank-ordered likelihood; recovery, zero-heterogeneity and gradient/finite-difference tests pass in `tests/test_numerical_validation.py`; no public probability API or independent covariance check yet. |

#### Known limitations

`STABLE` means the evidence categories exist for that model in
`tests/test_numerical_validation.py`; it is not a claim that every option
combination has been exercised. The limits below bound what a status means.

- **No external benchmark.** No model is compared in CI against Larch,
  Biogeme or another implementation; recovery is measured against data
  generated by the same model class. The one exception is the hybrid choice
  (ICLV) model: `tests/test_hybrid_benchmark.py` checks its likelihood against
  Biogeme 3.3 in CI (the job fails if a parity test skips), and a one-off fit
  on the same draws matched Biogeme's estimates, classical errors and robust
  errors.
  Cross-implementation parity for the other models is tracked in issues #29
  and #30.
- **`MultinomialLogit`.** A case whose alternatives are all unavailable
  returns an all-zero probability row instead of raising. `predict_setup`
  requires long-format new data with case ids and rebuilds the design
  matrices on the model (fitted estimates and inference are restored
  afterwards).
- **`MixedLogit`.** The likelihood is simulated from a fixed draw bank, and
  the reported standard errors come from a numeric Hessian of that simulated
  objective, uncorrected for simulation noise; raise `n_draws` to reduce it.
  `cov_params()` needs a stored `Hinv` and raises without one.
- **`CrossNestedLogit`.** Each nest has one scale (1 = plain logit, larger =
  closer substitutes) and all overlapping alternatives share one `alpha`: the
  share in the first nest listed is `alpha`, and later nests split the rest
  equally. Scales and `alpha` need large samples: in simulations with four
  alternatives, 95% intervals for `alpha` covered the truth 86% of the time at
  1,000 choices and 94% at 4,000. A scale can grow very large when the data
  shows no nesting.
- **`MixedLogitGSE`.** The likelihood is simulated from fixed draws, and the
  reported standard errors come from finite differences of the analytic
  gradient of the simulated objective, uncorrected for simulation noise;
  raise `n_draws` to reduce it. The covariance test uses `random_gamma=False`;
  random-gamma recovery, probability, gradient and draw creation are tested
  separately, but random-gamma covariance is not checked.
- **`MultinomialProbit`.** Inference uses the BHHH (outer-product)
  covariance, an asymptotic approximation rather than the exact Hessian.
- **`RandomRegret`.** `compute_stderr` inverts a finite-difference Hessian and
  falls back to zero standard errors when that inverse has no positive
  diagonal entry, so a blank inference column is a silent failure mode.
- **`MixedRandomRegret`.** It does not integrate over panels; shared panel ids
  raise `ValueError`, so it is a cross-sectional simulated MLE. It uses fixed
  Halton draws, and its covariance comes from the BFGS inverse Hessian
  approximation of the simulated objective.
- **`ExplodedLogit`.** There is no public probability or prediction API; the
  tests rebuild the conditional exploded-choice probabilities from the
  exploded design to check the invariant instead. `_compute_se` forward
  differences the gradient and falls back to unit standard errors on failure,
  `_loglik` adds `1e-10` inside the log, and `alt_var` must be integer-like
  because the alternative count is `int(max(alt_var)) + 1`.
- **`MixedExplodedLogit`.** Simulated rank-ordered likelihood with the same
  missing public probability API; gradient/finite-difference agreement is
  tested, but there is no independent covariance validation test yet.
- **`spatial.acdc` (ACDC2 variables).** The package builds the AC/AS columns
  (`expanded_acdc2`, `select_acdc2_attributes`, `map_acdc2_to_alternatives`)
  and reports identification from the utility differences
  (`identified_design_diagnostics`). The destination-choice models that use
  them are `BIACDCConditionalLogit` and `BIACDCMixedLogit`:
  `V_ij = b_d ln(d) + b_g L_g + theta_g AC_g + phi_g AS_g`, plus traveller
  characteristics interacted with any of those terms. Search the form with
  `Experiment.search_space`:

  ```python
  space = BIACDCSearchSpace(
      landuse=("retail", "recreation", "education"),   # L_g
      acdc=("retail", "recreation", "education"),      # AC_g, AS_g
      individual=("income", "age"),                    # traveller variables
      max_interactions=5,
      # optional: require behavioural terms in each block
      min_block_interactions={"distance": 1, "landuse": 1, "acdc": 1},
  )
  result = Experiment(config, trips, site_attributes=sites,
                      site_distances=distances).search_space(space)
  result.best.config.bi_acdc_spec()
  ```

  Pass `include_mixed=True` to add random coefficients. It is a local search,
  so it does not guarantee the global best. Limits: land use enters linearly
  (add a transformed column such as `log_retail` as another land use to test a
  curved effect); there are no destination constants, which would absorb the
  land-use effects; `distance_power` and `substitute_threshold` are fixed by
  the configuration. `AC_g` is zero everywhere when every site has land use
  `g`, unless `substitute_threshold` is raised. AC/AS usually vary little
  within a choice set, so they need large samples to detect.
- **`MDCEVModel`.** `fit` is a moment-based heuristic and `fit_mle` a quasi-MLE
  refinement; neither is covered by the cross-model validation suite.
- **`BETA` choice models** (`NestedLogit`, `MultiLayerNestedLogit`,
  `OrderedLogit`, `OrderedLogitLong`, `BinaryProbit`, `HeckmanTwoStep`,
  `ZeroInflatedOrderedProbit`, `LatentClassMixedLogit`,
  `HybridChoiceModel`) have recovery or smoke coverage at most and no
  cross-model probability and covariance validation.
- **`EXPERIMENTAL` models** (`MixedNested`) warn on construction; their
  likelihoods are not yet trustworthy.

---

## Standalone model fitting (no search)

Every model class can also be fitted directly:

```python
from SearchLibrium import MultinomialLogit, MixedLogit, RandomRegret, MixedRandomRegret

# ── Multinomial logit ──────────────────────────────────────────────
mnl = MultinomialLogit()
mnl.setup(X=X, y=y, varnames=varnames, alts=alts, ids=ids,
          isvars=isvars, transvars=[], base_alt="car", fit_intercept=False)
mnl.fit()
mnl.summarise()          # coefficient table + goodness-of-fit (McFadden R², AIC, BIC)

# ── Mixed logit (panel) ────────────────────────────────────────────
mxl = MixedLogit()
mxl.setup(X=X, y=y, varnames=varnames, alts=alts, ids=ids, panels=panels,
          randvars={"TIME": "n", "COST": "ln"}, n_draws=500)
mxl.fit()
mxl.summarise()

# ── Random regret minimisation ─────────────────────────────────────
rrm = RandomRegret(df=df, short=False)
rrm.fit()
rrm.report()

# ── Mixed RRM ──────────────────────────────────────────────────────
mrrm = MixedRandomRegret(df=df)
mrrm.fit()
```

Here `X` is the stacked design matrix in long format (rows ordered observation-major:
all alternatives of observation 1, then observation 2, ...), `y` the stacked 1/0 choices,
and `alts` / `ids` the per-row alternative labels / observation ids.

Fitted models expose: `coeff_est`, `coeff_names`, `stderr`, `zvalues`, `pvalues`,
`loglik`, `aic`, `bic`, `converged`, and `summarise()` for a formatted report.

`loglik`, `aic` and `bic` describe the data alone, in every model. Penalties used
while fitting or searching are taken back out: `shrinkage_penalty` holds what
`reg_penalty` / `l2_penalty`, `l1_penalty` and `sd_penalty` cost at the estimates,
and `selection_penalty` the `pval_penalty` (default 5) per insignificant
coefficient. A search still ranks on the charged values, so `best["bic"]` can be
larger than `best["model"].bic`. The estimates themselves stay shrunk; set the
penalties to 0 and refit to get maximum-likelihood estimates and standard errors.
A `[singularity]` warning still means a surcharge was added to `aic` and `bic`.

For standalone MNL, `avail` is a binary long-format availability mask. Each
choice set must contain an available alternative and the chosen alternative
must be available. `covariance_status` reports `observed` (inverse negative log-likelihood
Hessian: from JAX autodiff on the JAX engine, from central differences of the
score on the `SL_ENGINE=numba` path, so both engines report the same matrix),
`finite_difference` (central differences of the JAX gradient if autodiff
inversion fails), `opg` (score outer product, used when the caller passes
`_jax=False`), `failed`, or `not_requested` (`return_hess=False`). `covariance_message`
contains failure details; `cov_params()` requires an available covariance.
Singular or non-positive information is not treated as an identified
covariance. Convergence is reported independently, and MNL AIC/BIC use the
unpenalized likelihood and parameter count, not covariance or p-value penalties.
JAX covariance excludes fitting regularization; inference at an L1 kink,
with active constraints, or under weak identification may be unreliable.
The NumPy/SciPy OPG estimator is an approximation and, with weights, uses
the outer products of weighted scores rather than the observed information.
The masked MNL numerical regression tests use float64, a `1e-5` central
difference step and `2e-6` absolute gradient tolerance; fitted coefficients
are compared with an independent SciPy likelihood to `2e-4` absolute tolerance.

---

## Multi-objective search (BIC + MAE)

List multiple criteria to obtain a Pareto-optimal specification:

```python
params = Parameters(
    criterions=[("bic", -1), ("mae", -1)],   # minimise both
    df=df, df_test=df_test,                  # test set required for MAE
    varnames=varnames, asvarnames=varnames,
    choice_set=choice_set, choices=choices, alt_var=alt_var,
    choice_id=choice_id, base_alt="car",
    models=["multinomial", "mixed_logit"],
    allow_random=True,
)
best = call_siman(params)
# The printed dashboard lists the full non-dominated Pareto archive.
```

If `df_test` is omitted while MAE is an objective, the package splits `df` internally
(25% validation share by default, split by `ind_id`).

---

## Constraints

Use `ConstraintBuilder` to enforce domain knowledge during the search:

```python
from SearchLibrium import Parameters, ConstraintBuilder, call_siman

constraints = ConstraintBuilder()

constraints.force_include("TIME", "COST")     # must always appear
constraints.never_include("ID", "DUMMY")      # must never appear

# At most ONE member of each group may appear in any solution
constraints.mutually_exclusive("SPEED", "TIME")
constraints.mutually_exclusive("LOG_INCOME", "INCOME_DUMMY")

# Require >= N variables from a pool without picking which ones
constraints.min_behavioral(2, "PRICE", "BIKELANE", "DIST6", "RECRE")

# Random-parameter rules
constraints.force_random("TIME", distribution="n")
constraints.exclude_random("HEADWAY")

params = Parameters(
    criterions=[("bic", -1)],
    df=df, varnames=varnames, asvarnames=varnames,
    choice_set=choice_set, choices=choices, alt_var=alt_var,
    choice_id=choice_id, base_alt="car",
    models=["multinomial", "mixed_logit"],
    allow_random=True, p_val=0.05,
    pre_spec_constraints=constraints.dict(),   # attach here
)
best = call_siman(params)
```

Constraints are enforced during solution generation, perturbation and post-evaluation
cleanup — violating specifications are never created, never mutated into, and pruned if
they somehow appear.

---

## Interpreting the dashboard

After every search a dashboard is printed:

```text
============================================================
  NEW BEST SOLUTION FOUND
============================================================
  Solution #            : 43
  Model type            : mixed_logit
  AS variables          : TIME, COST
  IS variables          : INCOME
  Random parameters     : TIME~n, COST~ln
  BIC                   : 658.22
  AIC                   : 634.90
  Log-likelihood        : -312.45
  ...
Evaluations : 247   Converged : 198   Accepted : 43
```

How to read it:

- **Lower BIC/AIC = better** fit-vs-complexity trade-off (when minimising).
- Every accepted solution has been through backward elimination — all reported
  coefficients satisfy p < `p_val`.
- **Random parameters** (`var~dist`) indicate taste heterogeneity in that attribute.
- For multi-objective runs the full Pareto archive is shown, one row per non-dominated
  solution.
- The returned `Solution` object contains everything programmatically: `asvars`,
  `isvars`, `randvars`, `corvars`, `bcvars`, `asc_ind`, `model_n`, `bic`, `aic`,
  `loglik`, `mae`, `converged`, `coeff`, `coeff_names`, `pvalues`, plus the fitted
  `model`.

---

## Output files

Each run writes timestamped artefacts next to your working directory (or `sa_runs/`):

| File | Content |
| ---- | ------- |
| `*_results.txt` | Human-readable log: settings, progress, final best solution |
| `*_progress.csv` | One row per iteration: iteration, current objective |
| console | Live heartbeat + final dashboard |

Set `id_num="mylabel"` on any `call_*` function to tag filenames with your own run id.

---

## Bundled datasets

Three classic choice datasets ship inside the package (`SearchLibrium/data/*.csv`) — no
download needed, works offline:

```python
from SearchLibrium import (
    load_electricity_data, load_travel_mode_data, load_swiss_metro_data, preview_datasets,
)

preview_datasets()               # prints shape + head of all three
df = load_swiss_metro_data()     # SM / train / car stated-preference study
```

| Name | Loader | Alts | Rows |
| ---- | ------ | ---- | ---- |
| `electricity` | `load_electricity_data()` | 4 | 17,232 |
| `travel_mode` | `load_travel_mode_data()` | 4 | 840 |
| `swiss_metro` | `load_swiss_metro_data()` | 3 | 24,948 |

> The three loaders use different column-naming conventions (e.g. `travel_mode`'s choice
> column is `"yes"/"no"` keyed by `mode`, not `0/1` keyed by `alt`). Each docstring shows
> the exact `Parameters(...)` call for that dataset — see `help(load_travel_mode_data)`.

---

## CLI

```bash
python -m SearchLibrium --info              # print package guide
python -m SearchLibrium --preview_datasets  # preview bundled datasets
python -m SearchLibrium --test_search       # MNL/MXL search demo on travel_mode
python -m SearchLibrium --test_search_nest  # nested-logit search demo
```

---

## Differential Evolution warm start

MLE can land in poor local optima on difficult likelihood surfaces (latent class models,
many random parameters). Enable a global DE pass before the gradient solver:

```python
params = Parameters(
    ...,
    de_init=True,      # turn ON DE warm start (off by default)
    de_popsize=6,      # DE population size
    de_maxiter=20,     # max DE generations
    de_tol=0.1,        # DE convergence tolerance
    de_polish=False,   # optional L-BFGS-B polish after DE
)
```

You can also pass `de_init=False` explicitly to guarantee it stays off.

---

## ML-guided latent classes

`SearchLibrium.lc_ml` implements a practical answer to *"what is the class-membership
model, and what is the best choice model inside each class?"*:

1. **Fit latent classes** with EM (`fit_latent_classes`).  The posterior class
   probabilities define behaviourally distinct segments without imposing a
   membership equation.
2. **Discover the membership model with ML** (`discover_membership`).  An Extra
   Trees classifier (or Random Forest) predicts class membership from
   person/household covariates.  You get cross-validated AUC / accuracy /
   log-loss, permutation importance, a compact multinomial logit and
   decision-tree rules.
3. **Search inside each class** (`search_within_classes`).  People are assigned
   to their most likely class, and the ordinary SearchLibrium search runs
   independently inside every class.  Each class gets its own best MNL/MXL/RRM/...
   specification.
4. **Or search jointly** (`search_joint_latent_class`).  The ML-discovered
   membership covariates seed a latent-class specification search in which
   SearchLibrium also searches the per-class utility specifications.

```python
from SearchLibrium import (
    fit_latent_classes, discover_membership, search_within_classes,
)

# long_df: balanced long format, one row per alternative per choice task
# person_frame: one row per person/panel, indexed by the panel id
lc = fit_latent_classes(
    long_df,
    utility_vars=["TIME", "COST", "ASC_TRAIN", "ASC_BUS"],
    n_classes=2, n_init=2, maxiter=120,
)

disc = discover_membership(
    lc, person_frame,
    candidate_vars=["INCOME", "CARS", "AGE", "LICENCE", "WORKSTATUS"],
    top_k=5,
)
print(disc.summary())            # CV scores + importance + decision rules
print(disc.selected_vars)        # the discovered membership covariates

# Assign each person to a class, then run the usual search per class.
assignment = dict(zip(lc.panel_ids, disc.hard_labels))
per_class = search_within_classes(
    long_df, assignment,
    utility_vars=["TIME", "COST", "ASC_TRAIN", "ASC_BUS"],
    models=["multinomial"], criterions=[("bic", -1)],
    ctrl=(300, 0.01, 15, 10),
)
for cls, best in per_class.items():
    print(cls, best["asvars"], best["bic"])
```

Notes:

- Class labels are estimated, so `discover_membership` scores are
  *pseudo-label* scores unless you fit the LC model on a training split and
  evaluate the classifier on held-out people.
- `search_within_classes` uses hard assignments; `search_joint_latent_class`
  keeps the soft membership equation.
- Use a held-out choice log-likelihood to compare the pooled and segmented
  models; per-class BICs are not directly comparable to a pooled BIC.
- A complete HHTS mode-choice example, including pooled-vs-segmented test
  log-likelihood and soft-membership prediction, is in
  `benchmarks/lc_ml_hhts.py`:

```bash
python benchmarks/lc_ml_hhts.py --classes 2 --ctrl 300,0.01,15,10
```

`membership_intercept=True` on `LatentClassMixedLogit` (or `'_inter'` in a
membership spec) adds the class-share constant to the membership equation.

---

## LLM-assisted experiment setup

Yes — the package ships an optional, provider-agnostic experiment assistant.
It drives the *setup* conversation (data path → response → model classes →
variable pruning → constraint hierarchy → objective), then runs the ordinary
SearchLibrium search, diagnoses the result, and can revise the constraints for
another round.

The LLM is **not required**.  With no API key it uses a deterministic offline
planner.  With a provider configured it receives only the schema and summary
statistics by default — never your rows.

```python
from SearchLibrium import ExperimentAssistant, LLMConfig

exp = ExperimentAssistant(
    data=r"C:\data\mode_choice.csv",
    response="choice",                     # the count/response column
    config=LLMConfig.from_env(),           # offline if nothing is configured
)

print(exp.profile().summary())             # file shape, dtypes, missingness
print(exp.roles().summary())               # choice / alt / ids / AS / IS

plan = exp.plan()                          # models, variables, constraints,
                                           # objectives, open questions
print(plan.summary())

best = exp.run(plan)                       # ordinary, full SearchLibrium search
issues = exp.diagnose(best)                # non-convergence, singularity,
                                           # class collapse, insignificance, ...
print(issues)
plan = exp.revise(issues)                  # apply suggested constraints
best = exp.run(plan)                       # retry with the revised plan
```

Interactive mode asks the questions directly:

```python
exp = ExperimentAssistant(interactive=True)
exp.chat()
```

Provider configuration is via `LLMConfig` or standard environment variables:

| Provider | Configuration |
| --- | --- |
| OpenAI / OpenAI-compatible | `OPENAI_API_KEY`, or `LLMConfig(provider="openai", model="gpt-4o-mini")` |
| Anthropic | `ANTHROPIC_API_KEY`, or `LLMConfig(provider="anthropic")` |
| Ollama (local) | `OLLAMA_HOST`, or `LLMConfig(provider="ollama")` |
| Downloaded GGUF (local) | `LLMConfig(provider="local", model_path=r"C:\models\model.gguf")` |
| Custom endpoint | `LLMConfig(provider="custom", base_url=..., api_key=...)` |
| Offline (default) | no configuration; deterministic planner |

### Using a free downloaded local LLM

The simplest route is **Ollama** (free, no API key):

```bash
ollama pull qwen2.5:7b-instruct
```

```python
from SearchLibrium import ExperimentAssistant, LLMConfig

exp = ExperimentAssistant(
    data=r"C:\data\mode_choice.csv",
    response="choice",
    config=LLMConfig(provider="ollama", model="qwen2.5:7b-instruct"),
)
```

If you already have a **GGUF file** (e.g. from Hugging Face, LM Studio, or
TheBloke), use the direct local backend:

```bash
pip install llama-cpp-python
```

```python
from SearchLibrium import ExperimentAssistant, LLMConfig, find_local_models

# Optional: search common model folders for *.gguf files.
print(find_local_models(r"C:\models"))

exp = ExperimentAssistant(
    data=r"C:\data\mode_choice.csv",
    response="choice",
    config=LLMConfig(
        provider="local",
        model_path=r"C:\models\Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        n_ctx=8192,
        n_gpu_layers=-1,   # offload all layers when the build supports it
    ),
)
```

LM Studio is also free and exposes an OpenAI-compatible local server:

```python
LLMConfig(
    provider="custom",
    base_url="http://localhost:1234/v1",
    api_key="lm-studio",
    model="local-model",
)
```

Suggested small models for experiment planning: **Qwen2.5-7B-Instruct**,
**Llama-3.1-8B-Instruct**, **Mistral-7B-Instruct**, or **Phi-3.5-mini**.
A 4-bit quantised 7B/8B model runs on a normal laptop CPU (slowly) or a
reasonably sized GPU. Once the model is downloaded, setup and planning are
fully offline; only the schema/summary is sent to the model.

Useful details:

- `ExperimentAssistant.plan(answers={...})` accepts explicit overrides such as
  `models`, `objectives`, `p_val`, `allow_random`, `force_include`,
  `force_exclude`, `mutually_exclusive` and `min_behavioral`.
- `diagnose` returns machine-readable `Issue` objects with a `patch` that
  `revise` can apply (e.g. add a mutual-exclusion constraint, increase
  `maxiter`, reduce the number of latent classes).
- `run_loop(max_rounds=3)` automates run → diagnose → revise → re-run.
- `send_data=False` (the default) keeps raw values local; only column names,
  dtypes and summary statistics are sent to a remote provider.
- `read_table` supports CSV/TSV, Parquet, pickle, JSON, Excel and Stata.

A zero-configuration demo on the bundled travel-mode dataset:

```bash
python benchmarks/llm_setup_demo.py
```

---

## Checking a specification before estimation

A model can converge, pass a rank test and still give a table that is misread.
`check_choice_data` looks for the common causes in a long data frame:

```python
from SearchLibrium import check_choice_data

for finding in check_choice_data(
        df, ["distance", "AC_all", "AS_all"],
        case="trip_id", alternative="suburb", choice="chosen",
        person="person_id", person_columns=["age_group", "gender"]):
    print(finding.kind, finding.terms, finding.message)
```

| `kind` | Problem |
|---|---|
| `component` | A total is entered next to one of its own parts (`AC + AS` and `AS`), so the part's coefficient is a difference, not an effect |
| `interchangeable` | Two terms correlate at 0.95 or more within choice sets |
| `no_variation` | A term is constant within every choice set |
| `outcome_derived` | An attraction measure ranks alternatives as the observed choices do; it may have been counted from them (needs six or more alternatives) |
| `mixed_people` | A fixed trait changes within a person id, so grouped folds and clustered errors may be wrong |

`duplicate_alternatives(names, distances)` lists alternatives that may be one
place under two names. The pairs are for review: real neighbours can qualify.

Every search logs these findings for its candidate pool when it starts, the
BI-ACDC models warn about interchangeable terms when they are fitted, and
`prepare_acdc2_frame` warns about duplicate sites and about attributes that
share one geography. For those, `pool=True` gives one `AC_all` and one `AS_all`
column, used with `BIACDCSpec(acdc=("all",))`.

---

## Troubleshooting & FAQ

**A model reports `converged: False`.**
Convergence flags come straight from the optimiser. Common remedies: increase
`maxiter`, loosen `ftol`/`gtol` slightly, scale very large monetary variables (e.g.
divide costs by 100), or enable `de_init=True` for multimodal surfaces.

**My search is slow.**
Mixed models dominate runtime: reduce `n_draws` (250–500 is often enough for search;
increase only for the final fit), restrict `models=[...]` to what you actually need,
or shrink `ctrl` iterations. Use `estimate_ctrl(params)` to sanity-check the budget
before launching.

**Do I need `ind_id`?**
For pure MNL/nested/ordered fits, `ind_id = choice_id` is fine. Mixed logit and other
panel models use `ind_id` to group repeated observations per individual.

**Can I force certain variables in/out?**
Yes — see [Constraints](#constraints).

**Windows console shows mojibake/odd symbols.**
The dashboards use box-drawing characters; they degrade gracefully on non-UTF-8
consoles. Setting `PYTHONIOENCODING=utf-8` gives pixel-perfect output.

**Reproducibility.**
Set numpy's seed before searching: `np.random.seed(42)` — the heuristics draw from
numpy's global generator.

---

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use SearchLibrium in academic work, please cite:

```text
Ahern, Z., Taco Morales, M.F., Paz, A., Beeramole, P., & Burdett, R. (2026).
SearchLibrium: Automated discrete choice model search.
https://pypi.org/project/SearchLibrium/
```
